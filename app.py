from flask import Flask, request, jsonify, send_file
import ffmpeg
import os
import uuid
from scipy.io import wavfile
from scipy.signal import find_peaks
import numpy as np
import io
import wave
from PIL import Image
from pillow_heif import register_heif_opener
import cv2
import tempfile
import shutil
import time
import requests
from ssrf_guard import safe_get, is_reference_container, SAFE_MEDIA_EXTENSIONS  # SSRF-safe fetch + media input checks
from video_norm import concat_pair_vf, concat_n_vf  # concat filters (square pixels, see module)
from documents.routes import bp as documents_bp  # PDF / Excel building, pictures out of files
register_heif_opener()

app = Flask(__name__)
app.register_blueprint(documents_bp)

# Request body cap (Werkzeug answers 413 before a route reads the body). The
# largest legit caller is a user upload forwarded by ropewalk-back
# (/transform-video, /extract-*-frame, /concat …), bounded by the host nginx
# client_max_body_size 500M, so the default sits just above it. Override with
# CONVERTER_MAX_CONTENT_MB.
MAX_CONTENT_MB = int(os.environ.get('CONVERTER_MAX_CONTENT_MB', '512'))
app.config['MAX_CONTENT_LENGTH'] = MAX_CONTENT_MB * 1024 * 1024


@app.errorhandler(413)
def request_too_large(_error):
    return jsonify({'error': f'Request body exceeds {MAX_CONTENT_MB} MB'}), 413

from werkzeug.middleware.proxy_fix import ProxyFix
app.wsgi_app = ProxyFix(app.wsgi_app)

# Configuration for temp directory
CONFIG = {
    'temp_dir': '/tmp'
}

def calculate_peaks(channel_data, sample_rate, num_peaks=300):
    # Calculate peaks for visualization in WaveSurfer
    # num_peaks is the fixed number of peaks we want to calculate
    window_size = len(channel_data) // num_peaks
    peaks = []
    for i in range(num_peaks):
        window_start = i * window_size
        window_end = window_start + window_size
        window = channel_data[window_start:window_end]
        if len(window) == 0:
            break
        peak = np.max(np.abs(window)) / 32767.0  # Normalize to range [-1, 1]
        peaks.append(peak)
        
    return peaks

@app.route('/add_watermark', methods=['POST'])
def add_watermark():
    if 'file' not in request.files:
        return 'No file part', 400

    image_file = request.files['file']
    main_image = Image.open(image_file).convert("RGBA")
    
    # Crop to square if image is vertical
    width, height = main_image.size
    if height > width:
        # Calculate the crop box for center square
        crop_size = width
        top = (height - width) // 2
        bottom = top + crop_size
        crop_box = (0, top, width, bottom)
        main_image = main_image.crop(crop_box)

    watermark = Image.open('ropewalk-watermark.png').convert("RGBA")

    # Calculate new watermark size (15% of image width)
    new_height = int(main_image.width * 0.15)
    aspect_ratio = watermark.width / watermark.height
    new_width = int(new_height * aspect_ratio)

    watermark = watermark.resize((new_width, new_height), Image.LANCZOS)

    position = (0, main_image.height - watermark.height)

    watermarked = Image.new('RGBA', main_image.size)

    watermarked.paste(main_image, (0, 0))

    watermarked.paste(watermark, position, mask=watermark)

    watermarked = watermarked.convert("RGB")

    img_io = io.BytesIO()
    watermarked.save(img_io, 'WEBP', quality=95)  # Adjust quality as needed

    img_io.seek(0)

    return send_file(
        img_io,
        mimetype='image/webp',
        as_attachment=True,
        download_name='watermarked_image.webp'
    )

@app.route('/convert', methods=['POST'])
def convert_audio():
    # Check if the post request has the file part
    if 'file' not in request.files:
        return 'No file part', 400
    file = request.files['file']
    if file.filename == '':
        return 'No selected file', 400
    if file:
        # Save the original file
        original_filename = str(uuid.uuid4())
        input_path = f'/tmp/{original_filename}'
        file.save(input_path)

        # Set the output path
        output_filename = f'{original_filename}.mp3'
        output_path = f'/tmp/{output_filename}'

        # Convert the file
        stream = ffmpeg.input(input_path)
        stream = ffmpeg.output(stream, output_path, audio_bitrate='320k')
        ffmpeg.run(stream)

        # Send the converted file
        return send_file(output_path, as_attachment=True)

@app.route('/track-meta', methods=['POST'])
def get_track_meta():
    # Check if the post request has the file part
    if 'file' not in request.files:
        return 'No file part', 400
    file = request.files['file']
    if file.filename == '':
        return 'No selected file', 400
    if file:
        # Save the uploaded file
        original_filename = str(uuid.uuid4())
        input_path = f'/tmp/{original_filename}'
        output_wav_path = f'{input_path}.wav'
        file.save(input_path)

        # Convert the file to WAV format for processing
        ffmpeg.input(input_path).output(output_wav_path).run()

        # Read the WAV file data
        with wave.open(output_wav_path, 'r') as wav_file:
            frames = wav_file.readframes(wav_file.getnframes())
            channels = wav_file.getnchannels()
            sample_rate = wav_file.getframerate()  # Get the sample rate from the file
            num_frames = wav_file.getnframes()  # Get the number of frames from the file
            duration = num_frames / float(sample_rate)  # Calculate the duration of the track

            # Convert frames to numpy array
            frame_data = np.frombuffer(frames, dtype=np.int16)
            if channels == 1:
                # Duplicate the mono channel data for stereo processing
                left_channel = right_channel = frame_data
            elif channels == 2:
                # Split stereo into left and right channels
                left_channel = frame_data[::2]
                right_channel = frame_data[1::2]
            else:
                return 'Audio file has more than 2 channels', 400

        # Find peaks for WaveSurfer
        left_peaks = calculate_peaks(left_channel, sample_rate)
        right_peaks = calculate_peaks(right_channel, sample_rate)

        # Clean up the temporary files
        os.remove(input_path)
        os.remove(output_wav_path)

        return jsonify({'left_peaks': left_peaks, 'right_peaks': right_peaks, 'duration': duration})

@app.route('/convert-image', methods=['POST'])
def convert_image():
    # Check if the post request has the file part and required parameters
    if 'file' not in request.files:
        return 'No file part', 400
    file = request.files['file']
    if file.filename == '':
        return 'No selected file', 400

    # Check for output format in the request
    output_format = request.form.get('outputFormat', 'webp').lower()  # Default to webp if not specified
    try:
        desired_width = int(request.form.get('width', 0))
        desired_height = int(request.form.get('height', 0))
        watermark = request.form.get('watermark', None)  # This example does not implement watermarking
    except ValueError:
        return 'Invalid parameters', 400

    if file:
        # Open the image
        img = Image.open(file.stream)

        # Apply EXIF orientation so portrait phone photos (esp. HEIC from iOS)
        # don't end up sideways in the converted output. Pillow exposes a
        # helper that rotates pixels and strips the EXIF Orientation tag.
        try:
            from PIL import ImageOps
            img = ImageOps.exif_transpose(img)
        except Exception:
            pass

        # Preserve EXIF on JPEG output (camera metadata; orientation is now
        # baked into pixels above). WebP/PNG ignore the exif kwarg silently.
        exif_bytes = img.info.get('exif') or b''

        # If no desired dimensions are provided, skip resizing and cropping
        if desired_width > 0 and desired_height > 0:
            # Calculate the desired aspect ratio
            desired_aspect_ratio = desired_width / desired_height
            original_width, original_height = img.size
            original_aspect_ratio = original_width / original_height

            if original_aspect_ratio > desired_aspect_ratio:
                # The image is wider than the desired aspect ratio, so crop the sides
                new_height = original_height
                new_width = int(desired_aspect_ratio * new_height)
                left = (original_width - new_width) / 2
                top = 0
                right = (original_width + new_width) / 2
                bottom = original_height
            else:
                # The image is taller than the desired aspect ratio, so crop the top and bottom
                new_width = original_width
                new_height = int(new_width / desired_aspect_ratio)
                left = 0
                top = (original_height - new_height) / 2
                right = original_width
                bottom = (original_height + new_height) / 2

            img = img.crop((left, top, right, bottom))
            img = img.resize((desired_width, desired_height), Image.LANCZOS)
        # Else, proceed without resizing or cropping

        # Convert to the desired format. JPEG/WebP must be RGB (drop alpha).
        if output_format in ('jpeg', 'jpg') and img.mode in ('RGBA', 'LA', 'P'):
            img = img.convert('RGB')
        img_io = io.BytesIO()
        save_kwargs = {'format': output_format.upper(), 'quality': 95}
        if exif_bytes and output_format in ('jpeg', 'jpg', 'webp'):
            save_kwargs['exif'] = exif_bytes
        img.save(img_io, **save_kwargs)
        img_io.seek(0)

        return send_file(img_io, mimetype=f'image/{output_format}')

    return 'File processing error', 500

def find_closest_dimension(original_width, original_height, allowed_dimensions):
    """
    Finds the closest dimension from the allowed dimensions based on the closest aspect ratio.
    """
    original_aspect_ratio = original_width / original_height
    closest_dimension = allowed_dimensions[0]
    smallest_diff = float('inf')
    for width, height in allowed_dimensions:
        current_diff = abs((width / height) - original_aspect_ratio)
        if current_diff < smallest_diff:
            closest_dimension = (width, height)
            smallest_diff = current_diff
    return closest_dimension

def resize_and_crop(img, target_width, target_height):
    """
    Resize and crop the PIL Image to the target dimensions.
    """
    original_width, original_height = img.size
    original_aspect_ratio = original_width / original_height
    target_aspect_ratio = target_width / target_height

    if original_aspect_ratio > target_aspect_ratio:
        # The image is wider than the target aspect ratio, resize based on height
        resize_height = target_height
        resize_width = int(resize_height * original_aspect_ratio)
    else:
        # The image is taller than the target aspect ratio, resize based on width
        resize_width = target_width
        resize_height = int(resize_width / original_aspect_ratio)

    img_resized = img.resize((resize_width, resize_height), Image.Resampling.LANCZOS)

    # Calculate cropping box
    x_center = resize_width / 2
    y_center = resize_height / 2
    x0 = int(x_center - target_width / 2)
    y0 = int(y_center - target_height / 2)
    x1 = int(x_center + target_width / 2)
    y1 = int(y_center + target_height / 2)

    img_cropped = img_resized.crop((x0, y0, x1, y1))
    return img_cropped

@app.route('/transform-reference', methods=['POST'])
def transform_image():
    if 'file' not in request.files or 'dimensions' not in request.form:
        return 'Missing file or dimensions', 400
    file = request.files['file']
    dimensions_str = request.form['dimensions']
    output_format = request.form.get('output_format', 'webp').lower()  # Default to webp if not specified
    
    if file.filename == '':
        return 'No selected file', 400

    # Parse dimensions from the requestfileType
    allowed_dimensions = parse_dimensions(dimensions_str)
    if not allowed_dimensions:
        return 'Invalid dimensions format', 400

    # Load the image
    img = Image.open(file.stream)

    # Find the closest dimension based on the aspect ratio
    closest_dimension = find_closest_dimension(*img.size, allowed_dimensions)

    # Resize and crop the image to exactly match the closest dimension
    img_transformed = resize_and_crop(img, *closest_dimension)

    output = io.BytesIO()
    img_format = img.format if img.format is not None else 'JPEG'  # Default to JPEG if format is not detected
    img_transformed.save(output, format=output_format)
    output.seek(0)

    # Send the transformed file
    return send_file(output, mimetype=f'image/{img_format.lower()}', as_attachment=True, download_name=f'transformed.{img_format.lower()}')

def parse_dimensions(dimensions_str):
    """
    Parses the dimensions from a string format (e.g., "1024x1024,1152x896") into a list of tuples.
    """
    dimensions = []
    for dim_str in dimensions_str.split(','):
        try:
            width, height = map(int, dim_str.split('x'))
            dimensions.append((width, height))
        except ValueError:
            continue  # Skip invalid formats
    return dimensions

def ensure_dirs():
    """Ensure necessary directories exist"""
    os.makedirs(CONFIG['temp_dir'], exist_ok=True)

def validate_ffmpeg():
    """Validate that ffmpeg is working properly"""
    try:
        # Test ffmpeg availability by running a simple command
        import subprocess
        result = subprocess.run(['ffmpeg', '-version'], capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            print("FFmpeg validation successful")
            return True
        else:
            print(f"FFmpeg validation failed with return code: {result.returncode}")
            return False
    except FileNotFoundError:
        print("FFmpeg not found in PATH")
        return False
    except Exception as e:
        print(f"FFmpeg validation failed: {e}")
        return False

def download_remote_file_if_needed(url_or_path, temp_dir, file_type, allow_local=None):
    """
    Download a remote file if URL is provided, otherwise return the local path.
    Returns the local path to the file.
    """
    if url_or_path.startswith(('http://', 'https://')):
        # Download remote file
        try:
            print(f"Starting download of {file_type} from: {url_or_path}")
            response = safe_get(url_or_path, stream=True, timeout=60)
            response.raise_for_status()

            # Check content length
            content_length = response.headers.get('content-length')
            if content_length:
                content_length = int(content_length)
                if content_length < 1000:
                    raise Exception(f"Remote file is too small ({content_length} bytes)")
                print(f"Expected file size: {content_length} bytes")

            # Determine file extension from content-type or URL. Only plain
            # media extensions: a playlist / concat / SDP name (.m3u8, .txt…)
            # would make ffmpeg fetch the URLs listed inside it, unguarded.
            content_type = response.headers.get('content-type', '').lower()
            if 'mpegurl' in content_type or 'sdp' in content_type:
                raise Exception(f"Unsupported {file_type} content type: {content_type}")
            if 'video' in content_type:
                ext = '.mp4'
            elif 'audio' in content_type:
                ext = '.mp3'
            else:
                # Extract extension from URL
                from urllib.parse import urlparse
                parsed_url = urlparse(url_or_path)
                ext = os.path.splitext(parsed_url.path)[1].lower()
                if ext not in SAFE_MEDIA_EXTENSIONS:
                    ext = '.mp4'

            temp_filename = f"{file_type}_{uuid.uuid4()}{ext}"
            temp_path = os.path.join(temp_dir, temp_filename)

            downloaded_size = 0
            with open(temp_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
                        downloaded_size += len(chunk)

            # Verify download was successful
            if content_length and downloaded_size != content_length:
                raise Exception(f"Download incomplete: expected {content_length} bytes, got {downloaded_size} bytes")

            if downloaded_size < 1000:
                raise Exception(f"Downloaded file is too small ({downloaded_size} bytes)")

            # ffmpeg detects HLS / concat / SDP / playlists by content too.
            if is_reference_container(temp_path):
                raise Exception(f"Unsupported {file_type}: playlists and reference files are not accepted")

            print(f"Successfully downloaded {file_type}: {temp_path} ({downloaded_size} bytes)")
            return temp_path

        except requests.exceptions.Timeout:
            raise Exception(f"Download timeout for {file_type} from {url_or_path}")
        except requests.exceptions.RequestException as e:
            raise Exception(f"Network error downloading {file_type} from {url_or_path}: {str(e)}")
        except Exception as e:
            raise Exception(f"Failed to download {file_type} from {url_or_path}: {str(e)}")
    else:
        # Every caller passes a request value: a bare path here would let any
        # caller on the network make ffmpeg read files off this box.
        # Only the smoke-test container opts in (CONVERTER_ALLOW_LOCAL_PATHS=1).
        if allow_local is None:
            allow_local = os.environ.get('CONVERTER_ALLOW_LOCAL_PATHS') == '1'
        if not allow_local:
            raise Exception(f"{file_type} must be an http(s) URL")
        # Local file path - validate it exists
        if not os.path.exists(url_or_path):
            raise Exception(f"Local {file_type} file does not exist: {url_or_path}")

        file_size = os.path.getsize(url_or_path)
        if file_size < 1000:
            raise Exception(f"Local {file_type} file is too small ({file_size} bytes): {url_or_path}")

        print(f"Using local {file_type} file: {url_or_path} ({file_size} bytes)")
        return url_or_path

def _media_duration_seconds(path):
    """Probe a media file's container duration; None when unavailable."""
    try:
        probe = ffmpeg.probe(path)
        return float(probe['format']['duration'])
    except Exception as e:
        print(f"Could not probe duration of {path}: {e}")
        return None

def add_audio_to_video(video_path, audio_path, output_path, audio_delay_ms=0,
                       duration_policy='trimAudio'):
    """
    Merge audio with video using ffmpeg, with optional audio delay.

    duration_policy controls what happens when the audio (plus delay) outlasts
    the video — without a policy ffmpeg writes the container to the longer
    stream, leaving a tail with no video frames ("stuck" playback):
      trimAudio       (default) cap output at the shorter stream (-shortest)
      freezeLastFrame clone the last video frame until the audio ends (tpad)
      loopVideo       loop the video from the start until the audio ends
    Unknown values fall back to trimAudio.
    """
    try:
        # Validate input files exist and are readable
        if not os.path.exists(video_path):
            raise Exception(f"Video file does not exist: {video_path}")
        if not os.path.exists(audio_path):
            raise Exception(f"Audio file does not exist: {audio_path}")

        # Check file sizes to ensure they're not empty
        video_size = os.path.getsize(video_path)
        audio_size = os.path.getsize(audio_path)

        if video_size < 100:
            raise Exception(f"Video file is too small or empty: {video_size} bytes")
        if audio_size < 100:
            raise Exception(f"Audio file is too small or empty: {audio_size} bytes")

        print(f"Merging video ({video_size} bytes) with audio ({audio_size} bytes)")

        if duration_policy not in ('trimAudio', 'freezeLastFrame', 'loopVideo'):
            print(f"Unknown durationPolicy '{duration_policy}', falling back to trimAudio")
            duration_policy = 'trimAudio'

        video_input = (ffmpeg.input(video_path, stream_loop=-1)
                       if duration_policy == 'loopVideo'
                       else ffmpeg.input(video_path))
        audio_input = ffmpeg.input(audio_path)
        # Select the audio stream BEFORE filtering: a filter node has no
        # named 'a' pad, so `filtered.audio` later asked ffmpeg for a
        # non-existent label ("Output with label 's0:a' does not exist") and
        # every merge with audioDelayMs != 0 failed.
        audio_stream = audio_input.audio

        # Apply audio delay if specified
        if audio_delay_ms != 0:
            delay_seconds = audio_delay_ms / 1000.0
            audio_stream = audio_stream.filter('adelay', f"{delay_seconds}s|{delay_seconds}s")

        video_stream = video_input.video
        extra_output_args = {}
        if duration_policy in ('freezeLastFrame', 'loopVideo'):
            video_dur = _media_duration_seconds(video_path)
            audio_dur = _media_duration_seconds(audio_path)
            audio_end = (audio_dur + audio_delay_ms / 1000.0) if audio_dur is not None else None
            if duration_policy == 'freezeLastFrame':
                if video_dur is not None and audio_end is not None and audio_end > video_dur:
                    video_stream = video_stream.filter(
                        'tpad', stop_mode='clone',
                        stop_duration=round(audio_end - video_dur, 3))
                elif audio_end is None:
                    print("freezeLastFrame: durations unavailable, behaving like trimAudio")
            else:  # loopVideo
                # -shortest alone overshoots on a looped input (the video
                # encoder runs ahead of the muxer's stop decision); cap the
                # output hard at the audio end instead.
                if audio_end is not None:
                    extra_output_args['t'] = round(audio_end, 3)
                else:
                    print("loopVideo: audio duration unavailable, behaving like trimAudio")

        # Combine video and audio. -shortest caps the container at the shorter
        # stream in every policy: trimAudio directly; freezeLastFrame/loopVideo
        # after the video has been padded/looped to (at least) the audio length.
        output = ffmpeg.output(
            video_stream,
            audio_stream,
            output_path,
            vcodec='libx264',
            acodec='aac',
            audio_bitrate='128k',
            video_bitrate='2M',
            movflags='faststart',
            shortest=None,
            **extra_output_args
        )

        # Run ffmpeg without quiet mode to see any errors
        ffmpeg.run(output, overwrite_output=True)

        # Verify the output file was created and has content
        if not os.path.exists(output_path):
            raise Exception(f"FFmpeg failed to create output file: {output_path}")

        output_size = os.path.getsize(output_path)
        if output_size < 1000:
            raise Exception(f"Output file is too small ({output_size} bytes), likely corrupted")

        print(f"Successfully created merged video: {output_path} ({output_size} bytes)")

    except ffmpeg.Error as e:
        # Handle FFmpeg specific errors
        error_msg = "FFmpeg error"
        if hasattr(e, 'stderr') and e.stderr:
            error_msg += f": {e.stderr.decode('utf-8', errors='ignore')}"
        elif str(e):
            error_msg += f": {str(e)}"
        raise Exception(f"Failed to merge audio with video: {error_msg}")
    except Exception as e:
        raise Exception(f"Failed to merge audio with video: {str(e)}")

@app.route('/extract-first-frame', methods=['POST'])
def extract_first_frame():
    if 'file' not in request.files:
        return 'No file part', 400
    
    file = request.files['file']
    if file.filename == '':
        return 'No selected file', 400

    # Save the uploaded video file temporarily
    temp_video_path = f'/tmp/{str(uuid.uuid4())}.mp4'
    file.save(temp_video_path)

    # Optional seek: extract the frame at timestampSec instead of frame 0.
    try:
        timestamp_sec = float(request.form.get('timestampSec', 0) or 0)
    except (TypeError, ValueError):
        timestamp_sec = 0

    try:
        # Open the video file
        cap = cv2.VideoCapture(temp_video_path)
        if timestamp_sec > 0:
            cap.set(cv2.CAP_PROP_POS_MSEC, timestamp_sec * 1000.0)

        # Read the frame at the current position (start when no seek given)
        ret, frame = cap.read()
        if not ret and timestamp_sec > 0:
            # Seek past the end — fall back to the first frame.
            cap.set(cv2.CAP_PROP_POS_MSEC, 0)
            ret, frame = cap.read()
        if not ret:
            return 'Could not extract frame from video', 400

        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Convert to PIL Image
        img = Image.fromarray(frame_rgb)
        
        # Save to bytes buffer
        img_io = io.BytesIO()
        img.save(img_io, 'WEBP', quality=95)
        img_io.seek(0)

        # Clean up
        cap.release()
        os.remove(temp_video_path)

        return send_file(
            img_io,
            mimetype='image/webp',
            as_attachment=True,
            download_name='first_frame.webp'
        )

    except Exception as e:
        # Clean up in case of error
        if os.path.exists(temp_video_path):
            os.remove(temp_video_path)
        return f'Error processing video: {str(e)}', 500


@app.route('/merge-audio', methods=['POST'])
def merge_audio_with_video_endpoint():
    """Merge provided audio with a video and return the merged video stream."""
    temp_dir = None
    temp_output_path = None
    will_stream = False
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No JSON data provided'}), 400

        video_url = data.get('videoUrl')
        audio_url = data.get('audioUrl')
        options = data.get('options', {}) or {}
        audio_delay_ms = int(options.get('audioDelayMs', 0) or 0)
        duration_policy = str(options.get('durationPolicy') or 'trimAudio')

        if not video_url:
            return jsonify({'error': 'videoUrl is required'}), 400
        if not audio_url:
            return jsonify({'error': 'audioUrl is required'}), 400

        ensure_dirs()

        # Validate ffmpeg availability
        if not validate_ffmpeg():
            return jsonify({'error': 'FFmpeg is not available or not working properly'}), 500

        temp_dir = tempfile.mkdtemp(dir=CONFIG['temp_dir'])

        # Resolve local paths (supports remote URLs)
        print(f"Downloading video from: {video_url}")
        local_video_path = download_remote_file_if_needed(video_url, temp_dir, 'video')
        print(f"Downloading audio from: {audio_url}")
        local_audio_path = download_remote_file_if_needed(audio_url, temp_dir, 'audio')

        if not local_video_path or not os.path.exists(local_video_path):
            return jsonify({'error': 'Video file not found after resolution'}), 404
        if not local_audio_path or not os.path.exists(local_audio_path):
            return jsonify({'error': 'Audio file not found after resolution'}), 404

        # Validate downloaded files
        try:
            video_size = os.path.getsize(local_video_path)
            audio_size = os.path.getsize(local_audio_path)
            print(f"Downloaded video size: {video_size} bytes")
            print(f"Downloaded audio size: {audio_size} bytes")

            if video_size < 1000:
                return jsonify({'error': f'Video file is too small ({video_size} bytes)'}), 400
            if audio_size < 1000:
                return jsonify({'error': f'Audio file is too small ({audio_size} bytes)'}), 400

        except OSError as e:
            return jsonify({'error': f'Error validating downloaded files: {str(e)}'}), 500

        # Prepare output filename
        timestamp = int(time.time())
        output_filename = f"merged_with_audio_{timestamp}.mp4"
        temp_output_path = os.path.join(temp_dir, output_filename)

        # Combine (replace video audio with provided audio track)
        add_audio_to_video(local_video_path, local_audio_path, temp_output_path,
                           audio_delay_ms, duration_policy)

        # Double-check the output file exists and is valid (prevent race condition)
        if not os.path.exists(temp_output_path):
            return jsonify({'error': 'Failed to create merged video file'}), 500

        try:
            output_size = os.path.getsize(temp_output_path)
            if output_size < 1000:
                return jsonify({'error': f'Merged video file is too small ({output_size} bytes)'}), 500
            print(f"Merged video file size: {output_size} bytes")
        except OSError as e:
            return jsonify({'error': f'Error validating merged video file: {str(e)}'}), 500

        def generate():
            try:
                # Check file exists right before opening to prevent race condition
                if not os.path.exists(temp_output_path):
                    raise Exception("Output file was deleted before streaming could begin")

                with open(temp_output_path, 'rb') as video_file:
                    while True:
                        chunk = video_file.read(8192)
                        if not chunk:
                            break
                        yield chunk
            except Exception as stream_error:
                print(f"Error during streaming: {stream_error}")
                raise
            finally:
                try:
                    if os.path.exists(temp_output_path):
                        os.unlink(temp_output_path)
                        print(f"Cleaned up temp file: {temp_output_path}")
                except Exception as cleanup_error:
                    print(f"Failed to clean up temp file: {cleanup_error}")
                # Also remove the temp directory now that streaming is complete
                try:
                    if temp_dir and os.path.exists(temp_dir):
                        shutil.rmtree(temp_dir)
                        print(f"Cleaned up temp directory: {temp_dir}")
                except Exception as cleanup_error:
                    print(f"Failed to clean up temp directory {temp_dir}: {cleanup_error}")

        response = app.response_class(
            generate(),
            mimetype='video/mp4',
            headers={
                'Content-Disposition': f'attachment; filename="{output_filename}"',
                'Content-Type': 'video/mp4',
                'X-Filename': output_filename
            }
        )
        will_stream = True
        return response
    except Exception as e:
        print(f"Error in merge_audio_with_video_endpoint: {e}")
        if temp_output_path and os.path.exists(temp_output_path):
            try:
                os.unlink(temp_output_path)
            except Exception:
                pass
        return jsonify({'error': str(e)}), 500
    finally:
        # If we returned a streaming response, defer cleanup to the generator's finally
        if temp_dir and os.path.exists(temp_dir) and not will_stream:
            try:
                shutil.rmtree(temp_dir)
            except Exception as cleanup_error:
                print(f"Failed to clean up temp directory {temp_dir}: {cleanup_error}")


@app.route('/mix-audio', methods=['POST'])
def mix_audio():
    """Combine 2-10 audio tracks into one file.

    JSON body:
      tracks: [{ url, volume?: float (default 1.0), offsetMs?: int (default 0) }]
      mode: 'mix' (overlay, default) | 'concat' (sequential; offsets ignored)
      outputFormat: 'mp3' (default) | 'wav' | 'm4a'
    """
    temp_dir = None
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No JSON data provided'}), 400

        tracks = data.get('tracks')
        if not isinstance(tracks, list) or not (2 <= len(tracks) <= 10):
            return jsonify({'error': 'tracks must be an array of 2-10 items'}), 400
        mode = str(data.get('mode') or 'mix')
        if mode not in ('mix', 'concat'):
            return jsonify({'error': "mode must be 'mix' or 'concat'"}), 400
        output_format = str(data.get('outputFormat') or 'mp3').lower()
        codec_map = {
            'mp3': ('libmp3lame', 'audio/mpeg'),
            'wav': ('pcm_s16le', 'audio/wav'),
            'm4a': ('aac', 'audio/mp4'),
        }
        if output_format not in codec_map:
            return jsonify({'error': f'Unsupported outputFormat: {output_format}'}), 400
        acodec, mime = codec_map[output_format]

        ensure_dirs()
        if not validate_ffmpeg():
            return jsonify({'error': 'FFmpeg is not available or not working properly'}), 500

        temp_dir = tempfile.mkdtemp(dir=CONFIG['temp_dir'])
        local_paths = []
        volumes = []
        offsets_ms = []
        for i, track in enumerate(tracks):
            url = (track or {}).get('url')
            if not url:
                return jsonify({'error': f'tracks[{i}].url is required'}), 400
            local_paths.append(download_remote_file_if_needed(url, temp_dir, f'audio{i}'))
            try:
                volumes.append(float(track.get('volume', 1.0) or 1.0))
            except (TypeError, ValueError):
                return jsonify({'error': f'tracks[{i}].volume must be a number'}), 400
            try:
                offsets_ms.append(max(0, int(track.get('offsetMs', 0) or 0)))
            except (TypeError, ValueError):
                return jsonify({'error': f'tracks[{i}].offsetMs must be an integer'}), 400

        output_path = os.path.join(temp_dir, f'mixed.{output_format}')

        import subprocess
        cmd = ['ffmpeg', '-y']
        for p in local_paths:
            cmd += ['-i', p]

        n = len(local_paths)
        filters = []
        labels = []
        for i in range(n):
            # Normalize rate/layout first — concat and amix require uniform
            # stream parameters across all inputs.
            steps = ['aformat=sample_rates=44100:channel_layouts=stereo',
                     f'volume={volumes[i]}']
            if mode == 'mix' and offsets_ms[i] > 0:
                # adelay needs one value per channel; 'all=1' applies to all
                steps.append(f'adelay={offsets_ms[i]}:all=1')
            filters.append(f'[{i}:a]{",".join(steps)}[a{i}]')
            labels.append(f'[a{i}]')
        if mode == 'mix':
            filters.append(
                f'{"".join(labels)}amix=inputs={n}:duration=longest:normalize=0[out]')
        else:
            filters.append(f'{"".join(labels)}concat=n={n}:v=0:a=1[out]')

        cmd += ['-filter_complex', ';'.join(filters), '-map', '[out]', '-c:a', acodec]
        if output_format == 'mp3':
            cmd += ['-b:a', '320k']
        cmd += [output_path]

        result = subprocess.run(cmd, capture_output=True, timeout=300)
        if result.returncode != 0:
            err = result.stderr.decode('utf-8', errors='ignore')[-2000:]
            return jsonify({'error': f'ffmpeg mix failed: {err}'}), 500

        if not os.path.exists(output_path) or os.path.getsize(output_path) < 1000:
            return jsonify({'error': 'Mixed audio output is missing or too small'}), 500

        return send_file(
            output_path,
            mimetype=mime,
            as_attachment=True,
            download_name=f'mixed.{output_format}'
        )
    except Exception as e:
        print(f"Error in mix_audio: {e}")
        return jsonify({'error': str(e)}), 500
    finally:
        # send_file has fully buffered/streamed from the open fd by teardown on
        # small files; keep parity with other routes and clean the temp dir.
        if temp_dir and os.path.exists(temp_dir):
            try:
                shutil.rmtree(temp_dir)
            except Exception as cleanup_error:
                print(f"Failed to clean up temp directory {temp_dir}: {cleanup_error}")


@app.route('/video-duration', methods=['POST'])
def get_video_duration():
    """Get video duration from a video URL"""
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No JSON data provided'}), 400

        video_url = data.get('url')
        if not video_url:
            return jsonify({'error': 'videoUrl is required'}), 400

        ensure_dirs()

        # Validate ffmpeg availability
        if not validate_ffmpeg():
            return jsonify({'error': 'FFmpeg is not available or not working properly'}), 500

        temp_dir = None
        try:
            temp_dir = tempfile.mkdtemp(dir=CONFIG['temp_dir'])

            # Download or resolve the video file
            print(f"Processing video from: {video_url}")
            local_video_path = download_remote_file_if_needed(video_url, temp_dir, 'video')

            if not local_video_path or not os.path.exists(local_video_path):
                return jsonify({'error': 'Video file not found after resolution'}), 404

            # Validate downloaded file
            file_size = os.path.getsize(local_video_path)
            if file_size < 1000:
                return jsonify({'error': f'Video file is too small ({file_size} bytes)'}), 400

            print(f"Video file size: {file_size} bytes")

            # Probe video to get duration
            probe = ffmpeg.probe(local_video_path)

            # Find video stream
            video_stream = None
            for stream in probe.get('streams', []):
                if stream.get('codec_type') == 'video':
                    video_stream = stream
                    break

            if not video_stream:
                return jsonify({'error': 'No video stream found in the file'}), 400

            # Get duration from format info (more reliable)
            format_info = probe.get('format', {})
            duration = float(format_info.get('duration', 0))

            # Fallback to stream duration if format duration is not available
            if duration == 0 and video_stream.get('duration'):
                duration = float(video_stream.get('duration', 0))

            if duration == 0:
                return jsonify({'error': 'Could not determine video duration'}), 400

            # Get additional video information
            width = int(video_stream.get('width', 0))
            height = int(video_stream.get('height', 0))

            def parse_fps(fps_str):
                try:
                    if '/' in str(fps_str):
                        num, den = map(float, str(fps_str).split('/'))
                        return num / den if den != 0 else 30.0
                    return float(fps_str)
                except:
                    return 30.0

            fps = parse_fps(video_stream.get('r_frame_rate', '30/1'))
            codec = video_stream.get('codec_name', 'unknown')

            return jsonify({
                'duration': round(duration, 2),
                'duration_formatted': format_duration(duration),
                'width': width,
                'height': height,
                'fps': round(fps, 2),
                'codec': codec,
                'file_size': file_size
            })

        except Exception as e:
            return jsonify({'error': f'Failed to process video: {str(e)}'}), 500
        finally:
            if temp_dir and os.path.exists(temp_dir):
                try:
                    shutil.rmtree(temp_dir)
                except Exception as cleanup_error:
                    print(f"Failed to clean up temp directory {temp_dir}: {cleanup_error}")

    except Exception as e:
        return jsonify({'error': f'Failed to get video duration: {str(e)}'}), 500


def format_duration(seconds):
    """Format duration in seconds to HH:MM:SS format"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)

    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    else:
        return f"{minutes:02d}:{secs:02d}"


@app.route('/compose-og-card', methods=['POST'])
def compose_og_card():
    """Render a branded 1200x630 OG share card for a generation.

    Body JSON:
      {
        "template": "generation",
        "data": {
          "background_url": "<url of the generation image>",
          "prompt": "...",
          "username": "alice",
          "model_label": "Flux Pro",
          "is_agent_run": false
        }
      }
    Returns: image/webp bytes.
    """
    try:
        from og.compose import compose_card
        payload = request.get_json(silent=True) or {}
        webp_bytes = compose_card(payload)
        return send_file(
            io.BytesIO(webp_bytes),
            mimetype='image/webp',
            as_attachment=False,
            download_name='og-card.webp',
        )
    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        app.logger.exception('compose-og-card failed')
        return jsonify({'error': str(e)}), 500


@app.route('/render-model-preview', methods=['POST'])
def render_model_preview():
    """Still render of a 3D model (GLB/glTF/OBJ/STL/PLY) at a 3/4 angle.

    Body JSON: {"url": "<model url>", "size": 1024, "background": "transparent"|"brand"}
    Returns: image/png. The URL is fetched through ssrf_guard.safe_get.
    """
    try:
        from og.model_render import render_model_png
        payload = request.get_json(silent=True) or {}
        url = str(payload.get('url') or '')
        if not url.startswith(('http://', 'https://')):
            return jsonify({'error': 'url required'}), 400
        size = max(256, min(int(payload.get('size') or 1024), 1536))
        background = 'brand' if payload.get('background') == 'brand' else 'transparent'
        png = render_model_png(url, size=size, background=background)
        return send_file(io.BytesIO(png), mimetype='image/png', as_attachment=False, download_name='model.png')
    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        app.logger.exception('render-model-preview failed')
        return jsonify({'error': str(e)}), 500


@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint to verify the service is running properly"""
    try:
        # Check if ffmpeg is available
        ffmpeg_available = validate_ffmpeg()

        # Check if temp directory is writable
        temp_dir_writable = os.access(CONFIG['temp_dir'], os.W_OK)

        return jsonify({
            'status': 'healthy' if ffmpeg_available and temp_dir_writable else 'unhealthy',
            'ffmpeg_available': ffmpeg_available,
            'temp_dir_writable': temp_dir_writable,
            'temp_dir': CONFIG['temp_dir']
        })
    except Exception as e:
        return jsonify({
            'status': 'error',
            'error': str(e)
        }), 500

@app.route('/extract-last-frame', methods=['POST'])
def extract_last_frame():
    if 'file' not in request.files:
        return 'No file part', 400
    file = request.files['file']
    if file.filename == '':
        return 'No selected file', 400

    temp_video_path = f'/tmp/{str(uuid.uuid4())}.mp4'
    file.save(temp_video_path)
    cap = None
    try:
        # Try OpenCV first — fast in-process, no subprocess overhead.
        cap = cv2.VideoCapture(temp_video_path)
        frame = None
        if cap.isOpened():
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if frame_count and frame_count > 1:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_count - 1)
                ret, frame = cap.read()
                if not ret or frame is None:
                    start = max(0, frame_count - 5)
                    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
                    last = None
                    while True:
                        ret, f = cap.read()
                        if not ret:
                            break
                        last = f
                    frame = last
            else:
                last = None
                while True:
                    ret, f = cap.read()
                    if not ret:
                        break
                    last = f
                frame = last
        try:
            if cap is not None:
                cap.release()
        except Exception:
            pass
        cap = None

        # Fallback: many Replicate-served videos (Seedance, Grok, etc.) confuse
        # OpenCV's seek semantics. Use ffmpeg's -sseof (seek from end) which is
        # robust across containers/codecs. (B-2)
        if frame is None:
            ffmpeg_jpeg = f'/tmp/{str(uuid.uuid4())}.jpg'
            try:
                import subprocess
                subprocess.run(
                    [
                        'ffmpeg', '-y', '-hide_banner', '-loglevel', 'error',
                        '-sseof', '-0.5', '-i', temp_video_path,
                        '-frames:v', '1', '-q:v', '2', ffmpeg_jpeg,
                    ],
                    check=True, timeout=60,
                )
                if os.path.exists(ffmpeg_jpeg) and os.path.getsize(ffmpeg_jpeg) > 0:
                    pil_img = Image.open(ffmpeg_jpeg).convert('RGB')
                    img_io = io.BytesIO()
                    pil_img.save(img_io, 'WEBP', quality=95)
                    img_io.seek(0)
                    return send_file(
                        img_io,
                        mimetype='image/webp',
                        as_attachment=True,
                        download_name='last_frame.webp',
                    )
            except subprocess.TimeoutExpired:
                return 'Could not extract last frame from video (ffmpeg timeout)', 500
            except subprocess.CalledProcessError as ffe:
                return f'Could not extract last frame from video (ffmpeg failed): {ffe}', 500
            finally:
                if os.path.exists(ffmpeg_jpeg):
                    try:
                        os.remove(ffmpeg_jpeg)
                    except Exception:
                        pass

            return 'Could not extract last frame from video', 400

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame_rgb)
        img_io = io.BytesIO()
        img.save(img_io, 'WEBP', quality=95)
        img_io.seek(0)

        return send_file(
            img_io,
            mimetype='image/webp',
            as_attachment=True,
            download_name='last_frame.webp'
        )
    except Exception as e:
        return f'Error processing video: {str(e)}', 500
    finally:
        try:
            if cap is not None:
                cap.release()
        except Exception:
            pass
        if os.path.exists(temp_video_path):
            try:
                os.remove(temp_video_path)
            except Exception:
                pass


@app.route('/concat', methods=['POST'])
def concat_videos():
    if 'file1' not in request.files or 'file2' not in request.files:
        return 'Missing files', 400

    f1 = request.files['file1']
    f2 = request.files['file2']
    if f1.filename == '' or f2.filename == '':
        return 'No selected file', 400

    # Generate unique filenames
    temp_id = str(uuid.uuid4())
    in1 = f"/tmp/{temp_id}_1.mp4"
    in2 = f"/tmp/{temp_id}_2.mp4"
    normalized1 = f"/tmp/{temp_id}_norm1.mp4"
    normalized2 = f"/tmp/{temp_id}_norm2.mp4"
    out = f"/tmp/{temp_id}_output.mp4"
    
    temp_files = [in1, in2, normalized1, normalized2, out]

    try:
        # Save uploaded files
        f1.save(in1)
        f2.save(in2)

        def get_video_info(path):
            """Get comprehensive video information including codecs, resolution, fps"""
            try:
                probe = ffmpeg.probe(path)
                video_stream = None
                audio_stream = None
                
                for stream in probe.get('streams', []):
                    if stream.get('codec_type') == 'video' and not video_stream:
                        video_stream = stream
                    elif stream.get('codec_type') == 'audio' and not audio_stream:
                        audio_stream = stream
                
                return {
                    'video': video_stream,
                    'audio': audio_stream,
                    'duration': float(probe.get('format', {}).get('duration', 0))
                }
            except Exception as e:
                raise Exception(f"Failed to probe video {path}: {str(e)}")

        def detect_hardware_acceleration():
            """Detect available hardware acceleration"""
            try:
                # Check for NVIDIA GPU support
                ffmpeg.run(ffmpeg.input('color=c=black:s=64x64:d=0.1', f='lavfi')
                          .output('/tmp/test_nvenc.mp4', vcodec='h264_nvenc', t=0.1, loglevel='quiet'), 
                          overwrite_output=True)
                os.remove('/tmp/test_nvenc.mp4')
                return 'h264_nvenc'
            except:
                try:
                    # Check for Intel Quick Sync
                    ffmpeg.run(ffmpeg.input('color=c=black:s=64x64:d=0.1', f='lavfi')
                              .output('/tmp/test_qsv.mp4', vcodec='h264_qsv', t=0.1, loglevel='quiet'), 
                              overwrite_output=True)
                    os.remove('/tmp/test_qsv.mp4')
                    return 'h264_qsv'
                except:
                    # Fallback to software encoding
                    return 'libx264'

        def get_optimal_specs(info1, info2):
            """Determine optimal video specifications for concatenation"""
            # Get resolutions
            res1 = (info1['video'].get('width', 1920), info1['video'].get('height', 1080))
            res2 = (info2['video'].get('width', 1920), info2['video'].get('height', 1080))
            
            # Use the lower resolution to avoid upscaling
            target_width = min(res1[0], res2[0])
            target_height = min(res1[1], res2[1])
            
            # Ensure dimensions are even (required for H.264)
            target_width = target_width - (target_width % 2)
            target_height = target_height - (target_height % 2)
            
            # Cap resolution to prevent H.264 level issues
            max_pixels = 1920 * 1080  # 1080p max
            current_pixels = target_width * target_height
            if current_pixels > max_pixels:
                ratio = (max_pixels / current_pixels) ** 0.5
                target_width = int(target_width * ratio) - (int(target_width * ratio) % 2)
                target_height = int(target_height * ratio) - (int(target_height * ratio) % 2)
            
            # Get frame rates and cap to reasonable maximum
            def parse_fps(fps_str):
                try:
                    if '/' in str(fps_str):
                        num, den = map(float, str(fps_str).split('/'))
                        return num / den if den != 0 else 30.0
                    return float(fps_str)
                except:
                    return 30.0
            
            fps1 = parse_fps(info1['video'].get('r_frame_rate', '30/1'))
            fps2 = parse_fps(info2['video'].get('r_frame_rate', '30/1'))
            
            # Use the lower fps to avoid issues, but cap at 60fps
            target_fps = min(max(fps1, fps2), 60.0)
            
            # Check audio compatibility
            has_audio = info1['audio'] is not None and info2['audio'] is not None
            
            return {
                'width': target_width,
                'height': target_height,
                'fps': target_fps,
                'has_audio': has_audio
            }

        def normalize_video(input_path, output_path, target_specs):
            """Normalize video to consistent format for concatenation"""
            try:
                input_stream = ffmpeg.input(input_path)
                
                # Use hardware-accelerated encoding if available
                vcodec = detect_hardware_acceleration()
                
                # Calculate bitrate based on resolution and fps to stay within H.264 limits
                pixels_per_second = target_specs['width'] * target_specs['height'] * target_specs['fps']
                
                # Conservative bitrate calculation to avoid level limits
                if pixels_per_second > 1920 * 1080 * 30:
                    video_bitrate = '8M'  # High resolution/fps
                elif pixels_per_second > 1280 * 720 * 30:
                    video_bitrate = '5M'  # 720p
                else:
                    video_bitrate = '3M'  # Lower resolution
                
                # Normalize to common settings with H.264 level constraints
                video_args = {
                    'vcodec': vcodec,
                    'pix_fmt': 'yuv420p',
                    # A scale filter (not `-s`) so setsar=1 can follow it:
                    # clips with different SAR made the concat filter fail.
                    'vf': concat_pair_vf(target_specs['width'], target_specs['height']),
                    'r': target_specs['fps'],
                    'movflags': 'faststart',
                    'video_bitrate': video_bitrate,
                }
                
                # Add codec-specific settings
                if vcodec == 'libx264':
                    video_args.update({
                        'preset': 'medium',
                        'level': '4.1',  # Ensures compatibility with most devices
                        'maxrate': video_bitrate,
                        'bufsize': f"{int(video_bitrate[:-1]) * 2}M"  # 2x bitrate for buffer
                    })
                elif vcodec in ['h264_nvenc', 'h264_qsv']:
                    video_args.update({
                        'preset': 'medium',
                        'level': '4.1'
                    })
                
                if target_specs['has_audio']:
                    # Include audio normalization
                    audio_args = {
                        'acodec': 'aac',
                        'audio_bitrate': '128k',
                        'ar': 44100
                    }
                    stream = ffmpeg.output(input_stream, output_path, **video_args, **audio_args)
                else:
                    # Video only
                    stream = ffmpeg.output(input_stream.video, output_path, **video_args)
                
                ffmpeg.run(stream, overwrite_output=True, quiet=True)
                
            except Exception as e:
                raise Exception(f"Failed to normalize video {input_path}: {str(e)}")

        # Get video information
        info1 = get_video_info(in1)
        info2 = get_video_info(in2)
        
        # Validate video specs and warn about potential issues
        def validate_video_specs(info):
            issues = []
            fps_str = info['video'].get('r_frame_rate', '30/1')
            
            def parse_fps(fps_str):
                try:
                    if '/' in str(fps_str):
                        num, den = map(float, str(fps_str).split('/'))
                        return num / den if den != 0 else 30.0
                    return float(fps_str)
                except:
                    return 30.0
            
            fps = parse_fps(fps_str)
            width = int(info['video'].get('width', 0))
            height = int(info['video'].get('height', 0))
            
            if fps > 120:
                issues.append(f"Extremely high frame rate ({fps:.1f} fps) detected")
            if width * height > 4096 * 2160:  # 4K
                issues.append(f"Ultra-high resolution ({width}x{height}) may cause issues")
            
            return issues
        
        validation_issues = []
        validation_issues.extend(validate_video_specs(info1))
        validation_issues.extend(validate_video_specs(info2))
        
        # Log validation issues but continue processing with normalization
        if validation_issues:
            print(f"Video validation warnings: {validation_issues}")
        
        # Determine optimal specifications
        target_specs = get_optimal_specs(info1, info2)
        
        # Normalize both videos to ensure compatibility
        normalize_video(in1, normalized1, target_specs)
        normalize_video(in2, normalized2, target_specs)

        # Optimized concatenation using normalized inputs
        input1 = ffmpeg.input(normalized1)
        input2 = ffmpeg.input(normalized2)
        
        # Detect best encoder for final output
        vcodec = detect_hardware_acceleration()
        
        # Calculate appropriate bitrate for final output
        pixels_per_second = target_specs['width'] * target_specs['height'] * target_specs['fps']
        
        if pixels_per_second > 1920 * 1080 * 30:
            final_bitrate = '10M'  # High quality for high resolution
        elif pixels_per_second > 1280 * 720 * 30:
            final_bitrate = '6M'   # 720p quality
        else:
            final_bitrate = '4M'   # Standard quality
        
        # Configure optimal encoding settings with H.264 constraints
        encode_args = {
            'vcodec': vcodec,
            'movflags': 'faststart',
            'video_bitrate': final_bitrate,
        }
        
        # Add codec-specific settings for final output
        if vcodec == 'libx264':
            encode_args.update({
                'preset': 'slow',      # Better quality for final output
                'level': '4.1',        # H.264 level constraint
                'maxrate': final_bitrate,
                'bufsize': f"{int(final_bitrate[:-1]) * 2}M",
                'profile': 'high'      # Better compression
            })
        elif vcodec in ['h264_nvenc', 'h264_qsv']:
            encode_args.update({
                'preset': 'slow',
                'level': '4.1',
                'profile': 'high'
            })

        if target_specs['has_audio']:
            # Concatenate both video and audio
            v1, a1 = input1.video, input1.audio
            v2, a2 = input2.video, input2.audio
            
            # A FilterNode is indexed, not unpacked: `a, b = node` iterates it
            # and raised "too many values to unpack (expected 2)" on every
            # pair of clips WITH audio — the agents' extend-video then
            # delivered only the new segment (Ropewalk prod, 2026-10-25).
            joined = ffmpeg.concat(v1, a1, v2, a2, v=1, a=1).node
            joined_video, joined_audio = joined[0], joined[1]
            
            stream = ffmpeg.output(
                joined_video, joined_audio, out,
                acodec='aac',
                audio_bitrate='192k',  # Higher quality audio
                **encode_args
            )
        else:
            # Video only concatenation
            v1, v2 = input1.video, input2.video
            joined_video = ffmpeg.concat(v1, v2, v=1, a=0).node[0]
            
            stream = ffmpeg.output(joined_video, out, **encode_args)

        # Run with progress monitoring
        ffmpeg.run(stream, overwrite_output=True)

        return send_file(out, mimetype='video/mp4', as_attachment=True, download_name='concatenated.mp4')
        
    except Exception as e:
        return jsonify({'error': f'Failed to concatenate videos: {str(e)}'}), 500
    finally:
        # Clean up all temporary files
        for temp_file in temp_files:
            try:
                if os.path.exists(temp_file):
                    os.remove(temp_file)
            except Exception:
                pass

@app.route('/concat-n', methods=['POST'])
def concat_n_videos():
    """Concatenate 2-10 videos, URL-based (additive alternative to /concat).

    JSON body: { videoUrls: [url-or-local-path, ...] }
    All clips are normalized to shared specs (min resolution, capped 60fps,
    silent audio injected where a clip has none) then joined losslessly with
    the concat demuxer.
    """
    import subprocess
    temp_dir = None
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No JSON data provided'}), 400
        video_urls = data.get('videoUrls')
        if not isinstance(video_urls, list) or not (2 <= len(video_urls) <= 10):
            return jsonify({'error': 'videoUrls must be an array of 2-10 items'}), 400

        ensure_dirs()
        if not validate_ffmpeg():
            return jsonify({'error': 'FFmpeg is not available or not working properly'}), 500

        temp_dir = tempfile.mkdtemp(dir=CONFIG['temp_dir'])
        local_paths = [download_remote_file_if_needed(u, temp_dir, f'video{i}')
                       for i, u in enumerate(video_urls)]

        # Probe every clip for specs.
        infos = []
        for i, p in enumerate(local_paths):
            probe = ffmpeg.probe(p)
            v = next((s for s in probe.get('streams', []) if s.get('codec_type') == 'video'), None)
            a = next((s for s in probe.get('streams', []) if s.get('codec_type') == 'audio'), None)
            if v is None:
                return jsonify({'error': f'videoUrls[{i}] has no video stream'}), 400
            infos.append({'video': v, 'audio': a,
                          'duration': float(probe.get('format', {}).get('duration', 0))})

        def parse_fps(fps_str):
            try:
                if '/' in str(fps_str):
                    num, den = map(float, str(fps_str).split('/'))
                    return num / den if den != 0 else 30.0
                return float(fps_str)
            except Exception:
                return 30.0

        width = min(int(i['video'].get('width', 1920)) for i in infos)
        height = min(int(i['video'].get('height', 1080)) for i in infos)
        width -= width % 2
        height -= height % 2
        fps = min(max(parse_fps(i['video'].get('r_frame_rate', '30/1')) for i in infos), 60.0)
        any_audio = any(i['audio'] is not None for i in infos)

        normalized = []
        for i, p in enumerate(local_paths):
            out_i = os.path.join(temp_dir, f'norm{i}.mp4')
            vf = concat_n_vf(width, height, fps)
            cmd = ['ffmpeg', '-y', '-i', p]
            if any_audio and infos[i]['audio'] is None:
                # Inject silence so every normalized clip has an audio stream —
                # the concat demuxer requires uniform stream layouts.
                cmd += ['-f', 'lavfi', '-t', str(max(infos[i]['duration'], 0.1)),
                        '-i', 'anullsrc=r=44100:cl=stereo', '-map', '0:v', '-map', '1:a']
            elif any_audio:
                cmd += ['-map', '0:v', '-map', '0:a']
            else:
                cmd += ['-map', '0:v']
            cmd += ['-vf', vf, '-c:v', 'libx264', '-preset', 'medium',
                    '-pix_fmt', 'yuv420p', '-movflags', 'faststart']
            if any_audio:
                cmd += ['-c:a', 'aac', '-ar', '44100', '-b:a', '128k', '-shortest']
            cmd += [out_i]
            result = subprocess.run(cmd, capture_output=True, timeout=600)
            if result.returncode != 0:
                err = result.stderr.decode('utf-8', errors='ignore')[-1500:]
                return jsonify({'error': f'normalize failed for clip {i}: {err}'}), 500
            normalized.append(out_i)

        list_path = os.path.join(temp_dir, 'list.txt')
        with open(list_path, 'w') as f:
            for p in normalized:
                f.write(f"file '{p}'\n")
        out_path = os.path.join(temp_dir, 'concatenated.mp4')
        result = subprocess.run(
            ['ffmpeg', '-y', '-f', 'concat', '-safe', '0', '-i', list_path,
             '-c', 'copy', '-movflags', 'faststart', out_path],
            capture_output=True, timeout=300)
        if result.returncode != 0:
            err = result.stderr.decode('utf-8', errors='ignore')[-1500:]
            return jsonify({'error': f'concat failed: {err}'}), 500
        if not os.path.exists(out_path) or os.path.getsize(out_path) < 1000:
            return jsonify({'error': 'Concatenated output is missing or too small'}), 500

        return send_file(out_path, mimetype='video/mp4', as_attachment=True,
                         download_name='concatenated.mp4')
    except Exception as e:
        print(f"Error in concat_n_videos: {e}")
        return jsonify({'error': str(e)}), 500
    finally:
        if temp_dir and os.path.exists(temp_dir):
            try:
                shutil.rmtree(temp_dir)
            except Exception as cleanup_error:
                print(f"Failed to clean up temp directory {temp_dir}: {cleanup_error}")


@app.route('/collage', methods=['POST'])
def collage_images():
    """Compose 2-9 images into a collage.

    JSON body:
      images: [url-or-local-path, ...]
      layout: 'grid' (default) | 'horizontal' | 'vertical'
      gap: int px between cells (default 8)
      background: hex color (default '#ffffff')
      cellSize: int px for the long edge of each cell (default 512)
    """
    temp_dir = None
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No JSON data provided'}), 400
        images = data.get('images')
        if not isinstance(images, list) or not (2 <= len(images) <= 9):
            return jsonify({'error': 'images must be an array of 2-9 items'}), 400
        layout = str(data.get('layout') or 'grid')
        if layout not in ('grid', 'horizontal', 'vertical'):
            return jsonify({'error': "layout must be 'grid', 'horizontal' or 'vertical'"}), 400
        gap = max(0, int(data.get('gap', 8) or 0))
        background = str(data.get('background') or '#ffffff')
        cell = max(64, min(2048, int(data.get('cellSize', 512) or 512)))

        temp_dir = tempfile.mkdtemp(dir=CONFIG['temp_dir'])
        pil_images = []
        for i, u in enumerate(images):
            path = download_remote_file_if_needed(u, temp_dir, f'image{i}')
            img = Image.open(path)
            try:
                from PIL import ImageOps
                img = ImageOps.exif_transpose(img)
            except Exception:
                pass
            img = img.convert('RGB')
            img.thumbnail((cell, cell), Image.LANCZOS)
            pil_images.append(img)

        n = len(pil_images)
        if layout == 'horizontal':
            cols, rows = n, 1
        elif layout == 'vertical':
            cols, rows = 1, n
        else:
            cols = int(np.ceil(np.sqrt(n)))
            rows = int(np.ceil(n / cols))

        # Uniform cell box; images are centered inside their cell.
        cell_w = max(im.width for im in pil_images)
        cell_h = max(im.height for im in pil_images)
        canvas_w = cols * cell_w + (cols + 1) * gap
        canvas_h = rows * cell_h + (rows + 1) * gap
        canvas = Image.new('RGB', (canvas_w, canvas_h), background)
        for idx, im in enumerate(pil_images):
            r, c = divmod(idx, cols)
            x = gap + c * (cell_w + gap) + (cell_w - im.width) // 2
            y = gap + r * (cell_h + gap) + (cell_h - im.height) // 2
            canvas.paste(im, (x, y))

        img_io = io.BytesIO()
        canvas.save(img_io, 'WEBP', quality=92)
        img_io.seek(0)
        return send_file(img_io, mimetype='image/webp', as_attachment=True,
                         download_name='collage.webp')
    except Exception as e:
        print(f"Error in collage_images: {e}")
        return jsonify({'error': str(e)}), 500
    finally:
        if temp_dir and os.path.exists(temp_dir):
            try:
                shutil.rmtree(temp_dir)
            except Exception as cleanup_error:
                print(f"Failed to clean up temp directory {temp_dir}: {cleanup_error}")


@app.route('/video-to-gif', methods=['POST'])
def video_to_gif():
    """Convert a video (or a segment of it) to an optimized GIF.

    JSON body: { videoUrl, fps?: int (default 12), maxWidth?: int (default 480),
                 startSec?: float, durationSec?: float }
    Uses the two-pass palettegen/paletteuse pipeline for quality.
    """
    import subprocess
    temp_dir = None
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No JSON data provided'}), 400
        video_url = data.get('videoUrl')
        if not video_url:
            return jsonify({'error': 'videoUrl is required'}), 400
        fps = max(1, min(30, int(data.get('fps', 12) or 12)))
        max_width = max(64, min(960, int(data.get('maxWidth', 480) or 480)))
        start_sec = float(data.get('startSec', 0) or 0)
        duration_sec = data.get('durationSec')

        ensure_dirs()
        if not validate_ffmpeg():
            return jsonify({'error': 'FFmpeg is not available or not working properly'}), 500

        temp_dir = tempfile.mkdtemp(dir=CONFIG['temp_dir'])
        local_path = download_remote_file_if_needed(video_url, temp_dir, 'video')
        palette = os.path.join(temp_dir, 'palette.png')
        out_path = os.path.join(temp_dir, 'out.gif')

        seek = ['-ss', str(start_sec)] if start_sec > 0 else []
        clip = ['-t', str(float(duration_sec))] if duration_sec else []
        vf = f'fps={fps},scale={max_width}:-2:flags=lanczos'

        r1 = subprocess.run(
            ['ffmpeg', '-y', *seek, '-i', local_path, *clip,
             '-vf', f'{vf},palettegen', palette],
            capture_output=True, timeout=300)
        if r1.returncode != 0:
            err = r1.stderr.decode('utf-8', errors='ignore')[-1500:]
            return jsonify({'error': f'palettegen failed: {err}'}), 500
        r2 = subprocess.run(
            ['ffmpeg', '-y', *seek, '-i', local_path, '-i', palette, *clip,
             '-lavfi', f'{vf}[x];[x][1:v]paletteuse', out_path],
            capture_output=True, timeout=300)
        if r2.returncode != 0:
            err = r2.stderr.decode('utf-8', errors='ignore')[-1500:]
            return jsonify({'error': f'gif encode failed: {err}'}), 500
        if not os.path.exists(out_path) or os.path.getsize(out_path) < 1000:
            return jsonify({'error': 'GIF output is missing or too small'}), 500

        return send_file(out_path, mimetype='image/gif', as_attachment=True,
                         download_name='converted.gif')
    except Exception as e:
        print(f"Error in video_to_gif: {e}")
        return jsonify({'error': str(e)}), 500
    finally:
        if temp_dir and os.path.exists(temp_dir):
            try:
                shutil.rmtree(temp_dir)
            except Exception as cleanup_error:
                print(f"Failed to clean up temp directory {temp_dir}: {cleanup_error}")


@app.route('/analyze-video', methods=['POST'])
def analyze_video():
    """Analyze video file and return comprehensive information"""
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    temp_path = f"/tmp/{uuid.uuid4()}.mp4"
    
    try:
        file.save(temp_path)
        
        # Get detailed video information
        probe = ffmpeg.probe(temp_path)
        
        video_stream = None
        audio_stream = None
        
        for stream in probe.get('streams', []):
            if stream.get('codec_type') == 'video' and not video_stream:
                video_stream = stream
            elif stream.get('codec_type') == 'audio' and not audio_stream:
                audio_stream = stream
        
        if not video_stream:
            return jsonify({'error': 'No video stream found'}), 400
        
        # Parse frame rate
        def parse_fps(fps_str):
            try:
                if '/' in str(fps_str):
                    num, den = map(float, str(fps_str).split('/'))
                    return num / den if den != 0 else 30.0
                return float(fps_str)
            except:
                return 30.0
        
        fps = parse_fps(video_stream.get('r_frame_rate', '30/1'))
        width = int(video_stream.get('width', 0))
        height = int(video_stream.get('height', 0))
        duration = float(probe.get('format', {}).get('duration', 0))
        
        # Calculate specs and potential issues
        pixels_per_second = width * height * fps
        total_pixels = width * height
        
        # Check for potential issues
        issues = []
        warnings = []
        
        if fps > 60:
            issues.append(f"Very high frame rate ({fps:.1f} fps) may cause encoding issues")
        elif fps > 30:
            warnings.append(f"High frame rate ({fps:.1f} fps) detected")
        
        if total_pixels > 1920 * 1080:
            issues.append(f"Resolution ({width}x{height}) exceeds 1080p, may be downscaled")
        
        if pixels_per_second > 1920 * 1080 * 60:
            issues.append("Video complexity may exceed H.264 level limits")
        
        # Determine recommended settings
        recommended_fps = min(fps, 60.0)
        recommended_width = min(width, 1920)
        recommended_height = min(height, 1080)
        
        # Ensure even dimensions
        recommended_width = recommended_width - (recommended_width % 2)
        recommended_height = recommended_height - (recommended_height % 2)
        
        response_data = {
            'original_specs': {
                'width': width,
                'height': height,
                'fps': round(fps, 2),
                'duration': round(duration, 2),
                'codec': video_stream.get('codec_name'),
                'bitrate': video_stream.get('bit_rate'),
                'has_audio': audio_stream is not None,
                'audio_codec': audio_stream.get('codec_name') if audio_stream else None
            },
            'recommended_specs': {
                'width': recommended_width,
                'height': recommended_height,
                'fps': recommended_fps,
                'max_bitrate': '10M' if pixels_per_second > 1920 * 1080 * 30 else '6M'
            },
            'analysis': {
                'pixels_per_second': int(pixels_per_second),
                'h264_level_compatible': pixels_per_second <= 1920 * 1080 * 60,
                'issues': issues,
                'warnings': warnings,
                'concatenation_ready': len(issues) == 0
            }
        }
        
        return jsonify(response_data)
        
    except Exception as e:
        return jsonify({'error': f'Failed to analyze video: {str(e)}'}), 500
    finally:
        try:
            if os.path.exists(temp_path):
                os.remove(temp_path)
        except Exception:
            pass

@app.route('/downscale-image', methods=['POST'])
def downscale_image():
    """Downscale an image to fit within max dimensions while maintaining aspect ratio."""
    temp_dir = None
    try:
        # Determine input source: file upload or JSON body with imageUrl
        if 'file' in request.files and request.files['file'].filename != '':
            uploaded_file = request.files['file']
            max_width = int(request.form.get('maxWidth', 2048))
            max_height = int(request.form.get('maxHeight', 2048))
            quality = int(request.form.get('quality', 90))
            output_format = request.form.get('outputFormat', 'webp').lower()
            img = Image.open(uploaded_file.stream)
        else:
            data = request.get_json()
            if not data or not data.get('imageUrl'):
                return jsonify({'error': 'Either a file upload or imageUrl is required'}), 400

            image_url = data['imageUrl']
            max_width = int(data.get('maxWidth', 2048))
            max_height = int(data.get('maxHeight', 2048))
            quality = int(data.get('quality', 90))
            output_format = data.get('outputFormat', 'webp').lower()

            ensure_dirs()
            temp_dir = tempfile.mkdtemp(dir=CONFIG['temp_dir'])

            # Download the image
            print(f"Downloading image from: {image_url}")
            response = safe_get(image_url, stream=True, timeout=60)
            response.raise_for_status()

            from urllib.parse import urlparse
            parsed_url = urlparse(image_url)
            ext = os.path.splitext(parsed_url.path)[1] or '.jpg'
            temp_path = os.path.join(temp_dir, f"image_{uuid.uuid4()}{ext}")

            with open(temp_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)

            img = Image.open(temp_path)

        if output_format not in ('webp', 'png', 'jpeg', 'jpg'):
            return jsonify({'error': f'Unsupported output format: {output_format}'}), 400
        if output_format == 'jpg':
            output_format = 'jpeg'

        # Convert RGBA to RGB for JPEG output
        if output_format == 'jpeg' and img.mode in ('RGBA', 'P'):
            img = img.convert('RGB')

        original_width, original_height = img.size

        # Downscale if needed
        if original_width > max_width or original_height > max_height:
            img.thumbnail((max_width, max_height), Image.LANCZOS)

        new_width, new_height = img.size

        # Save to buffer
        img_io = io.BytesIO()
        save_kwargs = {'format': output_format.upper()}
        if output_format in ('jpeg', 'webp'):
            save_kwargs['quality'] = quality
        img.save(img_io, **save_kwargs)
        img_io.seek(0)

        mimetype = f'image/{output_format}'
        if output_format == 'jpeg':
            mimetype = 'image/jpeg'

        resp = send_file(img_io, mimetype=mimetype)
        resp.headers['X-Original-Width'] = str(original_width)
        resp.headers['X-Original-Height'] = str(original_height)
        resp.headers['X-New-Width'] = str(new_width)
        resp.headers['X-New-Height'] = str(new_height)
        return resp

    except Exception as e:
        return jsonify({'error': f'Failed to downscale image: {str(e)}'}), 500
    finally:
        if temp_dir and os.path.exists(temp_dir):
            try:
                shutil.rmtree(temp_dir)
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Generic transcoders used by the backend ConversionService to satisfy
# per-setting `targetFormat` declarations. These re-encode any input into the
# requested container/codec, optionally downscaling and trimming. They are
# intentionally simple wrappers around ffmpeg.
# ---------------------------------------------------------------------------

def _seek_args(start_sec):
    """`-ss` placed BEFORE `-i`: fast input seeking that, combined with the
    re-encode every transform route does, is frame/sample accurate. Skipping
    the head of a track is the opposite of `adelay` (which inserts silence)."""
    try:
        start = float(start_sec or 0)
    except (TypeError, ValueError):
        start = 0.0
    return ['-ss', str(start)] if start > 0 else []


def _ffmpeg_to(input_path, output_path, *, vf=None, acodec=None, vcodec=None,
               max_duration=None, output_format=None, start_sec=None):
    """Run ffmpeg with consistent flags. Raises CalledProcessError on failure."""
    import subprocess
    cmd = ['ffmpeg', '-y', *_seek_args(start_sec), '-i', input_path]
    if max_duration:
        cmd += ['-t', str(int(max_duration))]
    if vf:
        cmd += ['-vf', vf]
    if vcodec:
        cmd += ['-c:v', vcodec]
    if acodec:
        cmd += ['-c:a', acodec]
    # Sensible defaults for video output
    if output_format in ('mp4', 'mov', 'm4v'):
        cmd += ['-movflags', '+faststart', '-pix_fmt', 'yuv420p']
    cmd += [output_path]
    subprocess.run(cmd, check=True, capture_output=True, timeout=180)


@app.route('/transform-video', methods=['POST'])
def transform_video():
    """Re-encode a video to a target container, optionally downscale + trim.

    Form fields:
      file:           required, the source video upload
      output_format:  optional (default 'mp4'); one of mp4|webm|mov|m4v
      max_width:      optional int; downscale (preserve aspect) if larger
      start_sec:      optional float seconds; drop everything before this point
      max_duration:   optional int seconds; keep at most this much (after start_sec)
    """
    if 'file' not in request.files:
        return 'No file part', 400
    f = request.files['file']
    if not f or f.filename == '':
        return 'No selected file', 400

    output_format = (request.form.get('output_format') or 'mp4').lower()
    max_width = request.form.get('max_width', type=int)
    max_duration = request.form.get('max_duration', type=int)
    start_sec = request.form.get('start_sec', type=float)

    temp_dir = tempfile.mkdtemp(dir=CONFIG['temp_dir'])
    try:
        in_path = os.path.join(temp_dir, 'in_' + (f.filename or 'video'))
        out_path = os.path.join(temp_dir, f'out.{output_format}')
        f.save(in_path)

        vf = None
        if max_width and max_width > 0:
            # scale=W:-2 keeps aspect, ensures even height required by yuv420p
            vf = f'scale={max_width}:-2'

        # Pick codecs by container
        if output_format == 'webm':
            vcodec, acodec = 'libvpx-vp9', 'libopus'
        else:
            vcodec, acodec = 'libx264', 'aac'

        _ffmpeg_to(
            in_path, out_path,
            vf=vf, vcodec=vcodec, acodec=acodec,
            max_duration=max_duration, output_format=output_format,
            start_sec=start_sec,
        )
        mime = {'mp4': 'video/mp4', 'mov': 'video/quicktime', 'webm': 'video/webm', 'm4v': 'video/mp4'}.get(output_format, 'video/mp4')
        return send_file(out_path, mimetype=mime, as_attachment=True, download_name=f'transformed.{output_format}')
    except Exception as e:
        return f'Video transform failed: {e}', 500
    finally:
        try:
            shutil.rmtree(temp_dir)
        except Exception:
            pass


@app.route('/transform-audio', methods=['POST'])
def transform_audio():
    """Re-encode any audio (or extract audio from video) to a target codec.

    Form fields:
      file:           required, the source audio/video upload
      output_format:  optional (default 'mp3'); one of mp3|wav|m4a|ogg|flac
      start_sec:      optional float seconds; drop everything before this point
                      (start "further into" the track — this is NOT a delay)
      max_duration:   optional int seconds; keep at most this much (after start_sec)
    """
    if 'file' not in request.files:
        return 'No file part', 400
    f = request.files['file']
    if not f or f.filename == '':
        return 'No selected file', 400

    output_format = (request.form.get('output_format') or 'mp3').lower()
    max_duration = request.form.get('max_duration', type=int)
    start_sec = request.form.get('start_sec', type=float)

    temp_dir = tempfile.mkdtemp(dir=CONFIG['temp_dir'])
    try:
        in_path = os.path.join(temp_dir, 'in_' + (f.filename or 'audio'))
        out_path = os.path.join(temp_dir, f'out.{output_format}')
        f.save(in_path)

        codec_map = {
            'mp3':  ('libmp3lame', 'audio/mpeg'),
            'wav':  ('pcm_s16le', 'audio/wav'),
            'm4a':  ('aac', 'audio/mp4'),
            'ogg':  ('libvorbis', 'audio/ogg'),
            'flac': ('flac', 'audio/flac'),
        }
        if output_format not in codec_map:
            return f'Unsupported output_format: {output_format}', 400
        acodec, mime = codec_map[output_format]

        # -vn drops video so this works for both audio uploads and video uploads
        # where the user wants the audio track only.
        import subprocess
        cmd = ['ffmpeg', '-y', *_seek_args(start_sec), '-i', in_path, '-vn']
        if max_duration:
            cmd += ['-t', str(int(max_duration))]
        cmd += ['-c:a', acodec]
        if output_format == 'mp3':
            cmd += ['-b:a', '320k']
        cmd += [out_path]
        subprocess.run(cmd, check=True, capture_output=True, timeout=180)
        return send_file(out_path, mimetype=mime, as_attachment=True, download_name=f'transformed.{output_format}')
    except Exception as e:
        return f'Audio transform failed: {e}', 500
    finally:
        try:
            shutil.rmtree(temp_dir)
        except Exception:
            pass


# Document → Markdown text via Microsoft markitdown. Replaces the prior
# `/docx-to-text` (LibreOffice) and `/pdf-to-text` (pdfplumber) endpoints with
# a single route that handles DOCX, DOC, PPTX, XLSX, XLS, PDF, HTML, EPUB,
# CSV, JSON, XML, TXT and more in-process — no LibreOffice subprocess, no
# Python 3.9 ceiling.
#
# Returns {text, chars, source_format, source_filename}; on conversion
# failure returns 500 with the error message trimmed to 2000 chars. Used by
# ropewalk-back/src/entities/file/file.service.ts::extractDocumentText to feed
# real document content to Claude/OpenAI text models instead of shipping raw
# bytes mislabelled as application/pdf (which providers silently fail to
# decode → empty generation output).
#
# Note: markitdown emits Markdown, not raw plaintext. Headings, lists, and
# tables come through as `#`, `-`, `|` syntax — which is *better* for LLM
# consumption than the prior whitespace-collapsed plaintext. For PDFs, the
# `pageCount` field comes from markitdown's underlying pdfminer parse when
# available; visual / image-only PDFs return empty `text` and the caller
# should pair with `/pdf-to-pages` for per-page rasters.
@app.route('/markitdown', methods=['POST'])
def markitdown_route():
    from pathlib import Path

    # markitdown identifies format by extension via the stream_info hint, so
    # we validate against the same allow-list both old endpoints accepted plus
    # the new formats it unlocks. Anything else is rejected explicitly so we
    # don't accidentally feed an audio/video file through it.
    ALLOWED_EXTS = {
        'docx', 'doc', 'rtf', 'odt',           # ex-/docx-to-text
        'pdf',                                  # ex-/pdf-to-text
        'pptx', 'ppt',                          # PowerPoint
        'xlsx', 'xls',                          # Excel
        'csv', 'tsv',                           # Tabular text
        'json', 'xml',                          # Structured text
        'html', 'htm',                          # Web
        'epub',                                 # Ebook
        'txt', 'md',                            # Plaintext / markdown
        'msg',                                  # Outlook email
    }

    if 'file' not in request.files:
        return jsonify({'error': 'no file in multipart payload under key "file"'}), 400
    f = request.files['file']
    filename = f.filename or 'document'
    ext = Path(filename).suffix.lower().lstrip('.')
    if ext not in ALLOWED_EXTS:
        return jsonify({
            'error': f'unsupported extension: {ext!r}',
            'allowed': sorted(ALLOWED_EXTS),
        }), 400

    temp_dir = tempfile.mkdtemp(prefix='md_')
    try:
        # Use a deterministic safe basename to avoid encoding surprises with
        # the user's original filename (Cyrillic / spaces / etc.). Markitdown
        # uses the path's suffix for format detection.
        safe_stem = f'doc_{uuid.uuid4().hex}'
        src = os.path.join(temp_dir, f'{safe_stem}.{ext}')
        f.save(src)

        # Lazy-import so audio/video callers don't pay the markitdown import
        # cost on every request — keeps cold start for `/convert` / `/track-meta`
        # comparable to the pre-migration baseline.
        from markitdown import MarkItDown
        md = MarkItDown(enable_plugins=False)
        try:
            result = md.convert(src)
        except Exception as e:
            return jsonify({
                'error': f'markitdown conversion failed: {str(e)[:2000]}',
                'source_format': ext,
                'source_filename': filename,
            }), 500

        text = result.text_content or ''
        response = {
            'text': text,
            'chars': len(text),
            'source_format': ext,
            'source_filename': filename,
        }
        # PDFs get a pageCount when markitdown's pdfminer-based path succeeded.
        # Markitdown's DocumentConverterResult doesn't expose page count on
        # its public API, so derive from form-feed separators if present
        # (pdfminer emits \f between pages by default).
        if ext == 'pdf':
            page_count = text.count('\f') + 1 if text else 0
            response['pageCount'] = page_count
        return jsonify(response)
    except Exception as e:
        return jsonify({'error': f'markitdown failed: {e}'}), 500
    finally:
        try:
            shutil.rmtree(temp_dir)
        except Exception:
            pass


# PDF → per-page PNG byte stream via pdf2image (shells out to poppler-utils).
# Returns multipart-ish JSON: {pageCount, truncated, pages: [{pageIndex, pngBase64, width, height}]}.
# pngBase64 is the raw PNG bytes base64-encoded — small enough at default DPI
# (150) to round-trip through JSON; the caller decodes and uploads each page
# to S3 as its own File doc.
#
# Used by ropewalk-back/src/entities/file/file.service.ts::extractDocumentText
# at upload time. Hard ceiling of 24 pages protects downstream storage and the
# 20-slot agent context manifest from runaway PDF uploads — see plan
# `2026-05-30-document-llm-ingestion.md` §"Manifest hygiene".
@app.route('/pdf-to-pages', methods=['POST'])
def pdf_to_pages():
    from base64 import b64encode
    from io import BytesIO
    from pathlib import Path

    if 'file' not in request.files:
        return jsonify({'error': 'no file in multipart payload under key "file"'}), 400
    f = request.files['file']
    filename = f.filename or 'document.pdf'
    ext = Path(filename).suffix.lower().lstrip('.')
    if ext != 'pdf':
        return jsonify({'error': f'unsupported extension: {ext!r}; this endpoint is PDF-only'}), 400

    # Defaults: 8 pages at 150 DPI. Hard ceiling: 24 pages, 200 DPI.
    try:
        max_pages = min(int(request.form.get('maxPages', '8')), 24)
        dpi = min(int(request.form.get('dpi', '150')), 200)
    except (TypeError, ValueError):
        return jsonify({'error': 'maxPages and dpi must be integers'}), 400
    if max_pages < 1:
        return jsonify({'error': 'maxPages must be >= 1'}), 400

    temp_dir = tempfile.mkdtemp(prefix='pdf2pages_')
    try:
        safe_stem = f'doc_{uuid.uuid4().hex}'
        src = os.path.join(temp_dir, f'{safe_stem}.pdf')
        f.save(src)

        from pdf2image import convert_from_path, pdfinfo_from_path

        try:
            # pdfinfo_from_path shells out to poppler's `pdfinfo` — already
            # installed for pdf2image, so no extra Python dep needed (replaced
            # the prior pypdf probe during the markitdown migration).
            total_pages = pdfinfo_from_path(src).get('Pages', 0) or 0
            if not total_pages:
                raise ValueError('pdfinfo returned no Pages field')
        except Exception as e:
            return jsonify({'error': f'pdfinfo failed to read PDF: {e}'}), 500

        page_limit = min(max_pages, total_pages)
        try:
            images = convert_from_path(
                src,
                dpi=dpi,
                first_page=1,
                last_page=page_limit,
                fmt='png',
                output_folder=temp_dir,
            )
        except Exception as e:
            return jsonify({
                'error': f'pdf2image failed (is poppler-utils installed?): {e}',
                'pageCount': total_pages,
            }), 500

        pages = []
        for i, img in enumerate(images):
            buf = BytesIO()
            img.save(buf, format='PNG', optimize=True)
            pages.append({
                'pageIndex': i + 1,
                'pngBase64': b64encode(buf.getvalue()).decode('ascii'),
                'width': img.width,
                'height': img.height,
            })

        return jsonify({
            'pageCount': total_pages,
            'truncated': total_pages > page_limit,
            'pages': pages,
            'source_filename': filename,
        })
    except Exception as e:
        return jsonify({'error': f'pdf-to-pages failed: {e}'}), 500
    finally:
        try:
            shutil.rmtree(temp_dir)
        except Exception:
            pass


if __name__ == '__main__':
    # Only run the development server if explicitly requested
    import os
    debug_mode = os.getenv('FLASK_DEBUG', 'false').lower() == 'true'

    if debug_mode:
        print("Running in development mode - Use FLASK_DEBUG=true only for development!")
        app.run(debug=True, host='0.0.0.0', port=5000)
    else:
        print("Production mode detected. Use a WSGI server like Gunicorn.")
        print("Example: gunicorn --bind 0.0.0.0:5000 app:app")
        print("For Docker deployment, the app will be served by gunicorn automatically.")
        # In Docker/containerized environments, don't exit - let the WSGI server handle it
        if os.getenv('DOCKER_CONTAINER', '').lower() in ('true', '1', 'yes'):
            print("Running in Docker container - app object is available for WSGI server")
        else:
            print("Not running in Docker - exiting. Use gunicorn for production deployment.")
            exit(1)