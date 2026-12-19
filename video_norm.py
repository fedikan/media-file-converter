"""Video filters for the concat routes (/concat, /concat-n).

Kept apart from app.py so tests can check them with plain ffmpeg, without the
app's image stack (OpenCV, scipy, Pillow).

Every clip ends with ``setsar=1``. ffmpeg's ``scale`` keeps the display shape,
so a clip with a non-square sample aspect ratio (SAR, e.g. 66:65 from a vendor
or an earlier join) keeps that SAR at the target size. The concat filter then
refuses the pair ("Input link … parameters … do not match … SAR"), and the
concat demuxer would label the whole result with the first clip's SAR.
"""


def concat_pair_vf(width, height):
    """/concat: scale to the common size, square pixels."""
    return f'scale={width}:{height},setsar=1'


def concat_n_vf(width, height, fps):
    """/concat-n: fit inside the common size, pad, common fps, square pixels."""
    return (f'scale={width}:{height}:force_original_aspect_ratio=decrease,'
            f'pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,fps={fps},setsar=1')
