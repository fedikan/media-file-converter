"""
OG cards per generation result type ('media') and for invite links ('invite').

Both are additive templates next to compose.py's 'generation' / 'model' /
'canvas' / 'marketing' (shared container: nothing existing changes).

template 'media' — data:
  kind:          'image' | 'video' | '3d' | 'audio' | 'text'
  image_url:     the visual (image, video poster, 3D render); optional
  video_url:     mp4 to take a poster frame from when there is no image_url
  duration:      seconds (video, audio); optional
  peaks:         list of 0..1 floats (audio waveform); optional
  prompt:        the user's prompt (title of the card)
  excerpt:       text results: a short excerpt of the reply
  username:      without @
  model_label:   e.g. "Kling 3"
  is_agent_run:  bool
  locale:        'en' | 'ru'

template 'invite' — data:
  chat_name, chat_avatar_url (optional; else a monogram tile),
  inviter_name (shown as given, e.g. "@alice"), inviter_avatar_url (optional),
  role: 'editor' | 'viewer', stats_line (optional, already localized), locale
"""
import io
import math
import os
import shutil
import subprocess
import tempfile

from PIL import Image, ImageDraw, ImageFilter

from ssrf_guard import safe_get, is_reference_container
from . import common as c
from .i18n import T, DEFAULT_LOCALE

W, H = 1200, 630
FETCH_TIMEOUT = 6.0
MAX_VIDEO_BYTES = 80 * 1024 * 1024

LABELS = {
    "kind.image": {"en": "IMAGE", "ru": "КАРТИНКА"},
    "kind.video": {"en": "VIDEO", "ru": "ВИДЕО"},
    "kind.3d": {"en": "3D MODEL", "ru": "3D-МОДЕЛЬ"},
    "kind.audio": {"en": "AUDIO", "ru": "АУДИО"},
    "kind.text": {"en": "TEXT", "ru": "ТЕКСТ"},
    "kind.agent": {"en": "AGENT", "ru": "АГЕНТ"},
    "invite.invites": {"en": "invites you", "ru": "приглашает вас"},
    "invite.join": {"en": "Join", "ru": "Присоединиться"},
    "invite.editor": {"en": "as an editor", "ru": "как редактора"},
    "invite.viewer": {"en": "as a viewer", "ru": "как зрителя"},
}


def L(key, locale):
    entry = LABELS.get(key, {})
    return entry.get(locale) or entry.get(DEFAULT_LOCALE) or key


def fmt_duration(seconds) -> str:
    try:
        s = int(round(float(seconds or 0)))
    except (TypeError, ValueError):
        return ""
    if s <= 0:
        return ""
    if s >= 3600:
        return f"{s // 3600}:{(s % 3600) // 60:02d}:{s % 60:02d}"
    return f"{s // 60}:{s % 60:02d}"


def _fetch_image(url):
    if not url:
        return None
    try:
        r = safe_get(url, timeout=FETCH_TIMEOUT, stream=True)
        r.raise_for_status()
        img = Image.open(io.BytesIO(r.content))
        img.load()
        return img.convert("RGB")
    except Exception:
        return None


def _video_frame(url):
    """Poster frame of a video (0.5 s in, else the first frame) via ffmpeg."""
    if not url or not shutil.which("ffmpeg"):
        return None
    tmpdir = tempfile.mkdtemp(prefix="ogframe-")
    try:
        src = os.path.join(tmpdir, "in.mp4")
        r = safe_get(url, timeout=15, stream=True)
        r.raise_for_status()
        size = 0
        with open(src, "wb") as f:
            for chunk in r.iter_content(256 * 1024):
                size += len(chunk)
                if size > MAX_VIDEO_BYTES:
                    return None
                f.write(chunk)
        # ffmpeg follows the URLs inside playlists / concat lists unguarded.
        if is_reference_container(src):
            return None
        out = os.path.join(tmpdir, "frame.png")
        for ss in ("0.5", "0"):
            subprocess.run(
                ["ffmpeg", "-loglevel", "error", "-y", "-protocol_whitelist", "file", "-ss", ss, "-i", src, "-frames:v", "1", out],
                timeout=30, check=False,
            )
            if os.path.exists(out) and os.path.getsize(out) > 0:
                img = Image.open(out)
                img.load()
                return img.convert("RGB")
        return None
    except Exception:
        return None
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def _model_still(url):
    """A 3/4 studio render of the model on the brand background, or None."""
    try:
        from .model_render import download_model, render_model
        tmpdir, path = download_model(url)
        try:
            return render_model(path, size=900, background="brand").convert("RGB")
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)
    except Exception:
        return None


def _cube_icon(size):
    """Isometric cube in the accent colours: the 3D card when there is no model to show."""
    tile = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(tile)
    cx, cy, r = size / 2, size / 2, size * 0.36
    top = [(cx, cy - r), (cx + r * 0.87, cy - r / 2), (cx, cy), (cx - r * 0.87, cy - r / 2)]
    left = [(cx - r * 0.87, cy - r / 2), (cx, cy), (cx, cy + r), (cx - r * 0.87, cy + r / 2)]
    right = [(cx, cy), (cx + r * 0.87, cy - r / 2), (cx + r * 0.87, cy + r / 2), (cx, cy + r)]
    d.polygon(top, fill=c.ACCENT)
    d.polygon(left, fill=c.MUTED_ACCENT)
    d.polygon(right, fill=c.NODE_STROKE)
    for poly in (top, left, right):
        d.line(poly + [poly[0]], fill=(255, 255, 255, 90), width=max(2, size // 120))
    return tile


def _chip(img, x, y, text, dot=None, size=22, bg=c.CHIP_BG, fg=c.TEXT_PRIMARY):
    draw = ImageDraw.Draw(img)
    font = c.get_font(size, "bold")
    asc, desc = font.getmetrics()
    th = asc + desc
    tw = draw.textlength(text, font=font)
    pad_x, pad_y, r = 18, 9, 5
    lead = (r * 2 + 10) if dot else 0
    w, h = int(pad_x * 2 + lead + tw), th + pad_y * 2
    draw.rounded_rectangle((x, y, x + w, y + h), radius=h // 2, fill=bg, outline=c.NODE_STROKE, width=1)
    if dot:
        cy = y + h // 2
        draw.ellipse((x + pad_x, cy - r, x + pad_x + 2 * r, cy + r), fill=dot)
    draw.text((x + pad_x + lead, y + pad_y), text, fill=fg, font=font)
    return x + w, y + h


def _chips_row(img, x, y, items, max_x):
    """Chips left→right, wrapping to a new row when they don't fit."""
    cx, cy, row_h = x, y, 0
    for text, dot in items:
        if not text:
            continue
        probe = ImageDraw.Draw(img).textlength(text, font=c.get_font(22, "bold")) + 60
        if cx > x and cx + probe > max_x:
            cx, cy = x, cy + row_h + 10
        ex, ey = _chip(img, cx, cy, text, dot=dot)
        row_h = max(row_h, ey - cy)
        cx = ex + 10
    return cy + row_h


def _text(img, text, x, y, width, size, line_h, max_lines, weight="semibold", fill=c.TEXT_PRIMARY):
    draw = ImageDraw.Draw(img)
    font = c.get_font(size, weight)
    lines = c.clamp_lines(c.wrap_text(draw, (text or "").replace("\n", " "), font, width), max_lines)
    for line in lines:
        draw.text((x, y), line, fill=fill, font=font)
        y += line_h
    return y


def _play_badge(img, cx, cy, r=46):
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(0, 0, 0, 150), outline=(255, 255, 255, 230), width=3)
    s = r * 0.42
    d.polygon([(cx - s * 0.7, cy - s), (cx - s * 0.7, cy + s), (cx + s, cy)], fill=(255, 255, 255, 240))
    img.alpha_composite(layer)


def _pill(img, x, y, text, size=22, anchor_right=False):
    draw = ImageDraw.Draw(img)
    font = c.get_font(size, "bold")
    asc, desc = font.getmetrics()
    tw = draw.textlength(text, font=font)
    w, h = int(tw + 24), asc + desc + 12
    if anchor_right:
        x -= w
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(layer).rounded_rectangle((x, y, x + w, y + h), radius=8, fill=(0, 0, 0, 170))
    img.alpha_composite(layer)
    ImageDraw.Draw(img).text((x + 12, y + 6), text, fill=c.WHITE, font=font)


def _backdrop(visual):
    if visual is not None:
        return c.blur_cover(visual, W, H, blur_radius=44, darkness=0.62).convert("RGBA")
    return c.vertical_gradient(W, H, c.BG_TOP, c.BG_BOTTOM).convert("RGBA")


def _finish(canvas):
    final = canvas.convert("RGB")
    c.paste_wordmark(final, right_pad=40, bottom_pad=32)
    out = io.BytesIO()
    final.save(out, "WEBP", quality=84, method=6)
    return out.getvalue()


def _visual_card(data, kind, visual, locale):
    """Image / video / 3D: the visual whole on the left, text on the right."""
    canvas = _backdrop(visual)
    box_w, box_h, pad = 600, 550, 40
    if visual is not None:
        v = visual.copy()
        v.thumbnail((box_w, box_h), Image.LANCZOS)
        if v.width < 360 and v.height < 360:  # tiny: scale up to fill the box
            v = c.resize_cover(visual, min(box_w, box_h), min(box_w, box_h))
        vx = pad + (box_w - v.width) // 2
        vy = (H - v.height) // 2
        ring = c.round_corners(Image.new("RGBA", (v.width + 4, v.height + 4), (0, 0, 0, 120)), 24)
        canvas.paste(ring, (vx - 2, vy - 2), ring)
        rounded = c.round_corners(v, 22)
        canvas.paste(rounded, (vx, vy), rounded)
        if kind == "video":
            _play_badge(canvas, vx + v.width // 2, vy + v.height // 2)
            dur = fmt_duration(data.get("duration"))
            if dur:
                _pill(canvas, vx + v.width - 14, vy + v.height - 50, dur, anchor_right=True)
        col_x = pad + box_w + 44
    elif kind == "3d":
        panel = c.round_corners(Image.new("RGBA", (box_w - 80, box_h - 40), (*c.NODE_FILL, 255)), 28)
        px, py = pad + 40, (H - panel.height) // 2
        canvas.paste(panel, (px, py), panel)
        cube = _cube_icon(min(panel.size) - 120)
        canvas.alpha_composite(cube, (px + (panel.width - cube.width) // 2, py + (panel.height - cube.height) // 2))
        col_x = pad + box_w + 44
    else:
        col_x = 80
    col_w = W - col_x - 56
    kind_label = L("kind.agent", locale) if data.get("is_agent_run") else L(f"kind.{kind}", locale)
    dur = fmt_duration(data.get("duration")) if kind in ("video", "audio") else ""
    y = _chips_row(canvas, col_x, 70, [
        (f"{kind_label} · {dur}" if dur else kind_label, c.ACCENT),
        ((data.get("model_label") or "").strip(), None),
    ], col_x + col_w)
    user = (data.get("username") or "").strip()
    if user:
        y = _chips_row(canvas, col_x, y + 12, [(f"@{user}", None)], col_x + col_w)
    _text(canvas, data.get("prompt"), col_x, y + 30, col_w, 36, 48, 6 if visual is not None else 4)
    return _finish(canvas)


def _waveform(canvas, peaks, x, y, w, h, bars=64):
    vals = [abs(float(p)) for p in (peaks or []) if isinstance(p, (int, float)) and math.isfinite(p)]
    if len(vals) >= 2:
        step = len(vals) / bars
        sampled = [max(vals[int(i * step):max(int((i + 1) * step), int(i * step) + 1)]) for i in range(bars)]
        top = max(sampled) or 1.0
        levels = [0.08 + 0.92 * (v / top) ** 0.8 for v in sampled]
    else:  # no peaks: a calm decorative wave
        levels = [0.25 + 0.55 * abs(math.sin(i * 0.37) * math.cos(i * 0.11)) for i in range(bars)]
    d = ImageDraw.Draw(canvas)
    gap = 6
    bw = (w - gap * (bars - 1)) / bars
    mid = y + h / 2
    for i, lv in enumerate(levels):
        bh = max(6, lv * h)
        bx = x + i * (bw + gap)
        d.rounded_rectangle((bx, mid - bh / 2, bx + bw, mid + bh / 2), radius=bw / 2,
                            fill=c.ACCENT if i < bars * 0.35 else c.MUTED_ACCENT)


def _audio_card(data, locale):
    canvas = _backdrop(None)
    x, wcol = 80, W - 160
    dur = fmt_duration(data.get("duration"))
    kind_label = L("kind.agent", locale) if data.get("is_agent_run") else L("kind.audio", locale)
    y = _chips_row(canvas, x, 64, [
        (f"{kind_label} · {dur}" if dur else kind_label, c.ACCENT),
        ((data.get("model_label") or "").strip(), None),
        (f"@{data['username'].strip()}" if (data.get("username") or "").strip() else "", None),
    ], x + wcol)
    y = _text(canvas, data.get("prompt"), x, y + 34, wcol, 46, 58, 2, weight="bold")
    # Play button + waveform
    wave_y = max(y + 40, 330)
    r = 44
    d = ImageDraw.Draw(canvas)
    d.ellipse((x, wave_y + 60 - r, x + 2 * r, wave_y + 60 + r), fill=c.ACCENT)
    s = r * 0.42
    cx, cy = x + r + 4, wave_y + 60
    d.polygon([(cx - s * 0.7, cy - s), (cx - s * 0.7, cy + s), (cx + s, cy)], fill=c.BG_BOTTOM)
    _waveform(canvas, data.get("peaks"), x + 2 * r + 36, wave_y, wcol - 2 * r - 36, 120)
    return _finish(canvas)


def _text_card(data, locale):
    canvas = _backdrop(None)
    x, wcol = 80, W - 160
    kind_label = L("kind.agent", locale) if data.get("is_agent_run") else L("kind.text", locale)
    y = _chips_row(canvas, x, 60, [
        (kind_label, c.ACCENT),
        ((data.get("model_label") or "").strip(), None),
        (f"@{data['username'].strip()}" if (data.get("username") or "").strip() else "", None),
    ], x + wcol)
    y = _text(canvas, data.get("prompt"), x, y + 28, wcol, 40, 52, 2, weight="bold")
    excerpt = (data.get("excerpt") or "").strip()
    if excerpt:
        top = y + 26
        bottom = H - 110
        panel = Image.new("RGBA", (wcol, bottom - top), (0, 0, 0, 0))
        ImageDraw.Draw(panel).rounded_rectangle((0, 0, wcol, bottom - top), radius=18,
                                                 fill=(255, 255, 255, 14), outline=(255, 255, 255, 30))
        canvas.alpha_composite(panel, (x, top))
        ImageDraw.Draw(canvas).rounded_rectangle((x, top, x + 6, bottom), radius=3, fill=c.ACCENT)
        lines = max(1, (bottom - top - 40) // 40)
        _text(canvas, excerpt, x + 32, top + 22, wcol - 60, 28, 40, lines, weight="regular", fill=c.TEXT_SECONDARY)
    return _finish(canvas)


def render_media_card(data: dict) -> bytes:
    data = data or {}
    locale = data.get("locale") or DEFAULT_LOCALE
    kind = (data.get("kind") or "").strip().lower()
    if kind == "audio":
        return _audio_card(data, locale)
    if kind == "text":
        return _text_card(data, locale)
    if kind not in ("image", "video", "3d"):
        kind = "image"
    visual = _fetch_image(data.get("image_url"))
    if visual is None and kind == "video":
        visual = _video_frame(data.get("video_url"))
    if visual is None and kind == "3d" and data.get("model_url"):
        visual = _model_still(data.get("model_url"))
    if visual is None and (data.get("excerpt") or "").strip():
        return _text_card(data, locale)
    return _visual_card(data, kind, visual, locale)


# --------------------------------------------------------------------- invite

def _monogram(name, size):
    tile = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(tile)
    d.rounded_rectangle((0, 0, size, size), radius=size // 5, fill=c.NODE_FILL, outline=c.NODE_STROKE, width=3)
    letters = "".join(w[0] for w in (name or "R").split()[:2]).upper() or "R"
    font = c.get_font(int(size * 0.42), "bold")
    tw = d.textlength(letters, font=font)
    asc, desc = font.getmetrics()
    d.text(((size - tw) / 2, (size - asc - desc) / 2), letters, fill=c.ACCENT, font=font)
    return tile


def _circle(img, size):
    v = c.resize_cover(img, size, size).convert("RGBA")
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).ellipse((0, 0, size, size), fill=255)
    out = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    out.paste(v, (0, 0), mask)
    return out


def render_invite_card(data: dict) -> bytes:
    data = data or {}
    locale = data.get("locale") or DEFAULT_LOCALE
    name = (data.get("chat_name") or "").strip() or "Ropewalk"
    avatar = _fetch_image(data.get("chat_avatar_url"))
    canvas = _backdrop(avatar)
    # Chat avatar (or monogram), large, left.
    size, ax = 400, 80
    ay = (H - size) // 2 - 10
    if avatar is not None:
        tile = c.round_corners(c.resize_cover(avatar, size, size), 48)
    else:
        tile = _monogram(name, size)
    canvas.paste(tile, (ax, ay), tile)
    col_x = ax + size + 60
    col_w = W - col_x - 60
    # Inviter line.
    inviter = (data.get("inviter_name") or "").strip()
    y = 92
    d = ImageDraw.Draw(canvas)
    if inviter:
        iav = _fetch_image(data.get("inviter_avatar_url"))
        ix = col_x
        if iav is not None:
            circ = _circle(iav, 56)
            canvas.paste(circ, (col_x, y - 6), circ)
            ix += 72
        font = c.get_font(26, "semibold")
        inv = f"{inviter} {L('invite.invites', locale)}"
        lines = c.clamp_lines(c.wrap_text(d, inv, font, col_w - (ix - col_x)), 2)
        for ln in lines:
            d.text((ix, y + 6), ln, fill=c.TEXT_SECONDARY, font=font)
            y += 34
        y += 40
    else:
        y += 20
    # Chat name, large.
    y = _text(canvas, name, col_x, y, col_w, 60, 70, 2, weight="bold")
    stats = (data.get("stats_line") or "").strip()
    if stats:
        y = _text(canvas, stats, col_x, y + 10, col_w, 26, 34, 1, weight="regular", fill=c.TEXT_SECONDARY)
    # Join pill.
    label = L("invite.join", locale)
    font = c.get_font(30, "bold")
    tw = d.textlength(label, font=font)
    pw, ph = int(tw + 72), 66
    py = min(max(y + 34, 400), H - ph - 110)
    d = ImageDraw.Draw(canvas)
    d.rounded_rectangle((col_x, py, col_x + pw, py + ph), radius=ph // 2, fill=c.ACCENT)
    asc, desc = font.getmetrics()
    d.text((col_x + 36, py + (ph - asc - desc) // 2), label, fill=c.BG_BOTTOM, font=font)
    return _finish(canvas)
