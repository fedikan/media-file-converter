"""
Designed cards for Ropewalk's static pages — `marketing` template with a
`variant` (additive: without `variant` the original marketing card renders).

data:
  variant:  'montage' | 'about' | 'pricing' | 'calm'
  title:    big type, already localized (≤ ~6 words)
  subtitle: optional small line
  images:   montage tiles (image or mp4 URLs; mp4 → a frame), up to 6
  plans:    pricing: [{name, price}] up to 4
  locale

Big type so the card reads at Telegram's small preview size.
"""
import io

from PIL import Image, ImageDraw, ImageFilter

from . import common as c
from .media_cards import _fetch_image, _video_frame

W, H = 1200, 630


def _tile_source(url):
    if not url:
        return None
    if url.split("?")[0].lower().endswith((".mp4", ".mov", ".webm", ".m4v")):
        return _video_frame(url)
    return _fetch_image(url)


def _lines(draw, text, font, width, max_lines):
    return c.clamp_lines(c.wrap_text(draw, (text or "").strip(), font, width), max_lines)


def _finish(img, wordmark=True):
    final = img.convert("RGB")
    if wordmark:
        c.paste_wordmark(final, right_pad=40, bottom_pad=32)
    out = io.BytesIO()
    final.save(out, "WEBP", quality=84, method=6)
    return out.getvalue()


def _glow(canvas, cx, cy, r, color, alpha):
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(layer).ellipse((cx - r, cy - r, cx + r, cy + r), fill=(*color, alpha))
    canvas.alpha_composite(layer.filter(ImageFilter.GaussianBlur(r // 2)))


def _title_block(canvas, x, y, width, title, subtitle, size=76, sub_size=30, max_lines=3):
    d = ImageDraw.Draw(canvas)
    font = c.get_font(size, "bold")
    for line in _lines(d, title, font, width, max_lines):
        d.text((x, y), line, fill=c.WHITE, font=font)
        y += int(size * 1.12)
    if subtitle:
        y += 14
        sf = c.get_font(sub_size, "regular")
        for line in _lines(d, subtitle, sf, width, 2):
            d.text((x, y), line, fill=(200, 205, 205), font=sf)
            y += int(sub_size * 1.35)
    return y


def _logo_row(canvas, x, y, h=44):
    logo = c.load_logo(h, tint=c.WHITE)
    if logo is not None:
        canvas.paste(logo, (x, y), logo)
        x += logo.width + 12
    wm = c.load_wordmark(int(h * 0.8), tint=c.WHITE)
    if wm is not None:
        canvas.paste(wm, (x, y + (h - wm.height) // 2), wm)


def render_montage(data):
    """Real results in a tilted 3×2 grid on the right, the line on the left."""
    canvas = c.vertical_gradient(W, H, c.BG_TOP, c.BG_BOTTOM).convert("RGBA")
    tiles = [t for t in (_tile_source(u) for u in (data.get("images") or [])[:6]) if t is not None]
    if tiles:
        grid = Image.new("RGBA", (3 * 260 + 2 * 18, 2 * 260 + 18), (0, 0, 0, 0))
        for i in range(6):
            src = tiles[i % len(tiles)]
            t = c.round_corners(c.resize_cover(src, 260, 260), 26)
            grid.paste(t, ((i % 3) * 278, (i // 3) * 278), t)
        grid = grid.rotate(8, resample=Image.BICUBIC, expand=True)
        canvas.alpha_composite(grid, (W - grid.width + 150, (H - grid.height) // 2))
    # Fade the grid into the text side.
    fade = Image.new("L", (W, 1))
    for x in range(W):
        fade.putpixel((x, 0), max(0, min(255, int(255 * (1 - (x - 380) / 360)))))
    shade = Image.new("RGBA", (W, H), (*c.BG_BOTTOM, 255))
    shade.putalpha(fade.resize((W, H)))
    canvas.alpha_composite(shade)
    _glow(canvas, 120, 560, 220, c.ACCENT, 50)
    _logo_row(canvas, 72, 64)
    _title_block(canvas, 72, 180, 600, data.get("title"), data.get("subtitle"), size=68, sub_size=30)
    return _finish(canvas, wordmark=False)


def render_about(data):
    canvas = c.vertical_gradient(W, H, c.BG_TOP, c.BG_BOTTOM).convert("RGBA")
    _glow(canvas, 980, 140, 260, c.ACCENT, 70)
    _glow(canvas, 1080, 520, 180, c.MUTED_ACCENT, 60)
    # Node motif: the logo, large and faint, on the right.
    logo = c.load_logo(420, tint=c.ACCENT)
    if logo is not None:
        faint = logo.copy()
        faint.putalpha(faint.getchannel("A").point(lambda a: int(a * 0.22)))
        canvas.alpha_composite(faint, (W - logo.width - 40, (H - logo.height) // 2))
    _logo_row(canvas, 80, 70)
    _title_block(canvas, 80, 190, 700, data.get("title"), data.get("subtitle"), size=72, sub_size=30)
    return _finish(canvas, wordmark=False)


def render_pricing(data):
    canvas = c.vertical_gradient(W, H, c.BG_TOP, c.BG_BOTTOM).convert("RGBA")
    _glow(canvas, 600, 640, 380, c.ACCENT, 45)
    _logo_row(canvas, 72, 56)
    d = ImageDraw.Draw(canvas)
    tf = c.get_font(64, "bold")
    title = _lines(d, data.get("title"), tf, W - 144, 1)
    if title:
        d.text((72, 140), title[0], fill=c.WHITE, font=tf)
    plans = [p for p in (data.get("plans") or []) if isinstance(p, dict) and p.get("name")][:4]
    if plans:
        gap = 24
        cw = (W - 144 - gap * (len(plans) - 1)) // len(plans)
        ch = 250
        y = 270
        for i, p in enumerate(plans):
            x = 72 + i * (cw + gap)
            card = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
            cd = ImageDraw.Draw(card)
            highlight = i == len(plans) // 2 if len(plans) > 2 else i == len(plans) - 1
            cd.rounded_rectangle((0, 0, cw - 1, ch - 1), radius=28,
                                 fill=(*c.NODE_FILL, 235), outline=c.ACCENT if highlight else c.NODE_STROKE,
                                 width=4 if highlight else 2)
            nf = c.get_font(34, "semibold")
            cd.text((30, 34), str(p.get("name"))[:18], fill=c.TEXT_SECONDARY, font=nf)
            pf = c.get_font(64 if len(plans) <= 3 else 52, "bold")
            price = str(p.get("price") or "")[:14]
            while cd.textlength(price, font=pf) > cw - 60 and pf.size > 30:
                pf = c.get_font(pf.size - 4, "bold")
            cd.text((30, 100), price, fill=c.WHITE, font=pf)
            per = str(p.get("per") or "")[:16]
            if per:
                cd.text((30, 186), per, fill=c.TEXT_SECONDARY, font=c.get_font(26, "regular"))
            canvas.alpha_composite(card, (x, y))
    return _finish(canvas)


def render_calm(data):
    """Help / legal: quiet, readable, no imagery."""
    canvas = c.vertical_gradient(W, H, (14, 18, 18), c.BG_BOTTOM).convert("RGBA")
    d = ImageDraw.Draw(canvas)
    d.rectangle((80, 236, 86, 236 + 150), fill=c.ACCENT)
    _logo_row(canvas, 80, 80, h=40)
    _title_block(canvas, 112, 232, W - 240, data.get("title"), data.get("subtitle"), size=70, sub_size=30, max_lines=2)
    return _finish(canvas)


VARIANTS = {
    "montage": render_montage,
    "about": render_about,
    "pricing": render_pricing,
    "calm": render_calm,
}


def render_page_card(data: dict):
    """Rendered bytes, or None when `variant` is unknown (caller keeps the classic card)."""
    fn = VARIANTS.get(str((data or {}).get("variant") or ""))
    return fn(data) if fn else None
