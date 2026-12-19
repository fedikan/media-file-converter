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


def _tokens(text):
    """Words, with a short word (≤ 3 letters: "и", "об", "to", "a") glued to the
    next one, so it never dangles at the end of a line."""
    words = (text or "").split()
    out, i = [], 0
    while i < len(words):
        tok = words[i]
        while len(words[i]) <= 3 and i + 1 < len(words):
            i += 1
            tok = f"{tok} {words[i]}"
            if len(words[i]) > 3:
                break
        out.append(tok)
        i += 1
    return out


def _lines(draw, text, font, width, max_lines):
    lines, cur = [], ""
    for tok in _tokens(text):
        cand = f"{cur} {tok}".strip()
        if not cur or draw.textlength(cand, font=font) <= width:
            cur = cand
        else:
            lines.append(cur)
            cur = tok
    if cur:
        lines.append(cur)
    return c.clamp_lines(lines, max_lines)


def _fit_font(draw, text, width, size, max_lines, weight="bold", min_size=36):
    """Largest font ≤ size at which every word fits the width and the text fits
    max_lines — preferring, within 20 % of that size, one without a lone word
    on the last line ("Create anything with / AI")."""
    toks = _tokens(text)

    def fits(font):
        return all(draw.textlength(t, font=font) <= width for t in toks) \
            and len(_lines(draw, text, font, width, 99)) <= max_lines

    best = None
    while size > min_size:
        if fits(c.get_font(size, weight)):
            best = size
            break
        size -= 4
    if best is None:
        return c.get_font(min_size, weight)
    for s2 in range(best, max(min_size, int(best * 0.8)) - 1, -2):
        lines = _lines(draw, text, c.get_font(s2, weight), width, 99)
        if len(lines) == 1 or len(lines[-1].split()) > 1:
            return c.get_font(s2, weight)
    return c.get_font(best, weight)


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
    font = _fit_font(d, title, width, size, max_lines)
    for line in _lines(d, title, font, width, max_lines):
        d.text((x, y), line, fill=c.WHITE, font=font)
        y += int(font.size * 1.12)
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
    """A tilted wall of real results bleeding off the right edge, the line on the left."""
    canvas = c.vertical_gradient(W, H, c.BG_TOP, c.BG_BOTTOM).convert("RGBA")
    tiles = [t for t in (_tile_source(u) for u in (data.get("images") or [])[:9]) if t is not None]
    if tiles:
        size, gap, cols, rows = 236, 18, 3, 3
        grid = Image.new("RGBA", (cols * size + (cols - 1) * gap, rows * size + (rows - 1) * gap), (0, 0, 0, 0))
        for i in range(cols * rows):
            # Offset per row so a repeat never sits next to itself.
            src = tiles[(i + i // cols) % len(tiles)]
            t = c.round_corners(c.resize_cover(src, size, size), 24)
            grid.paste(t, ((i % cols) * (size + gap), (i // cols) * (size + gap)), t)
        grid = grid.rotate(9, resample=Image.BICUBIC, expand=True)
        # A wall, not a clipped grid: it fills the right half edge to edge.
        canvas.alpha_composite(grid, (610, (H - grid.height) // 2))
    fade = Image.new("L", (W, 1))
    for x in range(W):
        fade.putpixel((x, 0), max(0, min(255, int(255 * (1 - (x - 540) / 240)))))
    shade = Image.new("RGBA", (W, H), (*c.BG_BOTTOM, 255))
    shade.putalpha(fade.resize((W, H)))
    canvas.alpha_composite(shade)
    _glow(canvas, 120, 560, 220, c.ACCENT, 50)
    _logo_row(canvas, 72, 64)
    d = ImageDraw.Draw(canvas)
    col_w = 500
    tf = _fit_font(d, data.get("title"), col_w, 68, 3)
    lh = int(tf.size * 1.12)
    sf = c.get_font(30, "regular")
    t_lines = _lines(d, data.get("title"), tf, col_w, 3)
    s_lines = _lines(d, data.get("subtitle"), sf, col_w, 2)
    block = len(t_lines) * lh + (18 + len(s_lines) * 40 if s_lines else 0)
    y = max(150, (H - block) // 2 + 30)
    for line in t_lines:
        d.text((72, y), line, fill=c.WHITE, font=tf)
        y += lh
    if s_lines:
        y += 18
        for line in s_lines:
            d.text((72, y), line, fill=(200, 205, 205), font=sf)
            y += 40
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
    tf = _fit_font(d, data.get("title"), W - 144, 64, 1)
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
    return _finish(canvas, wordmark=False)


# ---------------------------------------------------------------- calm cards

def _glyph(kind, size):
    """A large, clean line glyph (drawn at 4x and downsampled): help (lifebuoy),
    document, shield, envelope, card. Accent strokes on transparent."""
    S = size * 4
    g = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(g)
    w = int(S * 0.055)
    acc, mut, white = (*c.ACCENT, 255), (*c.MUTED_ACCENT, 255), (235, 245, 243, 255)
    m = S * 0.14
    if kind == "help":
        box = (m, m, S - m, S - m)
        d.ellipse(box, outline=white, width=w)
        inner = S * 0.34
        d.ellipse((inner, inner, S - inner, S - inner), outline=white, width=w)
        # Four accent bands between the rings.
        for start in (20, 110, 200, 290):
            d.arc((m + w / 2, m + w / 2, S - m - w / 2, S - m - w / 2), start, start + 50, fill=acc, width=int(S * 0.2) - w)
        d.ellipse(box, outline=white, width=w)
        d.ellipse((inner, inner, S - inner, S - inner), outline=white, width=w)
    elif kind == "document":
        x0, y0, x1, y1 = S * 0.24, S * 0.12, S * 0.76, S * 0.88
        fold = S * 0.14
        d.polygon([(x0, y0), (x1 - fold, y0), (x1, y0 + fold), (x1, y1), (x0, y1)], fill=(255, 255, 255, 18), outline=white, width=w)
        d.line([(x1 - fold, y0), (x1 - fold, y0 + fold), (x1, y0 + fold)], fill=white, width=w, joint="curve")
        for i, frac in enumerate((0.40, 0.52, 0.64, 0.76)):
            y = S * frac
            d.line([(x0 + S * 0.08, y), (x1 - S * (0.08 if i < 3 else 0.2), y)], fill=acc if i == 0 else mut, width=int(w * 0.8))
    elif kind == "shield":
        cx = S / 2
        pts = [(cx, S * 0.1), (S * 0.8, S * 0.24), (S * 0.78, S * 0.52), (cx, S * 0.9), (S * 0.22, S * 0.52), (S * 0.2, S * 0.24)]
        d.polygon(pts, fill=(255, 255, 255, 18), outline=white, width=w)
        d.line([(S * 0.36, S * 0.5), (S * 0.47, S * 0.61), (S * 0.66, S * 0.38)], fill=acc, width=int(w * 1.3), joint="curve")
    elif kind == "envelope":
        x0, y0, x1, y1 = S * 0.12, S * 0.24, S * 0.88, S * 0.76
        d.rounded_rectangle((x0, y0, x1, y1), radius=S * 0.06, fill=(255, 255, 255, 18), outline=white, width=w)
        d.line([(x0 + w, y0 + w), (S / 2, S * 0.53), (x1 - w, y0 + w)], fill=acc, width=w, joint="curve")
    elif kind == "card":
        x0, y0, x1, y1 = S * 0.1, S * 0.26, S * 0.9, S * 0.74
        d.rounded_rectangle((x0, y0, x1, y1), radius=S * 0.06, fill=(255, 255, 255, 18), outline=white, width=w)
        d.rectangle((x0 + w / 2, S * 0.36, x1 - w / 2, S * 0.44), fill=acc)
        d.rounded_rectangle((S * 0.18, S * 0.54, S * 0.34, S * 0.64), radius=S * 0.02, fill=mut)
    else:
        return None
    return g.resize((size, size), Image.LANCZOS)


def _dot_grid(canvas, x0, y0, x1, y1, step=34, r=2, alpha=38):
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for y in range(y0, y1, step):
        for x in range(x0, x1, step):
            d.ellipse((x - r, y - r, x + r, y + r), fill=(*c.ACCENT, alpha))
    canvas.alpha_composite(layer)


def render_calm(data):
    """Help / legal / contacts: one quiet composition — title and a short
    subtitle centred on the left, a large glyph in a soft tile on the right,
    brand gradient with a faint dot grid. One brand mark (top-left)."""
    canvas = c.vertical_gradient(W, H, (16, 26, 26), c.BG_BOTTOM).convert("RGBA")
    _glow(canvas, 900, 315, 300, c.ACCENT, 38)
    _dot_grid(canvas, 640, 40, W, H)
    # Fade the dots out towards the text.
    fade = Image.new("L", (W, 1))
    for x in range(W):
        fade.putpixel((x, 0), max(0, min(255, int(255 * (1 - (x - 560) / 220)))))
    shade = c.vertical_gradient(W, H, (16, 26, 26), c.BG_BOTTOM).convert("RGBA")
    shade.putalpha(fade.resize((W, H)))
    canvas.alpha_composite(shade)
    # Glyph tile on the right.
    tile = 330
    tx, ty = W - tile - 110, (H - tile) // 2
    panel = Image.new("RGBA", (tile, tile), (0, 0, 0, 0))
    ImageDraw.Draw(panel).rounded_rectangle((0, 0, tile - 1, tile - 1), radius=64,
                                             fill=(*c.NODE_FILL, 230), outline=(*c.NODE_STROKE, 255), width=3)
    canvas.alpha_composite(panel, (tx, ty))
    glyph = _glyph(str(data.get("icon") or "document"), 230)
    if glyph is not None:
        canvas.alpha_composite(glyph, (tx + (tile - 230) // 2, ty + (tile - 230) // 2))
    # Text block, vertically centred in the left column.
    d = ImageDraw.Draw(canvas)
    col_x, col_w = 80, tx - 80 - 60
    tf = _fit_font(d, data.get("title"), col_w, 66, 3)
    lh = int(tf.size * 1.15)
    sf = c.get_font(32, "regular")
    t_lines = _lines(d, data.get("title"), tf, col_w, 3)
    s_lines = _lines(d, data.get("subtitle"), sf, col_w, 2)
    block = len(t_lines) * lh + (22 + len(s_lines) * 42 if s_lines else 0)
    y = (H - block) // 2 + 20
    for line in t_lines:
        d.text((col_x, y), line, fill=c.WHITE, font=tf)
        y += lh
    if s_lines:
        y += 22
        for line in s_lines:
            d.text((col_x, y), line, fill=(178, 196, 194), font=sf)
            y += 42
    _logo_row(canvas, 80, 56, h=40)
    return _finish(canvas, wordmark=False)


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
