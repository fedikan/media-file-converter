"""HTML page(s) -> designed PDF, with layout checks and page previews.

Runs as a child process (documents/worker.py), never inside a gunicorn worker: a pathological page can only
cost that child its time and memory limits, and the memory goes back to the shared host afterwards.

WeasyPrint has no JavaScript. Every URL in the page (pictures, stylesheets) goes through ssrf_guard.safe_get;
file: and every other scheme is refused.
"""
import base64
import html as html_entities
import io
import re
import time
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

from ssrf_guard import safe_get

MAX_HTML_CHARS = 6_000_000  # inline data: pictures count
MAX_PAGES = 150
MAX_FETCH_BYTES = 20 * 1024 * 1024
MAX_TOTAL_FETCH_BYTES = 400 * 1024 * 1024
MAX_FETCHES = 80
FETCH_TIMEOUT_S = 20
# Picture hosts such as Wikimedia answer 403 to a library's default name.
HEADERS = {'User-Agent': 'Mozilla/5.0 (compatible; DocumentRenderer/1.0)', 'Accept': 'image/*,text/css,*/*;q=0.5'}
MAX_IMAGE_EDGE = 2200  # sharp at full A4 width, keeps the PDF small

# The families are installed locally (documents/fonts); fetching these stylesheets would only add a delay.
FONT_HOSTS = re.compile(r'^https?://(fonts\.googleapis\.com|fonts\.gstatic\.com|use\.typekit\.net)/', re.I)
IMG_SRC = re.compile(r'''<img\b[^>]*?\ssrc\s*=\s*["'](https?://[^"']+)["']''', re.I)
CSS_URL = re.compile(r'''url\(\s*["']?(https?://[^"')]+)["']?\s*\)''', re.I)
ENTITY = re.compile(r'&(?:#\d+|#x[0-9a-f]+|[a-z][a-z0-9]*);', re.I)  # with its semicolon: "?a=1&copy=2" is a plain link

# An emoji font named in a font stack also takes over the digits ("2 0 2 6"): emoji are found without naming it.
EMOJI_FONT = re.compile(r'''\s*,?\s*(["']?)(?:Noto Color Emoji|Apple Color Emoji|Segoe UI Emoji|Segoe UI Symbol|Twemoji Mozilla|EmojiOne Color)\1''', re.I)

# Below the author's CSS: sane pictures and a font with Cyrillic for every page.
BASE_CSS = '''
@page { size: A4; margin: 14mm; }
html { font-family: Inter, "Noto Sans", sans-serif; }
img, svg { max-width: 100%; }
'''


def _page_links(html):
    """Links written in the page, as the renderer will ask for them: a signed link has &amp; between its parameters."""
    return [ENTITY.sub(lambda m: html_entities.unescape(m.group()), u) for u in IMG_SRC.findall(html) + CSS_URL.findall(html)]


class PageFetcher:
    """Downloads (three at a time: each phone photo is ~40 MB decoded; once per URL) and remembers what failed.

    prefetch() guesses the links from the text of the page, so only what fetch() was asked for counts as lost.
    """

    def __init__(self):
        self.cache = {}
        self.failed = {}
        self.lost = {}
        self.total = 0

    def prefetch(self, urls):
        todo = [u for u in dict.fromkeys(urls) if not FONT_HOSTS.match(u)][:MAX_FETCHES]
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(self._download, todo))

    def _download(self, url):
        if url in self.cache or url in self.failed:
            return
        try:
            if len(self.cache) >= MAX_FETCHES:
                raise ValueError('too many files in one page')
            deadline = time.monotonic() + FETCH_TIMEOUT_S
            with safe_get(url, stream=True, timeout=(8, 12), headers=HEADERS) as r:
                r.raise_for_status()
                body = io.BytesIO()
                for chunk in r.iter_content(65536):
                    body.write(chunk)
                    self.total += len(chunk)
                    if body.tell() > MAX_FETCH_BYTES or self.total > MAX_TOTAL_FETCH_BYTES:
                        raise ValueError('file is too large')
                    if time.monotonic() > deadline:
                        raise ValueError('download took too long')
                mime = (r.headers.get('content-type') or '').split(';')[0].strip().lower()
            self.cache[url] = _shrink(body.getvalue(), mime)
        except Exception as e:  # one lost picture must not lose the document
            self.failed[url] = str(e)[:200] or type(e).__name__

    def fetch(self, url):
        if url.startswith('data:'):
            return _shrink(*_data_url(url))
        if FONT_HOSTS.match(url):
            return b'', 'text/css'
        if not re.match(r'^https?://', url, re.I):
            self.lost[url[:200]] = 'only https links and chat asset ids can be used'
            raise ValueError('scheme not allowed')
        self._download(url)
        if url not in self.cache:
            self.lost[url] = self.failed.get(url, 'not available')
            raise ValueError(self.lost[url])
        return self.cache[url]


def _data_url(url):
    from urllib.parse import unquote_to_bytes
    head, _, body = url[5:].partition(',')
    mime = head.split(';')[0] or 'text/plain'
    raw = unquote_to_bytes(body)
    return (base64.b64decode(raw + b'=' * (-len(raw) % 4)) if head.endswith(';base64') else raw), mime


def _shrink(data, mime):
    """Downscale oversized rasters and turn the photo's EXIF rotation into pixels; anything else passes through."""
    if mime.startswith('text/') or mime == 'image/svg+xml' or data.lstrip()[:5].lower() in (b'<?xml', b'<svg ', b'<svg>'):
        return data, mime or 'image/svg+xml'
    try:
        from PIL import ImageOps
        img = Image.open(io.BytesIO(data))
        fmt = img.format
        if fmt == 'JPEG':
            img.draft('RGB', (MAX_IMAGE_EDGE, MAX_IMAGE_EDGE))  # a 50 MP photo is decoded at a fraction of its size
        rotated = img.getexif().get(0x0112, 1) not in (0, 1)
        if max(img.size) <= MAX_IMAGE_EDGE and not rotated and fmt in ('PNG', 'JPEG', 'WEBP'):
            return data, Image.MIME.get(fmt, mime)
        img = ImageOps.exif_transpose(img)
        img.thumbnail((MAX_IMAGE_EDGE, MAX_IMAGE_EDGE), Image.LANCZOS)
        out = io.BytesIO()
        if img.mode in ('RGBA', 'LA', 'P'):
            img.convert('RGBA').save(out, 'PNG', optimize=True)
            return out.getvalue(), 'image/png'
        img.convert('RGB').save(out, 'JPEG', quality=88)
        return out.getvalue(), 'image/jpeg'
    except Exception:
        return data, mime


def _weasy_fetcher(fetcher):
    from weasyprint.urls import URLFetcher, URLFetcherResponse

    class Guarded(URLFetcher):
        def fetch(self, url, headers=None):
            body, mime = fetcher.fetch(url)
            return URLFetcherResponse(url, body, {'Content-Type': mime})

    return Guarded()


def _text_boxes(box):
    from weasyprint.formatting_structure import boxes
    stack = [box]
    while stack:
        b = stack.pop()
        if isinstance(b, boxes.TextBox):
            yield b
        stack.extend(getattr(b, 'children', None) or [])


def _overflow(pages):
    """Text that leaves the sheet: cut off in print and on screen."""
    out = []
    for n, page in enumerate(pages, 1):
        pb = page._page_box
        width, height = pb.margin_width(), pb.margin_height()
        lost = []
        for t in _text_boxes(pb):
            if not t.text.strip() or t.width is None or t.height is None:
                continue
            if t.position_x + t.width > width + 2 or t.position_x < -2 or t.position_y + t.height > height + 2 or t.position_y < -2:
                lost.append(t.text.strip())
        if lost:
            out.append({'page': n, 'kind': 'cut-off-text', 'detail': ' / '.join(lost)[:160]})
    return out


def _reach(img, top, bottom):
    """How far down the page the content goes (0..1, 0 = nothing), page numbers in the margins not counted."""
    import numpy as np
    a = np.asarray(img.convert('L'), dtype=np.int16)
    first, last = round(top * a.shape[0]), round((1 - bottom) * a.shape[0])
    area = a[first:last]
    # Against the bottom corner, not the median: a page may be mostly one pale panel.
    rows = np.where((np.abs(area - area[-1, -1]) > 10).any(axis=1))[0] if area.size else []
    return float(rows[-1] + 1) / area.shape[0] if len(rows) else 0.0


def _b64_jpeg(img, quality=80):
    out = io.BytesIO()
    img.convert('RGB').save(out, 'JPEG', quality=quality, optimize=True)
    return base64.b64encode(out.getvalue()).decode('ascii')


def contact_sheet(images, columns=None, width=1500):
    """Pages side by side with their numbers: one picture for a person or a model to look over."""
    from PIL import ImageDraw, ImageFont
    n = len(images)
    landscape = images[0].width > images[0].height
    columns = columns or min(n, 2 if landscape else 3)
    gap, label = 18, 24
    cell = (width - gap * (columns + 1)) // columns
    thumbs = [i.convert('RGB').resize((cell, round(cell * i.height / i.width)), Image.LANCZOS) for i in images]
    rows = [thumbs[i:i + columns] for i in range(0, n, columns)]
    height = sum(max(t.height for t in r) + gap + label for r in rows) + gap
    sheet = Image.new('RGB', (width, height), (120, 124, 132))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=18)
    y, k = gap, 1
    for r in rows:
        for c, t in enumerate(r):
            x = gap + c * (cell + gap)
            draw.text((x, y), f'page {k}', fill=(255, 255, 255), font=font)
            sheet.paste(t, (x, y + label))
            k += 1
        y += max(t.height for t in r) + gap + label
    return sheet


def page_images(pdf, count, width):
    """One page picture at a time: a hundred of them together take hundreds of megabytes."""
    import pypdfium2 as pdfium
    doc = pdfium.PdfDocument(pdf)
    try:
        for i in range(min(len(doc), count)):
            page = doc[i]
            yield page.render(scale=width / page.get_width()).to_pil()
            page.close()
    finally:
        doc.close()


def render(spec):
    from pillow_heif import register_heif_opener
    from weasyprint import CSS, HTML
    from weasyprint.text.fonts import FontConfiguration
    register_heif_opener()

    html = spec.get('html') or ''
    if not html.strip():
        return {'error': 'html is empty'}
    if len(html) > MAX_HTML_CHARS:
        return {'error': f'html is over {MAX_HTML_CHARS} characters'}

    html = EMOJI_FONT.sub('', html)
    fetcher = PageFetcher()
    fetcher.prefetch(_page_links(html))
    fonts = FontConfiguration()
    document = HTML(string=html, url_fetcher=_weasy_fetcher(fetcher), base_url='about:blank').render(
        stylesheets=[CSS(string=BASE_CSS, font_config=fonts)],
        font_config=fonts, presentational_hints=True, optimize_images=True, jpeg_quality=88, dpi=220,
    )
    if len(document.pages) > MAX_PAGES:
        return {'error': f'the document came out at {len(document.pages)} pages; the limit is {MAX_PAGES}'}
    problems = _overflow(document.pages)
    if re.search(r'<canvas\b', html, re.I):
        problems.append({'page': 0, 'kind': 'script-content', 'detail': 'canvas / JavaScript charts stay empty in a PDF: draw them as inline SVG'})
    pdf = document.write_pdf()

    preview_pages = max(1, min(int(spec.get('previewPages') or 9), 12))
    total = len(document.pages)
    for n, (img, page) in enumerate(zip(page_images(pdf, MAX_PAGES, 420), document.pages), 1):
        box = page._page_box
        reach = _reach(img, box.margin_top / box.margin_height(), box.margin_bottom / box.margin_height())
        if reach == 0:
            problems.append({'page': n, 'kind': 'blank-page', 'detail': 'nothing on this page'})
        elif 2 < n < total and reach < 0.2:  # not the cover or a short contents page
            problems.append({'page': n, 'kind': 'almost-empty-page', 'detail': 'the content ends near the top'})
        elif total > 1 and n == total and reach < 0.12:
            problems.append({'page': n, 'kind': 'almost-empty-last-page', 'detail': 'only a few lines spill onto the last page'})
    large = list(page_images(pdf, preview_pages, 900))
    return {
        'pdfBase64': base64.b64encode(pdf).decode('ascii'),
        'pageCount': total,
        'coverBase64': _b64_jpeg(large[0], 84),
        'sheetBase64': _b64_jpeg(contact_sheet(large)),
        'sheetPages': len(large),
        'problems': problems,
        'imagesLoaded': sum(1 for _, m in fetcher.cache.values() if m.startswith('image/')),
        'imagesFailed': [{'url': u[:300], 'reason': r} for u, r in fetcher.lost.items()],
    }
