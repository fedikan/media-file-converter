"""Pictures inside an uploaded PDF / Word / PowerPoint / Excel file.

A designed résumé keeps its portrait only inside the PDF: "add the photo from the file I sent" needs it out.
"""
import base64
import hashlib
import io
import zipfile

from PIL import Image

MIN_EDGE = 64          # icons, bullets, rules
MAX_IMAGES = 24
MAX_EDGE = 2200
MAX_ZIP_MEMBER = 40 * 1024 * 1024
MAX_ZIP_TOTAL = 300 * 1024 * 1024
MAX_PDF_PAGES = 60
RASTER = ('.png', '.jpg', '.jpeg', '.webp', '.gif', '.bmp', '.tif', '.tiff')
OFFICE_MEDIA = ('word/media/', 'ppt/media/', 'xl/media/')


def _pack(img, page):
    img.thumbnail((MAX_EDGE, MAX_EDGE), Image.LANCZOS)
    out = io.BytesIO()
    transparent = img.mode in ('RGBA', 'LA', 'PA') and img.convert('RGBA').getextrema()[3][0] < 250
    if transparent:
        img.convert('RGBA').save(out, 'PNG', optimize=True)
    else:
        img.convert('RGB').save(out, 'JPEG', quality=92)
    return {
        'page': page, 'width': img.width, 'height': img.height,
        'format': 'png' if transparent else 'jpg', 'base64': base64.b64encode(out.getvalue()).decode('ascii'),
    }


def _from_pdf(data):
    import pypdfium2 as pdfium
    import pypdfium2.raw as raw
    doc = pdfium.PdfDocument(data)
    try:
        for n in range(min(len(doc), MAX_PDF_PAGES)):
            for obj in doc[n].get_objects(filter=[raw.FPDF_PAGEOBJ_IMAGE]):
                try:
                    # render=True applies the soft mask, so a cut-out portrait keeps its transparency.
                    yield obj.get_bitmap(render=True, scale_to_original=True).to_pil(), n + 1
                except Exception:
                    continue
    finally:
        doc.close()


def _from_office(data):
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        media = [i for i in z.infolist() if i.filename.startswith(OFFICE_MEDIA) and i.filename.lower().endswith(RASTER)]
        total = 0
        for info in media:
            total += info.file_size
            if info.file_size > MAX_ZIP_MEMBER or total > MAX_ZIP_TOTAL:
                continue
            try:
                yield Image.open(io.BytesIO(z.read(info))), None
            except Exception:
                continue


def extract(data):
    source = _from_pdf(data) if data[:1024].lstrip().startswith(b'%PDF') else _from_office(data) if data[:2] == b'PK' else None
    if source is None:
        return {'error': 'only PDF, DOCX, PPTX and XLSX files can be opened for their pictures'}
    images, seen, skipped = [], set(), 0
    for img, page in source:
        if min(img.size) < MIN_EDGE:
            skipped += 1
            continue
        img.load()
        key = hashlib.sha1(img.convert('RGB').resize((32, 32)).tobytes()).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        if len(images) >= MAX_IMAGES:
            skipped += 1
            continue
        images.append(_pack(img, page))
    return {'images': images, 'skipped': skipped}
