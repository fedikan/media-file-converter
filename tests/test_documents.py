"""Document routes (documents/): python -m unittest tests.test_documents (needs requirements.txt and pango)."""
import base64
import io
import json
import os
import subprocess
import sys
import unittest
import zipfile
from unittest import mock

from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
WORKER = os.path.join(ROOT, 'documents', 'worker.py')


def run(job):
    done = subprocess.run([sys.executable, '-I', WORKER], input=json.dumps(job).encode(), capture_output=True, timeout=120)
    return json.loads(done.stdout)


def render(html, **more):
    return run({'kind': 'render', 'html': html, **more})


def picture(size=(300, 200), color=(200, 30, 30), fmt='PNG', mode='RGB'):
    buf = io.BytesIO()
    Image.new(mode, size, color).save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode()


PAGE = '<!doctype html><meta charset="utf-8"><style>@page{size:A4;margin:20mm}</style>'


class Render(unittest.TestCase):
    def test_cyrillic_page_with_preview(self):
        r = render(PAGE + '<h1 style="font-family:Montserrat">Привет, отчёт</h1>' + '<p>Текст документа.</p>' * 12)
        self.assertNotIn('error', r)
        self.assertEqual((r['pageCount'], r['problems']), (1, []))
        self.assertTrue(base64.b64decode(r['pdfBase64']).startswith(b'%PDF'))
        self.assertEqual(Image.open(io.BytesIO(base64.b64decode(r['coverBase64']))).width, 900)

    def test_the_named_font_is_embedded(self):
        import pypdfium2 as pdfium
        r = render(PAGE + '<p style="font-family:Unbounded;font-weight:800">Шрифт</p>')
        raw = base64.b64decode(r['pdfBase64'])
        self.assertEqual(pdfium.PdfDocument(raw)[0].get_textpage().get_text_bounded().strip(), 'Шрифт')
        # Object streams are compressed: look at the decoded font names.
        import re
        import zlib
        names = b''.join(_inflate(zlib, s) for s in re.findall(rb'stream\r?\n(.*?)\r?\nendstream', raw, re.S)) + raw
        self.assertIn(b'Unbounded', names)

    def test_text_past_the_edge_is_reported(self):
        r = render(PAGE + '<p style="white-space:nowrap">' + 'длинная строка ' * 30 + '</p>')
        self.assertIn('cut-off-text', [p['kind'] for p in r['problems']])

    def test_blank_and_nearly_empty_pages_are_reported(self):
        r = render(PAGE + '<style>@page{@bottom-center{content:counter(page)}}</style><p>Раз</p><div style="break-before:page"></div><div style="break-before:page"></div><p style="break-before:page">Хвост</p>')
        kinds = {p['kind'] for p in r['problems']}
        self.assertIn('blank-page', kinds)
        self.assertIn('almost-empty-last-page', kinds)

    def test_a_few_lines_on_a_middle_page_are_reported(self):
        page = '<p style="break-before:page">Одна строка</p>'
        r = render(PAGE + '<p>Обложка</p>' + page * 2 + '<div style="break-before:page;height:200mm;background:#eee">Конец</div>')
        self.assertEqual([(p['page'], p['kind']) for p in r['problems']], [(3, 'almost-empty-page')])

    def test_private_addresses_and_files_are_not_read(self):
        r = render(PAGE + '<p>x</p><img src="http://127.0.0.1:5000/health"><img src="http://169.254.169.254/latest"><img src="file:///etc/passwd">'
                          '<style>@import url(file:///etc/passwd);</style>')
        self.assertNotIn('error', r)
        self.assertEqual(r['imagesLoaded'], 0)
        self.assertGreaterEqual(len(r['imagesFailed']), 3)

    def test_too_many_pages_is_refused(self):
        self.assertIn('limit', render(PAGE + '<p style="break-before:page">x</p>' * 200)['error'])


class PictureLinks(unittest.TestCase):
    """Runs in this process, so that the download can be replaced."""
    SIGNED = 'https://cdn.example.com/private/a.png?X-Amz-Algorithm=A&X-Amz-Signature=B'

    def render(self, html, *served):
        from documents import render as module
        asked = []

        def safe_get(url, **_):
            asked.append(url)
            response = mock.MagicMock()
            response.__enter__.return_value = response
            if url in served:
                response.headers = {'content-type': 'image/png'}
                response.iter_content.return_value = [base64.b64decode(picture())]
            else:
                response.raise_for_status.side_effect = ValueError('403 Forbidden')
            return response

        with mock.patch.object(module, 'safe_get', safe_get):
            return module.render({'html': PAGE + html}), asked

    def test_escaped_signed_link_is_loaded_once(self):
        link = self.SIGNED.replace('&', '&amp;')
        for html in (f'<img src="{link}">', f'<div style="height:50mm;background:url({link})">x</div>'):
            with self.subTest(html=html):
                r, asked = self.render(html, self.SIGNED)
                self.assertEqual((r['imagesLoaded'], r['imagesFailed'], asked), (1, [], [self.SIGNED]))

    def test_bare_ampersands_are_kept(self):
        link = 'https://cdn.example.com/a.png?x=1&copy=2'
        r, asked = self.render(f'<img src="{link}">', link)
        self.assertEqual((r['imagesLoaded'], r['imagesFailed'], asked), (1, [], [link]))

    def test_link_the_page_does_not_use_is_not_a_lost_picture(self):
        r, _ = self.render(f'<!-- <img src="https://cdn.example.com/old.png"> --><img src="{self.SIGNED}">', self.SIGNED)
        self.assertEqual((r['imagesLoaded'], r['imagesFailed']), (1, []))

    def test_lost_picture_is_reported_once(self):
        r, asked = self.render(f'<img src="{self.SIGNED.replace("&", "&amp;")}">')
        self.assertEqual([i['url'] for i in r['imagesFailed']], [self.SIGNED])
        self.assertEqual(asked, [self.SIGNED])


def _inflate(zlib, data):
    try:
        return zlib.decompress(data)
    except zlib.error:
        return b''


class Extract(unittest.TestCase):
    def job(self, data):
        return run({'kind': 'extract', 'dataBase64': base64.b64encode(data).decode()})

    def test_photo_out_of_a_pdf_icons_skipped(self):
        r = render(PAGE + f'<img src="data:image/png;base64,{picture()}"><img src="data:image/png;base64,{picture((20, 20))}">')
        out = self.job(base64.b64decode(r['pdfBase64']))
        self.assertEqual([(i['page'], i['width'], i['height']) for i in out['images']], [(1, 300, 200)])

    def test_cut_out_portrait_keeps_transparency(self):
        r = render(PAGE + f'<img src="data:image/png;base64,{picture(color=(10, 20, 30, 90), mode="RGBA")}">')
        self.assertEqual(self.job(base64.b64decode(r['pdfBase64']))['images'][0]['format'], 'png')

    def test_office_media_and_duplicates(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, 'w') as z:
            z.writestr('word/media/image1.png', base64.b64decode(picture()))
            z.writestr('word/media/image2.png', base64.b64decode(picture()))
            z.writestr('word/document.xml', '<x/>')
        self.assertEqual(len(self.job(buf.getvalue())['images']), 1)

    def test_other_files_are_refused(self):
        self.assertIn('error', self.job(b'hello'))


class Sheets(unittest.TestCase):
    SPEC = {'kind': 'xlsx', 'title': 'Смета', 'accent': '0F766E', 'sheets': [{
        'name': 'Смета',
        'columns': [{'header': 'Работа'}, {'header': 'Кол-во', 'format': 'integer'}, {'header': 'Цена', 'format': 'money', 'currency': '₽'},
                    {'header': 'Сумма', 'format': 'money', 'currency': '₽', 'highlight': 'bars'}, {'header': 'Срок', 'format': 'date'},
                    {'header': 'Статус', 'options': ['Готово', 'В работе']}],
        'rows': [['Покраска', 10, 500, {'f': '=B2*C2', 'v': 5000}, '2026-12-25', 'Готово'],
                 [{'url': 'https://ropewalk.ai', 'text': 'Плитка'}, 4, 2500, {'f': '=B3*C3', 'v': 10000}, None, '=не формула']],
        'totals': ['Итого', None, None, {'f': '=SUM(D2:D3)', 'v': 15000}, None, None],
        'charts': [{'type': 'column', 'categories': 0, 'series': [3]}, {'type': 'doughnut', 'categories': 0, 'series': [3]}],
    }]}

    def test_formulas_values_links_charts(self):
        import openpyxl
        data = base64.b64decode(run(self.SPEC)['xlsxBase64'])
        ws = openpyxl.load_workbook(io.BytesIO(data))['Смета']
        self.assertEqual((ws['D2'].value, ws['D4'].value), ('=B2*C2', '=SUM(D2:D3)'))
        self.assertEqual(ws['A3'].hyperlink.target, 'https://ropewalk.ai')
        self.assertEqual(ws['E2'].value.isoformat()[:10], '2026-12-25')
        self.assertEqual(ws['F3'].data_type, 's')  # text from a user's file never turns into a formula
        self.assertEqual(ws.freeze_panes, 'A2')
        self.assertEqual(openpyxl.load_workbook(io.BytesIO(data), data_only=True)['Смета']['D4'].value, 15000)
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            self.assertEqual(sum(n.startswith('xl/charts/chart') for n in z.namelist()), 2)


if __name__ == '__main__':
    unittest.main()
