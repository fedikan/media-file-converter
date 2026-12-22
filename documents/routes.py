"""POST /render-document, /create-xlsx, /extract-images (Ropewalk agents: Word/PDF/slides/Excel files)."""
import base64
import json
import os
import subprocess
import sys

from flask import Blueprint, jsonify, request

from ssrf_guard import safe_get

bp = Blueprint('documents', __name__)
WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'worker.py')
TIMEOUT_S = 90
MAX_SOURCE_BYTES = 60 * 1024 * 1024


def _run(job):
    try:
        done = subprocess.run([sys.executable, '-I', WORKER], input=json.dumps(job).encode(), capture_output=True, timeout=TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return jsonify({'error': f'the document took over {TIMEOUT_S} s to build: simplify it or use fewer pictures'}), 422
    try:
        result = json.loads(done.stdout)
    except ValueError:
        print(f'[documents] worker exit {done.returncode}: {done.stderr[-500:]!r}')
        return jsonify({'error': 'the document could not be built (out of memory or an unsupported construct)'}), 422
    return jsonify(result), 422 if result.get('error') else 200


@bp.route('/render-document', methods=['POST'])
def render_document():
    """{ html, previewPages? } -> { pdfBase64, pageCount, coverBase64, sheetBase64, problems, imagesFailed }"""
    body = request.get_json(silent=True) or {}
    if not isinstance(body.get('html'), str):
        return jsonify({'error': 'html is required'}), 400
    return _run({'kind': 'render', 'html': body['html'], 'previewPages': body.get('previewPages')})


@bp.route('/create-xlsx', methods=['POST'])
def create_xlsx():
    """Workbook spec (documents/sheets.py) -> { xlsxBase64 }"""
    body = request.get_json(silent=True) or {}
    if not isinstance(body.get('sheets'), list) or not body['sheets']:
        return jsonify({'error': 'sheets is required'}), 400
    return _run({**body, 'kind': 'xlsx'})


@bp.route('/extract-images', methods=['POST'])
def extract_images():
    """{ url } -> { images: [{ page, width, height, format, base64 }], skipped }"""
    url = (request.get_json(silent=True) or {}).get('url')
    if not isinstance(url, str) or not url:
        return jsonify({'error': 'url is required'}), 400
    try:
        data = b''
        with safe_get(url, stream=True, timeout=(8, 30)) as r:
            r.raise_for_status()
            for chunk in r.iter_content(262144):
                data += chunk
                if len(data) > MAX_SOURCE_BYTES:
                    return jsonify({'error': 'the file is over 60 MB'}), 422
    except Exception as e:
        return jsonify({'error': f'could not download the file: {str(e)[:200]}'}), 422
    return _run({'kind': 'extract', 'dataBase64': base64.b64encode(data).decode('ascii')})
