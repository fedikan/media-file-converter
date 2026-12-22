"""Child process of the document routes: one JSON job on stdin, one JSON answer on stdout."""
import base64
import json
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    try:
        import resource
        limit = int(os.environ.get('DOCUMENT_MEMORY_MB', '1400')) * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    except (ImportError, ValueError, OSError):
        pass  # macOS refuses RLIMIT_AS; the container is Linux
    logging.getLogger('weasyprint').setLevel(logging.CRITICAL)
    logging.getLogger('fontTools').setLevel(logging.CRITICAL)
    answer, sys.stdout = sys.stdout, sys.stderr  # a chatty library must not break the JSON
    job = json.load(sys.stdin)
    try:
        if job['kind'] == 'render':
            from documents.render import render
            result = render(job)
        elif job['kind'] == 'extract':
            from documents.extract import extract
            result = extract(base64.b64decode(job['dataBase64']))
        elif job['kind'] == 'xlsx':
            from documents.sheets import build
            result = {'xlsxBase64': base64.b64encode(build(job)).decode('ascii')}
        else:
            result = {'error': 'unknown job'}
    except MemoryError:
        result = {'error': 'the document needs too much memory: use fewer or smaller pictures'}
    except Exception as e:
        result = {'error': f'{type(e).__name__}: {e}'[:400]}
    json.dump(result, answer)


if __name__ == '__main__':
    main()
