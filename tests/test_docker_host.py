"""Callers reach the converter by its Docker container name, which has
underscores (not valid hostname characters). Werkzeug 3.1.0-3.1.7 answered
such requests with 400 "Host is not trusted"; >=3.1.8 treats the host as
empty and serves the request. Keep that working (requirements pin >=3.1.8)."""
import io
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import app as converter  # noqa: E402
from PIL import Image  # noqa: E402

DOCKER_HOSTS = ['aiphoria_audio_converter:5000', 'aiphoria_audio_converter']


class DockerHostname(unittest.TestCase):
    def setUp(self):
        self.client = converter.app.test_client()

    def test_health_via_container_name(self):
        for host in DOCKER_HOSTS:
            r = self.client.get('/health', headers={'Host': host})
            self.assertEqual(r.status_code, 200, host)

    def test_post_via_container_name(self):
        buf = io.BytesIO()
        Image.new('RGB', (16, 16), (10, 20, 30)).save(buf, format='PNG')
        r = self.client.post(
            '/convert-image',
            headers={'Host': DOCKER_HOSTS[0]},
            data={'file': (io.BytesIO(buf.getvalue()), 'a.png'), 'outputFormat': 'webp'},
            content_type='multipart/form-data',
        )
        self.assertEqual(r.status_code, 200, r.data[:200])


if __name__ == '__main__':
    unittest.main()
