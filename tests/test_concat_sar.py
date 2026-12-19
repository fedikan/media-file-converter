"""Clips with different pixel aspect (SAR) join: python -m unittest tests.test_concat_sar (needs ffmpeg).

converter#20: an extended video (SAR 265:261 after an earlier join) and a new
segment (no SAR) failed in /concat with "Input link … do not match … SAR".
Runs the same filters the routes use, with plain ffmpeg (no app imports).
"""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from video_norm import concat_pair_vf, concat_n_vf  # noqa: E402

FFMPEG = shutil.which('ffmpeg')


def _run(args):
    return subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', *args],
                          capture_output=True, text=True, timeout=120)


def _sar(path):
    return subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
                           '-show_entries', 'stream=sample_aspect_ratio', '-of', 'csv=p=0', path],
                          capture_output=True, text=True, timeout=60).stdout.strip()


@unittest.skipUnless(FFMPEG, 'ffmpeg not installed')
class ConcatDifferentSar(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.odd = os.path.join(self.dir, 'odd.mp4')    # SAR 265:261, as in the prod failure
        self.square = os.path.join(self.dir, 'sq.mp4')  # square pixels
        for path, vf in ((self.odd, 'setsar=265/261'), (self.square, 'setsar=1')):
            r = _run(['-f', 'lavfi', '-i', 'testsrc=s=464x848:r=24:d=1', '-vf', vf,
                      '-pix_fmt', 'yuv420p', path])
            self.assertEqual(r.returncode, 0, r.stderr)
        self.assertNotEqual(_sar(self.odd), _sar(self.square))

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def _concat_filter(self, a, b):
        return _run(['-i', a, '-i', b, '-filter_complex', '[0:v][1:v]concat=n=2:v=1:a=0[v]',
                     '-map', '[v]', '-pix_fmt', 'yuv420p', os.path.join(self.dir, 'out.mp4')])

    def _normalize(self, src, vf, name):
        out = os.path.join(self.dir, name)
        r = _run(['-i', src, '-vf', vf, '-r', '24', '-pix_fmt', 'yuv420p', out])
        self.assertEqual(r.returncode, 0, r.stderr)
        return out

    def test_old_size_only_normalize_still_fails(self):
        # What /concat did before (`-s WxH`): SAR survives, concat refuses.
        outs = []
        for i, src in enumerate((self.odd, self.square)):
            out = os.path.join(self.dir, f'old{i}.mp4')
            self.assertEqual(_run(['-i', src, '-s', '464x848', '-pix_fmt', 'yuv420p', out]).returncode, 0)
            outs.append(out)
        r = self._concat_filter(*outs)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn('do not match', r.stderr)

    def test_pair_filter_joins(self):
        a = self._normalize(self.odd, concat_pair_vf(464, 848), 'a.mp4')
        b = self._normalize(self.square, concat_pair_vf(464, 848), 'b.mp4')
        self.assertEqual(_sar(a), '1:1')
        self.assertEqual(_sar(b), '1:1')
        r = self._concat_filter(a, b)
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_concat_n_filter_gives_square_pixels(self):
        a = self._normalize(self.odd, concat_n_vf(464, 848, 24.0), 'na.mp4')
        b = self._normalize(self.square, concat_n_vf(464, 848, 24.0), 'nb.mp4')
        self.assertEqual(_sar(a), '1:1')
        self.assertEqual(_sar(b), '1:1')
        lst = os.path.join(self.dir, 'list.txt')
        with open(lst, 'w') as f:
            f.write(f"file '{a}'\nfile '{b}'\n")
        out = os.path.join(self.dir, 'joined.mp4')
        r = _run(['-f', 'concat', '-safe', '0', '-i', lst, '-c', 'copy', out])
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(_sar(out), '1:1')


if __name__ == '__main__':
    unittest.main()
