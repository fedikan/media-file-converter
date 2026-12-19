"""OG 'media' and 'invite' templates: every result type renders a 1200x630
card offline (no network: the fetchers are stubbed), and the frame grabber
never hands ffmpeg a playlist."""
import io
import os
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PIL import Image  # noqa: E402

from og import media_cards  # noqa: E402
from og.compose import compose_card  # noqa: E402


def size_of(b):
    img = Image.open(io.BytesIO(b))
    return img.size, img.format


class MediaCardsTest(unittest.TestCase):
    def setUp(self):
        self.square = Image.new("RGB", (800, 800), (200, 40, 40))
        self.tall = Image.new("RGB", (480, 864), (40, 200, 40))

    def render(self, template, data):
        return size_of(compose_card({"template": template, "data": data}))

    def test_every_kind_renders_1200x630(self):
        with mock.patch.object(media_cards, "_fetch_image", return_value=self.square):
            for kind in ("image", "video", "3d"):
                self.assertEqual(self.render("media", {"kind": kind, "image_url": "x", "prompt": "p", "duration": 5}), ((1200, 630), "WEBP"))
        for kind, extra in (("audio", {"peaks": [0, 0.2, 0.9, 0.4] * 50, "duration": 164}),
                            ("text", {"excerpt": "a reply " * 80}), ("3d", {})):
            self.assertEqual(self.render("media", {"kind": kind, "prompt": "Привет мир", "locale": "ru", **extra}), ((1200, 630), "WEBP"))

    def test_video_without_poster_uses_a_frame(self):
        with mock.patch.object(media_cards, "_fetch_image", return_value=None), \
             mock.patch.object(media_cards, "_video_frame", return_value=self.tall) as frame:
            self.assertEqual(self.render("media", {"kind": "video", "video_url": "v.mp4"}), ((1200, 630), "WEBP"))
            frame.assert_called_once_with("v.mp4")

    def test_audio_without_peaks_and_bad_peaks(self):
        for peaks in (None, [], ["x", float("nan"), None]):
            self.assertEqual(self.render("media", {"kind": "audio", "peaks": peaks}), ((1200, 630), "WEBP"))

    def test_invite_with_and_without_avatars(self):
        with mock.patch.object(media_cards, "_fetch_image", return_value=self.square):
            self.assertEqual(self.render("invite", {"chat_name": "Game Archaeologist", "chat_avatar_url": "a", "inviter_name": "@alice", "inviter_avatar_url": "b"}), ((1200, 630), "WEBP"))
        self.assertEqual(self.render("invite", {"chat_name": "Игровой археолог", "inviter_name": "", "locale": "ru"}), ((1200, 630), "WEBP"))

    def test_duration_format(self):
        self.assertEqual(media_cards.fmt_duration(4.04), "0:04")
        self.assertEqual(media_cards.fmt_duration(164.4), "2:44")
        self.assertEqual(media_cards.fmt_duration(3725), "1:02:05")
        self.assertEqual(media_cards.fmt_duration(None), "")

    def test_frame_grabber_refuses_playlists(self):
        playlist = b"#EXTM3U\n#EXT-X-VERSION:3\nhttp://169.254.169.254/x.ts\n"
        resp = mock.Mock(iter_content=lambda n: [playlist], raise_for_status=lambda: None)
        with mock.patch.object(media_cards, "safe_get", return_value=resp), \
             mock.patch.object(media_cards.subprocess, "run") as run, \
             mock.patch.object(media_cards.shutil, "which", return_value="/usr/bin/ffmpeg"):
            self.assertIsNone(media_cards._video_frame("https://cdn.example/x.mp4"))
            run.assert_not_called()


if __name__ == "__main__":
    unittest.main()


class PageCardsAndModelRenderTest(unittest.TestCase):
    def render(self, data):
        return size_of(compose_card({"template": "marketing", "data": data}))

    def test_every_variant_renders_1200x630(self):
        from og import page_cards
        tile = Image.new("RGB", (512, 512), (40, 90, 200))
        with mock.patch.object(page_cards, "_tile_source", return_value=tile):
            self.assertEqual(self.render({"variant": "montage", "title": "Create anything with AI", "subtitle": "301 models", "images": ["a", "b"]}), ((1200, 630), "WEBP"))
        self.assertEqual(self.render({"variant": "montage", "title": "Нет картинок", "images": []}), ((1200, 630), "WEBP"))
        self.assertEqual(self.render({"variant": "about", "title": "One studio for every AI model"}), ((1200, 630), "WEBP"))
        self.assertEqual(self.render({"variant": "pricing", "title": "Тарифы", "plans": [{"name": "Junior", "price": "380 ₽", "per": "в месяц"}] * 5}), ((1200, 630), "WEBP"))
        self.assertEqual(self.render({"variant": "calm", "title": "Terms of Service"}), ((1200, 630), "WEBP"))

    def test_unknown_variant_keeps_the_classic_card(self):
        from og import page_cards
        self.assertIsNone(page_cards.render_page_card({"variant": "nope"}))
        self.assertEqual(self.render({"variant": "nope", "title": "Classic"}), ((1200, 630), "WEBP"))

    def test_model_still_from_a_mesh(self):
        try:
            import trimesh
        except ImportError:
            self.skipTest("trimesh not installed")
        from og.model_render import render_model
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "box.glb")
            trimesh.creation.box(extents=(1, 0.5, 2)).export(path)
            img = render_model(path, size=300)
            self.assertEqual(img.size, (300, 300))
            self.assertIsNotNone(img.getchannel("A").getbbox())  # something was drawn

    def test_3d_without_model_is_the_cube_card(self):
        self.assertEqual(size_of(compose_card({"template": "media", "data": {"kind": "3d", "prompt": "3D logo"}})), ((1200, 630), "WEBP"))

    def test_model_download_refuses_unknown_formats(self):
        from og.model_render import download_model
        with self.assertRaises(ValueError):
            download_model("https://cdn.example/x.exe")


class LucideIconsTest(unittest.TestCase):
    def test_every_vendored_icon_renders(self):
        from og import lucide
        names = [f[:-4] for f in os.listdir(lucide.ICON_DIR) if f.endswith(".svg")]
        self.assertGreaterEqual(len(names), 13)
        for name in names:
            img = lucide.icon(name, 96, (76, 221, 206))
            self.assertEqual(img.size, (96, 96))
            self.assertIsNotNone(img.getchannel("A").getbbox(), name)

    def test_arc_flags_without_separators_and_dots(self):
        from og.lucide import path_polylines, _arc_numbers
        self.assertEqual(_arc_numbers("2 2 0 011 2"), [2, 2, 0, 0, 1, 1, 2])
        polys = path_polylines("M6 22a2 2 0 0 1-2-2V4z")
        self.assertTrue(polys[0][1])                       # closed by z
        end = polys[0][0][-1]
        self.assertAlmostEqual(end[0], 6)
        dot = path_polylines("M12 12v.01")[0][0]
        self.assertEqual(len(dot), 2)

    def test_license_is_vendored(self):
        from og import lucide
        with open(os.path.join(lucide.ICON_DIR, "LICENSE"), encoding="utf-8") as f:
            self.assertIn("ISC License", f.read())
