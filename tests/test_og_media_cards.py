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
