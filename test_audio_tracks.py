from __future__ import annotations

import math
import unittest

from engines.audio_tracks import parse_audio_layer_caption


class AudioLayerCaptionTests(unittest.TestCase):
    def test_parses_music_voice_and_sfx_timing_and_mix_options(self):
        music = parse_audio_layer_caption(
            "music start=1.25 source=0.5 duration=20 gain=-6 "
            "fadein=0.4 fadeout=0.8 normalize=true duck=true"
        )
        self.assertEqual(music["role"], "music")
        self.assertEqual(music["start_seconds"], 1.25)
        self.assertEqual(music["source_start_seconds"], 0.5)
        self.assertEqual(music["duration_seconds"], 20.0)
        self.assertEqual(music["gain_db"], -6.0)
        self.assertTrue(music["ducking"])
        self.assertFalse(music["loop"])

        looping_music = parse_audio_layer_caption("music loop=true duration=30")
        self.assertTrue(looping_music["loop"])
        self.assertEqual(looping_music["duration_seconds"], 30.0)

        voice = parse_audio_layer_caption("voice start=2.5 gain=-2 normalize=false")
        self.assertEqual(voice["role"], "voice")
        self.assertFalse(voice["ducking"])
        self.assertFalse(voice["normalize"])

        sfx = parse_audio_layer_caption("sfx start=4.2 gain=-8 fadein=0.1")
        self.assertEqual(sfx["role"], "sfx")
        self.assertEqual(sfx["start_seconds"], 4.2)

    def test_empty_caption_defaults_to_duckable_music(self):
        result = parse_audio_layer_caption(None)
        self.assertEqual(result["role"], "music")
        self.assertTrue(result["normalize"])
        self.assertTrue(result["ducking"])

    def test_rejects_unknown_duplicate_non_finite_and_unsafe_values(self):
        invalid = (
            "ambient start=0",
            "music start=nan",
            "music gain=inf",
            "music start=1 start=2",
            "music start=-1",
            "music gain=13",
            "voice duck=true",
            "voice loop=true",
            "music normalize=yes",
            "music start=0 shell=touch",
            "music duration=1 fadein=0.8 fadeout=0.8",
        )
        for caption in invalid:
            with self.subTest(caption=caption):
                with self.assertRaises(ValueError):
                    parse_audio_layer_caption(caption)


if __name__ == "__main__":
    unittest.main()
