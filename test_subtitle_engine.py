import tempfile
import unittest
from pathlib import Path

from engines.subtitle_engine import (
    build_ass, build_karaoke_ass, build_subtitle_preview_text, edit_subtitle_cue,
    parse_srt, parse_vtt, remap_srt_to_timeline, write_ass,
)


SRT = """1
00:00:00,250 --> 00:00:01,800
Hello {\\an8} world

2
00:00:01,900 --> 00:00:02,800
Second line
"""


class SRTParserTests(unittest.TestCase):
    def test_parses_utf8_and_normalizes_milliseconds(self):
        cues = parse_srt(SRT.encode("utf-8"))
        self.assertEqual(len(cues), 2)
        self.assertEqual(cues[0].start_ms, 250)
        self.assertEqual(cues[0].end_ms, 1800)
        self.assertIn("｛", cues[0].text)

    def test_accepts_utf16_bom(self):
        self.assertEqual(len(parse_srt(SRT.encode("utf-16"))), 2)

    def test_rejects_overlapping_or_reversed_cues(self):
        with self.assertRaisesRegex(ValueError, "überlappen"):
            parse_srt("1\n00:00:00,000 --> 00:00:02,000\nA\n\n2\n00:00:01,000 --> 00:00:03,000\nB")
        with self.assertRaises(ValueError):
            parse_srt("1\n00:00:02,000 --> 00:00:01,000\nA")

    def test_rejects_oversized_and_too_many_cues(self):
        with self.assertRaisesRegex(ValueError, "1 MiB"):
            parse_srt("x" * (1024 * 1024 + 1))
        many = "\n\n".join(
            f"{i}\n00:00:{i // 60:02d},{(i % 60) * 10:03d} --> 00:00:{i // 60:02d},{(i % 60) * 10 + 5:03d}\nX"
            for i in range(501)
        )
        with self.assertRaisesRegex(ValueError, "500"):
            parse_srt(many)

    def test_rejects_invalid_timestamp_and_empty_cue(self):
        with self.assertRaises(ValueError):
            parse_srt("1\n00:99:00,000 --> 00:99:01,000\nX")
        with self.assertRaises(ValueError):
            parse_srt("1\n00:00:00,000 --> 00:00:01,000\n")


class WebVTTAndKaraokeTests(unittest.TestCase):
    VTT = """WEBVTT

00:00:00.250 --> 00:00:02.800
Welcome to karaoke captions

00:00:03.000 --> 00:00:04.500
Second language track
"""

    def test_parses_webvtt_and_generates_word_highlight_tags(self):
        cues = parse_vtt(self.VTT.encode("utf-8"))
        self.assertEqual(len(cues), 2)
        self.assertEqual((cues[0].start_ms, cues[0].end_ms), (250, 2800))
        ass = build_karaoke_ass(
            self.VTT, format="vtt", style="bold", animation="word-pop", language="en"
        )
        self.assertIn(r"{\kf", ass)
        self.assertIn(r"\t(0,120,\fscx100\fscy100)", ass)
        self.assertIn(",en,0,0,0,,", ass)

    def test_karaoke_word_durations_never_extend_past_short_cue(self):
        ass = build_karaoke_ass(
            """1
00:00:00,000 --> 00:00:00,050
One two three
""",
            animation="none",
        )
        durations = [int(value) for value in __import__("re").findall(r"\\kf(\d+)", ass)]
        self.assertEqual(sum(durations), 5)

    def test_empty_webvtt_end_timestamp_raises_value_error_not_index_error(self):
        with self.assertRaisesRegex(ValueError, "Endzeit"):
            parse_vtt("WEBVTT\n\n00:00.000 -->   \nCaption\n")

    def test_accepts_webvtt_minute_timestamp_and_skips_notes(self):
        source = "WEBVTT\n\nNOTE metadata ignored\nnot a cue\n\n00:01.200 --> 00:02.500\nWord timing\n"
        cues = parse_vtt(source)
        self.assertEqual(len(cues), 1)
        self.assertEqual(cues[0].start_ms, 1200)

    def test_cue_identifier_starting_with_note_is_not_metadata(self):
        source = "WEBVTT\n\nNOTES-1\n00:00:00.000 --> 00:00:01.000\nCaption stays\n"
        cues = parse_vtt(source)
        self.assertEqual(len(cues), 1)
        self.assertEqual(cues[0].text, "Caption stays")

    def test_rejects_webvtt_header_prefix_without_delimiter(self):
        for header in ("WEBVTTmalformed", "WEBVTTX", " WEBVTTjunk "): 
            with self.subTest(header=header), self.assertRaisesRegex(ValueError, "WEBVTT"):
                parse_vtt(header + "\n\n00:00:00.000 --> 00:00:01.000\nCaption")

    def test_rejects_bad_webvtt_header_overlap_and_size(self):
        with self.assertRaisesRegex(ValueError, "WEBVTT"):
            parse_vtt("not webvtt")
        with self.assertRaisesRegex(ValueError, "überlappen"):
            parse_vtt("WEBVTT\n\n00:00:00.000 --> 00:00:02.000\nA\n\n00:00:01.000 --> 00:00:03.000\nB")
        with self.assertRaisesRegex(ValueError, "1 MiB"):
            parse_vtt(b"WEBVTT\n" + b"x" * (1024 * 1024))

    def test_provides_compact_subtitle_preview(self):
        preview = build_subtitle_preview_text(self.VTT, format="vtt")
        self.assertIn("00.25s", preview)
        self.assertIn("Welcome to karaoke captions", preview)


class ASSTests(unittest.TestCase):
    def test_generates_allowlisted_tiktok_style_with_animation_and_position(self):
        ass = build_ass(SRT, style="bold", position="top", animation="pop", language="de")
        self.assertIn("Style: Default,DejaVu Sans,72", ass)
        self.assertIn(r"{\fscx85\fscy85\t(0,120,\fscx100\fscy100)}", ass)
        self.assertIn(",8,60,60,190,1", ass)
        self.assertIn(",de,0,0,0,,", ass)
        self.assertNotIn(r"{\an8}", ass)
        for animation, tag in (
            ("word-fade", r"\fad(80,0)"),
            ("word-bounce", r"\fscx75\fscy75"),
        ):
            with self.subTest(animation=animation):
                animated = build_ass(SRT, animation=animation)
                self.assertIn(tag, animated)

    def test_rejects_unknown_style_position_animation_and_language(self):
        for options in (
            {"style": "custom"},
            {"position": "outside"},
            {"animation": "execute"},
            {"language": "de;malicious"},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                build_ass(SRT, **options)

    def test_remaps_source_timestamps_through_selected_clips_and_crossfades(self):
        source_srt = (
            "1\n00:00:00,500 --> 00:00:01,500\nFirst clip\n\n"
            "2\n00:00:02,200 --> 00:00:03,000\nDropped section\n\n"
            "3\n00:00:04,200 --> 00:00:05,000\nSecond clip\n"
        )
        selections = [
            {"source_start_seconds": 0.0, "source_end_seconds": 2.0},
            {"source_start_seconds": 4.0, "source_end_seconds": 6.0},
        ]
        remapped = remap_srt_to_timeline(source_srt, selections, 0.18)
        cues = parse_srt(remapped)
        self.assertEqual(len(cues), 2)
        self.assertEqual((cues[0].start_ms, cues[0].end_ms), (500, 1500))
        self.assertEqual((cues[1].start_ms, cues[1].end_ms), (2020, 2820))
        self.assertNotIn("Dropped section", remapped)

    def test_remaps_short_later_clip_caption_instead_of_dropping_it_at_crossfade(self):
        source_srt = (
            "1\n00:00:03,500 --> 00:00:04,000\nPrevious word\n\n"
            "2\n00:00:10,000 --> 00:00:10,100\nNew word\n"
        )
        selections = [
            {"source_start_seconds": 0.0, "source_end_seconds": 4.0},
            {"source_start_seconds": 10.0, "source_end_seconds": 12.0},
        ]

        remapped = remap_srt_to_timeline(source_srt, selections, 0.18)
        cues = parse_srt(remapped)

        self.assertEqual([cue.text for cue in cues], ["Previous word", "New word"])
        self.assertEqual(
            [(cue.start_ms, cue.end_ms) for cue in cues],
            [(3500, 3820), (3820, 3920)],
        )

    def test_rejects_srt_without_cues_in_selected_source_ranges(self):
        with self.assertRaisesRegex(ValueError, "Keine SRT-Untertitel"):
            remap_srt_to_timeline(
                "1\n00:00:08,000 --> 00:00:09,000\nOutside\n",
                [{"source_start_seconds": 0.0, "source_end_seconds": 2.0}],
                0.18,
            )

    def test_writes_srt_to_ass_and_rejects_symlink_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, target = root / "captions.srt", root / "captions.ass"
            source.write_text(SRT, encoding="utf-8")
            self.assertEqual(write_ass(source, target), target)
            self.assertIn("[Events]", target.read_text(encoding="utf-8"))
            link = root / "link.srt"
            try:
                link.symlink_to(source)
            except OSError:
                self.skipTest("Symlinks are not supported")
            with self.assertRaisesRegex(ValueError, "reguläre"):
                write_ass(link, root / "link.ass")


    def test_manually_edits_vtt_word_and_atomically_normalizes_to_srt(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "words.vtt"
            source.write_text(
                "WEBVTT\n\n00:00:00.100 --> 00:00:00.400\nHello\n\n"
                "00:00:00.500 --> 00:00:00.900\nworld\n",
                encoding="utf-8",
            )
            edited = edit_subtitle_cue(
                source, 1, "00:00:00.120", "00:00:00.450", "Hallo"
            )
            self.assertEqual(edited.suffix, ".srt")
            self.assertFalse(source.exists())
            cues = parse_srt(edited.read_text(encoding="utf-8"))
            self.assertEqual(cues[0].text, "Hallo")
            self.assertEqual((cues[0].start_ms, cues[0].end_ms), (120, 450))

    def test_manual_vtt_edit_preserves_source_when_srt_directory_fsync_is_unconfirmed(self):
        from unittest.mock import patch
        import engines.subtitle_engine as subtitle_engine

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "words.vtt"
            source.write_text(
                "WEBVTT\n\n00:00:00.100 --> 00:00:00.400\nHello\n",
                encoding="utf-8",
            )
            real_replace = subtitle_engine.durable_replace
            calls = {"count": 0}

            def publish_but_report_unconfirmed(*args, **kwargs):
                calls["count"] += 1
                real_replace(*args, **kwargs)
                return False

            with patch(
                "engines.subtitle_engine.durable_replace",
                side_effect=publish_but_report_unconfirmed,
            ):
                edited = edit_subtitle_cue(
                    source, 1, "00:00:00.120", "00:00:00.450", "Hallo"
                )

            self.assertEqual(calls["count"], 1)
            self.assertTrue(source.exists(), "original VTT must remain as recovery copy")
            self.assertTrue(edited.exists(), "published SRT remains available")
            self.assertIn("Hallo", edited.read_text(encoding="utf-8"))

    def test_manual_edit_parent_swap_aborts_before_publishing_into_replacement(self):
        import os
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            parent = root / "subtitles"
            displaced = root / "displaced"
            parent.mkdir()
            source = parent / "words.vtt"
            source.write_text(
                "WEBVTT\n\n00:00:00.100 --> 00:00:00.400\nHello\n",
                encoding="utf-8",
            )
            original_parse_srt = __import__(
                "engines.subtitle_engine", fromlist=["parse_srt"]
            ).parse_srt

            def swap_parent_after_validation(value):
                os.replace(parent, displaced)
                parent.mkdir()
                return original_parse_srt(value)

            with patch(
                "engines.subtitle_engine.parse_srt",
                side_effect=swap_parent_after_validation,
            ):
                with self.assertRaises(OSError):
                    edit_subtitle_cue(
                        source, 1, "00:00:00.120", "00:00:00.450", "Hallo"
                    )

            self.assertTrue((displaced / "words.vtt").exists())
            self.assertFalse((displaced / "words.srt").exists())
            self.assertEqual(list(parent.iterdir()), [])
            self.assertFalse(any(item.name.endswith(".tmp") for item in displaced.iterdir()))

    def test_manual_edit_parent_swap_after_publish_preserves_vtt_and_reports_detached_path(self):
        import os
        from unittest.mock import patch
        import engines.subtitle_engine as subtitle_engine

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            parent = root / "subtitles"
            displaced = root / "displaced"
            parent.mkdir()
            source = parent / "words.vtt"
            source.write_text(
                "WEBVTT\n\n00:00:00.100 --> 00:00:00.400\nHello\n",
                encoding="utf-8",
            )
            real_replace = subtitle_engine.durable_replace

            def publish_then_swap(*args, **kwargs):
                result = real_replace(*args, **kwargs)
                os.replace(parent, displaced)
                parent.mkdir()
                return result

            with patch(
                "engines.subtitle_engine.durable_replace",
                side_effect=publish_then_swap,
            ):
                with self.assertRaises(subtitle_engine.SubtitlePathDetachedError):
                    edit_subtitle_cue(
                        source, 1, "00:00:00.120", "00:00:00.450", "Hallo"
                    )

            self.assertTrue((displaced / "words.srt").exists())
            self.assertTrue((displaced / "words.vtt").exists())
            self.assertIn("Hallo", (displaced / "words.srt").read_text(encoding="utf-8"))
            self.assertEqual(list(parent.iterdir()), [])
            self.assertFalse(
                any(item.name.endswith(".tmp") for item in displaced.iterdir())
            )

    def test_manual_edit_rejects_overlap_without_changing_original(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "words.srt"
            source.write_text(
                "1\n00:00:00,000 --> 00:00:01,000\nOne\n\n"
                "2\n00:00:01,100 --> 00:00:02,000\nTwo\n",
                encoding="utf-8",
            )
            original = source.read_bytes()
            with self.assertRaisesRegex(ValueError, "überlappen"):
                edit_subtitle_cue(
                    source, 2, "00:00:00.500", "00:00:01.500", "Two"
                )
            self.assertEqual(source.read_bytes(), original)


    def test_remaps_three_successive_crossfade_overlaps_without_losing_cues(self):
        source_srt = (
            "1\n00:00:03,500 --> 00:00:04,000\nClip one\n\n"
            "2\n00:00:10,000 --> 00:00:10,500\nClip two start\n\n"
            "3\n00:00:13,900 --> 00:00:14,000\nClip two end\n\n"
            "4\n00:00:20,000 --> 00:00:20,100\nClip three\n"
        )
        selections = [
            {"source_start_seconds": 0.0, "source_end_seconds": 4.0},
            {"source_start_seconds": 10.0, "source_end_seconds": 14.0},
            {"source_start_seconds": 20.0, "source_end_seconds": 22.0},
        ]
        cues = parse_srt(remap_srt_to_timeline(source_srt, selections, 0.18))
        self.assertEqual(
            [cue.text for cue in cues],
            ["Clip one", "Clip two start", "Clip three", "Clip two end"],
        )
        self.assertTrue(all(left.end_ms <= right.start_ms for left, right in zip(cues, cues[1:])))


    def test_vtt_source_removal_directory_fsync_failure_is_logged_after_durable_srt_publish(self):
        from unittest.mock import patch
        import engines.subtitle_engine as subtitle_engine

        for failure in (False, OSError("VTT removal directory fsync failed")):
            with self.subTest(failure=repr(failure)), tempfile.TemporaryDirectory() as directory:
                source = Path(directory) / "words.vtt"
                source.write_text(
                    "WEBVTT\n\n00:00:00.100 --> 00:00:00.400\nHello\n",
                    encoding="utf-8",
                )
                # Two writer-lease directory syncs, one SRT publication sync,
                # then the VTT-removal sync which this test intentionally fails.
                with patch(
                    "engines.subtitle_engine._fsync_directory_fd",
                    side_effect=[True, True, True, failure],
                ) as directory_sync, self.assertLogs(
                    "engines.subtitle_engine", level="WARNING"
                ) as captured:
                    edited = edit_subtitle_cue(
                        source, 1, "00:00:00.120", "00:00:00.450", "Hallo"
                    )

                self.assertEqual(directory_sync.call_count, 4)
                self.assertFalse(source.exists(), "VTT removal was committed before its directory fsync")
                self.assertTrue(edited.is_file(), "the previously synced SRT publication must remain")
                self.assertIn("Hallo", edited.read_text(encoding="utf-8"))
                expected_warning = (
                    "did not confirm crash durability"
                    if failure is False else "directory fsync failed"
                )
                self.assertTrue(
                    any("VTT removed" in line and expected_warning in line
                        for line in captured.output),
                    captured.output,
                )


if __name__ == "__main__":
    unittest.main()
