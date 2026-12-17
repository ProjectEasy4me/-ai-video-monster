import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from engines.speech_alignment import (
    RecognizedWord,
    align_transcript_words,
    transcribe_local_words,
    write_word_vtt,
    _validate_local_model_directory,
)


class WordAlignmentTests(unittest.TestCase):
    def test_matches_recognized_word_timestamps_in_order(self):
        spoken = [
            RecognizedWord(" Hello", 0.1, 0.4, 0.98),
            RecognizedWord(" world!", 0.5, 0.9, 0.95),
            RecognizedWord(" goodbye", 1.0, 1.4, 0.9),
        ]
        aligned = align_transcript_words("Hello, world!", spoken)
        self.assertEqual([word.start_seconds for word in aligned], [0.1, 0.5])

    def test_fuzzy_match_is_bounded_and_unmatched_words_are_not_fabricated(self):
        spoken = [
            RecognizedWord("colour", 0.1, 0.4),
            RecognizedWord("music", 0.5, 0.8),
        ]
        aligned = align_transcript_words("color missing music", spoken, minimum_similarity=0.7)
        self.assertEqual([word.text for word in aligned], ["color", "music"])
        self.assertEqual(
            align_transcript_words("color", spoken, minimum_similarity=1.0), ()
        )

    def test_rejects_malformed_recognizer_records_with_controlled_errors(self):
        for spoken in (
            [None],
            [object()],
            [RecognizedWord("", 0.1, 0.2)],
            [RecognizedWord("bad", True, 0.2)],
            [RecognizedWord("bad", 0.1, float("nan"))],
            [RecognizedWord("bad", 0.2, 0.1)],
            [RecognizedWord("later", 1.0, 1.2), RecognizedWord("earlier", 0.5, 0.8)],
            [RecognizedWord("bad", 0.1, 0.2, float("inf"))],
            [RecognizedWord("bad", 0.1, 0.2, 1.1)],
            [RecognizedWord("huge-start", 10 ** 1000, 10 ** 1000 + 1)],
            [RecognizedWord("huge-end", 0.1, 10 ** 1000)],
            [RecognizedWord("huge-probability", 0.1, 0.2, 10 ** 1000)],
        ):
            with self.subTest(spoken=spoken), self.assertRaises(ValueError):
                align_transcript_words("bad", spoken)

    def test_punctuation_only_tokens_never_receive_spoken_word_timestamps(self):
        spoken = [
            RecognizedWord("hello", 0.1, 0.3, 0.9),
            RecognizedWord("?!", 0.4, 0.5, 0.2),
            RecognizedWord("world", 0.6, 0.9, 0.95),
        ]
        aligned = align_transcript_words("Hello !!! world", spoken)
        self.assertEqual([word.text for word in aligned], ["Hello", "world"])
        self.assertEqual([word.start_seconds for word in aligned], [0.1, 0.6])

    def test_punctuation_only_transcript_does_not_match_any_asr_word(self):
        spoken = [RecognizedWord("?!", 0.1, 0.3)]
        self.assertEqual(align_transcript_words("!!! ...", spoken), ())

    def test_valid_recognizer_probability_and_timing_are_preserved(self):
        spoken = [RecognizedWord("hello", 0.25, 0.5, 0.91)]
        aligned = align_transcript_words("hello", spoken)
        self.assertEqual(aligned, tuple(spoken))

    def test_rejects_invalid_similarity_and_word_overflow(self):
        with self.assertRaises(ValueError):
            align_transcript_words("hello", [], minimum_similarity=2)
        with self.assertRaisesRegex(ValueError, "500"):
            align_transcript_words("x " * 501, [])

    def test_normalizes_small_chunk_overlap_and_rejects_regression(self):
        from engines.speech_alignment import normalize_word_timestamps
        normalized = normalize_word_timestamps([
            RecognizedWord("first", 1.0, 1.5),
            RecognizedWord("second", 1.47, 1.9),
        ], duration_seconds=2.0)
        self.assertEqual(normalized[1].start_seconds, 1.5)
        with self.assertRaisesRegex(ValueError, "monoton"):
            normalize_word_timestamps([
                RecognizedWord("first", 1.0, 1.5),
                RecognizedWord("bad", 1.2, 1.4),
            ])

    def test_normalization_converts_extreme_numeric_inputs_to_value_error(self):
        from engines.speech_alignment import normalize_word_timestamps
        huge = 10 ** 1000
        for kwargs in ({"duration_seconds": huge}, {"max_overlap_seconds": huge}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                normalize_word_timestamps([RecognizedWord("word", 0.1, 0.2)], **kwargs)
        for word in (RecognizedWord("huge-start", huge, huge + 1),
                     RecognizedWord("huge-end", 0.1, huge)):
            with self.subTest(word=word.text), self.assertRaises(ValueError):
                normalize_word_timestamps([word])

    def test_normalization_rejects_extreme_integer_confidence_as_value_error(self):
        from engines.speech_alignment import normalize_word_timestamps
        with self.assertRaisesRegex(ValueError, "Wortwahrscheinlichkeit"):
            normalize_word_timestamps([RecognizedWord("word", 0.1, 0.2, 10 ** 1000)])

    def test_normalization_rejects_non_word_records_with_value_error(self):
        from engines.speech_alignment import normalize_word_timestamps
        for invalid in (None, object(), {"text": "x"}):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "Wortdatensatz"):
                normalize_word_timestamps([invalid])

    def test_normalization_caps_word_count_at_500(self):
        from engines.speech_alignment import normalize_word_timestamps
        words = [RecognizedWord(f"w{i}", i * 0.2, i * 0.2 + 0.1) for i in range(4001)]
        with self.assertRaisesRegex(ValueError, "4.000 Wörter"):
            normalize_word_timestamps(words)

    def test_normalization_caps_raw_count_even_when_overlap_words_are_clipped(self):
        from engines.speech_alignment import normalize_word_timestamps
        words = [RecognizedWord("anchor", 0.0, 1.0)]
        words.extend(RecognizedWord(f"clip{i}", 0.93, 0.94) for i in range(4000))
        with self.assertRaisesRegex(ValueError, "4.000 Wörter"):
            normalize_word_timestamps(words)

    def test_normalization_rejects_time_beyond_ffprobe_duration(self):
        from engines.speech_alignment import normalize_word_timestamps
        with self.assertRaisesRegex(ValueError, "Audiodauer"):
            normalize_word_timestamps(
                [RecognizedWord("late", 1.0, 3.0)], duration_seconds=2.0
            )

    def test_writes_word_level_webvtt(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "aligned.vtt"
            words = [
                RecognizedWord("Hello", 0.1, 0.4),
                RecognizedWord("world", 0.5, 0.9),
            ]
            self.assertEqual(write_word_vtt(words, target), target)
            result = target.read_text(encoding="utf-8")
            self.assertIn("00:00:00.100 --> 00:00:00.400", result)
            self.assertIn("00:00:00.500 --> 00:00:00.900", result)

    def test_vtt_escapes_markup_and_ampersands_in_transcribed_words(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "escaped.vtt"
            write_word_vtt([RecognizedWord("<b>&hello</b>", 0.1, 0.4)], target)
            content = target.read_text(encoding="utf-8")
            self.assertIn("&lt;b&gt;&amp;hello&lt;/b&gt;", content)
            self.assertNotIn("<b>", content)


    def test_rejects_overlapping_or_empty_word_timestamps(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "bad.vtt"
            with self.assertRaisesRegex(ValueError, "überlappen"):
                write_word_vtt(
                    [
                        RecognizedWord("one", 0.0, 0.8),
                        RecognizedWord("two", 0.7, 1.0),
                    ],
                    target,
                )
            self.assertFalse(target.exists())

    def test_vtt_write_is_atomic_and_rejects_invalid_confidence(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "atomic.vtt"
            target.write_text("previous-valid-track", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Wortwahrscheinlichkeit"):
                write_word_vtt(
                    [RecognizedWord("bad", 0.1, 0.2, float("nan"))], target
                )
            self.assertEqual(target.read_text(encoding="utf-8"), "previous-valid-track")
            write_word_vtt(
                [RecognizedWord("hello", 0.1, 0.2, 0.99)], target
            )
            self.assertTrue(target.read_text(encoding="utf-8").startswith("WEBVTT\n"))
            self.assertEqual(list(Path(directory).glob(".atomic.vtt.*.tmp")), [])

    def test_vtt_replace_failure_preserves_previous_file_and_cleans_temp(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "atomic.vtt"
            target.write_text("known-good", encoding="utf-8")
            with patch("engines.speech_alignment.os.replace", side_effect=OSError("disk fault")):
                with self.assertRaisesRegex(OSError, "disk fault"):
                    write_word_vtt([RecognizedWord("hello", 0.1, 0.3)], target)
            self.assertEqual(target.read_text(encoding="utf-8"), "known-good")
            self.assertEqual(list(Path(directory).glob(".atomic.vtt.*.tmp")), [])

    def test_vtt_rejects_non_numeric_and_boolean_timestamps(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "bad.vtt"
            for word in (
                RecognizedWord("bad", "0.1", 0.2),
                RecognizedWord("bad", True, 0.2),
                RecognizedWord("bad", 0.1, float("inf")),
            ):
                with self.subTest(word=word), self.assertRaises(ValueError):
                    write_word_vtt([word], target)
            self.assertFalse(target.exists())

    def test_vtt_extreme_integer_timestamps_and_confidence_fail_as_value_error(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "huge.vtt"
            huge = 10 ** 1000
            for word in (
                RecognizedWord("huge-start", huge, huge + 1),
                RecognizedWord("huge-end", 0.1, huge),
                RecognizedWord("huge-confidence", 0.1, 0.2, huge),
            ):
                with self.subTest(word=word.text), self.assertRaises(ValueError):
                    write_word_vtt([word], target)
            self.assertFalse(target.exists())

    def test_vtt_caps_raw_input_even_when_overlapping_cues_are_clipped(self):
        from engines.speech_alignment import write_word_vtt
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "bounded.vtt"
            words = [RecognizedWord("anchor", 0.0, 1.0)]
            words.extend(RecognizedWord(f"clip{i}", 0.93, 0.94) for i in range(4000))
            with self.assertRaisesRegex(ValueError, "4.000 Wörter"):
                write_word_vtt(words, target)
            self.assertFalse(target.exists())

    def test_vtt_rejects_non_word_record_with_value_error(self):
        from engines.speech_alignment import write_word_vtt
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "bad.vtt"
            for invalid in (None, object(), {"text": "word"}):
                with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "Wortdatensatz"):
                    write_word_vtt([invalid], target)
            self.assertFalse(target.exists())

    def test_rejects_non_vtt_output_and_symlink(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "captions.srt"
            with self.assertRaises(ValueError):
                write_word_vtt([RecognizedWord("x", 0, 0.2)], target)


class LocalModelDirectoryTests(unittest.TestCase):
    def test_rejects_empty_model_directory_and_oversized_footprint(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "model"
            model.mkdir()
            with self.assertRaisesRegex(ValueError, "leer"):
                _validate_local_model_directory(model)
            weights = model / "model.bin"
            weights.write_bytes(b"12345")
            with patch("engines.speech_alignment.MAX_LOCAL_MODEL_BYTES", 4):
                with self.assertRaisesRegex(ValueError, "2 GiB"):
                    _validate_local_model_directory(model)


class LocalBackendGuardTests(unittest.IsolatedAsyncioTestCase):
    async def test_extreme_maximum_duration_is_rejected_before_probe(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.mp4"
            source.write_bytes(b"video")
            with patch("engines.video_engine.probe_video", new=AsyncMock()) as probe:
                with self.assertRaisesRegex(ValueError, "maximale Erkennungsdauer"):
                    await transcribe_local_words(source, directory, max_duration_seconds=10 ** 1000)
                probe.assert_not_awaited()

    async def test_missing_container_duration_uses_exact_video_stream_ticks(self):
        from engines.speech_alignment import AlignmentResult
        metadata = {
            "format": {},
            "streams": [{
                "codec_type": "video", "duration_ts": "1800000",
                "time_base": "1/90000", "disposition": {"attached_pic": 0},
            }],
        }
        result = AlignmentResult((RecognizedWord("hello", 0.1, 0.3),), "en", 0.99)
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.mp4"
            source.write_bytes(b"video")
            with (
                patch("engines.video_engine.probe_video", new=AsyncMock(return_value=metadata)),
                patch("engines.speech_alignment.asyncio.to_thread", new=AsyncMock(return_value=result)) as run,
            ):
                actual = await transcribe_local_words(source, directory, max_duration_seconds=30)
        self.assertEqual(actual, result)
        run.assert_awaited_once()

    async def test_rejects_missing_or_oversized_source_before_model_load(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "empty.mp4"
            source.write_bytes(b"")
            with self.assertRaises(ValueError):
                await transcribe_local_words(source, directory)
            source.write_bytes(b"oversized")
            with patch("engines.speech_alignment.MAX_ALIGNMENT_VIDEO_BYTES", 4):
                with self.assertRaisesRegex(ValueError, "512 MiB"):
                    await transcribe_local_words(source, directory)

    async def test_rejects_invalid_cpu_and_language_before_probe(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.mp4"
            source.write_bytes(b"video")
            with patch("engines.video_engine.probe_video", new=AsyncMock()) as probe:
                with self.assertRaises(ValueError):
                    await transcribe_local_words(source, directory, cpu_threads=8)
                with self.assertRaises(ValueError):
                    await transcribe_local_words(source, directory, language="de;rm")
                probe.assert_not_awaited()


class TranscriptInputBoundTests(unittest.TestCase):
    def test_alignment_rejects_oversized_transcript_before_consuming_asr_iterable(self):
        consumed = []
        def source():
            consumed.append(True)
            yield RecognizedWord("hello", 0.0, 0.2)
        with self.assertRaisesRegex(ValueError, "20.000"):
            align_transcript_words("x" * 20_001, source())
        self.assertEqual(consumed, [])

    def test_alignment_bounds_generator_consumption_at_501st_word(self):
        def endless():
            for index in range(10_000):
                yield RecognizedWord(f"w{index}", index * 0.2, index * 0.2 + 0.1)
        with self.assertRaisesRegex(ValueError, "500 Wörter"):
            align_transcript_words("caption", endless())

    def test_alignment_rejects_extreme_asr_token_length(self):
        with self.assertRaisesRegex(ValueError, "120 Zeichen"):
            align_transcript_words("x", [RecognizedWord("x" * 121, 0.0, 0.2)])

    def test_alignment_keeps_short_words_and_leaves_skipped_caption_words_unaligned(self):
        spoken = [
            RecognizedWord("I", 0.1, 0.2, 0.99),
            RecognizedWord("go", 0.3, 0.5, 0.95),
            RecognizedWord("home", 0.7, 1.0, 0.96),
        ]
        aligned = align_transcript_words("I go missing home", spoken)
        self.assertEqual([word.text for word in aligned], ["I", "go", "home"])
        self.assertEqual(
            [word.start_seconds for word in aligned], [0.1, 0.3, 0.7]
        )




class AmbiguousRepeatedWordAlignmentTests(unittest.TestCase):
    def test_repeated_caption_word_with_missing_asr_occurrence_is_left_unaligned(self):
        spoken = [
            RecognizedWord("go", 0.1, 0.25, 0.9),
            RecognizedWord("home", 0.5, 0.8, 0.95),
        ]
        aligned = align_transcript_words("go go home", spoken)
        self.assertEqual(
            [word.text for word in aligned],
            ["home"],
            "the lone ASR 'go' cannot safely identify which repeated caption occurrence was spoken",
        )

    def test_equal_repeated_words_are_not_guessed_when_surrounding_words_were_skipped_or_reordered(self):
        spoken = [
            RecognizedWord("I", 0.1, 0.2),
            RecognizedWord("go", 0.3, 0.4),
            RecognizedWord("now", 0.5, 0.6),
            RecognizedWord("go", 0.7, 0.8),
            RecognizedWord("home", 0.9, 1.1),
        ]
        aligned = align_transcript_words("I go home go now", spoken)
        self.assertNotIn(
            "go", [word.text.casefold() for word in aligned],
            "equal repeat counts do not prove which occurrence matches after omissions",
        )

    def test_repeated_asr_word_with_single_caption_occurrence_is_left_unaligned(self):
        spoken = [
            RecognizedWord("wait", 0.1, 0.3, 0.9),
            RecognizedWord("wait", 0.4, 0.6, 0.9),
            RecognizedWord("please", 0.7, 1.0, 0.95),
        ]
        aligned = align_transcript_words("wait please", spoken)
        self.assertEqual([word.text for word in aligned], ["please"])


if __name__ == "__main__":
    unittest.main()
