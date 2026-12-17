import asyncio
import os
import unittest
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

from engines.whisper_cpp import transcribe_whisper_cpp, transcribe_whisper_cpp_with_fallback
from engines.speech_alignment import AlignmentResult, RecognizedWord

from engines.whisper_cpp import parse_whisper_cpp_full_json, _communicate_with_limits



class WhisperChunkConfidenceTests(unittest.TestCase):
    def test_timestamp_shift_preserves_word_probability_and_text(self):
        from engines.whisper_cpp import _shift_word
        word = RecognizedWord("Hallo!", 1.25, 1.60, 0.87)
        shifted = _shift_word(word, 120.0)
        self.assertEqual(shifted.text, "Hallo!")
        self.assertAlmostEqual(shifted.start_seconds, 121.25)
        self.assertAlmostEqual(shifted.end_seconds, 121.60)
        self.assertEqual(shifted.probability, 0.87)

    def test_timestamp_shift_preserves_missing_probability(self):
        from engines.whisper_cpp import _shift_word
        shifted = _shift_word(RecognizedWord("word", 0.0, 0.2, None), 2.0)
        self.assertIsNone(shifted.probability)
        self.assertEqual((shifted.start_seconds, shifted.end_seconds), (2.0, 2.2))

class ExtractedPcmGuardTests(unittest.TestCase):
    def _fake_wave(self, *, channels=1, width=2, rate=16000, frames=16000):
        pcm = unittest.mock.MagicMock()
        pcm.__enter__.return_value.getnchannels.return_value = channels
        pcm.__enter__.return_value.getsampwidth.return_value = width
        pcm.__enter__.return_value.getframerate.return_value = rate
        pcm.__enter__.return_value.getnframes.return_value = frames
        pcm.__enter__.return_value.readframes.side_effect = lambda count: bytes(min(count, frames) * channels * width)
        return pcm

    def test_accepts_expected_mono_s16le_16khz_pcm_and_returns_duration(self):
        from engines.whisper_cpp import _validate_extracted_pcm
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "audio.wav"
            path.write_bytes(b"RIFF" + b"x" * 100)
            with patch("engines.whisper_cpp.wave.open", return_value=self._fake_wave()):
                self.assertEqual(_validate_extracted_pcm(path), 1.0)

    def test_chunk_guard_rejects_truncated_overlong_and_wrong_format_windows(self):
        from engines.whisper_cpp import _validate_pcm_chunk
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "chunk.wav"
            path.write_bytes(b"RIFF" + b"x" * 100)
            valid = self._fake_wave(frames=2 * 16000)
            with patch("engines.whisper_cpp.wave.open", return_value=valid):
                self.assertEqual(_validate_pcm_chunk(path, 2.0), 2.0)
            # AAC encoder delay/padding can make decoded PCM differ by ~0.1 s.
            with patch("engines.whisper_cpp.wave.open", return_value=self._fake_wave(frames=2 * 16000 + 2400)):
                self.assertAlmostEqual(_validate_pcm_chunk(path, 2.0), 2.15)
            with patch("engines.whisper_cpp.wave.open", return_value=self._fake_wave(frames=2 * 16000 + 4160)):
                with self.assertRaisesRegex(ValueError, "zu lang"):
                    _validate_pcm_chunk(path, 2.0)
            for fake, expected in (
                (self._fake_wave(frames=16000), "abgeschnitten"),
                (self._fake_wave(frames=3 * 16000), "zu lang"),
                (self._fake_wave(channels=2, frames=2 * 16000), "mono"),
            ):
                with patch("engines.whisper_cpp.wave.open", return_value=fake):
                    with self.assertRaisesRegex(ValueError, expected):
                        _validate_pcm_chunk(path, 2.0)


    def test_chunk_guard_rejects_non_numeric_boolean_and_nonfinite_expected_durations(self):
        from engines.whisper_cpp import _validate_pcm_chunk
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "chunk.wav"
            path.write_bytes(b"RIFF" + b"x" * 100)
            invalid_values = (True, False, "2.0", None, float("nan"),
                              float("inf"), float("-inf"), 0, -1, 120.01, 10 ** 1000)
            for value in invalid_values:
                with self.subTest(expected_seconds=value):
                    with self.assertRaisesRegex(ValueError, "erwartete Chunk-Laufzeit"):
                        _validate_pcm_chunk(path, value)

    def test_120_second_chunk_is_validated_in_bounded_frame_reads(self):
        from engines.whisper_cpp import _validate_pcm_chunk
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "chunk.wav"
            path.write_bytes(b"RIFF" + b"x" * 100)
            fake = self._fake_wave(frames=120 * 16000)
            reader = fake.__enter__.return_value
            requested = []
            reader.readframes.side_effect = lambda count: (
                requested.append(count) or bytes(count * 2)
            )
            with patch("engines.whisper_cpp.wave.open", return_value=fake):
                self.assertEqual(_validate_pcm_chunk(path, 120.0), 120.0)
            self.assertEqual(sum(requested), 120 * 16000)
            self.assertLessEqual(max(requested), 32 * 1024)
            self.assertGreater(len(requested), 1)

    def test_real_wav_truncated_payload_is_rejected_even_when_header_declares_full_frames(self):
        import wave
        from engines.whisper_cpp import _validate_extracted_pcm, _validate_pcm_chunk
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "truncated.wav"
            with wave.open(str(path), "wb") as writer:
                writer.setnchannels(1)
                writer.setsampwidth(2)
                writer.setframerate(16000)
                writer.writeframes(b"\\0" * (16000 * 2))
            # Keep the RIFF/data size fields intact; remove actual sample bytes.
            path.write_bytes(path.read_bytes()[:-200])
            with self.assertRaisesRegex(ValueError, "Payload unvollständig"):
                _validate_extracted_pcm(path)
            with self.assertRaisesRegex(ValueError, "Payload unvollständig"):
                _validate_pcm_chunk(path, 1.0)

    def test_oversized_pcm_files_are_rejected_before_wave_payload_read(self):
        from engines.whisper_cpp import _validate_extracted_pcm, _validate_pcm_chunk
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "oversized.wav"
            # Sparse files make the boundary regression cheap while exercising
            # the real filesystem size check before the WAV parser is invoked.
            with path.open("wb") as sparse_file:
                sparse_file.truncate(600 * 16000 * 2 + 65537)
            with patch("engines.whisper_cpp.wave.open") as wav_open:
                with self.assertRaisesRegex(ValueError, "600-s Ressourcenlimit"):
                    _validate_extracted_pcm(path)
                wav_open.assert_not_called()
            with path.open("wb") as sparse_file:
                sparse_file.truncate(120 * 16000 * 2 + 65537)
            with patch("engines.whisper_cpp.wave.open") as wav_open:
                with self.assertRaisesRegex(ValueError, "120-s Ressourcenlimit"):
                    _validate_pcm_chunk(path, 1.0)
                wav_open.assert_not_called()

    def test_rejects_wrong_pcm_layout_and_absolute_duration_overrun(self):
        from engines.whisper_cpp import _validate_extracted_pcm
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "audio.wav"
            path.write_bytes(b"RIFF" + b"x" * 100)
            for fake, expected in (
                (self._fake_wave(channels=2), "mono"),
                (self._fake_wave(width=4), "16-bit"),
                (self._fake_wave(rate=44100), "16 kHz"),
                (self._fake_wave(frames=600 * 16000 + 1), "0–600"),
            ):
                with patch("engines.whisper_cpp.wave.open", return_value=fake):
                    with self.assertRaisesRegex(ValueError, expected):
                        _validate_extracted_pcm(path)


    def test_long_pcm_payload_is_validated_in_bounded_64k_reads(self):
        from engines.whisper_cpp import _validate_extracted_pcm
        frames = 600 * 16000
        fake = self._fake_wave(frames=frames)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "long-audio.wav"
            path.write_bytes(b"RIFF" + b"x" * 100)
            with patch("engines.whisper_cpp.wave.open", return_value=fake):
                self.assertEqual(_validate_extracted_pcm(path), 600.0)
        requested = [call.args[0] for call in fake.__enter__.return_value.readframes.call_args_list]
        self.assertGreater(len(requested), 1)
        self.assertEqual(sum(requested), frames)
        self.assertLessEqual(max(requested), 32 * 1024)


class ChunkPlannerRegressionTests(unittest.TestCase):
    def test_planned_windows_cover_decoded_duration_without_gaps_or_oversized_tail(self):
        from engines.whisper_cpp import _plan_chunk_starts
        for duration in (0.01, 15, 119.9, 120.01, 121, 133, 134, 239, 241, 359, 600):
            with self.subTest(duration=duration):
                starts = _plan_chunk_starts(duration)
                self.assertEqual(starts[0], 0.0)
                self.assertEqual(starts, sorted(set(starts)))
                self.assertTrue(all(0 <= start < duration for start in starts))
                # Each 120-second window must touch/overlap the next one.
                self.assertTrue(all(right <= left + 120.0
                    for left, right in zip(starts, starts[1:])))
                self.assertLessEqual(duration - starts[-1], 120.0)
                self.assertGreaterEqual(duration - starts[-1], min(15.0, duration) - 1e-9)

    def test_chunk_planner_caps_worst_case_subprocess_fanout_at_600(self):
        from engines.whisper_cpp import _plan_chunk_starts, MAX_INFERENCE_CHUNKS
        starts = _plan_chunk_starts(
            600, window_seconds=1, overlap_seconds=0, minimum_final_window=1
        )
        self.assertEqual(len(starts), MAX_INFERENCE_CHUNKS)
        self.assertEqual(starts[-1], 599.0)
        self.assertTrue(all(right - left == 1 for left, right in zip(starts, starts[1:])))

    def test_chunk_planner_rejects_nonfinite_and_invalid_overlap_parameters(self):
        from engines.whisper_cpp import _plan_chunk_starts
        for duration in (float("nan"), float("inf"), 0, -1):
            with self.subTest(duration=duration), self.assertRaises(ValueError):
                _plan_chunk_starts(duration)
        with self.assertRaises(ValueError):
            _plan_chunk_starts(30, window_seconds=10, overlap_seconds=10)

    def test_chunk_planner_rejects_bool_strings_and_overflowing_numeric_inputs(self):
        from engines.whisper_cpp import _plan_chunk_starts
        invalid_cases = (
            (True, {}),
            (30, {"window_seconds": True}),
            (30, {"overlap_seconds": "2"}),
            (30, {"minimum_final_window": None}),
            (10 ** 1000, {}),
            (30, {"window_seconds": 10 ** 1000}),
        )
        for duration, kwargs in invalid_cases:
            with self.subTest(duration=repr(duration), kwargs=kwargs), self.assertRaises(ValueError):
                _plan_chunk_starts(duration, **kwargs)


class WhisperCppJsonTests(unittest.IsolatedAsyncioTestCase):
    def test_timestamp_string_formats_parse_as_seconds_and_reject_invalid_fields(self):
        from engines.whisper_cpp import _timestamp_seconds
        self.assertAlmostEqual(_timestamp_seconds("01:02.500"), 62.5)
        self.assertAlmostEqual(_timestamp_seconds("00:01:02.500"), 62.5)
        self.assertAlmostEqual(_timestamp_seconds("2.25"), 2.25)
        for invalid in (True, False):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                _timestamp_seconds(invalid)
        with self.assertRaisesRegex(ValueError, "Zeitmarke"):
            _timestamp_seconds(10 ** 1000)
        for invalid in ("1:75", "00:00:61", "00:75:00", "1:2:3:4", "nan:00"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                _timestamp_seconds(invalid)

    def test_cli_word_probability_is_mean_of_valid_bpe_token_probabilities(self):
        payload = json.dumps({"transcription": [{"tokens": [
            {"text": " hel", "offsets": {"from": 100, "to": 200}, "p": 0.8},
            {"text": "lo", "offsets": {"from": 200, "to": 300}, "p": 0.6},
            {"text": " world", "offsets": {"from": 310, "to": 500}, "p": 0.9},
            {"text": " [_EOT_]", "offsets": {"from": 500, "to": 500}, "p": 1.0},
        ]}]})
        result = parse_whisper_cpp_full_json(payload, "en")
        self.assertEqual([word.text for word in result.words], ["hello", "world"])
        self.assertAlmostEqual(result.words[0].probability, 0.72)  # weighted by visible BPE piece length
        self.assertAlmostEqual(result.words[1].probability, 0.9)

    def test_cli_word_confidence_is_unknown_if_any_bpe_piece_lacks_probability(self):
        payload = json.dumps({"transcription": [{"tokens": [
            {"text": " hel", "offsets": {"from": 100, "to": 200}, "p": 0.8},
            {"text": "lo", "offsets": {"from": 200, "to": 300}},
            {"text": " world", "offsets": {"from": 310, "to": 500}, "p": 0.9},
        ]}]})
        result = parse_whisper_cpp_full_json(payload, "en")
        self.assertEqual([word.text for word in result.words], ["hello", "world"])
        self.assertIsNone(result.words[0].probability)
        self.assertAlmostEqual(result.words[1].probability, 0.9)

    def test_cli_word_probability_ignores_invalid_token_confidence(self):
        payload = json.dumps({"transcription": [{"tokens": [
            {"text": " hello", "offsets": {"from": 100, "to": 200}, "p": float("nan")},
            {"text": " world", "offsets": {"from": 300, "to": 400}, "p": True},
        ]}]})
        result = parse_whisper_cpp_full_json(payload, "en")
        self.assertIsNone(result.words[0].probability)
        self.assertIsNone(result.words[1].probability)

    def test_merges_bpe_tokens_into_words_using_millisecond_offsets(self):
        payload = """{
          "result":{"language":"de"},
          "transcription":[{"tokens":[
            {"text":" Hallo","offsets":{"from":100,"to":280}},
            {"text":" Welt","offsets":{"from":300,"to":520}},
            {"text":"!","offsets":{"from":520,"to":560}},
            {"text":" [_EOT_]","offsets":{"from":560,"to":560}}
          ]}]
        }"""
        result = parse_whisper_cpp_full_json(payload, "en")
        self.assertEqual(result.backend, "whisper.cpp-local")
        self.assertEqual(result.language, "de")
        self.assertEqual([w.text for w in result.words], ["Hallo", "Welt!"])
        self.assertAlmostEqual(result.words[0].start_seconds, 0.1)
        self.assertAlmostEqual(result.words[1].end_seconds, 0.56)

    def test_merges_tokens_without_whitespace_into_one_word(self):
        payload = '{"transcription":[{"tokens":[{"text":" inter","offsets":{"from":10,"to":50}},{"text":"national","offsets":{"from":50,"to":100}}]}]}'
        result = parse_whisper_cpp_full_json(payload, "en")
        self.assertEqual([w.text for w in result.words], ["international"])

    def test_rejects_non_string_json_payload_with_controlled_error(self):
        for payload in (None, b"{}", 123, [], {}):
            with self.subTest(payload=type(payload).__name__):
                with self.assertRaisesRegex(ValueError, "muss Text sein"):
                    parse_whisper_cpp_full_json(payload, "en")

    def test_rejects_duplicate_json_object_keys_at_any_depth(self):
        payloads = (
            '{"transcription":[],"transcription":[{"tokens":[]}]}',
            '{"transcription":[{"tokens":[{"text":" hi","text":" bye","offsets":{"from":1,"to":2}}]}]}',
        )
        for payload in payloads:
            with self.subTest(payload=payload), self.assertRaisesRegex(ValueError, "doppelte Objekt-Schlüssel"):
                parse_whisper_cpp_full_json(payload, "en")

    def test_rejects_extremely_long_json_integer_without_leaking_parser_error(self):
        digits = "9" * 5000
        payload = '{"transcription":[{"tokens":[{"text":" hi","offsets":{"from":' + digits + ',"to":2}}]}]}'
        with self.assertRaisesRegex(ValueError, "Zeitmarke"):
            parse_whisper_cpp_full_json(payload, "en")

    def test_rejects_deeply_nested_json_with_controlled_value_error(self):
        # Both array nesting and object nesting can make json.loads recurse
        # beyond Python's parser stack; neither may leak RecursionError.
        payloads = (
            "[" * 2000 + "0" + "]" * 2000,
            '{"k":' * 2000 + "0" + "}" * 2000,
        )
        for payload in payloads:
            with self.subTest(nesting=payload[:5]), self.assertRaisesRegex(ValueError, "gültiges JSON"):
                parse_whisper_cpp_full_json(payload, "en")

    def test_rejects_missing_or_invalid_token_timestamps(self):
        with self.assertRaisesRegex(ValueError, "Zeitmarken"):
            parse_whisper_cpp_full_json('{"transcription":[{"tokens":[{"text":" hi"}]}]}', "en")
        with self.assertRaisesRegex(ValueError, "JSON"):
            parse_whisper_cpp_full_json("{oops", "en")

    def test_cli_json_rejects_malformed_segments_and_token_entries(self):
        malformed_payloads = (
            {"transcription": [None]},
            {"transcription": [{"tokens": [None]}]},
            {"transcription": [{"tokens": [{"text": None}]}]},
        )
        for payload in malformed_payloads:
            with self.subTest(payload=payload), self.assertRaisesRegex(ValueError, "whisper.cpp"):
                parse_whisper_cpp_full_json(json.dumps(payload), "en")


    async def test_cancellation_kills_and_reaps_running_child(self):
        process = await asyncio.create_subprocess_exec(
            __import__("sys").executable, "-c", "import time; time.sleep(30)",
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            start_new_session=(os.name == "posix"),
        )
        if os.name == "posix":
            # The shared process reaper targets the dedicated process group.
            self.assertEqual(os.getpgid(process.pid), process.pid)
        loop = asyncio.get_running_loop()
        task = asyncio.create_task(_communicate_with_limits(
            process, stage_timeout=40, deadline=loop.time()+45, stage="cancel-test"
        ))
        await asyncio.sleep(0.15)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertIsNotNone(process.returncode)
        self.assertNotEqual(process.returncode, 0)

    async def test_missing_ffprobe_fails_closed_before_subprocess_launch(self):
        with tempfile.TemporaryDirectory() as temp:
            video = Path(temp) / "video.mp4"
            video.write_bytes(b"fixture")
            model = Path(temp) / "model.ggml"
            model.write_bytes(b"fixture")
            def which(name):
                return {"whisper-cli": "/bin/whisper-cli", "ffmpeg": "/bin/ffmpeg"}.get(name)
            with patch("engines.whisper_cpp.shutil.which", side_effect=which), patch(
                "engines.whisper_cpp.asyncio.create_subprocess_exec"
            ) as launch:
                with self.assertRaisesRegex(RuntimeError, "ffprobe"):
                    await transcribe_whisper_cpp(video, model, language="en")
                launch.assert_not_called()

    async def test_missing_cpp_cli_falls_back_to_configured_local_faster_model(self):
        with tempfile.TemporaryDirectory() as temp:
            video = Path(temp) / "video.mp4"
            video.write_bytes(b"synthetic")
            faster_model = Path(temp) / "faster-model"
            faster_model.mkdir()
            expected = AlignmentResult((RecognizedWord("ok", 0.1, 0.2),), "en", None)
            async def fake_faster(*args, **kwargs):
                return expected
            with patch.dict("os.environ", {"MONSTER_WHISPER_MODEL": str(faster_model)}), patch(
                "engines.speech_alignment.transcribe_local_words", side_effect=fake_faster
            ):
                # Force CLI lookup failure without invoking FFmpeg or a model.
                with patch("engines.whisper_cpp.shutil.which", return_value=None):
                    result = await transcribe_whisper_cpp_with_fallback(
                        video, Path(temp) / "missing.ggml", language="en"
                    )
            self.assertIs(result, expected)

    def test_parses_upstream_verbose_json_segment_and_word_timestamps_fixture(self):
        # Shape from whisper.cpp server.cpp response construction: verbose_json
        # contains segments and word arrays; deliberately not CLI -ojf tokens.
        payload = {
            "task": "transcribe",
            "language": "english",
            "duration": 1.24,
            "text": " Hello, world!",
            "segments": [{
                "id": 0, "start": 0.1, "end": 1.1, "text": " Hello, world!",
                "words": [
                    {"word": " Hello,", "start": 0.1, "end": 0.48, "probability": 0.97},
                    {"word": " world!", "start": 0.52, "end": 1.1, "probability": 0.93},
                ],
            }],
        }
        result = parse_whisper_cpp_full_json(json.dumps(payload), "en")
        self.assertEqual([w.text for w in result.words], ["Hello,", "world!"])
        self.assertAlmostEqual(result.words[0].start_seconds, 0.1)
        self.assertAlmostEqual(result.words[1].end_seconds, 1.1)

    def test_chunk_local_word_bounds_reject_cross_window_timestamps(self):
        from engines.whisper_cpp import _validate_chunk_word_bounds
        valid = (RecognizedWord("near-end", 119.8, 120.2),)
        _validate_chunk_word_bounds(valid, 120.0)
        for word in (RecognizedWord("too-late", 120.26, 120.4),
                     RecognizedWord("ends-too-late", 119.9, 120.251),
                     RecognizedWord("reversed", 1.0, 0.9)):
            with self.subTest(word=word), self.assertRaisesRegex(ValueError, "außerhalb"):
                _validate_chunk_word_bounds((word,), 120.0)

    def test_chunk_local_word_bounds_normalizes_overflowing_numbers_to_value_error(self):
        from engines.whisper_cpp import _validate_chunk_word_bounds
        for duration in (10 ** 1000, float("-inf")):
            with self.subTest(duration=str(duration)[:24]), self.assertRaisesRegex(ValueError, "Laufzeit"):
                _validate_chunk_word_bounds((), duration)
        malformed_words = (
            RecognizedWord("overflow-start", 10 ** 1000, 10 ** 1001),
            RecognizedWord("overflow-end", 0.1, 10 ** 1000),
        )
        for word in malformed_words:
            with self.subTest(word=word.text), self.assertRaisesRegex(ValueError, "außerhalb"):
                _validate_chunk_word_bounds((word,), 2.0)


    def test_chunk_local_word_bounds_rejects_reordered_words_but_tolerates_small_jitter(self):
        from engines.whisper_cpp import _validate_chunk_word_bounds
        _validate_chunk_word_bounds((
            RecognizedWord("first", 0.0, 0.5),
            RecognizedWord("slight-overlap", 0.45, 0.8),
            RecognizedWord("next", 0.81, 1.0),
        ), 2.0)
        invalid = (
            (RecognizedWord("first", 0.8, 1.0), RecognizedWord("backwards", 0.2, 0.4)),
            (RecognizedWord("first", 0.0, 0.7), RecognizedWord("overlap", 0.5, 0.9)),
        )
        for words in invalid:
            with self.subTest(words=words), self.assertRaisesRegex(ValueError, "monoton"):
                _validate_chunk_word_bounds(words, 2.0)

    def test_chunk_local_word_bounds_reject_invalid_duration(self):
        from engines.whisper_cpp import _validate_chunk_word_bounds
        for duration in (True, 0, -1, float("nan"), float("inf"), 120.1):
            with self.subTest(duration=duration), self.assertRaisesRegex(ValueError, "Laufzeit"):
                _validate_chunk_word_bounds((), duration)

    def test_server_verbose_json_rejects_nonmonotonic_words_inside_same_segment(self):
        payload = {"segments": [{"start": 0.0, "end": 2.0, "words": [
            {"word": "first", "start": 0.8, "end": 1.2},
            {"word": "backwards", "start": 0.3, "end": 0.6},
        ]}]}
        with self.assertRaisesRegex(ValueError, "innerhalb des Segments"):
            parse_whisper_cpp_full_json(json.dumps(payload), "en")

    def test_server_verbose_json_rejects_words_outside_enclosing_segment_bounds(self):
        payloads = (
            {"segments": [{"start": 1.0, "end": 2.0, "words": [
                {"word": "early", "start": 0.4, "end": 0.8}
            ]}]},
            {"segments": [{"start": 1.0, "end": 2.0, "words": [
                {"word": "late", "start": 1.8, "end": 2.4}
            ]}]},
            {"segments": [{"start": 2.0, "end": 1.0, "words": [
                {"word": "bad", "start": 1.0, "end": 1.2}
            ]}]},
            {"segments": [{"start": 0.0, "words": [
                {"word": "missing-end", "start": 0.1, "end": 0.2}
            ]}]},
        )
        for payload in payloads:
            with self.subTest(payload=payload), self.assertRaisesRegex(ValueError, "Segment"):
                parse_whisper_cpp_full_json(json.dumps(payload), "en")

    def test_server_verbose_json_rejects_reversed_and_nonfinite_word_times(self):
        for start, end in ((0.8, 0.2), (float("nan"), 1.0), (0.0, float("inf"))):
            payload = {"language": "english", "segments": [{"words": [
                {"word": "bad", "start": start, "end": end, "probability": 0.8}
            ]}]}
            with self.subTest(start=start, end=end), self.assertRaisesRegex(ValueError, "Zeitmarken"):
                parse_whisper_cpp_full_json(json.dumps(payload), "en")

    def test_server_json_extreme_numeric_values_fail_closed_without_overflow(self):
        for start, end in ((10 ** 1000, 10 ** 1001), (0, 10 ** 1000)):
            payload = {"segments": [{"words": [
                {"word": "extreme", "start": start, "end": end}
            ]}]}
            with self.subTest(start=str(start)[:20]), self.assertRaisesRegex(ValueError, "Sekunden-Zeitmarken"):
                parse_whisper_cpp_full_json(json.dumps(payload), "en")
        payload = {"segments": [{"words": [
            {"word": "safe", "start": 0.1, "end": 0.2, "probability": 10 ** 1000}
        ]}]}
        result = parse_whisper_cpp_full_json(json.dumps(payload), "en")
        self.assertIsNone(result.words[0].probability)

    def test_server_verbose_json_rejects_regressing_segment_ends(self):
        payload = {"segments": [
            {"start": 1.0, "end": 3.0, "words": []},
            # Starts remain ordered, but the second segment's end regresses.
            {"start": 2.0, "end": 2.5, "words": []},
        ]}
        with self.assertRaisesRegex(ValueError, "Segmentenden sind nicht chronologisch"):
            parse_whisper_cpp_full_json(json.dumps(payload), "en")

    def test_server_verbose_json_rejects_reordered_empty_segments(self):
        payload = {"segments": [
            {"start": 1.0, "end": 2.0, "words": [
                {"word": "present", "start": 1.1, "end": 1.3}
            ]},
            # Empty segment still carries timestamps and must not silently
            # move the segment sequence backwards.
            {"start": 0.5, "end": 1.5, "words": []},
        ]}
        with self.assertRaisesRegex(ValueError, "Segmente sind nicht chronologisch"):
            parse_whisper_cpp_full_json(json.dumps(payload), "en")

    def test_server_verbose_json_rejects_nonmonotonic_word_sequence(self):
        payload = {"language": "english", "segments": [{"words": [
            {"word": "first", "start": 0.2, "end": 0.6, "probability": 0.9},
            {"word": "second", "start": 0.1, "end": 0.4, "probability": 0.8},
        ]}]}
        with self.assertRaisesRegex(ValueError, "chronologisch"):
            parse_whisper_cpp_full_json(json.dumps(payload), "en")

    def test_server_verbose_json_rejects_malformed_segments_and_word_entries(self):
        malformed_payloads = (
            {"language": "english", "segments": [None]},
            {"language": "english", "segments": [{"words": [None]}]},
            {"language": "english", "segments": [{"words": [
                {"word": " ", "start": 0.1, "end": 0.2}
            ]}]},
        )
        for payload in malformed_payloads:
            with self.subTest(payload=payload), self.assertRaisesRegex(ValueError, "Server"):
                parse_whisper_cpp_full_json(json.dumps(payload), "en")

    def test_rejects_excessive_raw_cli_token_count_before_parsing_tokens(self):
        from engines.whisper_cpp import MAX_JSON_ENTRIES
        tokens = [{"text": " [_EOT_]"}] * (MAX_JSON_ENTRIES + 1)
        payload = json.dumps({"transcription": [{"tokens": tokens}]})
        with self.assertRaisesRegex(ValueError, "100.000 Rohdatensätze"):
            parse_whisper_cpp_full_json(payload, "en")

    def test_rejects_excessive_server_segment_count(self):
        from engines.whisper_cpp import MAX_JSON_SEGMENTS
        payload = json.dumps({"segments": [{"words": []}] * (MAX_JSON_SEGMENTS + 1)})
        with self.assertRaisesRegex(ValueError, "10.000 Segmente"):
            parse_whisper_cpp_full_json(payload, "en")

    def test_rejects_excessive_raw_server_word_count(self):
        from engines.whisper_cpp import MAX_JSON_ENTRIES
        words = [{"word": "x", "start": 0.1, "end": 0.2}] * (MAX_JSON_ENTRIES + 1)
        payload = json.dumps({"segments": [{"words": words}]})
        with self.assertRaisesRegex(ValueError, "100.000 Rohdatensätze"):
            parse_whisper_cpp_full_json(payload, "en")

    def test_rejects_lone_surrogate_unicode_with_controlled_error(self):
        payload = '{"transcription":[{"tokens":[{"text":"' + chr(0xD800) + '","offsets":{"from":1,"to":2}}]}]}'
        with self.assertRaisesRegex(ValueError, "ungültiges Unicode"):
            parse_whisper_cpp_full_json(payload, "en")

    def test_rejects_oversized_json_and_no_words(self):
        with self.assertRaisesRegex(ValueError, "16 MiB"):
            parse_whisper_cpp_full_json(" " * (16 * 1024 * 1024 + 1), "en")
        with self.assertRaisesRegex(ValueError, "keine verwertbaren"):
            parse_whisper_cpp_full_json('{"transcription":[{"tokens":[]}]}', "en")


    def test_rejects_nonfinite_json_numeric_literals_and_exponent_overflow(self):
        # Python's json decoder otherwise accepts NaN/Infinity and maps
        # overflowing exponents such as 1e9999 to float('inf').
        payloads = (
            '{"segments":[{"words":[{"word":"nan","start":NaN,"end":1.0}]}]}',
            '{"segments":[{"words":[{"word":"inf","start":0.0,"end":Infinity}]}]}',
            '{"segments":[{"words":[{"word":"overflow","start":0.0,"end":1e9999}]}]}',
            '{"segments":[{"words":[{"word":"negative","start":-Infinity,"end":1.0}]}]}',
        )
        for payload in payloads:
            with self.subTest(payload=payload), self.assertRaisesRegex(ValueError, "Sekunden-Zeitmarken"):
                parse_whisper_cpp_full_json(payload, "en")

    def test_accepts_finite_json_exponent_timestamps(self):
        payload = '{"segments":[{"words":[{"word":"finite","start":1e-1,"end":2e-1}]}]}'
        result = parse_whisper_cpp_full_json(payload, "en")
        self.assertEqual(result.words[0].text, "finite")
        self.assertAlmostEqual(result.words[0].start_seconds, 0.1)
        self.assertAlmostEqual(result.words[0].end_seconds, 0.2)

def test_rejects_pathologically_long_numeric_lexemes_before_conversion(self):
        # A document-size cap alone permits one pathological numeric token.
        valid_words = '"segments":[{"words":[{"word":"ok","start":0.1,"end":0.2}]}]'
        for token in ("9" * 129, "0." + "1" * 128):
            payload = '{"meta":' + token + ',' + valid_words + '}'
            with self.subTest(token_kind="integer" if token.isdigit() else "decimal"):
                with self.assertRaisesRegex(ValueError, "gültiges JSON"):
                    parse_whisper_cpp_full_json(payload, "en")



class WhisperJSONNestingLimitRegressionTests(unittest.TestCase):
    def test_deep_json_and_deep_malformed_json_fail_as_controlled_value_error(self):
        deeply_nested = "[" * 200 + "0" + "]" * 200
        malformed_server = '{"segments":' + "[" * 200 + "null" + "]" * 200 + "}"
        for payload in (deeply_nested, malformed_server):
            with self.subTest(payload_prefix=payload[:24]):
                with self.assertRaisesRegex(ValueError, "gültiges JSON"):
                    parse_whisper_cpp_full_json(payload, "en")





class WhisperChunkTimestampOrderingTests(unittest.TestCase):
    def test_rejects_reversed_word_starts_even_when_end_times_remain_monotonic(self):
        from engines.whisper_cpp import _validate_chunk_word_bounds
        from engines.speech_alignment import RecognizedWord
        words = (RecognizedWord("later", 8.0, 8.2, 0.9), RecognizedWord("earlier", 7.5, 8.3, 0.9))
        with self.assertRaisesRegex(ValueError, "nicht monoton"):
            _validate_chunk_word_bounds(words, 10.0)

    def test_allows_small_start_rounding_jitter_within_eight_hundredths(self):
        from engines.whisper_cpp import _validate_chunk_word_bounds
        from engines.speech_alignment import RecognizedWord
        words = (RecognizedWord("one", 1.0, 1.2, 0.9), RecognizedWord("two", 1.15, 1.3, 0.9))
        _validate_chunk_word_bounds(words, 2.0)


class WhisperOverlapOneToOneTests(unittest.TestCase):
    def test_consumed_prior_occurrence_cannot_deduplicate_second_repetition(self):
        from engines.whisper_cpp import _find_overlap_duplicate
        prior = [RecognizedWord("go", 10.0, 10.2, 0.8)]
        first = _find_overlap_duplicate(
            prior, [0], current_window_index=1, normalized_text="go",
            shifted=RecognizedWord("go", 10.05, 10.25, 0.9),
            window_start=9.0, overlap_end=12.0, unavailable_indices=set())
        self.assertEqual(first, 0)
        second = _find_overlap_duplicate(
            prior, [0], current_window_index=1, normalized_text="go",
            shifted=RecognizedWord("go", 10.3, 10.5, 0.9),
            window_start=9.0, overlap_end=12.0, unavailable_indices={first})
        self.assertIsNone(second)

    def test_an_unconsumed_repeated_prior_occurrence_remains_matchable(self):
        from engines.whisper_cpp import _find_overlap_duplicate
        prior = [RecognizedWord("go", 10.0, 10.2, 0.8),
                 RecognizedWord("go", 10.35, 10.55, 0.8)]
        idx = _find_overlap_duplicate(
            prior, [0, 0], current_window_index=1, normalized_text="go",
            shifted=RecognizedWord("go", 10.4, 10.6, 0.9),
            window_start=9.0, overlap_end=12.0, unavailable_indices={0})
        self.assertEqual(idx, 1)


class WhisperOverlapMatchingTests(unittest.TestCase):
    def test_repeated_word_matches_nearest_prior_occurrence_not_first(self):
        from engines.whisper_cpp import _find_overlap_duplicate
        prior = (
            RecognizedWord("go", 10.0, 10.2, 0.8),
            RecognizedWord("go!", 10.7, 10.9, 0.9),
        )
        incoming = RecognizedWord("go", 10.75, 10.95, 0.95)
        self.assertEqual(
            _find_overlap_duplicate(list(prior), [0, 0], current_window_index=1,
                normalized_text="go", shifted=incoming, window_start=9.0,
                overlap_end=12.0),
            1,
        )

    def test_distinct_repetition_inside_expanded_tail_overlap_is_not_deduplicated(self):
        from engines.whisper_cpp import _find_overlap_duplicate
        prior = [RecognizedWord("echo", 117.4, 117.7, 0.9)]
        incoming = RecognizedWord("echo", 119.8, 120.1, 0.9)
        self.assertIsNone(_find_overlap_duplicate(
            prior, [0], current_window_index=1, normalized_text="echo",
            shifted=incoming, window_start=110.0, overlap_end=120.0))

    def test_same_overlap_word_with_small_timestamp_jitter_is_deduplicated(self):
        from engines.whisper_cpp import _find_overlap_duplicate
        prior = [RecognizedWord("seam", 119.5, 119.8, 0.8)]
        incoming = RecognizedWord("seam", 120.7, 121.0, 0.9)
        self.assertEqual(_find_overlap_duplicate(
            prior, [0], current_window_index=1, normalized_text="seam",
            shifted=incoming, window_start=110.0, overlap_end=121.0), 0)

    def test_matching_does_not_consume_distinct_repeated_word_farther_away(self):
        from engines.whisper_cpp import _find_overlap_duplicate
        prior = (RecognizedWord("go", 10.0, 10.2, 0.8),)
        incoming = RecognizedWord("go", 12.8, 13.0, 0.9)
        self.assertIsNone(_find_overlap_duplicate(
            list(prior), [0], current_window_index=1, normalized_text="go",
            shifted=incoming, window_start=9.0, overlap_end=13.0))


class WhisperChunkPlannerResourceBoundTests(unittest.TestCase):
    def test_planner_rejects_duration_and_window_above_resource_caps(self):
        from engines.whisper_cpp import _plan_chunk_starts
        for kwargs in ({"duration": 600.01}, {"duration": 10, "window_seconds": 120.01},
                       {"duration": 10 ** 1000}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                _plan_chunk_starts(**kwargs)


class WhisperPipeFailureReapingTests(unittest.IsolatedAsyncioTestCase):
    async def test_unexpected_communicate_oserror_kills_and_reaps_child(self):
        class BrokenChild:
            returncode = None
            def __init__(self):
                self.terminated = False
                self.reaped = False
            async def communicate(self):
                raise OSError("whisper pipe transport broke")
            def terminate(self):
                self.terminated = True
                self.returncode = -15
            def kill(self):
                self.returncode = -9
            async def wait(self):
                self.reaped = True
                return self.returncode
        child = BrokenChild()
        loop = asyncio.get_running_loop()
        with self.assertRaisesRegex(OSError, "pipe transport broke"):
            await _communicate_with_limits(child, stage_timeout=5,
                                          deadline=loop.time()+10, stage="pipe-test")
        self.assertTrue(child.terminated)
        self.assertTrue(child.reaped)



class WhisperBoundedPipeTests(unittest.IsolatedAsyncioTestCase):
    async def test_native_stdout_and_stderr_are_stream_capped_and_reaped(self):
        class Reader:
            def __init__(self, payload): self.payload, self.offset = payload, 0
            async def read(self, size):
                chunk=self.payload[self.offset:self.offset+size]; self.offset+=len(chunk); return chunk
        class Child:
            returncode=None
            def __init__(self, out, err): self.stdout=Reader(out); self.stderr=Reader(err); self.reaped=False
            def terminate(self): self.returncode=-15
            def kill(self): self.returncode=-9
            async def wait(self): self.reaped=True; return self.returncode
        loop=asyncio.get_running_loop()
        child=Child(b"x"*(16*1024**2+1),b"")
        with self.assertRaisesRegex(RuntimeError,"stdout.*16-MiB"):
            await _communicate_with_limits(child,stage_timeout=10,deadline=loop.time()+20,stage="bounded-test")
        self.assertTrue(child.reaped)
        child=Child(b"",b"x"*(8*1024**2+1))
        with self.assertRaisesRegex(RuntimeError,"stderr.*8-MiB"):
            await _communicate_with_limits(child,stage_timeout=10,deadline=loop.time()+20,stage="bounded-test")
        self.assertTrue(child.reaped)

class WhisperSinglePipeStallTests(unittest.IsolatedAsyncioTestCase):
    async def test_one_eof_pipe_does_not_mask_other_pipe_timeout(self):
        loop = asyncio.get_running_loop()
        class EOFReader:
            async def read(self, _size): return b""
        class StalledReader:
            async def read(self, _size): await asyncio.Event().wait()
        class Child:
            returncode = None
            stdout = EOFReader()
            stderr = StalledReader()
            def __init__(self): self.reaped = False
            def terminate(self): self.returncode = -15
            def kill(self): self.returncode = -9
            async def wait(self): self.reaped = True; return self.returncode
        child = Child()
        with self.assertRaisesRegex(RuntimeError, "Stufenzeitlimit"):
            await _communicate_with_limits(child, stage_timeout=0.02,
                                          deadline=loop.time()+5, stage="one-pipe-stall")
        self.assertTrue(child.reaped)


class WhisperPipeEOFChildHangTests(unittest.IsolatedAsyncioTestCase):
    async def test_child_wait_after_pipe_eof_is_bounded_and_reaped(self):
        from engines.whisper_cpp import _communicate_with_limits
        loop = asyncio.get_running_loop()
        class EOFReader:
            async def read(self, _size):
                return b""
        class Child:
            stdout = EOFReader()
            stderr = EOFReader()
            returncode = None
            def __init__(self):
                self.stopped = asyncio.Event()
                self.terminated = False
                self.reaped = False
            def terminate(self):
                self.terminated = True
                self.returncode = -15
                self.stopped.set()
            def kill(self):
                self.returncode = -9
                self.stopped.set()
            async def wait(self):
                await self.stopped.wait()
                self.reaped = True
                return self.returncode
        child = Child()
        with self.assertRaisesRegex(RuntimeError, "Stufenzeitlimit"):
            await _communicate_with_limits(
                child, stage_timeout=0.02, deadline=loop.time()+5, stage="eof-hang"
            )
        self.assertTrue(child.terminated)
        self.assertTrue(child.reaped)

class WhisperTimeoutReapingTests(unittest.IsolatedAsyncioTestCase):
    async def test_stage_timeout_uses_shared_terminate_and_reap_path(self):
        class TimedChild:
            returncode = None
            def __init__(self):
                self.terminated = False
                self.reaped = False
            async def communicate(self):
                await asyncio.Event().wait()
            def terminate(self):
                self.terminated = True
                self.returncode = -15
            def kill(self):
                self.returncode = -9
            async def wait(self):
                self.reaped = True
                return self.returncode
        child = TimedChild()
        loop = asyncio.get_running_loop()
        with self.assertRaisesRegex(RuntimeError, "Stufenzeitlimit"):
            await _communicate_with_limits(child, stage_timeout=0.01,
                                          deadline=loop.time()+5, stage="timeout-test")
        self.assertTrue(child.terminated)
        self.assertTrue(child.reaped)

    async def test_cancellation_uses_shielded_reaper(self):
        class CancelledChild:
            returncode = None
            def __init__(self):
                self.terminated = False
                self.reaped = False
            async def communicate(self):
                await asyncio.Event().wait()
            def terminate(self):
                self.terminated = True
                self.returncode = -15
            def kill(self):
                self.returncode = -9
            async def wait(self):
                self.reaped = True
                return self.returncode
        child = CancelledChild()
        loop = asyncio.get_running_loop()
        task = asyncio.create_task(_communicate_with_limits(
            child, stage_timeout=30, deadline=loop.time()+60, stage="cancel-test"))
        await asyncio.sleep(0)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(child.terminated)
        self.assertTrue(child.reaped)


class WhisperClockSyntaxRegressionTests(unittest.TestCase):
    def test_accepts_canonical_minute_and_hour_clock_fields(self):
        from engines.whisper_cpp import _timestamp_seconds
        self.assertAlmostEqual(_timestamp_seconds("01:02.500"), 62.5)
        self.assertAlmostEqual(_timestamp_seconds("01:02:03.250"), 3723.25)

    def test_rejects_fractional_or_exponent_nonfinal_clock_fields(self):
        from engines.whisper_cpp import _timestamp_seconds
        for value in ("1.5:02", "1e2:03", "01:2.5:03", "01:2e1:03"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "Zeitmarke"):
                _timestamp_seconds(value)


class WhisperCompatibilityOutputLimitTests(unittest.IsolatedAsyncioTestCase):
    async def test_communicate_only_adapter_obeys_stdout_and_stderr_caps(self):
        from engines.whisper_cpp import _communicate_with_limits
        loop = asyncio.get_running_loop()
        for stdout, stderr, message in (
            (b"x" * (16 * 1024**2 + 1), b"", "stdout.*16-MiB"),
            (b"", b"x" * (8 * 1024**2 + 1), "stderr.*8-MiB"),
        ):
            class Adapter:
                stdout = None
                stderr = None
                returncode = None
                def __init__(self):
                    self.terminated = False
                    self.reaped = False
                async def communicate(self):
                    return stdout, stderr
                def terminate(self):
                    self.terminated = True
                    self.returncode = -15
                def kill(self):
                    self.returncode = -9
                async def wait(self):
                    self.reaped = True
                    return self.returncode
            child = Adapter()
            with self.subTest(message=message), self.assertRaisesRegex(RuntimeError, message):
                await _communicate_with_limits(
                    child, stage_timeout=5, deadline=loop.time() + 10, stage="test-adapter"
                )
            self.assertTrue(child.terminated)
            self.assertTrue(child.reaped)


class WhisperNoCapturedStreamTests(unittest.IsolatedAsyncioTestCase):
    async def test_none_streams_from_devnull_are_normalized_to_empty_bytes(self):
        from engines.whisper_cpp import _communicate_with_limits
        loop = asyncio.get_running_loop()
        class Adapter:
            stdout = None
            stderr = None
            returncode = 0
            async def communicate(self):
                return None, None
            async def wait(self):
                return 0
            def terminate(self):
                self.returncode = -15
            def kill(self):
                self.returncode = -9
        result = await _communicate_with_limits(
            Adapter(), stage_timeout=5, deadline=loop.time() + 10, stage="devnull-test"
        )
        self.assertEqual(result, (b"", b""))

    async def test_single_devnull_pipe_keeps_the_captured_pipe_bounded(self):
        from engines.whisper_cpp import _communicate_with_limits
        loop = asyncio.get_running_loop()

        class Reader:
            def __init__(self, payload):
                self.payload = payload
                self.offset = 0
                self.max_requested = 0

            async def read(self, size):
                self.max_requested = max(self.max_requested, size)
                chunk = self.payload[self.offset:self.offset + size]
                self.offset += len(chunk)
                return chunk

        class Child:
            stdout = None  # FFmpeg/Whisper launched with stdout=DEVNULL.
            returncode = None

            def __init__(self, stderr):
                self.stderr = Reader(stderr)
                self.reaped = False

            async def communicate(self):
                raise AssertionError("communicate() would buffer the captured stderr without a limit")

            def terminate(self):
                self.returncode = -15

            def kill(self):
                self.returncode = -9

            async def wait(self):
                self.reaped = True
                return self.returncode

        child = Child(b"x" * (8 * 1024**2 + 1))
        with self.assertRaisesRegex(RuntimeError, "stderr.*8-MiB"):
            await _communicate_with_limits(
                child, stage_timeout=10, deadline=loop.time() + 20,
                stage="single-devnull-pipe",
            )
        self.assertTrue(child.reaped)
        self.assertLessEqual(child.stderr.max_requested, 64 * 1024 + 1)

    async def test_single_captured_pipe_with_devnull_sibling_returns_bounded_output(self):
        from engines.whisper_cpp import _communicate_with_limits
        loop = asyncio.get_running_loop()

        class Reader:
            def __init__(self):
                self.read_once = False

            async def read(self, size):
                if self.read_once:
                    return b""
                self.read_once = True
                return b"ok"[:size]

        class Child:
            stdout = None
            returncode = 0

            def __init__(self):
                self.stderr = Reader()
                self.reaped = False

            async def wait(self):
                self.reaped = True
                return 0

            async def communicate(self):
                raise AssertionError("bounded stream reader must be used")

            def terminate(self):
                self.returncode = -15

            def kill(self):
                self.returncode = -9

        child = Child()
        result = await _communicate_with_limits(
            child, stage_timeout=5, deadline=loop.time() + 10,
            stage="single-devnull-success",
        )
        self.assertEqual(result, (b"", b"ok"))
        self.assertTrue(child.reaped)


class WhisperClockMagnitudeBoundaryTests(unittest.TestCase):
    def test_rejects_extreme_clock_fields_before_overflowing_arithmetic(self):
        from engines.whisper_cpp import _timestamp_seconds
        for value in ("1e309", "999999999999999999999999:00", "999999999999999999999999:00:00"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "Zeitmarke"):
                _timestamp_seconds(value)

    def test_accepts_large_but_finite_clock_value_within_guard(self):
        from engines.whisper_cpp import _timestamp_seconds
        self.assertEqual(_timestamp_seconds("1000000000000"), 1000000000000.0)


class WhisperTimestampTypeGuardTests(unittest.TestCase):
    def test_chunk_bounds_reject_boolean_and_string_timestamps(self):
        from engines.whisper_cpp import _validate_chunk_word_bounds
        invalid = (
            RecognizedWord("bool-start", True, 0.2),
            RecognizedWord("bool-end", 0.1, False),
            RecognizedWord("string-start", "0.1", 0.2),
            RecognizedWord("string-end", 0.1, "0.2"),
        )
        for word in invalid:
            with self.subTest(word=word.text), self.assertRaisesRegex(ValueError, "außerhalb"):
                _validate_chunk_word_bounds((word,), 2.0)


class WhisperChunkPlannerAmplificationGuardTests(unittest.TestCase):
    def test_rejects_subsecond_windows_and_near_total_overlap(self):
        from engines.whisper_cpp import _plan_chunk_starts
        for kwargs in ({"window_seconds": 0.5, "overlap_seconds": 0.0},
                       {"window_seconds": 2.0, "overlap_seconds": 1.5}):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, "Chunk-Zeitparameter|Überlappung"):
                _plan_chunk_starts(600.0, **kwargs)

    def test_maximum_duration_has_bounded_number_of_windows(self):
        from engines.whisper_cpp import _plan_chunk_starts
        starts = _plan_chunk_starts(600.0, window_seconds=1.0, overlap_seconds=0.0, minimum_final_window=1.0)
        self.assertEqual(len(starts), 600)
        self.assertEqual(starts[-1], 599.0)


class WhisperTextAmplificationGuardTests(unittest.TestCase):
    def test_server_word_rejects_oversized_text(self):
        from engines.whisper_cpp import parse_whisper_cpp_full_json
        payload = json.dumps({"language":"en","segments":[{"start":0,"end":1,"words":[{"word":"x"*4097,"start":0.1,"end":0.2}]}]})
        with self.assertRaisesRegex(ValueError, "4096 Zeichen"):
            parse_whisper_cpp_full_json(payload, "en")

    def test_cli_token_rejects_oversized_text_before_word_assembly(self):
        from engines.whisper_cpp import parse_whisper_cpp_full_json
        payload = json.dumps({"transcription":[{"tokens":[{"text":"x"*4097,"offsets":{"from":100,"to":200}}]}]})
        with self.assertRaisesRegex(ValueError, "4096 Zeichen"):
            parse_whisper_cpp_full_json(payload, "en")

    def test_many_tokens_cannot_amplify_one_word_beyond_assembly_cap(self):
        from engines.whisper_cpp import parse_whisper_cpp_full_json
        tokens = [{"text":"x"*1024,"offsets":{"from":100,"to":200}} for _ in range(9)]
        payload = json.dumps({"transcription":[{"tokens":tokens}]})
        with self.assertRaisesRegex(ValueError, "8192-Zeichen-Limit"):
            parse_whisper_cpp_full_json(payload, "en")


class WhisperOverlapLexicalIdentityTests(unittest.TestCase):
    def test_overlap_key_keeps_contractions_distinct_but_ignores_edge_punctuation(self):
        from engines.whisper_cpp import _overlap_word_key
        self.assertNotEqual(_overlap_word_key("we're"), _overlap_word_key("were"))
        self.assertEqual(_overlap_word_key("we’re"), _overlap_word_key("we're"))
        self.assertEqual(_overlap_word_key("(Hello!)"), _overlap_word_key("hello"))
        self.assertEqual(_overlap_word_key("CAFÉ"), _overlap_word_key("café"))

class WhisperApostropheVariantOverlapTests(unittest.TestCase):
    def test_curly_and_modifier_apostrophes_preserve_contraction_identity(self):
        from engines.whisper_cpp import _overlap_word_key
        self.assertEqual(_overlap_word_key("we‘re"), _overlap_word_key("we're"))
        self.assertEqual(_overlap_word_key("weʼre"), _overlap_word_key("we're"))
        self.assertEqual(_overlap_word_key("we＇re"), _overlap_word_key("we're"))
        self.assertNotEqual(_overlap_word_key("we‘re"), _overlap_word_key("were"))


class WhisperUnicodeTextNormalizationTests(unittest.TestCase):
    def test_cli_token_word_is_normalized_to_nfc(self):
        payload = json.dumps({"transcription": [{"tokens": [
            {"text": "Cafe\u0301", "offsets": {"from": 100, "to": 500}},
        ]}]})
        result = parse_whisper_cpp_full_json(payload, "fr")
        self.assertEqual(result.words[0].text, "Café")

    def test_server_verbose_json_word_is_normalized_to_nfc(self):
        payload = json.dumps({"language": "fr", "segments": [{
            "start": 0.0, "end": 1.0,
            "words": [{"word": "Cafe\u0301", "start": 0.1, "end": 0.5}],
        }]})
        result = parse_whisper_cpp_full_json(payload, "en")
        self.assertEqual(result.words[0].text, "Café")
        self.assertEqual(result.language, "fr")

class WhisperCliServerDifferentialFixtures(unittest.TestCase):
    def test_equivalent_cli_milliseconds_and_server_seconds_normalize_identically(self):
        cli = {"transcription": [{"tokens": [
            {"text": " Hallo", "offsets": {"from": 1250, "to": 1600}, "p": 0.9},
            {"text": " [_EOT_]", "offsets": {"from": 1600, "to": 1600}, "p": 1.0}]}]}
        server = {"language": "de", "segments": [{"start": 1.0, "end": 1.8,
            "words": [{"word": "Hallo", "start": 1.25, "end": 1.6, "probability": 0.9}]}]}
        a, b = parse_whisper_cpp_full_json(json.dumps(cli), "de"), parse_whisper_cpp_full_json(json.dumps(server), "de")
        self.assertEqual([w.text for w in a.words], [w.text for w in b.words])
        self.assertAlmostEqual(a.words[0].start_seconds, b.words[0].start_seconds)
        self.assertAlmostEqual(a.words[0].end_seconds, b.words[0].end_seconds)
        self.assertEqual(a.language, b.language)

    def test_locale_decimal_comma_and_missing_timestamp_fields_fail_closed(self):
        payloads = (
            {"segments": [{"words": [{"word": "locale", "start": "1,25", "end": "1,60"}]}]},
            {"segments": [{"words": [{"word": "missing-start", "end": 1.6}]}]},
            {"segments": [{"words": [{"word": "missing-end", "start": 1.25}]}]},
        )
        for payload in payloads:
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                parse_whisper_cpp_full_json(json.dumps(payload), "de")


class WhisperNestedMalformedAndUnicodeDifferentialTests(unittest.TestCase):
    def test_deeply_nested_malformed_server_json_fails_as_controlled_value_error(self):
        payload = '{"segments":' + ("[" * 1200) + '{"words":[]}' + ("]" * 1200) + "}"
        with self.assertRaisesRegex(ValueError, "gültiges JSON"):
            parse_whisper_cpp_full_json(payload, "en")

    def test_duplicate_keys_nested_in_server_word_object_are_rejected(self):
        payload = '{"segments":[{"start":0,"end":1,"words":[{"word":"a","start":0.1,"start":0.2,"end":0.3}]}]}'
        with self.assertRaisesRegex(ValueError, "doppelte Objekt-Schlüssel"):
            parse_whisper_cpp_full_json(payload, "en")

    def test_cli_and_server_unicode_composed_and_decomposed_forms_are_equivalent(self):
        cli = {"transcription":[{"tokens":[
            {"text":" Café", "offsets":{"from":100,"to":450}},
            {"text":" 東京", "offsets":{"from":500,"to":900}},
        ]}]}
        server = {"language":"fr", "segments":[{"start":0.0,"end":1.0,"words":[
            {"word":"Café","start":0.1,"end":0.45},
            {"word":"東京","start":0.5,"end":0.9},
        ]}]}
        cli_result = parse_whisper_cpp_full_json(json.dumps(cli, ensure_ascii=False), "fr")
        server_result = parse_whisper_cpp_full_json(json.dumps(server, ensure_ascii=False), "en")
        self.assertEqual([word.text for word in cli_result.words], [word.text for word in server_result.words])
        self.assertEqual([word.text for word in cli_result.words], ["Café", "東京"])
        self.assertEqual([(word.start_seconds, word.end_seconds) for word in cli_result.words],
                         [(word.start_seconds, word.end_seconds) for word in server_result.words])
        self.assertEqual(cli_result.language, server_result.language)


class WhisperUnicodeScalarRegressionTests(unittest.TestCase):
    def test_cli_json_rejects_escaped_lone_surrogate_in_token_text(self):
        payload = r'{"transcription":[{"tokens":[{"text":" \ud800","offsets":{"from":1,"to":2}}]}]}'
        with self.assertRaisesRegex(ValueError, "Unicode-Surrogate"):
            parse_whisper_cpp_full_json(payload, "en")

    def test_server_json_rejects_escaped_lone_surrogate_in_word_text(self):
        payload = r'{"segments":[{"start":0,"end":1,"words":[{"word":"\ud800","start":0.1,"end":0.2}]}]}'
        with self.assertRaisesRegex(ValueError, "Unicode-Surrogate"):
            parse_whisper_cpp_full_json(payload, "en")

    def test_valid_surrogate_pair_is_accepted_and_normalized(self):
        payload = r'{"transcription":[{"tokens":[{"text":" \ud83d\ude00","offsets":{"from":100,"to":300}}]}]}'
        result = parse_whisper_cpp_full_json(payload, "en")
        self.assertEqual(result.words[0].text, "😀")


class WhisperBoundedJSONFileTests(unittest.TestCase):
    def test_reads_json_with_a_single_bounded_read(self):
        from engines.whisper_cpp import _read_whisper_json_bounded
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "chunk.json"
            path.write_text('{"transcription":[]}', encoding="utf-8")
            self.assertEqual(_read_whisper_json_bounded(path), '{"transcription":[]}')

    def test_rejects_file_over_limit(self):
        from engines.whisper_cpp import _read_whisper_json_bounded
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "chunk.json"
            path.write_bytes(b"x" * 17)
            with self.assertRaisesRegex(RuntimeError, "zu groß"):
                _read_whisper_json_bounded(path, limit=16)

    def test_rejects_invalid_utf8_as_controlled_runtime_error(self):
        from engines.whisper_cpp import _read_whisper_json_bounded
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "chunk.json"
            path.write_bytes(b'{"x":"' + bytes([255]) + b'"}')
            with self.assertRaisesRegex(RuntimeError, "UTF-8"):
                _read_whisper_json_bounded(path)


class WhisperLongTranscriptResourceTests(unittest.TestCase):
    def test_total_cue_budget_exceeds_per_chunk_limit_but_stays_bounded(self):
        from engines.whisper_cpp import (
            MAX_TOTAL_WORD_CUES, MAX_WORD_CUES, _validate_total_word_cues,
        )
        self.assertGreater(MAX_TOTAL_WORD_CUES, MAX_WORD_CUES)
        ordinary_long_transcript = [None] * (MAX_WORD_CUES + 1)
        _validate_total_word_cues(ordinary_long_transcript)
        with self.assertRaisesRegex(ValueError, "Gesamtausgabe"):
            _validate_total_word_cues([None] * (MAX_TOTAL_WORD_CUES + 1))

    def test_total_cue_budget_accepts_exact_limit(self):
        from engines.whisper_cpp import MAX_TOTAL_WORD_CUES, _validate_total_word_cues
        _validate_total_word_cues([None] * MAX_TOTAL_WORD_CUES)


class WhisperPrimaryVideoStreamSelectionTests(unittest.TestCase):
    def test_attached_cover_art_is_ignored_when_selecting_video_duration(self):
        from engines.whisper_cpp import _select_primary_video_stream
        cover = {
            "codec_type": "video",
            "duration": "0.04",
            "disposition": {"attached_pic": 1},
        }
        motion = {
            "codec_type": "video",
            "duration": "12.0",
            "disposition": {"attached_pic": 0},
        }
        audio = {"codec_type": "audio", "duration": "12.0"}
        self.assertIs(_select_primary_video_stream([cover, audio, motion]), motion)

    def test_ambiguous_multiple_motion_video_streams_fail_closed(self):
        from engines.whisper_cpp import _select_primary_video_stream
        streams = [
            {"codec_type": "video", "disposition": {"attached_pic": 0}},
            {"codec_type": "video", "disposition": {"attached_pic": 0}},
        ]
        with self.assertRaisesRegex(ValueError, "genau eine aktive Bildspur"):
            _select_primary_video_stream(streams)

    def test_missing_motion_video_stream_fails_closed(self):
        from engines.whisper_cpp import _select_primary_video_stream
        with self.assertRaisesRegex(ValueError, "genau eine aktive Bildspur"):
            _select_primary_video_stream([
                {"codec_type": "video", "disposition": {"attached_pic": 1}},
            ])

    def test_missing_cover_art_disposition_fails_closed(self):
        from engines.whisper_cpp import _select_primary_video_stream
        with self.assertRaisesRegex(ValueError, "keine prüfbare Streamdisposition"):
            _select_primary_video_stream([
                {"codec_type": "video", "duration": "12.0"},
            ])

    def test_malformed_cover_art_disposition_is_rejected(self):
        from engines.whisper_cpp import _select_primary_video_stream
        with self.assertRaisesRegex(ValueError, "Cover-Art-Disposition"):
            _select_primary_video_stream([
                {"codec_type": "video", "disposition": {"attached_pic": True}},
            ])


class WhisperChunkCueResourceBoundTests(unittest.TestCase):
    def test_chunk_bounds_reject_non_sequences_and_more_than_maximum_cues(self):
        from engines.whisper_cpp import MAX_WORD_CUES, _validate_chunk_word_bounds
        for words in (None, "not-a-word-list", iter(())):
            with self.subTest(words=type(words).__name__), self.assertRaisesRegex(ValueError, "Wort-Cues"):
                _validate_chunk_word_bounds(words, 2.0)
        excessive = tuple(RecognizedWord("word", i * 0.1, i * 0.1 + 0.05)
                          for i in range(MAX_WORD_CUES + 1))
        with self.assertRaisesRegex(ValueError, "500 Wort-Cues"):
            _validate_chunk_word_bounds(excessive, 120.0)

    def test_chunk_bounds_accept_exactly_maximum_cue_count(self):
        from engines.whisper_cpp import MAX_WORD_CUES, _validate_chunk_word_bounds
        words = tuple(RecognizedWord("word", i * 0.1, i * 0.1 + 0.05)
                      for i in range(MAX_WORD_CUES))
        _validate_chunk_word_bounds(words, 120.0)


class WhisperSilentChunkRegressionTests(unittest.TestCase):
    def test_silent_chunk_can_be_represented_without_weakening_default_parser(self):
        payload = json.dumps({"result": {"language": "en"}, "transcription": [{"tokens": []}]})
        with self.assertRaisesRegex(ValueError, "keine verwertbaren Wortzeitmarken"):
            parse_whisper_cpp_full_json(payload, "en")
        result = parse_whisper_cpp_full_json(payload, "en", allow_empty=True)
        self.assertEqual(result.words, ())
        self.assertEqual(result.language, "en")


class WhisperVeryShortWordRegressionTests(unittest.TestCase):
    def test_one_character_words_keep_distinct_millisecond_boundaries(self):
        payload = json.dumps({"transcription": [{"tokens": [
            {"text": " a", "offsets": {"from": 100, "to": 110}},
            {"text": " I", "offsets": {"from": 120, "to": 132}},
            {"text": " x!", "offsets": {"from": 140, "to": 155}},
        ]}]})
        result = parse_whisper_cpp_full_json(payload, "en")
        self.assertEqual([word.text for word in result.words], ["a", "I", "x!"])
        self.assertEqual(
            [(word.start_seconds, word.end_seconds) for word in result.words],
            [(0.1, 0.11), (0.12, 0.132), (0.14, 0.155)],
        )


if __name__ == "__main__":
    unittest.main()
