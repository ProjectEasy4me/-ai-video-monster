import asyncio
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from engines import processor
from engines.errors import PermanentJobError


async def _fake_agnes_generation(**kwargs):
    output = Path(kwargs["output_path"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(b"mock-generated-video")
    return str(output)


class ProcessorCleanupTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        # These tests mock the provider and verify request validation, not
        # whether paid generation is enabled in the production environment.
        self._paid_generation_env = patch.dict(
            os.environ, {"AGNES_ALLOW_PAID": "true"}
        )
        self._paid_generation_env.start()

    def tearDown(self):
        self._paid_generation_env.stop()

    async def test_partial_local_output_is_removed_when_render_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "input.mp4"
            source.write_bytes(b"input")
            processor.OUTPUT_DIR = Path(directory) / "out"

            async def failed_render(**kwargs):
                Path(kwargs["output_path"]).write_bytes(b"partial")
                return {"success": False, "error": "simulated failure"}

            metadata = {
                "streams": [{"codec_type": "video", "width": 640, "height": 480}],
                "format": {"duration": "30.0"},
            }
            with patch.object(
                processor, "probe_video", return_value=metadata
            ), patch.object(
                processor, "render_video", side_effect=failed_render
            ):
                with self.assertRaises(RuntimeError):
                    await processor.process_video_job({
                        "id": "local-fail",
                        "prompt": "Schwarz-Weiß",
                        "input_path": str(source),
                    })

            self.assertEqual(list(processor.OUTPUT_DIR.glob("*.mp4")), [])

    async def test_renderer_requires_exact_success_boolean(self):
        for render_result in (
            None,
            [],
            {"success": "true", "metadata": {"streams": [{"codec_type": "video"}]}},
            {"success": 1, "metadata": {"streams": [{"codec_type": "video"}]}},
        ):
            with self.subTest(render_result=render_result):
                with tempfile.TemporaryDirectory() as directory:
                    source = Path(directory) / "input.mp4"
                    source.write_bytes(b"input")
                    processor.OUTPUT_DIR = Path(directory) / "out"
                    metadata = {
                        "streams": [{"codec_type": "video", "width": 640, "height": 480}],
                        "format": {"duration": "30.0"},
                    }
                    async def fake_render(**kwargs):
                        Path(kwargs["output_path"]).write_bytes(b"partial")
                        return render_result
                    with patch.object(processor, "probe_video", return_value=metadata), patch.object(
                        processor, "render_video", side_effect=fake_render
                    ):
                        with self.assertRaises(RuntimeError):
                            await processor.process_video_job({
                                "id": "invalid-render-result",
                                "prompt": "Schwarz-Weiß",
                                "input_path": str(source),
                            })
                    self.assertEqual(list(processor.OUTPUT_DIR.glob("*.mp4")), [])

    async def test_symlink_input_is_rejected_before_probe(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "real.mp4"
            link = root / "linked.mp4"
            source.write_bytes(b"input")
            try:
                link.symlink_to(source)
            except (OSError, NotImplementedError):
                self.skipTest("Symlinks are not supported")
            with patch.object(processor, "probe_video") as probe:
                with self.assertRaisesRegex(
                    PermanentJobError, "Symbolische Links"
                ):
                    await processor.process_video_job({
                        "id": "symlink-input",
                        "prompt": "Schwarz-Weiß",
                        "input_path": str(link),
                    })
                probe.assert_not_awaited()

    async def test_corrupt_input_is_rejected_before_render(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "corrupt.mp4"
            source.write_bytes(b"not-a-video")
            processor.OUTPUT_DIR = Path(directory) / "out"
            with patch.object(processor, "probe_video", side_effect=RuntimeError("bad media")):
                with self.assertRaises(PermanentJobError):
                    await processor.process_video_job({
                        "id": "corrupt-input",
                        "prompt": "Schwarz-Weiß",
                        "input_path": str(source),
                    })

    async def test_oversized_dimensions_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "huge.mp4"
            source.write_bytes(b"input")
            metadata = {
                "streams": [{"codec_type": "video", "width": 7680, "height": 4322}],
                "format": {"duration": "30"},
            }
            with patch.object(processor, "probe_video", return_value=metadata):
                with self.assertRaisesRegex(PermanentJobError, "Dimensionen"):
                    await processor.process_video_job({
                        "id": "huge-input",
                        "prompt": "Schwarz-Weiß",
                        "input_path": str(source),
                    })

    async def test_audio_edit_is_rejected_when_source_has_no_audio_stream(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "silent.mp4"
            source.write_bytes(b"input")
            metadata = {
                "streams": [{"codec_type": "video", "width": 640, "height": 480}],
                "format": {"duration": "30"},
            }
            with patch.object(processor, "probe_video", return_value=metadata), patch.object(
                processor, "render_video"
            ) as render:
                with self.assertRaisesRegex(PermanentJobError, "keine."):
                    await processor.process_video_job({
                        "id": "silent-audio-edit",
                        "prompt": "Ton normalisieren",
                        "input_path": str(source),
                    })
                render.assert_not_awaited()
    async def test_keep_last_seconds_resolves_using_source_duration(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "last-seconds.mp4"
            source.write_bytes(b"input")
            processor.OUTPUT_DIR = Path(directory) / "out"
            metadata = {
                "streams": [{"codec_type": "video", "width": 640, "height": 480}],
                "format": {"duration": "30"},
            }
            captured = {}

            async def fake_render(**kwargs):
                captured.update(kwargs)
                Path(kwargs["output_path"]).write_bytes(b"rendered")
                return {"success": True, "metadata": {"streams": [{"codec_type": "video"}]}}

            with patch.object(processor, "probe_video", return_value=metadata), patch.object(
                processor, "render_video", side_effect=fake_render
            ):
                output = await processor.process_video_job({
                    "id": "keep-last-eight",
                    "prompt": "Behalte die letzten 8 Sekunden",
                    "input_path": str(source),
                })
            self.assertEqual(captured["trim_start_seconds"], 22.0)
            self.assertEqual(captured["trim_end_seconds"], 30.0)
            self.assertTrue(Path(output).is_file())

    async def test_keep_last_seconds_longer_than_source_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "short.mp4"
            source.write_bytes(b"input")
            metadata = {
                "streams": [{"codec_type": "video", "width": 640, "height": 480}],
                "format": {"duration": "5"},
            }
            with patch.object(processor, "probe_video", return_value=metadata), patch.object(
                processor, "render_video"
            ) as render:
                with self.assertRaisesRegex(PermanentJobError, "länger als das Eingabevideo"):
                    await processor.process_video_job({
                        "id": "keep-last-eight-too-long",
                        "prompt": "Behalte die letzten 8 Sekunden",
                        "input_path": str(source),
                    })
                render.assert_not_awaited()

    async def test_reverse_playback_accepts_silent_source(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "silent-reverse.mp4"
            source.write_bytes(b"input")
            processor.OUTPUT_DIR = Path(directory) / "out"
            metadata = {
                "streams": [{"codec_type": "video", "width": 640, "height": 480}],
                "format": {"duration": "30"},
            }

            async def render_silent(**kwargs):
                Path(kwargs["output_path"]).write_bytes(b"rendered")
                self.assertIn("reverse", kwargs["video_filters"])
                self.assertEqual(kwargs["audio_filters"], [])
                return {"success": True, "metadata": {"streams": [{"codec_type": "video"}]}}

            with patch.object(processor, "probe_video", return_value=metadata), patch.object(
                processor, "render_video", side_effect=render_silent
            ):
                output = await processor.process_video_job({
                    "id": "silent-reverse",
                    "prompt": "Video rückwärts abspielen",
                    "input_path": str(source),
                })
            self.assertTrue(Path(output).is_file())

    def test_primary_video_stream_ignores_attached_cover_art(self):
        metadata = {
            "streams": [
                {"codec_type": "video", "width": 640, "height": 480},
                {
                    "codec_type": "video",
                    "width": 600,
                    "height": 600,
                    "disposition": {"attached_pic": 1},
                },
            ],
        }
        selected = processor._select_primary_video_stream(metadata)
        self.assertEqual((selected["width"], selected["height"]), (640, 480))

    def test_active_video_streams_ignore_attached_cover_art_variants(self):
        metadata = {
            "streams": [
                {"codec_type": "video", "width": 1280, "height": 720},
                {
                    "codec_type": "video",
                    "width": 600,
                    "height": 600,
                    "disposition": {"attached_pic": 1},
                },
                {
                    "codec_type": "video",
                    "width": 600,
                    "height": 600,
                    "disposition": {"attached_pic": "1"},
                },
                {
                    "codec_type": "video",
                    "width": 600,
                    "height": 600,
                    "disposition": {"attached_pic": True},
                },
            ],
        }
        active = processor._active_video_streams(metadata)
        self.assertEqual(len(active), 1)
        self.assertEqual((active[0]["width"], active[0]["height"]), (1280, 720))

    def test_primary_video_stream_rejects_ambiguous_active_streams(self):
        metadata = {
            "streams": [
                {"codec_type": "video", "width": 1920, "height": 1080},
                {"codec_type": "video", "width": 1280, "height": 720},
            ],
        }
        with self.assertRaisesRegex(PermanentJobError, "mehrere aktive Videostreams"):
            processor._select_primary_video_stream(metadata)

    def test_primary_video_stream_rejects_missing_video(self):
        with self.assertRaisesRegex(PermanentJobError, "keinen Videostream"):
            processor._select_primary_video_stream({
                "streams": [{"codec_type": "audio"}],
            })

    def test_input_metadata_validation_rejects_malformed_probe_results(self):
        for metadata in (
            None,
            [],
            "invalid",
            {"streams": None, "format": {}},
            {"streams": [None], "format": {}},
            {"streams": [{"codec_type": 1}], "format": {}},
            {"streams": [], "format": None},
            {"streams": [], "format": []},
        ):
            with self.subTest(metadata=metadata):
                with self.assertRaises(PermanentJobError):
                    processor._validate_input_metadata(metadata)

    def test_generated_video_duration_must_be_finite_positive_and_bounded(self):
        valid = {"format": {"duration": "8.5"}}
        self.assertEqual(processor._validate_generated_video_duration(valid), 8.5)

        for metadata in (
            {"format": []},
            {},
            {"format": {}},
            {"format": {"duration": None}},
            {"format": {"duration": True}},
            {"format": {"duration": "nan"}},
            {"format": {"duration": "inf"}},
            {"format": {"duration": "unknown"}},
            {"format": {"duration": "0"}},
            {"format": {"duration": "-1"}},
            {"format": {"duration": "601"}},
        ):
            with self.subTest(metadata=metadata):
                with self.assertRaisesRegex(RuntimeError, "gültige Videodauer"):
                    processor._validate_generated_video_duration(metadata)

    def test_input_metadata_validation_accepts_valid_probe_results(self):
        metadata = {
            "streams": [{"codec_type": "video", "width": 640, "height": 480}],
            "format": {"duration": "10"},
        }
        self.assertIs(processor._validate_input_metadata(metadata), metadata)

    def test_output_audio_is_required_when_source_audio_should_be_kept(self):
        metadata = {"streams": [{"codec_type": "video"}, {"codec_type": "audio"}]}
        processor._validate_output_audio(metadata, expected_audio=True)

    def test_missing_output_audio_is_rejected_when_source_audio_should_be_kept(self):
        metadata = {"streams": [{"codec_type": "video"}]}
        with self.assertRaisesRegex(RuntimeError, "Audiospur fehlt"):
            processor._validate_output_audio(metadata, expected_audio=True)

    def test_output_audio_is_rejected_when_audio_removal_was_requested(self):
        metadata = {"streams": [{"codec_type": "video"}, {"codec_type": "audio"}]}
        with self.assertRaisesRegex(RuntimeError, "unerwartet eine Audiospur"):
            processor._validate_output_audio(metadata, expected_audio=False)

    def test_output_audio_validation_rejects_non_dict_metadata(self):
        for metadata in (None, [], "invalid"):
            with self.subTest(metadata=metadata):
                with self.assertRaisesRegex(RuntimeError, "Ausgabemetadaten"):
                    processor._validate_output_audio(metadata, expected_audio=False)

    def test_output_audio_validation_rejects_invalid_stream_shapes(self):
        invalid_metadata = (
            {"streams": None},
            {"streams": {}},
            {"streams": [None]},
            {"streams": ["audio"]},
            {"streams": [{"codec_type": 1}]},
        )
        for metadata in invalid_metadata:
            with self.subTest(metadata=metadata):
                with self.assertRaisesRegex(RuntimeError, "Audio-/Videostreams"):
                    processor._validate_output_audio(metadata, expected_audio=False)

    def test_silent_output_is_valid_when_no_audio_is_expected(self):
        metadata = {"streams": [{"codec_type": "video"}]}
        processor._validate_output_audio(metadata, expected_audio=False)
    async def test_processor_rejects_output_when_source_audio_was_lost(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "audio.mp4"
            source.write_bytes(b"input")
            processor.OUTPUT_DIR = Path(directory) / "out"
            input_metadata = {
                "streams": [
                    {"codec_type": "video", "width": 640, "height": 480},
                    {"codec_type": "audio"},
                ],
                "format": {"duration": "30"},
            }
            async def render_without_audio(**kwargs):
                Path(kwargs["output_path"]).write_bytes(b"rendered")
                return {"success": True, "metadata": {"streams": [{"codec_type": "video"}]}}
            with patch.object(processor, "probe_video", return_value=input_metadata), patch.object(
                processor, "render_video", side_effect=render_without_audio
            ):
                with self.assertRaisesRegex(RuntimeError, "Audiospur fehlt"):
                    await processor.process_video_job({
                        "id": "lost-audio",
                        "prompt": "Schwarz-Weiß",
                        "input_path": str(source),
                    })
            self.assertEqual(list(processor.OUTPUT_DIR.glob("*.mp4")), [])

    async def test_processor_rejects_audio_that_should_have_been_removed(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "audio.mp4"
            source.write_bytes(b"input")
            processor.OUTPUT_DIR = Path(directory) / "out"
            input_metadata = {
                "streams": [
                    {"codec_type": "video", "width": 640, "height": 480},
                    {"codec_type": "audio"},
                ],
                "format": {"duration": "30"},
            }
            async def render_with_audio(**kwargs):
                Path(kwargs["output_path"]).write_bytes(b"rendered")
                return {"success": True, "metadata": {"streams": [
                    {"codec_type": "video"}, {"codec_type": "audio"}
                ]}}
            with patch.object(processor, "probe_video", return_value=input_metadata), patch.object(
                processor, "render_video", side_effect=render_with_audio
            ):
                with self.assertRaisesRegex(RuntimeError, "unerwartet eine Audiospur"):
                    await processor.process_video_job({
                        "id": "audio-not-removed",
                        "prompt": "Ton entfernen",
                        "input_path": str(source),
                    })
            self.assertEqual(list(processor.OUTPUT_DIR.glob("*.mp4")), [])
    async def test_processor_rejects_malformed_output_stream_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "input.mp4"
            source.write_bytes(b"input")
            processor.OUTPUT_DIR = Path(directory) / "out"
            metadata = {
                "streams": [{"codec_type": "video", "width": 640, "height": 480}],
                "format": {"duration": "10"},
            }

            async def malformed_render(**kwargs):
                Path(kwargs["output_path"]).write_bytes(b"rendered")
                return {"success": True, "metadata": {"streams": [None]}}

            with patch.object(processor, "probe_video", return_value=metadata), patch.object(
                processor, "render_video", side_effect=malformed_render
            ):
                with self.assertRaisesRegex(RuntimeError, "ungültige Audio-/Videostreams"):
                    await processor.process_video_job({
                        "id": "malformed-output-streams",
                        "prompt": "Schwarz-Weiß",
                        "input_path": str(source),
                    })
            self.assertEqual(list((Path(directory) / "out").glob("*.mp4")), [])

    async def test_processor_rejects_missing_output_stream_list(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "input.mp4"
            source.write_bytes(b"input")
            processor.OUTPUT_DIR = Path(directory) / "out"
            metadata = {
                "streams": [{"codec_type": "video", "width": 640, "height": 480}],
                "format": {"duration": "10"},
            }

            async def missing_streams_render(**kwargs):
                Path(kwargs["output_path"]).write_bytes(b"rendered")
                return {"success": True, "metadata": {}}

            with patch.object(processor, "probe_video", return_value=metadata), patch.object(
                processor, "render_video", side_effect=missing_streams_render
            ):
                with self.assertRaisesRegex(RuntimeError, "ungültige Audio-/Videostreams"):
                    await processor.process_video_job({
                        "id": "missing-output-streams",
                        "prompt": "Schwarz-Weiß",
                        "input_path": str(source),
                    })
            self.assertEqual(list((Path(directory) / "out").glob("*.mp4")), [])

    async def test_processor_passes_quality_crf_to_renderer(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "input.mp4"
            source.write_bytes(b"input")
            processor.OUTPUT_DIR = Path(directory) / "out"
            metadata = {
                "streams": [{"codec_type": "video", "width": 640, "height": 480}],
                "format": {"duration": "30"},
            }
            captured = {}

            async def fake_render(**kwargs):
                captured.update(kwargs)
                Path(kwargs["output_path"]).write_bytes(b"rendered")
                return {"success": True, "metadata": {"streams": [{"codec_type": "video"}]}}

            with patch.object(processor, "probe_video", return_value=metadata), patch.object(
                processor, "render_video", side_effect=fake_render
            ):
                output = await processor.process_video_job({
                    "id": "quality-profile",
                    "prompt": "Bitte kleinere Datei erstellen",
                    "input_path": str(source),
                })
            self.assertEqual(captured["crf"], 28)
            self.assertTrue(Path(output).is_file())

    async def test_processor_passes_no_crop_fit_mode_to_renderer(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "input.mp4"
            source.write_bytes(b"input")
            processor.OUTPUT_DIR = Path(directory) / "out"
            metadata = {
                "streams": [{"codec_type": "video", "width": 640, "height": 480}],
                "format": {"duration": "30"},
            }
            captured = {}
            async def fake_render(**kwargs):
                captured.update(kwargs)
                Path(kwargs["output_path"]).write_bytes(b"rendered")
                return {"success": True, "metadata": {"streams": [{"codec_type": "video"}]}}
            with patch.object(processor, "probe_video", return_value=metadata), patch.object(
                processor, "render_video", side_effect=fake_render
            ):
                output = await processor.process_video_job({
                    "id": "fit-mode",
                    "prompt": "Schwarz-Weiß und vollständig sichtbar mit weißen Balken einpassen",
                    "input_path": str(source),
                })
            self.assertEqual(captured["fit_mode"], "fit")
            self.assertEqual(captured["pad_color"], "white")
            self.assertTrue(Path(output).is_file())
    async def test_video_over_ten_minutes_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "long.mp4"
            source.write_bytes(b"input")
            metadata = {
                "streams": [{"codec_type": "video", "width": 640, "height": 480}],
                "format": {"duration": "601"},
            }
            with patch.object(processor, "probe_video", return_value=metadata):
                with self.assertRaisesRegex(PermanentJobError, "600 Sekunden"):
                    await processor.process_video_job({
                        "id": "long-input",
                        "prompt": "Schwarz-Weiß",
                        "input_path": str(source),
                    })

    async def test_malformed_duration_strings_are_rejected(self):
        for value in ("NaN", "inf", " 10 ", "1e2", "10 seconds", ""):
            with self.subTest(duration=value):
                with tempfile.TemporaryDirectory() as directory:
                    source = Path(directory) / "malformed-duration.mp4"
                    source.write_bytes(b"input")
                    metadata = {
                        "streams": [{"codec_type": "video", "width": 640, "height": 480}],
                        "format": {"duration": value},
                    }
                    with patch.object(processor, "probe_video", return_value=metadata):
                        with self.assertRaisesRegex(PermanentJobError, "Videodauer"):
                            await processor.process_video_job({
                                "id": "malformed-duration",
                                "prompt": "Schwarz-Weiß",
                                "input_path": str(source),
                            })

    async def test_boolean_duration_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "boolean-duration.mp4"
            source.write_bytes(b"input")
            metadata = {
                "streams": [{"codec_type": "video", "width": 640, "height": 480}],
                "format": {"duration": True},
            }
            with patch.object(processor, "probe_video", return_value=metadata):
                with self.assertRaisesRegex(PermanentJobError, "Videodauer"):
                    await processor.process_video_job({
                        "id": "boolean-duration",
                        "prompt": "Schwarz-Weiß",
                        "input_path": str(source),
                    })

    async def test_overflowing_duration_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "overflow-duration.mp4"
            source.write_bytes(b"input")
            metadata = {
                "streams": [{"codec_type": "video", "width": 640, "height": 480}],
                "format": {"duration": 10 ** 10000},
            }
            with patch.object(processor, "probe_video", return_value=metadata):
                with self.assertRaisesRegex(PermanentJobError, "Videodauer"):
                    await processor.process_video_job({
                        "id": "overflow-duration",
                        "prompt": "Schwarz-Weiß",
                        "input_path": str(source),
                    })

    async def test_boolean_video_dimensions_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "boolean-dimensions.mp4"
            source.write_bytes(b"input")
            metadata = {
                "streams": [{
                    "codec_type": "video",
                    "width": True,
                    "height": 480,
                }],
                "format": {"duration": "10"},
            }
            with patch.object(processor, "probe_video", return_value=metadata):
                with self.assertRaisesRegex(PermanentJobError, "Dimensionen"):
                    await processor.process_video_job({
                        "id": "boolean-dimensions",
                        "prompt": "Schwarz-Weiß",
                        "input_path": str(source),
                    })

    async def test_missing_duration_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "unknown-duration.mp4"
            source.write_bytes(b"input")
            metadata = {
                "streams": [{"codec_type": "video", "width": 640, "height": 480}],
                "format": {},
            }
            with patch.object(processor, "probe_video", return_value=metadata):
                with self.assertRaisesRegex(PermanentJobError, "Videodauer"):
                    await processor.process_video_job({
                        "id": "unknown-duration",
                        "prompt": "Schwarz-Weiß",
                        "input_path": str(source),
                    })

    async def test_t2v_honors_explicit_generation_duration(self):
        for prompt, expected_seconds in (
            ("Erstelle ein Video mit einer Dauer von 4 Sekunden im Format 16:9", 4),
            ("Erstelle ein Video mit einer Dauer von 8 Sekunden im Format 16:9", 8),
            ("Create a video 12 seconds long in 16:9", 12),
        ):
            with self.subTest(prompt=prompt):
                with tempfile.TemporaryDirectory() as directory:
                    processor.OUTPUT_DIR = Path(directory)
                    old_key = os.environ.get("AGNES_API_KEY")
                    os.environ["AGNES_API_KEY"] = "mock-key"
                    try:
                        import engines.agnes_engine as agnes
                        with patch.object(processor, "probe_video", return_value={"streams": [{"codec_type": "video", "width": 1280, "height": 720}], "format": {"duration": "8.0", "format_name": "mp4"}}), patch.object(agnes, "generate_video", side_effect=_fake_agnes_generation) as generate:
                            await processor.process_video_job({
                                "id": "t2v-duration-8",
                                "prompt": prompt,
                                "input_path": "",
                            })
                        self.assertEqual(generate.await_args.kwargs["seconds"], expected_seconds)
                    finally:
                        if old_key is None:
                            os.environ.pop("AGNES_API_KEY", None)
                        else:
                            os.environ["AGNES_API_KEY"] = old_key

    async def test_t2v_recognizes_compact_duration_wording(self):
        for prompt in (
            "Erstelle ein 8-Sekunden-Video im Format 16:9",
            "Create an 8-second video in 16:9",
            "Create a video 8 sec in 16:9",
        ):
            with self.subTest(prompt=prompt):
                with tempfile.TemporaryDirectory() as directory:
                    processor.OUTPUT_DIR = Path(directory)
                    old_key = os.environ.get("AGNES_API_KEY")
                    os.environ["AGNES_API_KEY"] = "mock-key"
                    try:
                        import engines.agnes_engine as agnes
                        with patch.object(processor, "probe_video", return_value={"streams": [{"codec_type": "video", "width": 1280, "height": 720}], "format": {"duration": "8.0", "format_name": "mp4"}}), patch.object(agnes, "generate_video", side_effect=_fake_agnes_generation) as generate:
                            await processor.process_video_job({
                                "id": "t2v-duration-compact",
                                "prompt": prompt,
                                "input_path": "",
                            })
                        self.assertEqual(generate.await_args.kwargs["seconds"], 8)
                    finally:
                        if old_key is None:
                            os.environ.pop("AGNES_API_KEY", None)
                        else:
                            os.environ["AGNES_API_KEY"] = old_key

    async def test_t2v_keeps_12_second_default_without_duration_request(self):
        with tempfile.TemporaryDirectory() as directory:
            processor.OUTPUT_DIR = Path(directory)
            old_key = os.environ.get("AGNES_API_KEY")
            os.environ["AGNES_API_KEY"] = "mock-key"
            try:
                import engines.agnes_engine as agnes
                with patch.object(processor, "probe_video", return_value={"streams": [{"codec_type": "video", "width": 1280, "height": 720}], "format": {"duration": "8.0", "format_name": "mp4"}}), patch.object(agnes, "generate_video", side_effect=_fake_agnes_generation) as generate:
                    await processor.process_video_job({
                        "id": "t2v-duration-default",
                        "prompt": "Ein futuristischer Sportwagen im Format 16:9",
                        "input_path": "",
                    })
                self.assertEqual(generate.await_args.kwargs["seconds"], 12)
            finally:
                if old_key is None:
                    os.environ.pop("AGNES_API_KEY", None)
                else:
                    os.environ["AGNES_API_KEY"] = old_key

    async def test_t2v_rejects_duration_outside_provider_limits(self):
        with tempfile.TemporaryDirectory() as directory:
            processor.OUTPUT_DIR = Path(directory)
            old_key = os.environ.get("AGNES_API_KEY")
            os.environ["AGNES_API_KEY"] = "mock-key"
            try:
                import engines.agnes_engine as agnes
                with patch.object(processor, "probe_video", return_value={"streams": [{"codec_type": "video", "width": 1280, "height": 720}], "format": {"duration": "8.0", "format_name": "mp4"}}), patch.object(agnes, "generate_video") as generate:
                    with self.assertRaisesRegex(PermanentJobError, "4 bis 12 ganzen Sekunden"):
                        await processor.process_video_job({
                            "id": "t2v-duration-15",
                            "prompt": "Erstelle ein 15 Sekunden langes Video im Format 16:9",
                            "input_path": "",
                        })
                    generate.assert_not_awaited()
            finally:
                if old_key is None:
                    os.environ.pop("AGNES_API_KEY", None)
                else:
                    os.environ["AGNES_API_KEY"] = old_key

    async def test_t2v_rejects_minute_based_duration_instead_of_defaulting(self):
        for prompt in (
            "Erstelle ein Video mit einer Dauer von 1 Minute im Format 16:9",
            "Create a 1-minute video in 16:9",
        ):
            with self.subTest(prompt=prompt):
                with tempfile.TemporaryDirectory() as directory:
                    processor.OUTPUT_DIR = Path(directory)
                    old_key = os.environ.get("AGNES_API_KEY")
                    os.environ["AGNES_API_KEY"] = "mock-key"
                    try:
                        import engines.agnes_engine as agnes
                        with patch.object(processor, "probe_video", return_value={"streams": [{"codec_type": "video", "width": 1280, "height": 720}], "format": {"duration": "8.0", "format_name": "mp4"}}), patch.object(agnes, "generate_video") as generate:
                            with self.assertRaisesRegex(PermanentJobError, "4 bis 12 ganzen Sekunden"):
                                await processor.process_video_job({
                                    "id": "t2v-duration-minute",
                                    "prompt": prompt,
                                    "input_path": "",
                                })
                            generate.assert_not_awaited()
                    finally:
                        if old_key is None:
                            os.environ.pop("AGNES_API_KEY", None)
                        else:
                            os.environ["AGNES_API_KEY"] = old_key

    async def test_t2v_rejects_extremely_large_duration_without_overflow(self):
        with tempfile.TemporaryDirectory() as directory:
            processor.OUTPUT_DIR = Path(directory)
            old_key = os.environ.get("AGNES_API_KEY")
            os.environ["AGNES_API_KEY"] = "mock-key"
            try:
                import engines.agnes_engine as agnes
                with patch.object(processor, "probe_video", return_value={"streams": [{"codec_type": "video", "width": 1280, "height": 720}], "format": {"duration": "8.0", "format_name": "mp4"}}), patch.object(agnes, "generate_video") as generate:
                    with self.assertRaisesRegex(PermanentJobError, "4 bis 12 ganzen Sekunden"):
                        await processor.process_video_job({
                            "id": "t2v-duration-huge",
                            "prompt": f"Create a {'9' * 1000}-second video in 16:9",
                            "input_path": "",
                        })
                    generate.assert_not_awaited()
            finally:
                if old_key is None:
                    os.environ.pop("AGNES_API_KEY", None)
                else:
                    os.environ["AGNES_API_KEY"] = old_key

    async def test_t2v_rejects_fractional_second_duration(self):
        with tempfile.TemporaryDirectory() as directory:
            processor.OUTPUT_DIR = Path(directory)
            old_key = os.environ.get("AGNES_API_KEY")
            os.environ["AGNES_API_KEY"] = "mock-key"
            try:
                import engines.agnes_engine as agnes
                with patch.object(processor, "probe_video", return_value={"streams": [{"codec_type": "video", "width": 1280, "height": 720}], "format": {"duration": "8.0", "format_name": "mp4"}}), patch.object(agnes, "generate_video") as generate:
                    with self.assertRaisesRegex(PermanentJobError, "ganzen Sekunden"):
                        await processor.process_video_job({
                            "id": "t2v-duration-fraction",
                            "prompt": "Create a 5.5-second video in 16:9",
                            "input_path": "",
                        })
                    generate.assert_not_awaited()
            finally:
                if old_key is None:
                    os.environ.pop("AGNES_API_KEY", None)
                else:
                    os.environ["AGNES_API_KEY"] = old_key

    async def test_t2v_rejects_conflicting_generation_durations(self):
        with tempfile.TemporaryDirectory() as directory:
            processor.OUTPUT_DIR = Path(directory)
            old_key = os.environ.get("AGNES_API_KEY")
            os.environ["AGNES_API_KEY"] = "mock-key"
            try:
                import engines.agnes_engine as agnes
                with patch.object(processor, "probe_video", return_value={"streams": [{"codec_type": "video", "width": 1280, "height": 720}], "format": {"duration": "8.0", "format_name": "mp4"}}), patch.object(agnes, "generate_video") as generate:
                    with self.assertRaisesRegex(PermanentJobError, "Videodauer"):
                        await processor.process_video_job({
                            "id": "t2v-duration-conflict",
                            "prompt": "Erstelle ein Video mit Dauer 6 Sekunden und Länge 8 Sekunden im Format 16:9",
                            "input_path": "",
                        })
                    generate.assert_not_awaited()
            finally:
                if old_key is None:
                    os.environ.pop("AGNES_API_KEY", None)
                else:
                    os.environ["AGNES_API_KEY"] = old_key

    async def test_t2v_defaults_to_720p_for_vertical_video(self):
        with tempfile.TemporaryDirectory() as directory:
            processor.OUTPUT_DIR = Path(directory)
            old_key = os.environ.get("AGNES_API_KEY")
            os.environ["AGNES_API_KEY"] = "mock-key"
            try:
                import engines.agnes_engine as agnes
                with patch.object(processor, "probe_video", return_value={"streams": [{"codec_type": "video", "width": 720, "height": 1280}], "format": {"duration": "8.0", "format_name": "mp4"}}), patch.object(agnes, "generate_video", side_effect=_fake_agnes_generation) as generate:
                    await processor.process_video_job({
                        "id": "t2v-default-720p",
                        "prompt": "Erstelle ein Video im Hochformat 9:16",
                        "input_path": "",
                    })
                self.assertEqual(generate.await_args.kwargs["size"], "720P")
            finally:
                if old_key is None:
                    os.environ.pop("AGNES_API_KEY", None)
                else:
                    os.environ["AGNES_API_KEY"] = old_key

    async def test_t2v_uses_1080p_when_explicitly_requested(self):
        with tempfile.TemporaryDirectory() as directory:
            processor.OUTPUT_DIR = Path(directory)
            old_key = os.environ.get("AGNES_API_KEY")
            os.environ["AGNES_API_KEY"] = "mock-key"
            try:
                import engines.agnes_engine as agnes
                with patch.object(processor, "probe_video", return_value={"streams": [{"codec_type": "video", "width": 1280, "height": 720}], "format": {"duration": "8.0", "format_name": "mp4"}}), patch.object(agnes, "generate_video", side_effect=_fake_agnes_generation) as generate:
                    await processor.process_video_job({
                        "id": "t2v-1080p",
                        "prompt": "Erstelle ein Video in 16:9 und 1080p",
                        "input_path": "",
                    })
                self.assertEqual(generate.await_args.kwargs["size"], "1080P")
                self.assertEqual(generate.await_args.kwargs["model"], "agnes-video-2.5")
            finally:
                if old_key is None:
                    os.environ.pop("AGNES_API_KEY", None)
                else:
                    os.environ["AGNES_API_KEY"] = old_key

    async def test_t2v_rejects_local_video_filters_instead_of_ignoring_them(self):
        with tempfile.TemporaryDirectory() as directory:
            processor.OUTPUT_DIR = Path(directory)
            old_key = os.environ.get("AGNES_API_KEY")
            os.environ["AGNES_API_KEY"] = "mock-key"
            try:
                import engines.agnes_engine as agnes
                with patch.object(processor, "probe_video", return_value={"streams": [{"codec_type": "video", "width": 1280, "height": 720}], "format": {"duration": "8.0", "format_name": "mp4"}}), patch.object(agnes, "generate_video") as generate:
                    with self.assertRaisesRegex(PermanentJobError, "noch nicht unterstützt"):
                        await processor.process_video_job({
                            "id": "t2v-local-filter",
                            "prompt": "Erstelle ein Schwarz-Weiß-Video im Format 16:9",
                            "input_path": "",
                        })
                    generate.assert_not_awaited()
            finally:
                if old_key is None:
                    os.environ.pop("AGNES_API_KEY", None)
                else:
                    os.environ["AGNES_API_KEY"] = old_key

    async def test_t2v_rejects_local_quality_profiles_instead_of_ignoring_them(self):
        for prompt in (
            "Erstelle ein Video in 16:9 in höchster Qualität",
            "Erstelle ein Video in 16:9 als kleinere Datei",
        ):
            with self.subTest(prompt=prompt):
                with tempfile.TemporaryDirectory() as directory:
                    processor.OUTPUT_DIR = Path(directory)
                    old_key = os.environ.get("AGNES_API_KEY")
                    os.environ["AGNES_API_KEY"] = "mock-key"
                    try:
                        import engines.agnes_engine as agnes
                        with patch.object(processor, "probe_video", return_value={"streams": [{"codec_type": "video", "width": 1280, "height": 720}], "format": {"duration": "8.0", "format_name": "mp4"}}), patch.object(agnes, "generate_video") as generate:
                            with self.assertRaisesRegex(PermanentJobError, "noch nicht unterstützt"):
                                await processor.process_video_job({
                                    "id": "t2v-quality-profile",
                                    "prompt": prompt,
                                    "input_path": "",
                                })
                            generate.assert_not_awaited()
                    finally:
                        if old_key is None:
                            os.environ.pop("AGNES_API_KEY", None)
                        else:
                            os.environ["AGNES_API_KEY"] = old_key

    async def test_t2v_rejects_explicit_fps_instead_of_ignoring_it(self):
        with tempfile.TemporaryDirectory() as directory:
            processor.OUTPUT_DIR = Path(directory)
            old_key = os.environ.get("AGNES_API_KEY")
            os.environ["AGNES_API_KEY"] = "mock-key"
            try:
                import engines.agnes_engine as agnes
                with patch.object(processor, "probe_video", return_value={"streams": [{"codec_type": "video", "width": 1280, "height": 720}], "format": {"duration": "8.0", "format_name": "mp4"}}), patch.object(agnes, "generate_video") as generate:
                    with self.assertRaisesRegex(PermanentJobError, "noch nicht unterstützt"):
                        await processor.process_video_job({
                            "id": "t2v-fps",
                            "prompt": "Erstelle ein Video in 16:9 mit 60 FPS",
                            "input_path": "",
                        })
                    generate.assert_not_awaited()
            finally:
                if old_key is None:
                    os.environ.pop("AGNES_API_KEY", None)
                else:
                    os.environ["AGNES_API_KEY"] = old_key

    async def test_t2v_rejects_speed_edits_instead_of_ignoring_them(self):
        with tempfile.TemporaryDirectory() as directory:
            processor.OUTPUT_DIR = Path(directory)
            old_key = os.environ.get("AGNES_API_KEY")
            os.environ["AGNES_API_KEY"] = "mock-key"
            try:
                import engines.agnes_engine as agnes
                with patch.object(processor, "probe_video", return_value={"streams": [{"codec_type": "video", "width": 1280, "height": 720}], "format": {"duration": "8.0", "format_name": "mp4"}}), patch.object(agnes, "generate_video") as generate:
                    with self.assertRaisesRegex(PermanentJobError, "noch nicht unterstützt"):
                        await processor.process_video_job({
                            "id": "t2v-speed",
                            "prompt": "Erstelle ein Video in 16:9 mit 2x Geschwindigkeit",
                            "input_path": "",
                        })
                    generate.assert_not_awaited()
            finally:
                if old_key is None:
                    os.environ.pop("AGNES_API_KEY", None)
                else:
                    os.environ["AGNES_API_KEY"] = old_key

    async def test_t2v_rejects_conflicting_resolution_requests(self):
        with tempfile.TemporaryDirectory() as directory:
            processor.OUTPUT_DIR = Path(directory)
            old_key = os.environ.get("AGNES_API_KEY")
            os.environ["AGNES_API_KEY"] = "mock-key"
            try:
                import engines.agnes_engine as agnes
                with patch.object(processor, "probe_video", return_value={"streams": [{"codec_type": "video", "width": 1280, "height": 720}], "format": {"duration": "8.0", "format_name": "mp4"}}), patch.object(agnes, "generate_video") as generate:
                    with self.assertRaisesRegex(PermanentJobError, "Widersprüchliche Ausgabeauflösungen"):
                        await processor.process_video_job({
                            "id": "t2v-resolution-conflict",
                            "prompt": "Erstelle ein Video in 720p und 1080p",
                            "input_path": "",
                        })
                    generate.assert_not_awaited()
            finally:
                if old_key is None:
                    os.environ.pop("AGNES_API_KEY", None)
                else:
                    os.environ["AGNES_API_KEY"] = old_key

    async def test_t2v_rejects_unrecognized_explicit_ratio_instead_of_defaulting_to_portrait(self):
        with tempfile.TemporaryDirectory() as directory:
            processor.OUTPUT_DIR = Path(directory)
            old_key = os.environ.get("AGNES_API_KEY")
            os.environ["AGNES_API_KEY"] = "mock-key"
            try:
                import engines.agnes_engine as agnes
                with patch.object(processor, "probe_video", return_value={"streams": [{"codec_type": "video", "width": 1280, "height": 720}], "format": {"duration": "8.0", "format_name": "mp4"}}), patch.object(agnes, "generate_video") as generate:
                    with self.assertRaisesRegex(PermanentJobError, "Seitenverhältnis 5:4 wird derzeit nicht unterstützt"):
                        await processor.process_video_job({
                            "id": "t2v-unrecognized-ratio",
                            "prompt": "Erstelle ein Video im Seitenverhältnis 5:4",
                            "input_path": "",
                        })
                    generate.assert_not_awaited()
            finally:
                if old_key is None:
                    os.environ.pop("AGNES_API_KEY", None)
                else:
                    os.environ["AGNES_API_KEY"] = old_key

    async def test_t2v_rejects_unsupported_aspect_ratio_instead_of_changing_it(self):
        with tempfile.TemporaryDirectory() as directory:
            processor.OUTPUT_DIR = Path(directory)
            old_key = os.environ.get("AGNES_API_KEY")
            os.environ["AGNES_API_KEY"] = "mock-key"
            try:
                import engines.agnes_engine as agnes
                with patch.object(processor, "probe_video", return_value={"streams": [{"codec_type": "video", "width": 1280, "height": 720}], "format": {"duration": "8.0", "format_name": "mp4"}}), patch.object(agnes, "generate_video") as generate:
                    with self.assertRaisesRegex(PermanentJobError, "nur 16:9, 9:16 oder 1:1"):
                        await processor.process_video_job({
                            "id": "t2v-unsupported-ratio",
                            "prompt": "Erstelle ein Video im Instagram Feed Format 4:5",
                            "input_path": "",
                        })
                    generate.assert_not_awaited()
            finally:
                if old_key is None:
                    os.environ.pop("AGNES_API_KEY", None)
                else:
                    os.environ["AGNES_API_KEY"] = old_key

    async def test_invalid_generated_artifact_is_permanent_and_removed(self):
        with tempfile.TemporaryDirectory() as directory:
            processor.OUTPUT_DIR = Path(directory)
            old_key = os.environ.get("AGNES_API_KEY")
            os.environ["AGNES_API_KEY"] = "mock-key"

            async def invalid_generation(**kwargs):
                output = Path(kwargs["output_path"])
                output.write_bytes(b"not-a-valid-video")
                return str(output)

            invalid_metadata = {
                "streams": [{"codec_type": "video", "width": 1280, "height": 720}],
                "format": {"duration": "8.0"},
            }
            try:
                import engines.agnes_engine as agnes
                with patch.object(processor, "probe_video", return_value=invalid_metadata), patch.object(
                    agnes, "generate_video", side_effect=invalid_generation
                ):
                    with self.assertRaisesRegex(
                        PermanentJobError, "nicht automatisch neu generiert"
                    ):
                        await processor.process_video_job({
                            "id": "t2v-invalid-artifact-no-retry",
                            "prompt": "Erstelle ein Video im Querformat 16:9",
                            "input_path": "",
                        })
                self.assertEqual(list(Path(directory).glob("*.mp4")), [])
            finally:
                if old_key is None:
                    os.environ.pop("AGNES_API_KEY", None)
                else:
                    os.environ["AGNES_API_KEY"] = old_key

    async def test_partial_t2v_output_is_removed_when_generation_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            processor.OUTPUT_DIR = Path(directory)
            old_key = os.environ.get("AGNES_API_KEY")
            os.environ["AGNES_API_KEY"] = "mock-key"

            async def failed_generate(**kwargs):
                Path(kwargs["output_path"]).write_bytes(b"partial")
                raise RuntimeError("simulated provider failure")

            try:
                import engines.agnes_engine as agnes
                with patch.object(processor, "probe_video", return_value={"streams": [{"codec_type": "video", "width": 1280, "height": 720}], "format": {"duration": "8.0", "format_name": "mp4"}}), patch.object(agnes, "generate_video", side_effect=failed_generate):
                    with self.assertRaisesRegex(RuntimeError, "simulated provider failure"):
                        await processor.process_video_job({
                            "id": "t2v-fail",
                            "prompt": "Ein Sportwagen im Querformat 16:9",
                            "input_path": "",
                        })
                self.assertEqual(list(Path(directory).glob("*.mp4")), [])
            finally:
                if old_key is None:
                    os.environ.pop("AGNES_API_KEY", None)
                else:
                    os.environ["AGNES_API_KEY"] = old_key


    async def test_t2v_rejects_multiple_video_streams_and_cleans_output(self):
        with tempfile.TemporaryDirectory() as directory:
            processor.OUTPUT_DIR = Path(directory)
            old_key = os.environ.get("AGNES_API_KEY")
            old_paid = os.environ.get("AGNES_ALLOW_PAID")
            os.environ["AGNES_API_KEY"] = "mock-key"
            os.environ["AGNES_ALLOW_PAID"] = "true"

            async def fake_generation(**kwargs):
                output = Path(kwargs["output_path"])
                output.write_bytes(b"mock-generated-video")
                return str(output)

            metadata = {
                "streams": [
                    {"codec_type": "video", "width": 1280, "height": 720},
                    {"codec_type": "video", "width": 1280, "height": 720},
                ],
                "format": {"duration": "8.0", "format_name": "mp4"},
            }
            try:
                import engines.agnes_engine as agnes
                with patch.object(processor, "probe_video", return_value=metadata), patch.object(
                    agnes, "generate_video", side_effect=fake_generation
                ):
                    with self.assertRaisesRegex(RuntimeError, "unerwartete Anzahl"):
                        await processor.process_video_job({
                            "id": "t2v-multiple-video-streams",
                            "prompt": "Erstelle ein Video im Querformat 16:9",
                            "input_path": "",
                        })
                self.assertEqual(list(Path(directory).glob("*.mp4")), [])
            finally:
                if old_key is None:
                    os.environ.pop("AGNES_API_KEY", None)
                else:
                    os.environ["AGNES_API_KEY"] = old_key
                if old_paid is None:
                    os.environ.pop("AGNES_ALLOW_PAID", None)
                else:
                    os.environ["AGNES_ALLOW_PAID"] = old_paid


    def test_generated_video_aspect_ratio_validation_accepts_supported_geometry(self):
        for width, height, ratio in (
            (1280, 720, "16:9"),
            (720, 1280, "9:16"),
            (720, 720, "1:1"),
            (1920, 1080, "16:9"),
            (1080, 1920, "9:16"),
        ):
            with self.subTest(width=width, height=height, ratio=ratio):
                processor._validate_generated_video_aspect_ratio(width, height, ratio)

    def test_generated_video_aspect_ratio_validation_rejects_mismatch_and_invalid_target(self):
        for width, height, ratio in (
            (1280, 720, "9:16"),
            (720, 1280, "16:9"),
            (1280, 720, "1:1"),
            (1280, 720, "4:5"),
        ):
            with self.subTest(width=width, height=height, ratio=ratio):
                with self.assertRaisesRegex(RuntimeError, "Seitenverhältnis"):
                    processor._validate_generated_video_aspect_ratio(width, height, ratio)

    async def test_t2v_rejects_wrong_aspect_ratio_and_cleans_output(self):
        with tempfile.TemporaryDirectory() as directory:
            processor.OUTPUT_DIR = Path(directory)
            old_key = os.environ.get("AGNES_API_KEY")
            old_paid = os.environ.get("AGNES_ALLOW_PAID")
            os.environ["AGNES_API_KEY"] = "mock-key"
            os.environ["AGNES_ALLOW_PAID"] = "true"

            async def fake_generation(**kwargs):
                output = Path(kwargs["output_path"])
                output.write_bytes(b"mock-generated-video")
                return str(output)

            metadata = {
                "streams": [{"codec_type": "video", "width": 1280, "height": 720}],
                "format": {"duration": "8.0", "format_name": "mp4"},
            }
            try:
                import engines.agnes_engine as agnes
                with patch.object(processor, "probe_video", return_value=metadata), patch.object(
                    agnes, "generate_video", side_effect=fake_generation
                ):
                    with self.assertRaisesRegex(RuntimeError, "falschem Seitenverhältnis"):
                        await processor.process_video_job({
                            "id": "t2v-wrong-aspect-ratio",
                            "prompt": "Erstelle ein Video im Hochformat 9:16",
                            "input_path": "",
                        })
                self.assertEqual(list(Path(directory).glob("*.mp4")), [])
            finally:
                if old_key is None:
                    os.environ.pop("AGNES_API_KEY", None)
                else:
                    os.environ["AGNES_API_KEY"] = old_key
                if old_paid is None:
                    os.environ.pop("AGNES_ALLOW_PAID", None)
                else:
                    os.environ["AGNES_ALLOW_PAID"] = old_paid


    def test_generated_video_frame_rate_validation_accepts_valid_rates(self):
        for rate in ("24/1", "30/1", "24000/1001", "60", 30):
            with self.subTest(rate=rate):
                processor._validate_generated_video_frame_rate(
                    {"avg_frame_rate": rate}
                )

    def test_generated_video_frame_rate_validation_rejects_invalid_rates(self):
        for rate in ("0/0", "0/1", "121/1", "N/A", "nan", float("inf"), True, None):
            with self.subTest(rate=rate):
                with self.assertRaisesRegex(RuntimeError, "Bildrate"):
                    processor._validate_generated_video_frame_rate(
                        {"avg_frame_rate": rate}
                    )

    def test_generated_video_frame_rate_validation_allows_missing_optional_metadata(self):
        processor._validate_generated_video_frame_rate(
            {"codec_type": "video", "width": 1280, "height": 720}
        )

    async def test_t2v_rejects_invalid_frame_rate_and_cleans_output(self):
        with tempfile.TemporaryDirectory() as directory:
            processor.OUTPUT_DIR = Path(directory)
            old_key = os.environ.get("AGNES_API_KEY")
            old_paid = os.environ.get("AGNES_ALLOW_PAID")
            os.environ["AGNES_API_KEY"] = "mock-key"
            os.environ["AGNES_ALLOW_PAID"] = "true"

            async def fake_generation(**kwargs):
                output = Path(kwargs["output_path"])
                output.write_bytes(b"mock-generated-video")
                return str(output)

            metadata = {
                "streams": [{
                    "codec_type": "video",
                    "width": 1280,
                    "height": 720,
                    "avg_frame_rate": "0/0",
                }],
                "format": {"duration": "8.0", "format_name": "mp4"},
            }
            try:
                import engines.agnes_engine as agnes
                with patch.object(processor, "probe_video", return_value=metadata), patch.object(
                    agnes, "generate_video", side_effect=fake_generation
                ):
                    with self.assertRaisesRegex(RuntimeError, "Bildrate"):
                        await processor.process_video_job({
                            "id": "t2v-invalid-frame-rate",
                            "prompt": "Erstelle ein Video im Querformat 16:9",
                            "input_path": "",
                        })
                self.assertEqual(list(Path(directory).glob("*.mp4")), [])
            finally:
                if old_key is None:
                    os.environ.pop("AGNES_API_KEY", None)
                else:
                    os.environ["AGNES_API_KEY"] = old_key
                if old_paid is None:
                    os.environ.pop("AGNES_ALLOW_PAID", None)
                else:
                    os.environ["AGNES_ALLOW_PAID"] = old_paid


if __name__ == "__main__":
    unittest.main()
