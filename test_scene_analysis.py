import asyncio
import tempfile
import shutil
import subprocess
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from engines import scene_analysis


class BlackIntervalTests(unittest.TestCase):
    def test_parses_clamps_and_merges_black_intervals(self):
        log = ("black_start:-1 black_end:1.0 black_duration:2.0\\n"
               "black_start:0.99 black_end:2.0 black_duration:1.01\\n"
               "black_start:4.0 black_end:4.05 black_duration:0.05\\n"
               "black_start:8.0 black_end:12.0 black_duration:4.0")
        self.assertEqual(scene_analysis._parse_black_intervals(log, 10.0), [
            {"start_seconds": 0.0, "end_seconds": 2.0},
            {"start_seconds": 8.0, "end_seconds": 10.0},
        ])

    def test_rejects_interval_when_reported_duration_exceeds_clamped_span(self):
        # A malformed log may claim a long interval although its clamped endpoints
        # cover only 50 ms; use the actual interval as well as FFmpeg's duration.
        log = "black_start:-0.05 black_end:0.05 black_duration:1.0"
        self.assertEqual(scene_analysis._parse_black_intervals(log, 10.0), [])

    def test_rejects_invalid_duration(self):
        for value in (True, 0, float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                scene_analysis._parse_black_intervals("", value)

    def test_cut_plan_skips_mostly_black_scenes(self):
        segments = scene_analysis.build_scene_segments(9.0, [2.0, 6.0])
        plan = scene_analysis.build_tiktok_cut_plan(segments, black_intervals=[
            {"start_seconds": 0.0, "end_seconds": 2.0},
        ])
        self.assertEqual(plan["excluded_black_scenes"], 1)
        self.assertNotIn(1, [item["scene"] for item in plan["selections"]])

    def test_overlapping_black_intervals_are_unioned_before_scene_coverage(self):
        segments = scene_analysis.build_scene_segments(6.0, [3.0])
        plan = scene_analysis.build_tiktok_cut_plan(segments, black_intervals=[
            {"start_seconds": 0.0, "end_seconds": 1.2},
            {"start_seconds": 0.8, "end_seconds": 1.6},
        ])
        # True coverage is 1.6/3 ~= 53%; summing overlaps would falsely yield 67%.
        self.assertEqual(plan["excluded_black_scenes"], 0)
        self.assertIn(1, [item["scene"] for item in plan["selections"]])

    def test_all_black_scenes_fall_back_to_original_order(self):
        segments = scene_analysis.build_scene_segments(6.0, [2.0, 4.0])
        plan = scene_analysis.build_tiktok_cut_plan(segments, black_intervals=[
            {"start_seconds": 0.0, "end_seconds": 6.0},
        ])
        self.assertEqual(plan["excluded_black_scenes"], 0)
        self.assertGreater(plan["scene_count"], 0)

    def test_rejects_invalid_black_intervals(self):
        segments = scene_analysis.build_scene_segments(6.0, [2.0, 4.0])
        for interval in (
            {"start_seconds": True, "end_seconds": 1.0},
            {"start_seconds": 2.0, "end_seconds": 1.0},
            {"start_seconds": float("nan"), "end_seconds": 3.0},
        ):
            with self.subTest(interval=interval), self.assertRaises(ValueError):
                scene_analysis.build_tiktok_cut_plan(segments, black_intervals=[interval])


class VisualSceneMetricTests(unittest.TestCase):
    def test_parses_brightness_saturation_and_motion_samples(self):
        log = """frame:0 pts:0 pts_time:0.000
lavfi.signalstats.YAVG=112
lavfi.signalstats.SATAVG=80
lavfi.signalstats.YDIF=24
frame:1 pts:25 pts_time:1.000
lavfi.signalstats.YAVG=224
lavfi.signalstats.SATAVG=40
lavfi.signalstats.YDIF=12
"""
        self.assertEqual(scene_analysis._parse_visual_samples(log, 3.0), [
            {"timestamp_seconds": 0.0, "brightness": 112.0, "saturation": 80.0, "motion": 24.0},
            {"timestamp_seconds": 1.0, "brightness": 224.0, "saturation": 40.0, "motion": 12.0},
        ])

    def test_visual_motion_and_content_can_change_hook_choice(self):
        segments = scene_analysis.build_scene_segments(9.0, [3.0, 6.0])
        samples = [
            {"timestamp_seconds": 0.5, "brightness": 110, "saturation": 80, "motion": 1},
            {"timestamp_seconds": 3.5, "brightness": 110, "saturation": 80, "motion": 24},
            {"timestamp_seconds": 6.5, "brightness": 20, "saturation": 0, "motion": 0},
        ]
        plan = scene_analysis.build_tiktok_cut_plan(segments, visual_samples=samples)
        self.assertEqual(plan["hook_scene"], 2)
        self.assertGreater(plan["selections"][0]["visual_score"], 0.9)

    def test_tracking_score_contributes_to_tiktok_hook_and_selection(self):
        segments = scene_analysis.build_scene_segments(9.0, [3.0, 6.0])
        vision = [
            {"timestamp_seconds": 0.5, "composition_score": 0.1, "detections": []},
            {"timestamp_seconds": 3.5, "composition_score": 0.1, "detections": [
                {"category": "vehicle", "label": "car", "track_id": "obj-001",
                 "box": [0.2, 0.2, 0.4, 0.4], "speed": 0.3,
                 "tracking_status": "matched", "confidence": 0.95}]},
            {"timestamp_seconds": 6.5, "composition_score": 0.1, "detections": []},
        ]
        plan = scene_analysis.build_tiktok_cut_plan(segments, vision_samples=vision)
        self.assertEqual(plan["hook_scene"], 2)
        selected = next(item for item in plan["selections"] if item["scene"] == 2)
        self.assertGreater(selected["tracking_score"], 0)
        self.assertGreater(selected["motion_score"], 0)
        self.assertIn(selected["motion_pattern"], ("beschleunigend", "konstant"))
        self.assertGreaterEqual(selected["motion_trend_score"], 0)

    def test_positive_reliable_speed_trend_is_explained_in_hook_rationale(self):
        segments = scene_analysis.build_scene_segments(9.0, [3.0, 6.0])
        samples = []
        for timestamp, speed in ((3.5, 0.05), (4.0, 0.12), (4.5, 0.24)):
            samples.append({
                "timestamp_seconds": timestamp, "composition_score": 0.8,
                "detections": [{
                    "category": "vehicle", "label": "car", "track_id": "obj-001",
                    "tracking_status": "matched", "confidence": 0.98,
                    "speed": speed, "box": [0.2, 0.2, 0.4, 0.4],
                }],
            })
        plan = scene_analysis.build_tiktok_cut_plan(segments, vision_samples=samples)
        selected = next(item for item in plan["selections"] if item["scene"] == plan["hook_scene"])
        self.assertEqual(selected["motion_pattern"], "beschleunigend")
        self.assertGreater(selected["motion_trend_score"], 0)
        rationale = scene_analysis.format_tiktok_cut_plan(plan)
        self.assertIn("Trend beschleunigend", rationale)

    def test_visual_samples_must_be_unique_chronological_and_inside_source_duration(self):
        segments = scene_analysis.build_scene_segments(6.0, [3.0])
        base = {"brightness": 80, "saturation": 40, "motion": 10}
        for timestamps in ((1.0, 1.0), (2.0, 1.0), (6.1,)):
            samples = [{"timestamp_seconds": ts, **base} for ts in timestamps]
            with self.subTest(timestamps=timestamps), self.assertRaises(ValueError):
                scene_analysis.build_tiktok_cut_plan(segments, visual_samples=samples)

    def test_vision_samples_must_be_unique_chronological_and_inside_source_duration(self):
        segments = scene_analysis.build_scene_segments(6.0, [3.0])
        base = {"composition_score": 0.5, "detections": []}
        for timestamps in ((1.0, 1.0), (2.0, 1.0), (6.1,)):
            samples = [{"timestamp_seconds": ts, **base} for ts in timestamps]
            with self.subTest(timestamps=timestamps), self.assertRaises(ValueError):
                scene_analysis.build_tiktok_cut_plan(segments, vision_samples=samples)

    def test_rejects_invalid_visual_samples(self):
        segments = scene_analysis.build_scene_segments(6.0, [3.0])
        invalid = {"timestamp_seconds": True, "brightness": 20, "saturation": 20, "motion": 20}
        with self.assertRaises(ValueError):
            scene_analysis.build_tiktok_cut_plan(segments, visual_samples=[invalid])


class SceneTimestampTests(unittest.TestCase):
    def test_extracts_unique_increasing_in_range_timestamps(self):
        log = """
        [Parsed_showinfo_1] n: 1 pts_time:1.250
        [Parsed_showinfo_1] n: 2 pts_time:2.500
        [Parsed_showinfo_1] n: 3 pts_time:2.500
        [Parsed_showinfo_1] n: 4 pts_time:nan
        [Parsed_showinfo_1] n: 5 pts_time:99.000
        [Parsed_showinfo_1] n: 6 pts_time:3.750
        """
        self.assertEqual(
            scene_analysis._parse_scene_timestamps(log, 10.0, 10),
            [1.25, 2.5, 3.75],
        )

    def test_rounded_timestamps_remain_strictly_increasing_and_positive(self):
        log = """
        pts_time:0.0004
        pts_time:0.0012
        pts_time:1.0001
        pts_time:1.0002
        pts_time:1.0011
        """
        self.assertEqual(
            scene_analysis._parse_scene_timestamps(log, 2.0, 10),
            [0.001, 1.0, 1.001],
        )

    def test_respects_scene_limit(self):
        log = "\n".join(f"pts_time:{n}.000" for n in range(1, 6))
        self.assertEqual(
            scene_analysis._parse_scene_timestamps(log, 10.0, 2),
            [1.0, 2.0],
        )


class SceneAnalysisTests(unittest.IsolatedAsyncioTestCase):
    async def test_returns_local_scene_change_report(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "clip.mp4"
            source.write_bytes(b"fixture")
            metadata = {
                "streams": [
                    {"codec_type": "video", "disposition": {"attached_pic": 0}},
                    {"codec_type": "video", "disposition": {"attached_pic": 1}},
                ],
                "format": {"duration": "12.5"},
            }
            with patch.object(
                scene_analysis, "probe_video", new=AsyncMock(return_value=metadata)
            ), patch.object(
                scene_analysis,
                "_run_scene_detection",
                new=AsyncMock(return_value="pts_time:2.000\npts_time:7.250"),
            ) as run, patch.object(
                scene_analysis, "_run_visual_metrics",
                new=AsyncMock(return_value=[{"timestamp_seconds": 1.0, "brightness": 110.0,
                                             "saturation": 50.0, "motion": 10.0}]),
            ) as visual:
                result = await scene_analysis.analyze_scenes(source, threshold=0.4)
            self.assertIn("-nostdin", run.await_args.args[0])
            self.assertEqual(result, {
                "duration_seconds": 12.5,
                "threshold": 0.4,
                "scene_count": 2,
                "scene_changes_seconds": [2.0, 7.25],
                "black_intervals": [],
                "visual_samples": [{"timestamp_seconds": 1.0, "brightness": 110.0,
                                    "saturation": 50.0, "motion": 10.0}],
                "visual_analysis": "ffmpeg_signalstats",
                "vision_samples": [],
                "vision_analysis": "disabled",
                "vision_tracking": "disabled",
                "vision_track_count": 0,
                "tracking_preview": {
                    "scope": "temporary_within_scene_only",
                    "identity_warning": "Keine bestätigte Objekt- oder Personenidentität.",
                    "frame_count": 0, "track_count": 0, "frames": [], "tracks": [],
                },
                "analysis": "ffmpeg_scene_score_blackdetect_signalstats_optional_onnx_vision",
            })
            command = run.await_args.args[0]
            self.assertTrue(any("blackdetect=d=0.12:pix_th=0.10" in item for item in command))
            filter_arg = command[command.index("-vf") + 1]
            self.assertEqual(
                filter_arg,
                "blackdetect=d=0.12:pix_th=0.10,select='gt(scene,0.400)',showinfo",
            )
            self.assertIn("100", command)
            visual.assert_awaited_once()

    async def test_visual_metrics_failure_keeps_scene_detection_available(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "clip.mp4"
            source.write_bytes(b"fixture")
            metadata = {"streams": [{"codec_type": "video"}], "format": {"duration": "8"}}
            with patch.object(scene_analysis, "probe_video", new=AsyncMock(return_value=metadata)), \
                 patch.object(scene_analysis, "_run_scene_detection", new=AsyncMock(return_value="pts_time:2.000")), \
                 patch.object(scene_analysis, "_run_visual_metrics", new=AsyncMock(side_effect=RuntimeError("filter unavailable"))):
                report = await scene_analysis.analyze_scenes(source)
            self.assertEqual(report["scene_changes_seconds"], [2.0])
            self.assertEqual(report["visual_samples"], [])
            self.assertEqual(report["visual_analysis"], "unavailable")

    async def test_visual_metrics_disables_inherited_stdin(self):
        with patch.object(
            scene_analysis, "_run_scene_detection", new=AsyncMock(return_value="")
        ) as run:
            await scene_analysis._run_visual_metrics(Path("clip.mp4"), 8.0, 30.0)
        command = run.await_args.args[0]
        self.assertIn("-nostdin", command)

    async def test_rejects_multiple_active_video_streams_before_ffmpeg(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "clip.mp4"
            source.write_bytes(b"fixture")
            metadata = {
                "streams": [
                    {"codec_type": "video"},
                    {"codec_type": "video"},
                ],
                "format": {"duration": "12"},
            }
            with patch.object(
                scene_analysis, "probe_video", new=AsyncMock(return_value=metadata)
            ), patch.object(scene_analysis, "_run_scene_detection", new=AsyncMock()) as run:
                with self.assertRaisesRegex(ValueError, "genau eine aktive Videospur"):
                    await scene_analysis.analyze_scenes(source)
                run.assert_not_awaited()

    async def test_rejects_duration_over_ten_minutes(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "clip.mp4"
            source.write_bytes(b"fixture")
            metadata = {
                "streams": [{"codec_type": "video"}],
                "format": {"duration": "601"},
            }
            with patch.object(
                scene_analysis, "probe_video", new=AsyncMock(return_value=metadata)
            ), patch.object(scene_analysis, "_run_scene_detection", new=AsyncMock()) as run:
                with self.assertRaisesRegex(ValueError, "maximal 10 Minuten"):
                    await scene_analysis.analyze_scenes(source)
                run.assert_not_awaited()

    async def test_rejects_invalid_threshold_and_scene_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "clip.mp4"
            source.write_bytes(b"fixture")
            for kwargs in ({"threshold": True}, {"threshold": 1.0}, {"max_scenes": 101}):
                with self.subTest(kwargs=kwargs):
                    with self.assertRaises(ValueError):
                        await scene_analysis.analyze_scenes(source, **kwargs)

    async def test_rejects_symlink_before_probe(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "real.mp4"
            link = root / "link.mp4"
            source.write_bytes(b"fixture")
            try:
                link.symlink_to(source)
            except (OSError, NotImplementedError):
                self.skipTest("Symlinks are not supported")
            with patch.object(scene_analysis, "probe_video", new=AsyncMock()) as probe:
                with self.assertRaisesRegex(ValueError, "Symbolische Links"):
                    await scene_analysis.analyze_scenes(link)
                probe.assert_not_awaited()


class SceneSegmentationTests(unittest.TestCase):
    def test_builds_contiguous_chronological_scene_segments(self):
        segments = scene_analysis.build_scene_segments(
            10.0, [2.0, 5.5, 5.52, 9.0]
        )
        self.assertEqual(
            segments,
            [
                {"index": 1, "start_seconds": 0.0, "end_seconds": 2.0, "duration_seconds": 2.0},
                {"index": 2, "start_seconds": 2.0, "end_seconds": 5.5, "duration_seconds": 3.5},
                {"index": 3, "start_seconds": 5.5, "end_seconds": 9.0, "duration_seconds": 3.5},
                {"index": 4, "start_seconds": 9.0, "end_seconds": 10.0, "duration_seconds": 1.0},
            ],
        )

    def test_rejects_non_finite_or_out_of_range_scene_boundaries(self):
        for duration, changes in (
            (float("nan"), []),
            (10.0, [float("inf")]),
            (10.0, [-0.1]),
            (10.0, [10.0]),
            (10.0, [True]),
        ):
            with self.subTest(duration=duration, changes=changes):
                with self.assertRaises(ValueError):
                    scene_analysis.build_scene_segments(duration, changes)

    def test_builds_short_form_timeline_with_hook_and_fast_scene_beats(self):
        segments = scene_analysis.build_scene_segments(9.0, [2.0, 6.0])
        plan = scene_analysis.build_tiktok_cut_plan(segments)
        self.assertEqual(plan["format"], "9:16")
        self.assertEqual(plan["resolution"], "1080x1920")
        self.assertEqual(plan["fps"], 30)
        self.assertEqual(plan["target_duration_seconds"], 6.5)
        self.assertEqual(
            [item["role"] for item in plan["selections"]],
            ["Hook", "Hauptszene", "Abschluss"],
        )
        self.assertEqual(
            [item["duration_seconds"] for item in plan["selections"]],
            [1.5, 2.5, 2.5],
        )

    def test_cut_plan_rejects_overlapping_or_out_of_order_segments(self):
        valid = scene_analysis.build_scene_segments(6.0, [2.0, 4.0])
        overlapping = [dict(valid[0]), dict(valid[1]), dict(valid[2])]
        overlapping[1]["start_seconds"] = 1.5
        with self.assertRaisesRegex(ValueError, "chronologisch"):
            scene_analysis.build_tiktok_cut_plan(overlapping)
        reversed_segments = [dict(valid[1]), dict(valid[0]), dict(valid[2])]
        with self.assertRaisesRegex(ValueError, "chronologisch"):
            scene_analysis.build_tiktok_cut_plan(reversed_segments)

    def test_cut_plan_rejects_duplicate_indices_and_nonfinite_boundaries(self):
        valid = scene_analysis.build_scene_segments(6.0, [2.0, 4.0])
        duplicate = [dict(item) for item in valid]
        duplicate[1]["index"] = duplicate[0]["index"]
        with self.assertRaisesRegex(ValueError, "doppelte"):
            scene_analysis.build_tiktok_cut_plan(duplicate)
        malformed = [dict(item) for item in valid]
        malformed[0]["end_seconds"] = float("nan")
        with self.assertRaisesRegex(ValueError, "ungültig"):
            scene_analysis.build_tiktok_cut_plan(malformed)

    def test_cut_plan_limits_scenes_and_rejects_invalid_limit(self):
        segments = scene_analysis.build_scene_segments(
            20.0, [float(n) for n in range(1, 15)]
        )
        self.assertEqual(
            scene_analysis.build_tiktok_cut_plan(segments)["scene_count"], 10
        )
        with self.assertRaises(ValueError):
            scene_analysis.build_tiktok_cut_plan(segments, max_scenes=11)

    def test_formats_cut_plan_as_human_readable_timeline(self):
        plan = scene_analysis.build_tiktok_cut_plan(
            scene_analysis.build_scene_segments(5.0, [2.0])
        )
        text = scene_analysis.format_tiktok_cut_plan(plan)
        self.assertIn("TikTok-Schnittplan", text)
        self.assertIn("1080x1920", text)
        self.assertIn("Hook", text)
        self.assertIn("noch kein fertig gerendertes TikTok", text)


class ScenePreviewTests(unittest.IsolatedAsyncioTestCase):
    async def test_creates_one_midpoint_preview_for_each_scene(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.mp4"
            output = root / "previews"
            source.write_bytes(b"fixture")

            async def fake_ffmpeg(command, timeout):
                Path(command[-1]).write_bytes(b"jpeg")
                return ""

            with patch.object(
                scene_analysis, "_run_scene_detection", side_effect=fake_ffmpeg
            ) as run:
                result = await scene_analysis.create_scene_previews(
                    source,
                    {
                        "duration_seconds": 10.0,
                        "scene_changes_seconds": [2.0, 7.0],
                    },
                    output,
                )

            self.assertEqual(len(result["segments"]), 3)
            self.assertEqual(len(result["previews"]), 3)
            self.assertTrue(all(Path(path).is_file() for path in result["previews"]))
            commands = [call.args[0] for call in run.await_args_list]
            self.assertEqual([command[command.index("-ss") + 1] for command in commands],
                             ["1.000", "4.500", "8.500"])
            self.assertEqual(result["tiktok_plan"]["scene_count"], 3)

    async def test_tracking_preview_adds_only_valid_bounded_overlay_filters(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.mp4"
            source.write_bytes(b"fixture")

            async def fake_ffmpeg(command, timeout):
                Path(command[-1]).write_bytes(b"jpeg")
                return ""

            report = {
                "duration_seconds": 4.0, "scene_changes_seconds": [],
                "vision_samples": [{
                    "timestamp_seconds": 1.0, "composition_score": 0.8,
                    "detections": [
                        {"track_id": "obj-001", "label": "car", "category": "vehicle",
                         "confidence": 0.9, "tracking_status": "matched",
                         "velocity": [0.2, -0.1], "speed": 0.2236,
                         "box": [0.1, 0.2, 0.4, 0.6]},
                        {"track_id": None, "label": "car", "category": "vehicle",
                         "confidence": 0.4, "tracking_status": "ambiguous",
                         "box": [0.5, 0.2, 0.8, 0.6]},
                        {"track_id": "bad-id", "label": "car", "category": "vehicle",
                         "confidence": 0.8, "box": [0.2, 0.2, 0.4, 0.4]},
                    ],
                }],
            }
            with patch.object(scene_analysis, "_run_scene_detection", side_effect=fake_ffmpeg) as run:
                await scene_analysis.create_scene_previews(source, report, root / "previews")
            command = run.await_args.args[0]
            filters = command[command.index("-vf") + 1]
            self.assertIn("drawbox=", filters)
            self.assertIn("drawtext=text='obj-001 ↗ 0.224 norm/s'", filters)
            self.assertIn("drawtext=text='UNSICHER'", filters)
            self.assertIn("color=red@0.95", filters)
            self.assertNotIn("bad-id", filters)
            self.assertIn("-threads", command)
            self.assertEqual(command[command.index("-ss") + 1], "1.000")

    async def test_rejects_more_than_twenty_preview_segments(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.mp4"
            source.write_bytes(b"fixture")
            changes = [float(n) for n in range(1, 21)]
            with patch.object(
                scene_analysis, "_run_scene_detection", new=AsyncMock()
            ) as run:
                with self.assertRaisesRegex(ValueError, "maximal 20 Szenen"):
                    await scene_analysis.create_scene_previews(
                        source,
                        {"duration_seconds": 22.0, "scene_changes_seconds": changes},
                        root / "previews",
                    )
                run.assert_not_awaited()

    async def test_rejects_symlinked_source_and_output_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.mp4"
            link = root / "link.mp4"
            source.write_bytes(b"fixture")
            try:
                link.symlink_to(source)
            except (OSError, NotImplementedError):
                self.skipTest("Symlinks are not supported")
            with self.assertRaisesRegex(ValueError, "Medienquelle"):
                await scene_analysis.create_scene_previews(
                    link, {"duration_seconds": 1.0, "scene_changes_seconds": []},
                    root / "previews",
                )
            output_link = root / "output-link"
            output_link.symlink_to(root, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "symbolischer Link"):
                await scene_analysis.create_scene_previews(
                    source, {"duration_seconds": 1.0, "scene_changes_seconds": []},
                    output_link,
                )

class SceneSegmentFormattingTests(unittest.TestCase):
    def test_formats_chronological_segment_boundaries(self):
        segments = scene_analysis.build_scene_segments(10.0, [2.25, 7.5])
        report = scene_analysis.format_scene_segments(segments)
        self.assertIn("Szene 01: 00:00.000–00:02.250 (2.25s)", report)
        self.assertIn("Szene 02: 00:02.250–00:07.500 (5.25s)", report)
        self.assertIn("Szene 03: 00:07.500–00:10.000 (2.50s)", report)

    def test_rejects_inconsistent_or_unordered_segment_data(self):
        with self.assertRaises(ValueError):
            scene_analysis.format_scene_segments([])
        with self.assertRaises(ValueError):
            scene_analysis.format_scene_segments([
                {"index": 2, "start_seconds": 0.0, "end_seconds": 1.0, "duration_seconds": 1.0}
            ])
        with self.assertRaises(ValueError):
            scene_analysis.format_scene_segments([
                {"index": 1, "start_seconds": 0.0, "end_seconds": 2.0, "duration_seconds": 1.0}
            ])


class TikTokPlanConfigurationTests(unittest.TestCase):
    def setUp(self):
        self.segments = scene_analysis.build_scene_segments(
            20.0, [1.0, 3.5, 6.0, 9.0, 12.0, 15.0]
        )

    def test_configurable_duration_and_scene_limit_are_respected(self):
        plan = scene_analysis.build_tiktok_cut_plan(
            self.segments, max_scenes=3, target_duration_seconds=6.0
        )
        self.assertLessEqual(plan["scene_count"], 3)
        self.assertLessEqual(plan["target_duration_seconds"], 6.0)
        self.assertEqual(plan["max_scenes"], 3)
        self.assertEqual(plan["requested_duration_seconds"], 6.0)

    def test_hook_heuristic_prefers_concise_early_scene_and_explains_it(self):
        plan = scene_analysis.build_tiktok_cut_plan(
            self.segments, max_scenes=4, target_duration_seconds=12.0
        )
        self.assertEqual(plan["hook_scene"], 2)
        self.assertEqual(plan["selections"][0]["role"], "Hook")
        self.assertGreater(plan["selections"][0]["hook_score"], 0)
        self.assertIn("keine semantische", plan["note"])

    def test_short_targets_are_not_truncated_when_only_one_or_two_scenes_are_allowed(self):
        segments = scene_analysis.build_scene_segments(20.0, [10.0])
        one = scene_analysis.build_tiktok_cut_plan(
            segments, max_scenes=1, target_duration_seconds=5.0
        )
        two = scene_analysis.build_tiktok_cut_plan(
            segments, max_scenes=2, target_duration_seconds=5.0
        )
        self.assertEqual(one["target_duration_seconds"], 5.0)
        self.assertEqual(two["target_duration_seconds"], 5.0)

    def test_long_target_duration_is_distributed_across_configured_scenes(self):
        segments = scene_analysis.build_scene_segments(
            60.0, [6.0, 12.0, 18.0, 24.0, 30.0, 36.0, 42.0, 48.0, 54.0]
        )
        plan = scene_analysis.build_tiktok_cut_plan(
            segments, max_scenes=10, target_duration_seconds=60.0
        )
        self.assertEqual(plan["scene_count"], 10)
        self.assertEqual(plan["target_duration_seconds"], 60.0)

    def test_auto_resolution_uses_free_storage_budget(self):
        low = scene_analysis.build_tiktok_cut_plan(
            self.segments, resolution="auto", available_bytes=128 * 1024 * 1024
        )
        high = scene_analysis.build_tiktok_cut_plan(
            self.segments, resolution="auto", available_bytes=1024 * 1024 * 1024
        )
        self.assertEqual(low["resolution"], "720x1280")
        self.assertEqual(high["resolution"], "1080x1920")

    def test_explicit_resolution_and_invalid_configuration(self):
        plan = scene_analysis.build_tiktok_cut_plan(self.segments, resolution="720p")
        self.assertEqual(plan["resolution"], "720x1280")
        with self.assertRaises(ValueError):
            scene_analysis.build_tiktok_cut_plan(self.segments, target_duration_seconds=4)
        with self.assertRaises(ValueError):
            scene_analysis.build_tiktok_cut_plan(self.segments, max_scenes=11)
        with self.assertRaises(ValueError):
            scene_analysis.build_tiktok_cut_plan(self.segments, resolution="4k")


class TikTokExportTests(unittest.IsolatedAsyncioTestCase):
    def _plan(self):
        segments = scene_analysis.build_scene_segments(6.0, [2.0, 4.0])
        return scene_analysis.build_tiktok_cut_plan(segments)

    def _source_metadata(self, with_audio=True):
        streams = [{
            "codec_type": "video", "width": 720, "height": 1280,
            "avg_frame_rate": "30/1",
        }]
        if with_audio:
            streams.append({"codec_type": "audio", "sample_rate": "48000"})
        return {"streams": streams, "format": {"duration": "6.0"}}

    def _output_metadata(self, with_audio=True):
        streams = [{
            "codec_type": "video", "width": 1080, "height": 1920,
            "avg_frame_rate": "30/1",
        }]
        if with_audio:
            streams.append({"codec_type": "audio", "sample_rate": "48000"})
        return {
            "streams": streams,
            "format": {"duration": "5.14", "format_name": "mov,mp4,m4a"},
        }

    async def test_rejects_subtitle_cues_beyond_rendered_timeline(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.mp4"
            subtitle = root / "captions.srt"
            source.write_bytes(b"source")
            subtitle.write_text(
                "1\n00:00:30,000 --> 00:00:31,000\nToo late\n",
                encoding="utf-8",
            )
            with patch.object(
                scene_analysis, "probe_video",
                new=AsyncMock(return_value=self._source_metadata()),
            ), patch.object(
                scene_analysis, "_run_scene_detection", new=AsyncMock()
            ) as run:
                with self.assertRaisesRegex(ValueError, "Keine SRT-Untertitel"):
                    await scene_analysis.export_tiktok_video(
                        source, self._plan(), root / "result.mp4",
                        subtitle_path=subtitle,
                    )
                run.assert_not_awaited()
            self.assertEqual(list(root.glob("*.subtitles.ass")), [])

    async def test_renders_validated_portrait_mp4_with_audio_and_atomic_publish(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.mp4"
            output = root / "result.mp4"
            source.write_bytes(b"source")

            async def fake_ffmpeg(command, timeout):
                Path(command[-1]).write_bytes(b"rendered-mp4")
                return ""

            with patch.object(
                scene_analysis, "probe_video",
                new=AsyncMock(side_effect=[
                    self._source_metadata(), self._output_metadata()
                ]),
            ), patch.object(
                scene_analysis, "_run_scene_detection", side_effect=fake_ffmpeg
            ) as run:
                result = await scene_analysis.export_tiktok_video(
                    source, self._plan(), output
                )

            self.assertTrue(result["success"])
            self.assertIn(result["width"], (720, 1080))
            self.assertEqual(result["height"], result["width"] * 16 // 9)
            self.assertEqual(result["fps"], 30)
            self.assertTrue(result["audio"])
            self.assertEqual(result["segments"], 3)
            self.assertEqual(output.read_bytes(), b"rendered-mp4")
            command = run.await_args.args[0]
            graph = command[command.index("-filter_complex") + 1]
            self.assertIn("xfade=transition=fade", graph)
            self.assertIn("acrossfade=d=0.180", graph)
            self.assertIn("atrim=start=0.000:end=1.500", graph)
            self.assertIn("-c:a", command)
            self.assertEqual(run.await_args.kwargs["timeout"], 900.0)

    async def test_renders_silent_input_without_creating_audio_stream(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.mp4"
            output = root / "silent.mp4"
            source.write_bytes(b"source")

            async def fake_ffmpeg(command, timeout):
                Path(command[-1]).write_bytes(b"silent-render")
                return ""

            with patch.object(
                scene_analysis, "probe_video",
                new=AsyncMock(side_effect=[
                    self._source_metadata(False), self._output_metadata(False)
                ]),
            ), patch.object(
                scene_analysis, "_run_scene_detection", side_effect=fake_ffmpeg
            ) as run:
                result = await scene_analysis.export_tiktok_video(
                    source, self._plan(), output
                )

            self.assertFalse(result["audio"])
            command = run.await_args.args[0]
            self.assertIn("-an", command)
            graph = command[command.index("-filter_complex") + 1]
            self.assertIn("xfade=transition=fade", graph)
            self.assertNotIn("[aout]", graph)

    async def test_rejects_overlapping_or_inconsistent_plan_before_render(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.mp4"
            source.write_bytes(b"source")
            plan = self._plan()
            plan["selections"][1]["source_start_seconds"] = 1.0
            with patch.object(
                scene_analysis, "probe_video",
                new=AsyncMock(return_value=self._source_metadata()),
            ) as probe, patch.object(
                scene_analysis, "_run_scene_detection", new=AsyncMock()
            ) as run:
                with self.assertRaisesRegex(ValueError, "überlappende"):
                    await scene_analysis.export_tiktok_video(
                        source, plan, Path(directory) / "result.mp4"
                    )
                probe.assert_awaited_once_with(source)
                run.assert_not_awaited()

    async def test_rejects_oversized_render_and_preserves_existing_destination(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.mp4"
            output = root / "result.mp4"
            source.write_bytes(b"source")
            output.write_bytes(b"previous-good-file")

            async def fake_ffmpeg(command, timeout):
                Path(command[-1]).write_bytes(b"larger-than-limit")
                return ""

            with patch.object(
                scene_analysis, "probe_video",
                new=AsyncMock(return_value=self._source_metadata()),
            ), patch.object(
                scene_analysis, "_run_scene_detection", side_effect=fake_ffmpeg
            ):
                with self.assertRaisesRegex(RuntimeError, "Dateilimit"):
                    await scene_analysis.export_tiktok_video(
                        source, self._plan(), output, max_output_bytes=4
                    )

            self.assertEqual(output.read_bytes(), b"previous-good-file")
            self.assertEqual(sorted(path.name for path in root.iterdir()),
                             ["result.mp4", "source.mp4"])

    async def test_cancellation_removes_partial_render_and_preserves_destination(self):
        import asyncio

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.mp4"
            output = root / "result.mp4"
            source.write_bytes(b"source")
            output.write_bytes(b"previous-good-file")

            async def cancelled_ffmpeg(command, timeout):
                Path(command[-1]).write_bytes(b"partial")
                raise asyncio.CancelledError()

            with patch.object(
                scene_analysis, "probe_video",
                new=AsyncMock(return_value=self._source_metadata()),
            ), patch.object(
                scene_analysis, "_run_scene_detection", side_effect=cancelled_ffmpeg
            ):
                with self.assertRaises(asyncio.CancelledError):
                    await scene_analysis.export_tiktok_video(
                        source, self._plan(), output
                    )

            self.assertEqual(output.read_bytes(), b"previous-good-file")
            self.assertEqual(sorted(path.name for path in root.iterdir()),
                             ["result.mp4", "source.mp4"])

    async def test_rejects_symlinked_source_and_non_mp4_destination(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.mp4"
            link = root / "source-link.mp4"
            source.write_bytes(b"source")
            try:
                link.symlink_to(source)
            except (OSError, NotImplementedError):
                self.skipTest("Symlinks are not supported")
            with self.assertRaisesRegex(ValueError, "Medienquelle"):
                await scene_analysis.export_tiktok_video(
                    link, self._plan(), root / "result.mp4"
                )
            with self.assertRaisesRegex(ValueError, "MP4"):
                await scene_analysis.export_tiktok_video(
                    source, self._plan(), root / "result.mov"
                )


class TikTokRealFFmpegIntegrationTests(unittest.IsolatedAsyncioTestCase):
    @unittest.skipUnless(
        shutil.which("ffmpeg") and shutil.which("ffprobe"),
        "FFmpeg/FFprobe are not installed",
    )
    async def test_real_ffmpeg_renders_and_probes_final_tiktok_mp4(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "synthetic-source.mp4"
            output = root / "synthetic-tiktok.mp4"
            subprocess.run(
                [
                    "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                    "-f", "lavfi", "-i",
                    "testsrc2=size=320x180:rate=25:duration=3",
                    "-f", "lavfi", "-i",
                    "sine=frequency=440:sample_rate=44100:duration=3",
                    "-shortest", "-t", "3",
                    "-c:v", "libx264", "-preset", "ultrafast",
                    "-pix_fmt", "yuv420p", "-c:a", "aac",
                    "-movflags", "+faststart", str(source),
                ],
                check=True,
                capture_output=True,
                timeout=90,
            )

            plan = scene_analysis.build_tiktok_cut_plan(
                scene_analysis.build_scene_segments(3.0, [1.5])
            )
            subtitle_file = root / "captions.vtt"
            subtitle_file.write_text(
                "WEBVTT\n\n00:00:00.200 --> 00:00:01.600\nBurned-in karaoke subtitle\n",
                encoding="utf-8",
            )
            result = await scene_analysis.export_tiktok_video(
                source, plan, output, subtitle_path=subtitle_file,
                subtitle_style="tiktok", subtitle_position="bottom",
                subtitle_animation="word-pop", subtitle_language="en",
                subtitle_format="vtt", karaoke=True,
            )
            self.assertTrue(output.is_file())
            self.assertFalse(list(root.glob("*.subtitles.ass")))
            self.assertEqual(result["width"], 1080)
            self.assertEqual(result["height"], 1920)
            self.assertEqual(result["fps"], 30)
            self.assertTrue(result["audio"])
            self.assertLessEqual(
                result["size_bytes"], scene_analysis.MAX_TIKTOK_OUTPUT_BYTES
            )

            metadata = await scene_analysis.probe_video(output)
            video = [
                stream for stream in metadata["streams"]
                if stream.get("codec_type") == "video"
            ]
            audio = [
                stream for stream in metadata["streams"]
                if stream.get("codec_type") == "audio"
            ]
            self.assertEqual(len(video), 1)
            self.assertEqual(len(audio), 1)
            self.assertEqual(video[0]["width"], result["width"])
            self.assertEqual(video[0]["height"], result["height"])
            self.assertEqual(audio[0]["sample_rate"], "48000")

            output_720 = root / "synthetic-tiktok-720.mp4"
            plan_720 = scene_analysis.build_tiktok_cut_plan(
                scene_analysis.build_scene_segments(3.0, [1.5]),
                resolution="720p",
            )
            result_720 = await scene_analysis.export_tiktok_video(
                source, plan_720, output_720
            )
            self.assertEqual(result_720["width"], 720)
            self.assertEqual(result_720["height"], 1280)
            self.assertTrue(output_720.is_file())

            tracking_previews = await scene_analysis.create_scene_previews(
                source,
                {
                    "duration_seconds": 3.0,
                    "scene_changes_seconds": [1.5],
                    "vision_samples": [{
                        "timestamp_seconds": 1.0,
                        "composition_score": 0.9,
                        "detections": [{
                            "track_id": "obj-001", "label": "car",
                            "category": "vehicle", "confidence": 0.99,
                            "tracking_status": "matched",
                            "velocity": [0.2, -0.1], "speed": 0.2236,
                            "box": [0.2, 0.2, 0.5, 0.6],
                        }],
                    }],
                },
                root / "tracking-previews",
            )
            self.assertTrue(Path(tracking_previews["previews"][0]).is_file())
            self.assertTrue(Path(tracking_previews["previews"][0]).read_bytes().startswith(bytes.fromhex("ffd8")))
            self.assertTrue(Path(tracking_previews["previews"][1]).is_file())
            preview_bytes = Path(tracking_previews["previews"][0]).read_bytes()
            self.assertGreater(len(preview_bytes), 1000)
            self.assertTrue(preview_bytes.startswith(bytes.fromhex("ffd8")))

            measured_plan = scene_analysis.build_tiktok_cut_plan(
                scene_analysis.build_scene_segments(3.0, []),
                vision_samples=[{
                    "timestamp_seconds": 1.0, "composition_score": 0.9,
                    "detections": [
                        {"track_id": "obj-001", "label": "car", "category": "vehicle",
                         "tracking_status": "matched", "confidence": 0.99, "speed": 0.2},
                        {"track_id": None, "label": "car", "category": "vehicle",
                         "tracking_status": "ambiguous", "confidence": 0.4, "speed": 0.0},
                    ],
                }],
            )
            rationale = scene_analysis.format_tiktok_cut_plan(measured_plan)
            self.assertIn("Zuverlässigkeit 50%", rationale)
            self.assertIn("1 unsichere Zuordnung", rationale)
            self.assertIn("0.200 norm/s", rationale)

            visual_preview = root / "subtitle-preview.jpg"
            preview_result = await scene_analysis.render_subtitle_preview(
                source, subtitle_file, visual_preview,
                timestamp_seconds=1.0,
                subtitle_style="bold",
                subtitle_position="center",
                subtitle_animation="word-pop",
                subtitle_language="en",
                subtitle_format="vtt",
                karaoke=True,
            )
            self.assertTrue(visual_preview.is_file())
            self.assertTrue(visual_preview.read_bytes().startswith(bytes.fromhex("ffd8")))
            self.assertLessEqual(
                preview_result["size_bytes"], 2 * 1024 * 1024
            )
            self.assertFalse(list(root.glob("*.preview.ass")))




class TrackingTimelinePreviewTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_ffmpeg_renders_bounded_timeline_from_multiple_source_frames(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "synthetic.mp4"
            output = root / "tracking_timeline.mp4"
            subprocess.run([
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=10:duration=3",
                "-an", "-c:v", "libx264", "-preset", "ultrafast",
                "-pix_fmt", "yuv420p", str(source),
            ], check=True, capture_output=True, timeout=60)
            frames = []
            for index, timestamp in enumerate((0.5, 1.0, 1.5, 2.0)):
                left = 0.15 + (index % 2) * 0.05
                frames.append({
                    "timestamp_seconds": timestamp,
                    "scene_index": 1 if index < 2 else 2,
                    "cut_before": index == 2,
                    "detections": [{
                        "track_id": "obj-001" if index < 2 else "obj-002", "label": "car",
                        "box": [left, 0.2, left + 0.2, 0.5],
                        "confidence": 0.95, "tracking_status": "matched",
                        "velocity": [0.1, 0.0], "speed": 0.1 + index * 0.05,
                    }],
                })
            result = await scene_analysis.render_tracking_timeline_preview(
                source, {"frames": frames}, output
            )
            self.assertEqual(result["status"], "rendered")
            self.assertEqual(result["frame_count"], 4)
            self.assertEqual(result["duration_seconds"], 2.0)
            self.assertEqual(result["scene_cuts"], [1.5])
            self.assertEqual([track["track_id"] for track in result["tracks"]],
                             ["obj-001", "obj-002"])
            self.assertEqual(result["tracks"][0]["speed_trace"], [0.1, 0.15])
            self.assertEqual(result["tracks"][1]["speed_trace"], [0.2, 0.25])
            self.assertTrue(output.is_file())
            self.assertLessEqual(output.stat().st_size, scene_analysis.MAX_TRACKING_TIMELINE_BYTES)
            metadata = await scene_analysis.probe_video(output)
            video = [s for s in metadata["streams"] if s.get("codec_type") == "video"]
            self.assertEqual(len(video), 1)
            self.assertEqual(video[0]["width"], 480)
            self.assertEqual(video[0]["height"], 480)

    async def test_missing_optional_tracking_uses_offline_unavailable_result(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.mp4"
            source.write_bytes(b"synthetic")
            result = await scene_analysis.render_tracking_timeline_preview(
                source, {"frames": []}, root / "timeline.mp4"
            )
            self.assertEqual(result["status"], "unavailable")
            self.assertEqual(result["reason"], "no_tracking_samples")
            self.assertFalse((root / "timeline.mp4").exists())

    async def test_rejects_excessive_or_non_monotonic_tracking_frames(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.mp4"
            source.write_bytes(b"synthetic")
            with self.assertRaisesRegex(ValueError, "Frame-Limit"):
                await scene_analysis.render_tracking_timeline_preview(
                    source, {"frames": [{}] * 9}, root / "too-many.mp4"
                )
            invalid = [
                {"timestamp_seconds": 1.0, "detections": []},
                {"timestamp_seconds": 0.5, "detections": []},
            ]
            with self.assertRaisesRegex(ValueError, "ungültige Werte"):
                await scene_analysis.render_tracking_timeline_preview(
                    source, {"frames": invalid}, root / "unordered.mp4"
                )

    async def test_rejects_tracking_timestamps_beyond_six_hour_safety_bound(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.mp4"
            source.write_bytes(b"synthetic")
            with self.assertRaisesRegex(ValueError, "ungültige Werte"):
                await scene_analysis.render_tracking_timeline_preview(
                    source,
                    {"frames": [{"timestamp_seconds": 21600.001, "detections": []}]},
                    root / "too-far.mp4",
                )
            self.assertFalse((root / "too-far.mp4").exists())

    async def test_cancellation_cleans_temporary_frames_and_does_not_publish_partial_video(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.mp4"
            source.write_bytes(b"synthetic")
            samples = {"frames": [
                {"timestamp_seconds": 0.5, "detections": []},
                {"timestamp_seconds": 1.0, "detections": []},
            ]}
            with patch.object(
                scene_analysis, "_run_scene_detection",
                new=AsyncMock(side_effect=asyncio.CancelledError),
            ):
                with self.assertRaises(asyncio.CancelledError):
                    await scene_analysis.render_tracking_timeline_preview(
                        source, samples, root / "cancelled.mp4"
                    )
            self.assertFalse((root / "cancelled.mp4").exists())
            self.assertEqual(list(root.glob(".tracking-timeline-*")), [])


    async def test_out_of_range_confidence_never_promotes_tracking_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "synthetic.mp4"
            output = root / "confidence.mp4"
            subprocess.run([
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=5:duration=2",
                "-an", "-c:v", "libx264", "-preset", "ultrafast",
                "-pix_fmt", "yuv420p", str(source),
            ], check=True, capture_output=True, timeout=60)
            frames = [
                {"timestamp_seconds": 0.5, "detections": [{
                    "track_id": "obj-001", "box": [0.1, 0.1, 0.4, 0.4],
                    "confidence": 1.01, "tracking_status": "matched",
                    "velocity": [0.1, 0.0], "speed": 0.1,
                }]},
                {"timestamp_seconds": 1.0, "detections": [{
                    "track_id": "obj-001", "box": [0.2, 0.1, 0.5, 0.4],
                    "confidence": -0.01, "tracking_status": "matched",
                    "velocity": [0.1, 0.0], "speed": 0.1,
                }]},
            ]
            result = await scene_analysis.render_tracking_timeline_preview(
                source, {"frames": frames}, output
            )
            self.assertEqual(result["status"], "rendered")
            self.assertEqual(result["tracks"], [])
            self.assertTrue(output.is_file())


class TemporalHookEvidenceTests(unittest.TestCase):
    def test_hook_score_is_auditable_and_each_selection_exposes_source_cut(self):
        segments = scene_analysis.build_scene_segments(12.0, [2.0, 5.0, 8.0])
        plan = scene_analysis.build_tiktok_cut_plan(segments, max_scenes=4, target_duration_seconds=10.0)
        components = plan["hook_score_components"]
        self.assertEqual(set(components), {"visual", "composition", "reliable_tracking", "positive_motion_trend", "duration_fit"})
        self.assertTrue(all(0.0 <= value <= 0.47 for value in components.values()))
        hook = next(item for item in plan["selections"] if item["role"] == "Hook")
        self.assertEqual(hook["hook_evidence"], components)
        self.assertIn(hook["cut_decision"], ("scene_boundary", "source_start"))
        for item in plan["selections"]:
            boundary = item["source_scene_cut_before_seconds"]
            if item["source_start_seconds"] > 0:
                self.assertEqual(boundary, item["source_start_seconds"])
                self.assertEqual(item["cut_decision"], "scene_boundary")
            else:
                self.assertIsNone(boundary)
                self.assertEqual(item["cut_decision"], "source_start")

    def test_report_explains_hook_components_and_scene_boundary(self):
        plan = scene_analysis.build_tiktok_cut_plan(
            scene_analysis.build_scene_segments(8.0, [2.0, 4.0]), max_scenes=3
        )
        report = scene_analysis.format_tiktok_cut_plan(plan)
        self.assertIn("Hook-Beiträge:", report)
        self.assertIn("Entscheidung: scene_boundary", report)


class SceneTimestampParserBoundaryTests(unittest.TestCase):
    def test_rejects_invalid_duration_and_limit_before_parsing(self):
        from engines.scene_analysis import _parse_scene_timestamps
        for duration in (True, 0, -1, float("nan"), float("inf"), 10 ** 1000):
            with self.subTest(duration=duration), self.assertRaises(ValueError):
                _parse_scene_timestamps("pts_time:1.0", duration, 10)
        for limit in (True, 0, -1, 101, 1.5):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                _parse_scene_timestamps("pts_time:1.0", 10.0, limit)

    def test_parser_ignores_out_of_range_and_nonfinite_timestamps(self):
        from engines.scene_analysis import _parse_scene_timestamps
        log = "pts_time:nan pts_time:inf pts_time:10.0 pts_time:1.0 pts_time:2.0"
        self.assertEqual(_parse_scene_timestamps(log, 10.0, 10), [1.0, 2.0])

    def test_rejects_non_text_ffmpeg_log(self):
        from engines.scene_analysis import _parse_scene_timestamps
        with self.assertRaisesRegex(ValueError, "Text"):
            _parse_scene_timestamps(None, 10.0, 10)


class SceneMetricParserNumericOverflowRegressionTests(unittest.TestCase):
    def test_blackdetect_parser_normalizes_overflowing_numeric_inputs(self):
        from engines.scene_analysis import _parse_black_intervals
        for duration, minimum in ((10 ** 1000, 0.12), (10.0, 10 ** 1000)):
            with self.subTest(duration=repr(duration), minimum=repr(minimum)), self.assertRaises(ValueError):
                _parse_black_intervals("", duration, minimum_seconds=minimum)

    def test_signalstats_parser_rejects_bool_text_and_overflow_duration(self):
        from engines.scene_analysis import _parse_visual_samples
        for duration, log in ((True, ""), ("10", ""), (10 ** 1000, ""), (10.0, None)):
            with self.subTest(duration=repr(duration), log=repr(log)), self.assertRaises(ValueError):
                _parse_visual_samples(log, duration)

class SubtitlePreviewOutputSymlinkRaceTests(unittest.IsolatedAsyncioTestCase):
    async def test_leaf_symlink_created_during_probe_never_overwrites_target(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.mp4"
            captions = root / "captions.vtt"
            output = root / "preview.jpg"
            victim = root / "important.txt"
            source.write_bytes(b"video")
            captions.write_text(
                "WEBVTT\n\n00:00:00.000 --> 00:00:01.000\nHello\n",
                encoding="utf-8",
            )
            victim.write_bytes(b"must remain unchanged")

            async def create_racing_symlink(_source):
                output.symlink_to(victim)
                return {
                    "format": {"duration": "2.0"},
                    "streams": [{"codec_type": "video"}],
                }

            with patch.object(
                scene_analysis, "probe_video",
                new=AsyncMock(side_effect=create_racing_symlink),
            ), patch(
                "engines.subtitle_engine.build_karaoke_ass", return_value="[Script Info]",
            ), patch.object(
                scene_analysis, "_run_scene_detection", new=AsyncMock(),
            ) as render:
                with self.assertRaisesRegex(ValueError, "symbolischer Link"):
                    await scene_analysis.render_subtitle_preview(
                        source, captions, output,
                    )

            self.assertTrue(output.is_symlink())
            self.assertEqual(victim.read_bytes(), b"must remain unchanged")
            render.assert_not_awaited()

class TikTokExportDanglingSymlinkRaceTests(unittest.IsolatedAsyncioTestCase):
    async def test_dangling_output_symlink_created_during_probe_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.mp4"
            output = root / "export.mp4"
            victim = root / "outside" / "victim.mp4"
            source.write_bytes(b"video")

            async def create_dangling_symlink(_source):
                output.symlink_to(victim)
                return {
                    "format": {"duration": "2.0"},
                    "streams": [{"codec_type": "video"}],
                }

            plan = {
                "format": "9:16",
                "resolution": "1080x1920",
                "fps": 30,
                "transition_seconds": 0.0,
                "target_duration_seconds": 1.0,
                "selections": [{
                    "source_start_seconds": 0.0,
                    "source_end_seconds": 1.0,
                    "duration_seconds": 1.0,
                    "timeline_start_seconds": 0.0,
                    "timeline_end_seconds": 1.0,
                }],
            }
            with patch.object(
                scene_analysis, "probe_video",
                new=AsyncMock(side_effect=create_dangling_symlink),
            ), patch.object(
                scene_analysis, "_run_scene_detection", new=AsyncMock(),
            ) as render:
                with self.assertRaisesRegex(ValueError, "symbolischer Link"):
                    await scene_analysis.export_tiktok_video(source, plan, output)

            self.assertTrue(output.is_symlink())
            self.assertFalse(victim.exists())
            render.assert_not_awaited()


class SceneSegmentRoundedTailRegressionTests(unittest.TestCase):
    def test_cut_near_fractional_duration_cannot_create_zero_length_tail(self):
        segments = scene_analysis.build_scene_segments(10.0004, [2.0, 10.0002])
        self.assertEqual(len(segments), 2)
        self.assertGreater(segments[-1]["duration_seconds"], 0)
        self.assertEqual(segments[-1]["end_seconds"], 10.0)

    def test_cut_with_minimum_final_gap_is_retained(self):
        segments = scene_analysis.build_scene_segments(10.0, [9.949])
        self.assertEqual(len(segments), 2)
        self.assertGreater(segments[-1]["duration_seconds"], 0)


if __name__ == "__main__":
    unittest.main()
