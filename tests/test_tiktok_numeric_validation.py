from __future__ import annotations

import unittest

from engines.scene_analysis import build_tiktok_cut_plan


class TikTokNumericValidationRegressionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.segments = [
            {"index": 1, "start_seconds": 0.0, "end_seconds": 5.0},
        ]

    def assert_rejected(self, **kwargs: object) -> None:
        with self.assertRaises(ValueError):
            build_tiktok_cut_plan(self.segments, **kwargs)

    def test_huge_target_duration_is_rejected_as_value_error(self) -> None:
        self.assert_rejected(target_duration_seconds=10**1000)

    def test_huge_scene_boundary_is_rejected_as_value_error(self) -> None:
        segments = [{"index": 1, "start_seconds": 0, "end_seconds": 10**1000}]
        with self.assertRaises(ValueError):
            build_tiktok_cut_plan(segments)

    def test_huge_black_interval_is_rejected_as_value_error(self) -> None:
        self.assert_rejected(
            black_intervals=[{"start_seconds": 0, "end_seconds": 10**1000}]
        )

    def test_huge_visual_sample_value_is_rejected_as_value_error(self) -> None:
        self.assert_rejected(
            visual_samples=[{
                "timestamp_seconds": 1,
                "brightness": 10**1000,
                "saturation": 40,
                "motion": 5,
            }]
        )

    def test_huge_vision_timestamp_is_rejected_as_value_error(self) -> None:
        self.assert_rejected(
            vision_samples=[{
                "timestamp_seconds": 10**1000,
                "composition_score": 0.5,
                "detections": [],
            }]
        )

    def test_huge_vision_score_is_rejected_as_value_error(self) -> None:
        self.assert_rejected(
            vision_samples=[{
                "timestamp_seconds": 1,
                "composition_score": 10**1000,
                "detections": [],
            }]
        )



class TikTokExportNumericOverflowTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        import tempfile
        from pathlib import Path
        self.temp = tempfile.TemporaryDirectory()
        self.addAsyncCleanup(self._cleanup)
        self.source = Path(self.temp.name) / "source.mp4"
        self.source.write_bytes(b"fixture")

    async def _cleanup(self) -> None:
        self.temp.cleanup()

    def _plan(self, **overrides: object) -> dict[str, object]:
        plan: dict[str, object] = {
            "format": "9:16", "resolution": "720x1280", "fps": 30,
            "target_duration_seconds": 5.0, "transition_seconds": 0.0,
            "selections": [{
                "scene": 1, "source_start_seconds": 0.0,
                "source_end_seconds": 5.0, "duration_seconds": 5.0,
                "timeline_start_seconds": 0.0, "timeline_end_seconds": 5.0,
            }],
        }
        plan.update(overrides)
        return plan

    async def test_huge_transition_is_value_error_before_probe(self) -> None:
        from unittest.mock import patch, AsyncMock
        from engines.scene_analysis import export_tiktok_video
        with patch("engines.scene_analysis.probe_video", new=AsyncMock()) as probe:
            with self.assertRaises(ValueError):
                await export_tiktok_video(
                    self.source, self._plan(transition_seconds=10**1000),
                    self.source.parent / "out.mp4",
                )
            probe.assert_not_awaited()

    async def test_huge_selection_timestamp_is_value_error(self) -> None:
        from unittest.mock import patch, AsyncMock
        from engines.scene_analysis import export_tiktok_video
        metadata = {
            "format": {"duration": "5"},
            "streams": [{"codec_type": "video", "disposition": {"attached_pic": 0}}],
        }
        plan = self._plan()
        plan["selections"] = [{
            "scene": 1, "source_start_seconds": 0,
            "source_end_seconds": 10**1000, "duration_seconds": 5,
            "timeline_start_seconds": 0, "timeline_end_seconds": 5,
        }]
        with patch("engines.scene_analysis.probe_video", new=AsyncMock(return_value=metadata)):
            with self.assertRaises(ValueError):
                await export_tiktok_video(self.source, plan, self.source.parent / "out.mp4")

    async def test_huge_target_duration_is_value_error(self) -> None:
        from unittest.mock import patch, AsyncMock
        from engines.scene_analysis import export_tiktok_video
        metadata = {
            "format": {"duration": "5"},
            "streams": [{"codec_type": "video", "disposition": {"attached_pic": 0}}],
        }
        with patch("engines.scene_analysis.probe_video", new=AsyncMock(return_value=metadata)):
            with self.assertRaises(ValueError):
                await export_tiktok_video(
                    self.source, self._plan(target_duration_seconds=10**1000),
                    self.source.parent / "out.mp4",
                )



class SceneAndPreviewNumericOverflowTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        import tempfile
        from pathlib import Path
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.source = self.root / "source.mp4"
        self.captions = self.root / "captions.srt"
        self.source.write_bytes(b"fixture")
        self.captions.write_text("1\\n00:00:00,000 --> 00:00:01,000\\nTest\\n", encoding="utf-8")
        self.addCleanup(self.temp.cleanup)

    async def test_huge_scene_threshold_is_value_error_before_probe(self) -> None:
        from unittest.mock import patch, AsyncMock
        from engines.scene_analysis import analyze_scenes
        with patch("engines.scene_analysis.probe_video", new=AsyncMock()) as probe:
            with self.assertRaises(ValueError):
                await analyze_scenes(self.source, threshold=10**1000)
            probe.assert_not_awaited()

    async def test_huge_subtitle_preview_timestamp_is_value_error_before_probe(self) -> None:
        from unittest.mock import patch, AsyncMock
        from engines.scene_analysis import render_subtitle_preview
        with patch("engines.scene_analysis.probe_video", new=AsyncMock()) as probe:
            with self.assertRaises(ValueError):
                await render_subtitle_preview(
                    self.source, self.captions, self.root / "preview.jpg",
                    timestamp_seconds=10**1000,
                )
            probe.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
