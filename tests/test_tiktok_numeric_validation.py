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


if __name__ == "__main__":
    unittest.main()
