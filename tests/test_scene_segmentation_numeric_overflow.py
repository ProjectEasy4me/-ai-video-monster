from __future__ import annotations

import unittest

from engines.scene_analysis import build_scene_segments


class SceneSegmentationNumericOverflowTests(unittest.TestCase):
    def test_huge_duration_is_rejected_as_value_error(self) -> None:
        with self.assertRaises(ValueError):
            build_scene_segments(10**1000, [])

    def test_huge_cut_timestamp_is_rejected_as_value_error(self) -> None:
        with self.assertRaises(ValueError):
            build_scene_segments(10.0, [10**1000])

    def test_valid_boundaries_remain_chronological(self) -> None:
        segments = build_scene_segments(8.0, [2.0, 5.0])
        self.assertEqual(
            [(item["start_seconds"], item["end_seconds"]) for item in segments],
            [(0.0, 2.0), (2.0, 5.0), (5.0, 8.0)],
        )


if __name__ == "__main__":
    unittest.main()
