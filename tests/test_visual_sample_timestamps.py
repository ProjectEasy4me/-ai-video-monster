from __future__ import annotations

import unittest

from engines.scene_analysis import _parse_visual_samples


class VisualSampleTimestampRegressionTests(unittest.TestCase):
    def _frame(self, pts: str, brightness: str = "100", saturation: str = "40", motion: str = "8") -> str:
        return (
            f"[Parsed_metadata_0] frame: 1 pts: 1 pts_time:{pts}\\n"
            f"lavfi.signalstats.YAVG={brightness}\\n"
            f"lavfi.signalstats.SATAVG={saturation}\\n"
            f"lavfi.signalstats.YDIF={motion}\\n"
        )

    def test_duplicate_and_non_monotonic_pts_do_not_bias_scene_scores(self) -> None:
        log = (
            self._frame("1.000")
            + self._frame("1.000", "220", "90", "24")
            + self._frame("0.900", "240", "100", "30")
            + self._frame("1.001", "120", "50", "10")
            + self._frame("2.000", "130", "60", "12")
        )
        samples = _parse_visual_samples(log, duration=3.0)
        self.assertEqual([sample["timestamp_seconds"] for sample in samples], [1.0, 1.001, 2.0])
        self.assertEqual(samples[0]["brightness"], 100.0)

    def test_rounding_collisions_are_deduplicated(self) -> None:
        log = self._frame("0.1001") + self._frame("0.1002") + self._frame("0.101")
        samples = _parse_visual_samples(log, duration=1.0)
        self.assertEqual([sample["timestamp_seconds"] for sample in samples], [0.1, 0.101])

    def test_out_of_range_frames_are_ignored(self) -> None:
        log = self._frame("-0.1") + self._frame("1.0") + self._frame("2.0")
        samples = _parse_visual_samples(log, duration=1.5)
        self.assertEqual([sample["timestamp_seconds"] for sample in samples], [1.0])


