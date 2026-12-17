import unittest
from unittest.mock import patch

from tools.benchmark_render import (
    _device_diagnostics, _parse_meminfo, _parse_psnr_stats,
    _max_thermal_temperature, _profile_checks, _thermal_change, _thermal_temperature_celsius,
)


class BenchmarkDiagnosticsTests(unittest.TestCase):
    def test_android_root_environment_is_not_mistaken_for_root_access(self):
        with patch("tools.benchmark_render.os.geteuid", return_value=10252), patch.dict(
            "os.environ", {"ANDROID_ROOT": "/system"}, clear=True
        ):
            facts = _device_diagnostics()
        self.assertFalse(facts["is_root"])
        self.assertTrue(facts["android_root_env_present"])

    def test_meminfo_parser_converts_kib_to_bytes_and_ignores_bad_rows(self):
        values = _parse_meminfo(
            "MemTotal:       12000000 kB\nMemAvailable:    3000000 kB\nBroken: nope kB\n"
        )
        self.assertEqual(values["MemTotal"], 12000000 * 1024)
        self.assertEqual(values["MemAvailable"], 3000000 * 1024)
        self.assertNotIn("Broken", values)

    def test_thermal_parser_handles_millidegrees_and_invalid_values(self):
        self.assertEqual(_thermal_temperature_celsius("42500\n"), 42.5)
        self.assertIsNone(_thermal_temperature_celsius("not-a-number"))
        self.assertIsNone(_thermal_temperature_celsius("999999"))

    def test_psnr_parser_ignores_nan_infinity_and_malformed_values(self):
        values = _parse_psnr_stats(
            "n:1 psnr_avg:47.2\nn:2 psnr_avg:nan\nn:3 psnr_avg:inf\n"
            "n:4 psnr_avg:broken\nn:5 psnr_avg:48.4\n"
        )
        self.assertEqual(values, [47.2, 48.4])

    def test_profile_validation_does_not_accept_encoder_fallback_or_missing_audio(self):
        checks = _profile_checks(
            "hardware", {"encoder": "libx264"},
            {"codec_name": "h264", "width": 1080, "height": 1920,
             "avg_frame_rate": "30/1", "pix_fmt": "yuv420p",
             "start_time": "0", "duration": "4"},
            None, 4.0, 4.0, 120, 47.0, 1080, 1920, 30,
        )
        self.assertFalse(checks["expected_encoder_selected"])
        self.assertFalse(checks["audio_present"])
        self.assertFalse(checks["audio_48khz"])
        self.assertFalse(all(checks.values()))

    def test_profile_validation_detects_duration_and_audio_sync_drift(self):
        checks = _profile_checks(
            "software", {"encoder": "libx264"},
            {"codec_name": "h264", "width": 1080, "height": 1920,
             "avg_frame_rate": "30/1", "pix_fmt": "yuv420p",
             "start_time": "0", "duration": "3.5"},
            {"start_time": "0.3", "sample_rate": "48000", "duration": "3.5"},
            3.5, 4.0, 120, 47.0, 1080, 1920, 30,
        )
        self.assertFalse(checks["duration_preserved"])
        self.assertFalse(checks["audio_video_start_sync"])


    def test_profile_validation_rejects_missing_stream_timing_metadata(self):
        checks = _profile_checks(
            "software", {"encoder": "libx264"},
            {"codec_name": "h264", "width": 1080, "height": 1920,
             "avg_frame_rate": "30/1", "pix_fmt": "yuv420p"},
            {"sample_rate": "48000"}, 4.0, 4.0, 120, 47.0,
            1080, 1920, 30,
        )
        self.assertFalse(checks["audio_video_start_sync"])
        self.assertFalse(checks["audio_video_duration_sync"])
        self.assertFalse(checks["video_container_duration_sync"])
        self.assertFalse(checks["audio_container_duration_sync"])

    def test_profile_validation_rejects_equal_but_truncated_streams(self):
        checks = _profile_checks(
            "software", {"encoder": "libx264"},
            {"codec_name": "h264", "width": 1080, "height": 1920,
             "avg_frame_rate": "30/1", "pix_fmt": "yuv420p",
             "start_time": "0", "duration": "3.5"},
            {"start_time": "0", "duration": "3.5", "sample_rate": "48000"},
            4.0, 4.0, 120, 47.0, 1080, 1920, 30,
        )
        self.assertTrue(checks["audio_video_duration_sync"])
        self.assertFalse(checks["video_container_duration_sync"])
        self.assertFalse(checks["audio_container_duration_sync"])


    def test_thermal_summary_uses_max_valid_zone_and_reports_missing_sensors(self):
        zones = [
            {"temperature_c": 41.5},
            {"temperature_c": 47.2},
            {"temperature_c": float("nan")},
            {"temperature_c": True},
        ]
        self.assertEqual(_max_thermal_temperature(zones), 47.2)
        self.assertIsNone(_max_thermal_temperature([]))
        self.assertEqual(_thermal_change(41.5, 47.2), 5.7)
        self.assertIsNone(_thermal_change(None, 47.2))


if __name__ == "__main__":
    unittest.main()
