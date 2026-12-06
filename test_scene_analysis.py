import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from engines import scene_analysis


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
            ) as run:
                result = await scene_analysis.analyze_scenes(source, threshold=0.4)
            self.assertEqual(result, {
                "duration_seconds": 12.5,
                "threshold": 0.4,
                "scene_count": 2,
                "scene_changes_seconds": [2.0, 7.25],
                "analysis": "ffmpeg_scene_score",
            })
            command = run.await_args.args[0]
            self.assertIn("select='gt(scene,0.400)',showinfo", command)
            self.assertIn("100", command)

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


if __name__ == "__main__":
    unittest.main()
