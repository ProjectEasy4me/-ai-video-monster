from __future__ import annotations

import asyncio
import math
import shutil
import tempfile
import unittest
from pathlib import Path

from engines.timeline import render_timeline
from engines.video_engine import probe_video


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"),
                     "FFmpeg/ffprobe are required for real timeline tests")
class MultiSceneTimelineE2ETests(unittest.IsolatedAsyncioTestCase):
    async def _make_scene(self, path: Path, color: str, frequency: int, *, vfr=False,
                          with_audio=True):
        command = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                   "-f", "lavfi", "-i",
                   f"color=c={color}:size=320x180:rate=30:duration=2.4"]
        if with_audio:
            command += ["-f", "lavfi", "-i",
                        f"sine=frequency={frequency}:sample_rate=48000:duration=2.4"]
        if vfr:
            command += ["-vf", "settb=1/120,setpts=N*4+floor(N/2)", "-fps_mode", "vfr"]
        command += ["-map", "0:v:0"]
        if with_audio:
            command += ["-map", "1:a:0"]
        command += ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "18",
                    "-pix_fmt", "yuv420p"]
        if with_audio:
            command += ["-c:a", "aac", "-b:a", "128k"]
        command += [str(path)]
        process = await asyncio.create_subprocess_exec(
            *command, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
        )
        _, error = await asyncio.wait_for(process.communicate(), timeout=90)
        self.assertEqual(process.returncode, 0, error.decode(errors="replace")[-2000:])

    async def _sample_luma(self, path: Path, timestamp: float) -> float:
        process = await asyncio.create_subprocess_exec(
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
            "-ss", f"{timestamp:.3f}", "-i", str(path), "-frames:v", "1",
            "-vf", "scale=1:1:flags=area,format=gray", "-f", "rawvideo", "pipe:1",
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        data, error = await asyncio.wait_for(process.communicate(), timeout=30)
        self.assertEqual(process.returncode, 0, error.decode(errors="replace")[-1000:])
        self.assertEqual(len(data), 1)
        return float(data[0])

    async def test_four_scenes_render_three_real_video_and_audio_crossfades(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scenes = []
            for index, (color, frequency) in enumerate(
                (("black", 440), ("white", 660), ("black", 880), ("white", 990))
            ):
                source = root / f"scene-{index}.mp4"
                await self._make_scene(source, color, frequency, vfr=(index == 1))
                scenes.append({"path": str(source), "duration_seconds": 2.4})

            output = root / "timeline.mp4"
            result = await render_timeline(
                scenes, output, width=320, height=256, fps=30,
                transition_seconds=0.3, encoder_preference="software",
            )
            self.assertTrue(result["success"])
            self.assertEqual(result["transition_count"], 3)
            self.assertAlmostEqual(result["duration_seconds"], 8.7, delta=0.12)

            metadata = await probe_video(output)
            videos = [s for s in metadata["streams"] if s.get("codec_type") == "video"]
            audios = [s for s in metadata["streams"] if s.get("codec_type") == "audio"]
            self.assertEqual(len(videos), 1)
            self.assertEqual(len(audios), 1)
            self.assertEqual(videos[0]["avg_frame_rate"], "30/1")
            self.assertEqual(audios[0]["sample_rate"], "48000")
            video_start = float(videos[0].get("start_time", "0"))
            audio_start = float(audios[0].get("start_time", "0"))
            video_end = video_start + float(videos[0]["duration"])
            audio_end = audio_start + float(audios[0]["duration"])
            self.assertLessEqual(abs(video_start - audio_start), 0.05)
            self.assertLessEqual(abs(video_end - audio_end), 0.12)

            # At the midpoint of each overlap, black/white inputs must be mixed
            # to gray. This proves actual xfade output, not merely a command plan.
            for midpoint in (2.25, 4.35, 6.45):
                luma = await self._sample_luma(output, midpoint)
                self.assertGreater(luma, 75.0)
                self.assertLess(luma, 180.0)

            # All output frame timestamps must be unique and strictly increasing.
            probe = await asyncio.create_subprocess_exec(
                "ffprobe", "-v", "error", "-select_streams", "v:0",
                "-show_entries", "frame=best_effort_timestamp",
                "-of", "csv=p=0", str(output),
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            )
            raw_pts, error = await asyncio.wait_for(probe.communicate(), timeout=30)
            self.assertEqual(probe.returncode, 0, error.decode(errors="replace")[-1000:])
            pts = [int(line.strip()) for line in raw_pts.decode().splitlines() if line.strip()]
            self.assertGreaterEqual(len(pts), 250)
            self.assertEqual(len(pts), len(set(pts)))
            self.assertTrue(all(right > left for left, right in zip(pts, pts[1:])))

            # A continuous sine bed from each scene should not contain a silent
            # hole at any of the three crossfade boundaries.
            audio_check = await asyncio.create_subprocess_exec(
                "ffmpeg", "-nostdin", "-hide_banner", "-nostats", "-i", str(output),
                "-map", "0:a:0", "-af", "silencedetect=noise=-45dB:d=0.08",
                "-f", "null", "-",
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            )
            _, audio_log = await asyncio.wait_for(audio_check.communicate(), timeout=45)
            self.assertEqual(audio_check.returncode, 0, audio_log.decode(errors="replace")[-1200:])
            self.assertNotIn("silence_start:", audio_log.decode(errors="replace"))

    async def test_rejects_unsafe_timeline_inputs_before_creating_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "scene.mp4"
            await self._make_scene(source, "black", 440)
            output = root / "must-not-exist.mp4"
            invalid_cases = [
                ([{"path": str(source), "duration_seconds": 2.4}], 0.3),
                ([{"path": str(source), "duration_seconds": 2.4}] * 2, 1.2),
                ([{"path": str(source), "duration_seconds": float("nan")}] * 2, 0.3),
                ([{"path": str(source), "duration_seconds": True}] * 2, 0.3),
            ]
            for scenes, overlap in invalid_cases:
                with self.subTest(scenes=scenes, overlap=overlap):
                    with self.assertRaises((ValueError, TypeError)):
                        await render_timeline(
                            scenes, output, width=320, height=256,
                            transition_seconds=overlap, encoder_preference="software",
                        )
                    self.assertFalse(output.exists())

    async def test_rejects_missing_scene_audio_and_symlink_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            silent = root / "silent.mp4"
            normal = root / "normal.mp4"
            await self._make_scene(silent, "black", 440, with_audio=False)
            await self._make_scene(normal, "white", 660)
            output = root / "invalid.mp4"
            with self.assertRaisesRegex(ValueError, "Audio"):
                await render_timeline(
                    [{"path": str(silent), "duration_seconds": 2.4},
                     {"path": str(normal), "duration_seconds": 2.4}],
                    output, width=320, height=256, transition_seconds=0.3,
                    encoder_preference="software",
                )
            link = root / "scene-link.mp4"
            link.symlink_to(normal)
            with self.assertRaisesRegex(ValueError, "Symbolische Links"):
                await render_timeline(
                    [{"path": str(link), "duration_seconds": 2.4},
                     {"path": str(normal), "duration_seconds": 2.4}],
                    output, width=320, height=256, transition_seconds=0.3,
                    encoder_preference="software",
                )
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
