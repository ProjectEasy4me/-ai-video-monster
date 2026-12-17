from __future__ import annotations

import asyncio
import shutil
import tempfile
import unittest
from pathlib import Path

from engines.scene_analysis import export_tiktok_video
from engines.video_engine import probe_video


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"),
                     "FFmpeg/ffprobe are required for real timeline tests")
class MultiSceneTimelineE2ETests(unittest.IsolatedAsyncioTestCase):
    async def _make_vfr_source(self, path: Path):
        command = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y"]
        for color in ("black", "white", "black", "white", "black"):
            command += ["-f", "lavfi", "-i",
                        f"color=c={color}:size=320x180:rate=30:duration=0.6"]
        command += ["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=3"]
        command += [
            "-filter_complex",
            "[0:v][1:v][2:v][3:v][4:v]concat=n=5:v=1:a=0,"
            "settb=1/60000,setpts=N*2000+floor(N/2)*100[v]",
            "-map", "[v]", "-map", "5:a:0",
            "-fps_mode", "vfr", "-c:v", "libx264", "-preset", "ultrafast",
            "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", str(path),
        ]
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

    async def test_five_scene_vfr_export_uses_four_capped_video_and_audio_crossfades(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, output = root / "five-scenes-vfr.mp4", root / "tiktok.mp4"
            await self._make_vfr_source(source)
            source_metadata = await probe_video(source)
            source_video = next(s for s in source_metadata["streams"] if s.get("codec_type") == "video")
            self.assertNotEqual(source_video.get("avg_frame_rate"), source_video.get("r_frame_rate"))

            selections = []
            for index, start in enumerate((0.1, 0.7, 1.3, 1.9, 2.5)):
                timeline_start = index * 0.3
                selections.append({
                    "scene": index + 1,
                    "source_start_seconds": start,
                    "source_end_seconds": start + 0.3,
                    "duration_seconds": 0.3,
                    "timeline_start_seconds": timeline_start,
                    "timeline_end_seconds": timeline_start + 0.3,
                })
            plan = {
                "format": "9:16",
                "resolution": "720x1280",
                "fps": 30,
                "target_duration_seconds": 1.5,
                "scene_count": 5,
                "transition_seconds": 0.18,
                "selections": selections,
            }

            result = await export_tiktok_video(source, plan, output)
            self.assertTrue(result["success"])
            self.assertEqual(result["segments"], 5)
            # Each 300-ms clip caps its adjacent overlap at 100 ms. Four
            # transitions therefore shorten 1.5 s to 1.1 s, not 0.78 s.
            self.assertAlmostEqual(result["duration_seconds"], 1.1, delta=0.12)

            metadata = await probe_video(output)
            videos = [s for s in metadata["streams"] if s.get("codec_type") == "video"]
            audios = [s for s in metadata["streams"] if s.get("codec_type") == "audio"]
            self.assertEqual(len(videos), 1)
            self.assertEqual(len(audios), 1)
            self.assertEqual(videos[0]["avg_frame_rate"], "30/1")
            self.assertEqual(audios[0]["sample_rate"], "48000")
            video_start = float(videos[0].get("start_time") or 0)
            audio_start = float(audios[0].get("start_time") or 0)
            video_end = video_start + float(videos[0]["duration"])
            audio_end = audio_start + float(audios[0]["duration"])
            self.assertLessEqual(abs(video_start - audio_start), 0.08)
            self.assertLessEqual(abs(video_end - audio_end), 0.12)

            # Decode every output frame to one luma sample. A genuine xfade
            # contributes intermediate gray frames; hard cuts would contain
            # only the black/white source levels.
            luma_check = await asyncio.create_subprocess_exec(
                "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
                "-i", str(output), "-vf", "scale=1:1:flags=area,format=gray",
                "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1",
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            )
            luma_frames, luma_error = await asyncio.wait_for(
                luma_check.communicate(), timeout=45
            )
            self.assertEqual(
                luma_check.returncode, 0,
                luma_error.decode(errors="replace")[-1000:],
            )
            self.assertGreaterEqual(len(luma_frames), 25)
            blended_frames = sum(1 < value < 254 for value in luma_frames)
            self.assertGreaterEqual(
                blended_frames, 8,
                f"expected intermediate pixels from four real crossfades, got {blended_frames}",
            )

            probe = await asyncio.create_subprocess_exec(
                "ffprobe", "-v", "error", "-select_streams", "v:0",
                "-show_entries", "frame=best_effort_timestamp",
                "-of", "csv=p=0", str(output),
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            )
            raw_pts, error = await asyncio.wait_for(probe.communicate(), timeout=30)
            self.assertEqual(probe.returncode, 0, error.decode(errors="replace")[-1000:])
            pts = [int(line.split(",", 1)[0].strip()) for line in raw_pts.decode().splitlines() if line.split(",", 1)[0].strip().lstrip("-").isdigit()]
            self.assertGreaterEqual(len(pts), 25)
            self.assertEqual(len(pts), len(set(pts)))
            self.assertTrue(all(b > a for a, b in zip(pts, pts[1:])))

            audio_check = await asyncio.create_subprocess_exec(
                "ffmpeg", "-nostdin", "-hide_banner", "-nostats", "-i", str(output),
                "-map", "0:a:0", "-af", "silencedetect=noise=-45dB:d=0.08",
                "-f", "null", "-",
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            )
            _, audio_log = await asyncio.wait_for(audio_check.communicate(), timeout=45)
            self.assertEqual(audio_check.returncode, 0, audio_log.decode(errors="replace")[-1000:])
            self.assertNotIn("silence_start:", audio_log.decode(errors="replace"))


if __name__ == "__main__":
    unittest.main()
