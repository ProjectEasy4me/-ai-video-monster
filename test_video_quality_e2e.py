from __future__ import annotations

import asyncio
import shutil
import tempfile
import unittest
from pathlib import Path

from engines.video_engine import probe_video, render_video


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"),
                     "FFmpeg/ffprobe are required for real-media quality tests")
class RealRenderQualityIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_render_preserves_audio_and_meets_psnr_floor(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.mp4"
            output = root / "rendered.mp4"
            stats = root / "psnr.log"

            create = await asyncio.create_subprocess_exec(
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-f", "lavfi", "-i", "testsrc2=size=360x640:rate=30:duration=2",
                "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=2",
                "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18",
                "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
                "-shortest", str(source),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            _, error = await asyncio.wait_for(create.communicate(), timeout=120)
            self.assertEqual(create.returncode, 0, error.decode(errors="replace")[-2000:])

            result = await render_video(
                source, output, width=360, height=640, fps=30, crf=19,
                encoder_preference="software",
            )
            self.assertTrue(result["success"])
            self.assertEqual(result["encoder"], "libx264")

            metadata = await probe_video(output)
            videos = [x for x in metadata["streams"] if x.get("codec_type") == "video"]
            audios = [x for x in metadata["streams"] if x.get("codec_type") == "audio"]
            self.assertEqual(len(videos), 1)
            self.assertEqual(len(audios), 1)
            self.assertEqual(audios[0].get("sample_rate"), "48000")
            self.assertEqual(videos[0].get("pix_fmt"), "yuv420p")
            video_start = float(videos[0].get("start_time", "0"))
            audio_start = float(audios[0].get("start_time", "0"))
            self.assertLessEqual(abs(video_start - audio_start), 0.1)
            video_duration = float(videos[0].get("duration", metadata["format"]["duration"]))
            audio_duration = float(audios[0].get("duration", metadata["format"]["duration"]))
            self.assertLessEqual(abs(video_duration - audio_duration), 0.1)

            audio_check = await asyncio.create_subprocess_exec(
                "ffmpeg", "-hide_banner", "-nostats", "-i", str(output),
                "-map", "0:a:0", "-af", "volumedetect", "-f", "null", "-",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            _, audio_error = await asyncio.wait_for(audio_check.communicate(), timeout=60)
            self.assertEqual(audio_check.returncode, 0, audio_error.decode(errors="replace")[-1200:])
            audio_report = audio_error.decode(errors="replace")
            mean_line = next(
                (line for line in audio_report.splitlines() if "mean_volume:" in line),
                None,
            )
            self.assertIsNotNone(mean_line, audio_report[-1200:])
            mean_volume = float(mean_line.split("mean_volume:", 1)[1].split("dB", 1)[0].strip())
            self.assertGreater(mean_volume, -40.0)
            self.assertLess(mean_volume, -3.0)
            self.assertEqual((videos[0].get("width"), videos[0].get("height")), (360, 640))

            compare = await asyncio.create_subprocess_exec(
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-i", str(source), "-i", str(output),
                "-lavfi", f"[0:v:0][1:v:0]psnr=stats_file={stats}",
                "-f", "null", "-",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            _, compare_error = await asyncio.wait_for(compare.communicate(), timeout=120)
            self.assertEqual(compare.returncode, 0, compare_error.decode(errors="replace")[-2000:])
            psnr_lines = stats.read_text(encoding="utf-8").splitlines()
            values = []
            for line in psnr_lines:
                for field in line.split():
                    if field.startswith("psnr_avg:"):
                        try:
                            values.append(float(field.split(":", 1)[1]))
                        except ValueError:
                            pass
            self.assertGreaterEqual(len(values), 30)
            self.assertGreater(sum(values) / len(values), 30.0)



    async def test_real_vfr_render_preserves_two_independent_offset_audio_tracks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "vfr-two-audio-source.mp4"
            output = root / "vfr-two-audio-rendered.mp4"

            create = await asyncio.create_subprocess_exec(
                "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30:duration=6",
                "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100:duration=6.75",
                "-itsoffset", "1.0", "-f", "lavfi", "-i",
                "sine=frequency=880:sample_rate=44100:duration=3",
                "-vf", "settb=1/120,setpts=N*4+floor(N/2)",
                "-fps_mode", "vfr",
                "-map", "0:v:0", "-map", "1:a:0", "-map", "2:a:0",
                "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18",
                "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k",
                str(source),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            _, error = await asyncio.wait_for(create.communicate(), timeout=120)
            self.assertEqual(create.returncode, 0, error.decode(errors="replace")[-2000:])

            source_metadata = await probe_video(source)
            source_video = next(s for s in source_metadata["streams"] if s.get("codec_type") == "video")
            source_audio = next(s for s in source_metadata["streams"] if s.get("codec_type") == "audio")
            self.assertNotEqual(source_video.get("avg_frame_rate"), source_video.get("r_frame_rate"))
            source_video_end = float(source_video.get("start_time", "0")) + float(source_video["duration"])
            source_audio_end = float(source_audio.get("start_time", "0")) + float(source_audio["duration"])
            self.assertLessEqual(
                abs(source_video_end - source_audio_end), 0.15,
                "the VFR fixture itself must start with aligned primary audio and video",
            )

            result = await render_video(
                source, output, width=360, height=640, fps=30, crf=23,
                encoder_preference="software", expected_audio=True,
            )
            self.assertTrue(result["success"])
            metadata = await probe_video(output)
            videos = [s for s in metadata["streams"] if s.get("codec_type") == "video"]
            audios = [s for s in metadata["streams"] if s.get("codec_type") == "audio"]
            self.assertEqual(len(videos), 1)
            self.assertEqual(len(audios), 2)
            self.assertEqual(videos[0].get("avg_frame_rate"), "30/1")
            self.assertTrue(all(s.get("sample_rate") == "48000" for s in audios))

            video_start = float(videos[0].get("start_time", "0"))
            video_end = video_start + float(videos[0]["duration"])
            first_end = float(audios[0].get("start_time", "0")) + float(audios[0]["duration"])
            second_start = float(audios[1].get("start_time", "0"))
            second_end = second_start + float(audios[1]["duration"])
            self.assertLessEqual(abs(first_end - video_end), 0.35)
            self.assertGreater(second_start, video_start + 0.75)
            self.assertLess(second_end, video_end - 1.0)

    async def test_real_render_preserves_two_offset_audio_tracks_and_checks_each_end(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "two-audio-tracks.mp4"
            output = root / "two-audio-tracks-rendered.mp4"

            create = await asyncio.create_subprocess_exec(
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-f", "lavfi", "-i", "testsrc2=size=360x640:rate=30:duration=3",
                "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=3",
                "-itsoffset", "0.5", "-f", "lavfi", "-i",
                "sine=frequency=880:sample_rate=48000:duration=1.5",
                "-map", "0:v:0", "-map", "1:a:0", "-map", "2:a:0",
                "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18",
                "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k",
                str(source),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            _, error = await asyncio.wait_for(create.communicate(), timeout=120)
            self.assertEqual(create.returncode, 0, error.decode(errors="replace")[-2000:])

            result = await render_video(
                source, output, width=360, height=640, fps=30, crf=19,
                encoder_preference="software", expected_audio=True,
            )
            self.assertTrue(result["success"])
            metadata = await probe_video(output)
            videos = [s for s in metadata["streams"] if s.get("codec_type") == "video"]
            audios = [s for s in metadata["streams"] if s.get("codec_type") == "audio"]
            self.assertEqual(len(videos), 1)
            self.assertEqual(len(audios), 2)
            video_start = float(videos[0].get("start_time", "0"))
            video_duration = float(videos[0]["duration"])
            video_end = video_start + video_duration
            audio_ends = []
            for stream in audios:
                self.assertEqual(stream.get("sample_rate"), "48000")
                audio_start = float(stream.get("start_time", "0"))
                audio_duration = float(stream["duration"])
                audio_end = audio_start + audio_duration
                audio_ends.append(audio_end)
            self.assertLessEqual(abs(audio_ends[0] - video_end), 0.25)
            self.assertLess(
                audio_ends[1], video_end - 0.5,
                "a deliberately shorter second audio track must remain shorter",
            )


if __name__ == "__main__":
    unittest.main()
