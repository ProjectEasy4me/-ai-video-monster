from __future__ import annotations

import asyncio
import json
import shutil
import tempfile
import time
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


if __name__ == "__main__":
    unittest.main()
