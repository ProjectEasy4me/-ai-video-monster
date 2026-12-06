import asyncio
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from engines.whisper_cpp import transcribe_whisper_cpp


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg/FFprobe required")
class WhisperCppEndToEndTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="monster-whisper-e2e-")
        self.root = Path(self.temp.name)
        self.video = self.root / "synthetic.mp4"
        subprocess.run([
            shutil.which("ffmpeg"), "-nostdin", "-v", "error", "-y",
            "-f", "lavfi", "-i", "color=c=black:s=320x240:r=25:d=2",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=2",
            "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac", str(self.video)
        ], check=True, timeout=60)
        self.model = self.root / "tiny.ggml"
        self.model.write_bytes(b"synthetic model placeholder")
        self.cli = self.root / "whisper-cli-stub"
        self.cli.write_text(
            "#!/usr/bin/env python3\n"
            "import json, pathlib, sys\n"
            "args=sys.argv\n"
            "prefix=pathlib.Path(args[args.index('-of')+1])\n"
            "prefix.with_suffix('.json').write_text(json.dumps({"
            "'result':{'language':'en'},'transcription':[{'tokens':["
            "{'text':' Hello','offsets':{'from':100,'to':350}},"
            "{'text':' world!','offsets':{'from':400,'to':800}},"
            "{'text':' [_EOT_]','offsets':{'from':800,'to':800}}]}]}))\n"
        )
        self.cli.chmod(0o755)

    async def asyncTearDown(self):
        self.temp.cleanup()

    async def test_real_ffmpeg_input_stub_cli_and_ffprobe_bounded_word_times(self):
        result = await transcribe_whisper_cpp(
            self.video, self.model, language="en", executable=str(self.cli),
            cpu_threads=1, timeout_seconds=30,
        )
        self.assertEqual(result.backend, "whisper.cpp-local")
        self.assertEqual(result.language, "en")
        self.assertEqual([w.text for w in result.words], ["Hello", "world!"])
        probe = subprocess.run([
            shutil.which("ffprobe"), "-v", "error", "-show_entries",
            "format=duration", "-of", "json", str(self.video)
        ], capture_output=True, text=True, check=True, timeout=15)
        duration = float(json.loads(probe.stdout)["format"]["duration"])
        for word in result.words:
            self.assertGreaterEqual(word.start_seconds, 0)
            self.assertGreater(word.end_seconds, word.start_seconds)
            self.assertLessEqual(word.end_seconds, duration + 0.02)


    async def test_rejects_token_times_beyond_ffprobe_duration(self):
        script = self.cli.read_text(encoding="utf-8").replace("'to':800", "'to':9000")
        self.cli.write_text(script, encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "außerhalb der ffprobe-Quelldauer"):
            await transcribe_whisper_cpp(
                self.video, self.model, language="en", executable=str(self.cli),
                cpu_threads=1, timeout_seconds=30,
            )

    async def test_missing_cli_fails_closed_without_network_or_model_download(self):
        with self.assertRaisesRegex(RuntimeError, "CLI fehlt"):
            await transcribe_whisper_cpp(
                self.video, self.model, language="en",
                executable=str(self.root / "missing-whisper-cli"),
            )

    async def test_invalid_ggml_model_rejected_before_process_launch(self):
        invalid = self.root / "missing.ggml"
        with self.assertRaisesRegex(ValueError, "GGML-Datei"):
            await transcribe_whisper_cpp(
                self.video, invalid, language="en", executable=str(self.cli),
            )


if __name__ == "__main__":
    unittest.main()
