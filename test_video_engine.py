import asyncio
import tempfile
import unittest
from pathlib import Path

from engines.video_engine import render_video


class VideoFilterSafetyTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.source = Path(self.temp_dir.name) / "input.mp4"
        self.source.write_bytes(b"placeholder")
        self.output = Path(self.temp_dir.name) / "output.mp4"

    async def test_video_filtergraph_injection_is_rejected(self):
        payloads = (
            "eq=contrast=1.2,drawtext=text=INJECTED",
            "eq=contrast=1.2;[0:v]null",
            "eq=contrast=1.2[unsafe]",
            "eq=contrast=1.2\nmovie=secret.mp4",
        )
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "Nicht erlaubter Videoeffekt"):
                    await render_video(
                        self.source,
                        self.output,
                        video_filters=[payload],
                    )

    async def test_audio_filtergraph_injection_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Nicht erlaubter Audioeffekt"):
            await render_video(
                self.source,
                self.output,
                audio_filters=["volume=1.5,amovie=secret.mp4"],
            )

    async def test_empty_filter_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Nicht erlaubter Videoeffekt"):
            await render_video(
                self.source,
                self.output,
                video_filters=[""],
            )


if __name__ == "__main__":
    unittest.main()
