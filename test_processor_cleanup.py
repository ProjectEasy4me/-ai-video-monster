import asyncio
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from engines import processor
from engines.errors import PermanentJobError
from engines.errors import PermanentJobError


class ProcessorCleanupTests(unittest.IsolatedAsyncioTestCase):
    async def test_partial_local_output_is_removed_when_render_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "input.mp4"
            source.write_bytes(b"input")
            processor.OUTPUT_DIR = Path(directory) / "out"

            async def failed_render(**kwargs):
                Path(kwargs["output_path"]).write_bytes(b"partial")
                return {"success": False, "error": "simulated failure"}

            metadata = {"streams": [{"codec_type": "video", "width": 640, "height": 480}]}
            with patch.object(
                processor, "probe_video", return_value=metadata
            ), patch.object(
                processor, "render_video", side_effect=failed_render
            ):
                with self.assertRaises(RuntimeError):
                    await processor.process_video_job({
                        "id": "local-fail",
                        "prompt": "Schwarz-Weiß",
                        "input_path": str(source),
                    })

            self.assertEqual(list(processor.OUTPUT_DIR.glob("*.mp4")), [])

    async def test_corrupt_input_is_rejected_before_render(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "corrupt.mp4"
            source.write_bytes(b"not-a-video")
            processor.OUTPUT_DIR = Path(directory) / "out"
            with patch.object(processor, "probe_video", side_effect=RuntimeError("bad media")):
                with self.assertRaises(PermanentJobError):
                    await processor.process_video_job({
                        "id": "corrupt-input",
                        "prompt": "Schwarz-Weiß",
                        "input_path": str(source),
                    })

    async def test_partial_t2v_output_is_removed_when_generation_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            processor.OUTPUT_DIR = Path(directory)
            old_key = os.environ.get("AGNES_API_KEY")
            os.environ["AGNES_API_KEY"] = "mock-key"

            async def failed_generate(**kwargs):
                Path(kwargs["output_path"]).write_bytes(b"partial")
                raise RuntimeError("simulated provider failure")

            try:
                import engines.agnes_engine as agnes
                with patch.object(agnes, "generate_video", side_effect=failed_generate):
                    with self.assertRaisesRegex(RuntimeError, "simulated provider failure"):
                        await processor.process_video_job({
                            "id": "t2v-fail",
                            "prompt": "Ein Sportwagen im Querformat 16:9",
                            "input_path": "",
                        })
                self.assertEqual(list(Path(directory).glob("*.mp4")), [])
            finally:
                if old_key is None:
                    os.environ.pop("AGNES_API_KEY", None)
                else:
                    os.environ["AGNES_API_KEY"] = old_key


if __name__ == "__main__":
    unittest.main()
