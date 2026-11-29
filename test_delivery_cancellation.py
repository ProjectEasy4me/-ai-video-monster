import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from engines.delivery_worker import compress_for_delivery


class DeliveryCompressionCancellationTests(unittest.IsolatedAsyncioTestCase):
    async def test_compressed_copy_cleanup_ignores_filesystem_errors(self):
        from engines.delivery_worker import _cleanup_compressed_copy

        with patch.object(
            Path, "unlink", side_effect=PermissionError("blocked")
        ):
            _cleanup_compressed_copy(Path("temporary.delivery.mp4"), "job-1")

    async def test_timed_out_compression_kills_ffmpeg(self):
        class FakeProcess:
            def __init__(self):
                self.killed = False
                self.waited = False

            async def communicate(self):
                raise asyncio.TimeoutError

            def kill(self):
                self.killed = True

            async def wait(self):
                self.waited = True
                return -9

        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "large.mp4"
            source.write_bytes(b"input video")
            process = FakeProcess()

            with patch(
                "engines.delivery_worker.MAX_UPLOAD_BYTES",
                1,
            ), patch(
                "engines.delivery_worker.asyncio.create_subprocess_exec",
                return_value=process,
            ):
                with self.assertRaisesRegex(RuntimeError, "10 Minuten"):
                    await compress_for_delivery(source)

            self.assertTrue(process.killed)
            self.assertTrue(process.waited)
            self.assertFalse(source.with_name("large.delivery.mp4").exists())

    async def test_cancelled_compression_terminates_ffmpeg(self):
        class FakeProcess:
            def __init__(self):
                self.terminated = False
                self.waited = False

            async def communicate(self):
                await asyncio.Event().wait()

            def terminate(self):
                self.terminated = True

            async def wait(self):
                self.waited = True
                return 0

        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "large.mp4"
            source.write_bytes(b"input video")
            process = FakeProcess()

            with patch(
                "engines.delivery_worker.MAX_UPLOAD_BYTES",
                1,
            ), patch(
                "engines.delivery_worker.asyncio.create_subprocess_exec",
                return_value=process,
            ):
                task = asyncio.create_task(compress_for_delivery(source))
                await asyncio.sleep(0)
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task

            self.assertTrue(process.terminated)
            self.assertTrue(process.waited)
            self.assertFalse(source.with_name("large.delivery.mp4").exists())


if __name__ == "__main__":
    unittest.main()
