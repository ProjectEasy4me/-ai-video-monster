from __future__ import annotations

import asyncio
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

os.environ.setdefault("TELEGRAM_BOT_TOKEN", "123456:TEST_TOKEN")

from telegram.error import NetworkError
from bot import download_telegram_file


class TelegramDownloadRecoveryTests(unittest.IsolatedAsyncioTestCase):
    async def test_retries_two_resets_from_fresh_files_and_publishes_only_complete_download(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "upload.mp4"
            target.write_bytes(b"previous-good-file")
            class FlakyFile:
                attempts = 0
                async def download_to_drive(self, *, custom_path, **_kwargs):
                    self.attempts += 1
                    path = Path(custom_path)
                    path.write_bytes(f"partial-{self.attempts}".encode())
                    if self.attempts < 3:
                        raise NetworkError("connection reset during download")
                    path.write_bytes(b"complete-video-payload")
            telegram_file = FlakyFile()
            class FakeBot:
                get_file_calls = 0
                async def get_file(self, _file_id, **_kwargs):
                    self.get_file_calls += 1
                    return telegram_file
            fake = FakeBot()
            with patch("bot.asyncio.sleep", new=AsyncMock()) as sleep:
                await download_telegram_file(fake, "file-id", target)
            self.assertEqual(fake.get_file_calls, 3)
            self.assertEqual(telegram_file.attempts, 3)
            self.assertEqual(target.read_bytes(), b"complete-video-payload")
            self.assertEqual(list(Path(directory).glob("*.download")), [])
            self.assertEqual(sleep.await_count, 2)
            self.assertEqual([call.args[0] for call in sleep.await_args_list], [0.5, 1.0])

    async def test_retry_exhaustion_preserves_existing_destination_and_cleans_partials(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "upload.mp4"
            target.write_bytes(b"known-good")
            class AlwaysReset:
                attempts = 0
                async def download_to_drive(self, *, custom_path, **_kwargs):
                    self.attempts += 1
                    Path(custom_path).write_bytes(b"truncated")
                    raise NetworkError("repeated connection reset")
            telegram_file = AlwaysReset()
            class FakeBot:
                async def get_file(self, _file_id, **_kwargs):
                    return telegram_file
            with patch("bot.asyncio.sleep", new=AsyncMock()) as sleep:
                with self.assertRaises(NetworkError):
                    await download_telegram_file(FakeBot(), "file-id", target)
            self.assertEqual(telegram_file.attempts, 3)
            self.assertEqual(target.read_bytes(), b"known-good")
            self.assertEqual(list(Path(directory).glob("*.download")), [])
            self.assertEqual(sleep.await_count, 2)

    async def test_permanent_download_error_is_not_retried(self):
        class FakeBot:
            calls = 0
            async def get_file(self, _file_id, **_kwargs):
                self.calls += 1
                raise ValueError("invalid file identifier")
        fake = FakeBot()
        with tempfile.TemporaryDirectory() as directory:
            with patch("bot.asyncio.sleep", new=AsyncMock()) as sleep:
                with self.assertRaisesRegex(ValueError, "invalid file identifier"):
                    await download_telegram_file(fake, "bad-id", Path(directory) / "x.mp4")
        self.assertEqual(fake.calls, 1)
        sleep.assert_not_awaited()

    async def test_cancellation_removes_partial_and_preserves_existing_file(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "upload.mp4"
            target.write_bytes(b"previous-good")
            class CancelledFile:
                async def download_to_drive(self, *, custom_path, **_kwargs):
                    Path(custom_path).write_bytes(b"partial")
                    raise asyncio.CancelledError()
            class FakeBot:
                async def get_file(self, _file_id, **_kwargs):
                    return CancelledFile()
            with self.assertRaises(asyncio.CancelledError):
                await download_telegram_file(FakeBot(), "file-id", target)
            self.assertEqual(target.read_bytes(), b"previous-good")
            self.assertEqual(list(Path(directory).glob("*.download")), [])


if __name__ == "__main__":
    unittest.main()
