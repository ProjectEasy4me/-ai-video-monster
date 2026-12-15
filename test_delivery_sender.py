import asyncio
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

os.environ.setdefault("TELEGRAM_BOT_TOKEN", "123456:TEST_TOKEN")
import bot
from telegram.error import BadRequest, RetryAfter
from engines.delivery_worker import PermanentDeliveryError, RetryableDeliveryError, MAX_UPLOAD_BYTES


class TelegramDeliverySenderClassificationTests(unittest.IsolatedAsyncioTestCase):
    async def test_retry_after_is_classified_as_safe_retry_with_exact_delay(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "ready.mp4"
            video.write_bytes(b"video")
            app = SimpleNamespace(bot=SimpleNamespace(send_video=AsyncMock(side_effect=RetryAfter(73))))
            with self.assertRaises(RetryableDeliveryError) as raised:
                await bot.send_delivery(app, {"output_path": str(video), "user_id": 123})
            self.assertEqual(raised.exception.retry_after_seconds, 73)
            app.bot.send_video.assert_awaited_once()

    async def test_bad_request_is_classified_as_permanent_rejection(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "ready.mp4"
            video.write_bytes(b"video")
            app = SimpleNamespace(bot=SimpleNamespace(send_video=AsyncMock(side_effect=BadRequest("invalid request"))))
            with self.assertRaises(PermanentDeliveryError):
                await bot.send_delivery(app, {"output_path": str(video), "user_id": 123})
            app.bot.send_video.assert_awaited_once()

    async def test_oversized_file_is_rejected_before_telegram_api_call(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "too-large.mp4"
            with video.open("wb") as stream:
                stream.truncate(MAX_UPLOAD_BYTES + 1)
            app = SimpleNamespace(bot=SimpleNamespace(send_video=AsyncMock()))
            with self.assertRaisesRegex(PermanentDeliveryError, "Versandlimit"):
                await bot.send_delivery(app, {"output_path": str(video), "user_id": 123})
            app.bot.send_video.assert_not_awaited()

    async def test_missing_file_is_permanent_preflight_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            app = SimpleNamespace(bot=SimpleNamespace(send_video=AsyncMock()))
            with self.assertRaises(PermanentDeliveryError):
                await bot.send_delivery(app, {"output_path": str(Path(directory) / "missing.mp4"), "user_id": 123})
            app.bot.send_video.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
