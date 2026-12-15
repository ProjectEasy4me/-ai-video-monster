import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock


class TelegramUploadTimeoutTests(unittest.IsolatedAsyncioTestCase):
    async def test_video_upload_uses_long_write_timeout_and_closes_file(self):
        os.environ.setdefault("TELEGRAM_BOT_TOKEN", "123456:TEST_TOKEN")
        import bot

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "ready.mp4"
            output.write_bytes(b"valid-test-video")
            captured = {}

            async def send_video(**kwargs):
                captured.update(kwargs)
                self.assertEqual(kwargs["video"].read(), b"valid-test-video")

            app = SimpleNamespace(bot=SimpleNamespace(send_video=send_video))
            await bot.send_delivery(app, {
                "output_path": str(output),
                "user_id": 123456,
            })

            self.assertEqual(captured["connect_timeout"], 30)
            self.assertEqual(captured["write_timeout"], 600)
            self.assertEqual(captured["read_timeout"], 120)
            self.assertEqual(captured["pool_timeout"], 30)
            self.assertTrue(captured["supports_streaming"])
            self.assertTrue(captured["video"].closed)

    async def test_oversized_video_is_rejected_before_telegram_call(self):
        os.environ.setdefault("TELEGRAM_BOT_TOKEN", "123456:TEST_TOKEN")
        import bot

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "oversized.mp4"
            output.write_bytes(b"x")
            sender = AsyncMock()
            app = SimpleNamespace(bot=SimpleNamespace(send_video=sender))
            with unittest.mock.patch("bot.MAX_UPLOAD_BYTES", 0):
                with self.assertRaises(bot.PermanentDeliveryError):
                    await bot.send_delivery(app, {
                        "output_path": str(output),
                        "user_id": 123456,
                    })
            sender.assert_not_awaited()
