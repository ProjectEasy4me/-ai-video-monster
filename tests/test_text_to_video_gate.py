import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

with patch.dict(os.environ, {"TELEGRAM_BOT_TOKEN": "123456:TEST_TOKEN"}):
    import bot

from engines.user_messages import is_paid_generation_allowed


class FakeMessage:
    def __init__(self, text="Create a cinematic video"):
        self.text = text
        self.from_user = SimpleNamespace(id=12345)
        self.reply_text = AsyncMock()


class TextToVideoGateTests(unittest.IsolatedAsyncioTestCase):
    async def test_configured_api_key_without_paid_opt_in_does_not_create_job(self):
        message = FakeMessage()
        update = SimpleNamespace(message=message)
        context = SimpleNamespace(user_data={})

        with patch.dict(os.environ, {
            "AGNES_API_KEY": "configured-test-key",
            "AGNES_ALLOW_PAID": "false",
        }), patch("bot.database.create_job") as create_job:
            await bot.receive_prompt(update, context)

        create_job.assert_not_called()
        message.reply_text.assert_awaited_once()
        self.assertIn("Kostenschutz", message.reply_text.await_args.args[0])
        self.assertIn("AGNES_ALLOW_PAID=true", message.reply_text.await_args.args[0])

    async def test_missing_paid_opt_in_is_rejected_before_job_creation(self):
        message = FakeMessage()
        update = SimpleNamespace(message=message)
        context = SimpleNamespace(user_data={})

        with patch.dict(os.environ, {
            "AGNES_API_KEY": "configured-test-key",
            "AGNES_ALLOW_PAID": "",
        }), patch("bot.database.create_job") as create_job:
            await bot.receive_prompt(update, context)

        create_job.assert_not_called()
        self.assertIn("standardmäßig deaktiviert", message.reply_text.await_args.args[0])

    async def test_explicit_paid_opt_in_allows_job_queueing_without_calling_provider(self):
        message = FakeMessage()
        update = SimpleNamespace(message=message)
        context = SimpleNamespace(user_data={})

        with patch.dict(os.environ, {
            "AGNES_API_KEY": "configured-test-key",
            "AGNES_ALLOW_PAID": "true",
        }), patch("bot.database.create_job", return_value="0123456789abcdef") as create_job:
            await bot.receive_prompt(update, context)

        create_job.assert_called_once_with(
            user_id=12345,
            prompt="Create a cinematic video",
            input_path=None,
            require_staged_upload=False,
        )
        message.reply_text.assert_awaited_once()
        self.assertIn("Auftrag erfolgreich gespeichert", message.reply_text.await_args.args[0])

    async def test_existing_video_edit_remains_available_without_paid_opt_in(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "input.mp4"
            video.write_bytes(b"local input")
            message = FakeMessage("Make this video black and white")
            update = SimpleNamespace(message=message)
            context = SimpleNamespace(user_data={"video_path": str(video)})

            with patch.dict(os.environ, {
                "AGNES_API_KEY": "",
                "AGNES_ALLOW_PAID": "false",
            }), patch("bot.database.create_job", return_value="abcdef0123456789") as create_job:
                await bot.receive_prompt(update, context)

        create_job.assert_called_once_with(
            user_id=12345,
            prompt="Make this video black and white",
            input_path=str(video),
            require_staged_upload=True,
        )
        self.assertNotIn("video_path", context.user_data)

    def test_paid_generation_requires_explicit_recognized_value(self):
        for value in ("1", "true", "yes", "on", " TRUE "):
            with self.subTest(value=value):
                self.assertTrue(is_paid_generation_allowed(value))
        for value in (None, "", "false", "0", "enabled", "true please"):
            with self.subTest(value=value):
                self.assertFalse(is_paid_generation_allowed(value))


if __name__ == "__main__":
    unittest.main()
