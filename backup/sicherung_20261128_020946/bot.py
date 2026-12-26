
import os
import logging
import uuid
from pathlib import Path

from dotenv import load_dotenv
from telegram import Update
from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    ContextTypes,
    filters,
)

load_dotenv()

TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")

if not TOKEN:
    raise RuntimeError(
        "TELEGRAM_BOT_TOKEN fehlt in der .env-Datei!"
    )

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

VIDEO_DIR = Path("videos")
VIDEO_DIR.mkdir(exist_ok=True)

MAX_VIDEO_SIZE = 19 * 1024 * 1024


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "🔥 Willkommen beim AI Video Editor!\n\n"
        "1. Schicke mir ein Video.\n"
        "2. Schreibe deinen Bearbeitungs-Prompt.\n\n"
        "Beispiel: Erstelle einen aggressiven BMW-Edit."
    )


async def receive_video(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE
):
    message = update.message
    video = message.video or message.document

    if video.file_size and video.file_size > MAX_VIDEO_SIZE:
        await message.reply_text(
            "❌ Das Video ist zu groß. Bitte maximal 19 MB senden."
        )
        return

    old_path = context.user_data.get("video_path")
    if old_path:
        Path(old_path).unlink(missing_ok=True)

    filename = f"{uuid.uuid4().hex}.mp4"
    video_path = VIDEO_DIR / filename

    try:
        telegram_file = await context.bot.get_file(video.file_id)
        await telegram_file.download_to_drive(
            custom_path=str(video_path)
        )

        context.user_data["video_path"] = str(video_path)

        await message.reply_text(
            "✅ Video erhalten!\n\n"
            "Jetzt beschreibe, wie ich es bearbeiten soll."
        )

    except Exception:
        logger.exception("Fehler beim Video-Download")
        video_path.unlink(missing_ok=True)
        await message.reply_text(
            "❌ Video konnte nicht heruntergeladen werden."
        )


async def receive_prompt(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE
):
    video_path = context.user_data.get("video_path")

    if not video_path or not Path(video_path).is_file():
        await update.message.reply_text(
            "Bitte schicke zuerst ein Video."
        )
        return

    prompt = update.message.text.strip()

    if not prompt:
        await update.message.reply_text(
            "Bitte beschreibe deine gewünschten Änderungen."
        )
        return

    context.user_data["prompt"] = prompt

    await update.message.reply_text(
        "🔥 Prompt gespeichert!\n\n"
        f"Dein Wunsch: {prompt}\n\n"
        "Das Video ist bereit für die Bearbeitung. "
        "Die KI-Bearbeitung wird als nächster Schritt angeschlossen."
    )


async def cancel(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE
):
    old_path = context.user_data.pop("video_path", None)
    context.user_data.pop("prompt", None)

    if old_path:
        Path(old_path).unlink(missing_ok=True)

    await update.message.reply_text(
        "Vorgang abgebrochen. Schicke /start für einen Neustart."
    )


def main():
    app = Application.builder().token(TOKEN).build()

    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("cancel", cancel))

    app.add_handler(
        MessageHandler(
            filters.VIDEO | filters.Document.VIDEO,
            receive_video
        )
    )

    app.add_handler(
        MessageHandler(
            filters.TEXT & ~filters.COMMAND,
            receive_prompt
        )
    )

    print("🔥 Telegram Video Editor läuft!")

    app.run_polling()


if __name__ == "__main__":
    main()

