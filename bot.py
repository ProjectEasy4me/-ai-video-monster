from __future__ import annotations

import asyncio
from contextlib import ExitStack
import logging
import math
import os
import re
import shutil
import stat
import tempfile
import uuid
from pathlib import Path

from dotenv import load_dotenv
from telegram import InputMediaPhoto, Update
from telegram.error import BadRequest, Forbidden, NetworkError, RetryAfter
from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    ContextTypes,
    filters,
)

from engines import database
from engines.atomic_files import durable_replace_with_lease
from engines.processor import process_video_job
from engines.audio_tracks import parse_audio_layer_caption
from engines.video_engine import probe_video
from engines.scene_analysis import (
    MAX_PREVIEW_SCENES,
    analyze_scenes,
    create_scene_previews,
    export_tiktok_video,
    render_subtitle_preview,
    format_scene_report,
    format_scene_segments,
    format_tiktok_cut_plan,
)
from engines.subtitle_engine import (
    build_ass, build_subtitle_preview_text, parse_subtitles, edit_subtitle_cue,
    SubtitlePathDetachedError,
)
from engines.speech_alignment import (
    align_transcript_words, transcribe_local_words, write_word_vtt,
)
from engines.whisper_cpp import transcribe_whisper_cpp_with_fallback
from engines.errors import PermanentJobError
from engines.user_messages import format_processing_failure
from engines.user_messages import is_paid_generation_allowed
from engines.worker import create_worker
from engines.delivery_worker import (
    DeliveryWorker, PermanentDeliveryError, RetryableDeliveryError,
    MAX_UPLOAD_BYTES,
)
from engines.file_cleanup import (
    cleanup_delivered_outputs, cleanup_stale_uploads,
    cleanup_stale_delivery_artifacts, cleanup_stale_render_artifacts,
)
from engines.runtime_health import format_runtime_health
from engines.user_messages import format_text_to_video_availability
from engines.upload_validation import (
    validate_downloaded_video,
    validate_video_metadata,
    remove_temporary_upload,
)

load_dotenv()

TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")

if not TOKEN:
    raise RuntimeError("TELEGRAM_BOT_TOKEN fehlt in der .env-Datei!")

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)

logger = logging.getLogger(__name__)

VIDEO_DIR = Path("videos")
VIDEO_DIR.mkdir(exist_ok=True)

MAX_VIDEO_SIZE = 19 * 1024 * 1024
MAX_AUDIO_SIZE = 19 * 1024 * 1024
MAX_STAGED_AUDIO_LAYERS = 12
MAX_PROMPT_LENGTH = 4000

# Telegram's library defaults are intentionally short. Explicit budgets are
# required for multi-megabyte uploads on mobile connections.
TELEGRAM_CONNECT_TIMEOUT = 30
TELEGRAM_POOL_TIMEOUT = 30
TELEGRAM_DOWNLOAD_READ_TIMEOUT = 600
TELEGRAM_DOWNLOAD_WRITE_TIMEOUT = 60
TELEGRAM_GET_FILE_READ_TIMEOUT = 120
TELEGRAM_DOWNLOAD_ATTEMPTS = 3


async def download_telegram_file(bot, file_id: str, target: str | Path) -> None:
    """Retry transient transfers from byte zero and atomically publish a complete file."""
    destination = Path(target)
    for attempt in range(TELEGRAM_DOWNLOAD_ATTEMPTS):
        temporary = destination.with_name(
            f".{destination.name}.{uuid.uuid4().hex}.download"
        )
        try:
            telegram_file = await bot.get_file(
                file_id,
                connect_timeout=TELEGRAM_CONNECT_TIMEOUT,
                read_timeout=TELEGRAM_GET_FILE_READ_TIMEOUT,
                pool_timeout=TELEGRAM_POOL_TIMEOUT,
            )
            await telegram_file.download_to_drive(
                custom_path=str(temporary),
                connect_timeout=TELEGRAM_CONNECT_TIMEOUT,
                read_timeout=TELEGRAM_DOWNLOAD_READ_TIMEOUT,
                write_timeout=TELEGRAM_DOWNLOAD_WRITE_TIMEOUT,
                pool_timeout=TELEGRAM_POOL_TIMEOUT,
            )
            try:
                mode = temporary.lstat().st_mode
            except OSError as exc:
                raise RuntimeError("Telegram-Download wurde nicht vollständig angelegt") from exc
            if not stat.S_ISREG(mode):
                raise ValueError("Telegram-Download ist keine reguläre Datei")
            # Retry from byte zero rather than appending to an uncertain partial
            # stream; publish only after the complete sibling is durable.
            durable_replace_with_lease(temporary, destination)
            return
        except (NetworkError, ConnectionError, TimeoutError):
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                logger.warning(
                    "Unvollständiger Telegram-Download konnte nicht entfernt werden: %s",
                    temporary,
                    exc_info=True,
                )
            if attempt + 1 < TELEGRAM_DOWNLOAD_ATTEMPTS:
                await asyncio.sleep(min(2.0, 0.5 * (2 ** attempt)))
                continue
            raise
        except BaseException:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                logger.warning(
                    "Unvollständiger Telegram-Download konnte nicht entfernt werden: %s",
                    temporary,
                    exc_info=True,
                )
            raise



async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    ai_video_help = format_text_to_video_availability(
        os.getenv("AGNES_API_KEY"),
        os.getenv("AGNES_ALLOW_PAID"),
    )
    await update.message.reply_text(
        "🔥 AI VIDEO MONSTER\n\n"
        "🎬 Videobearbeitung:\n"
        "Schicke mir ein Video und beschreibe deinen gewünschten Edit.\n\n"
        + ai_video_help
        + "Dein Auftrag wird automatisch verarbeitet.\n\n"
        "Mit /status siehst du deine Auftragsübersicht und die letzten Aufträge.\n"
        "Mit /health prüfst du den Systemstatus und freien Speicher.\n"
        "Mit /analyze erhältst du Szenen-Vorschauen und einen TikTok-Schnittplan.\n"
        "Zusätzliche Musik, Voice-over und SFX: Audio senden, Caption z. B. „music start=0 gain=-6 fadein=0.5 fadeout=0.5“ oder „voice start=2.5“.\n"
        "Mit /audio_clear entfernst du alle vorgemerkten Audio-Layer.\n"
        "Sende .srt- oder .vtt-Dateien für bis zu fünf Sprachfassungen; der Bot zeigt eine Textvorschau und rendert je Sprache ein Video.\n"
        "Mit /subtitles bold center word-pop de karaoke aktivierst du wortweise Karaoke-Hervorhebung.\n"
        "Mit /subtitle_align de nutzt du ein bereits lokal installiertes Whisper-Modell für echte Wortzeitmarken.\n"
        "Mit /subtitle_preview 1.5 siehst du eine visuelle FFmpeg-Vorschau; /subtitle_edit korrigiert einzelne Cues.\n"
        "Mit /capabilities siehst du alle verfügbaren Funktionen.\n"
        "Mit /cancel verwirfst du ein noch nicht abgesendetes Video.\n"
        "Mit /canceljob AUFTRAGSNUMMER brichst du einen wartenden Auftrag ab.\n"
        "Mit /retrydelivery AUFTRAGSNUMMER startest du einen fehlgeschlagenen Video-Versand erneut. "
        "Für unklare Sendungen ist /retrydelivery AUFTRAGSNUMMER DUPLICATE_RISK erforderlich."
    )

async def configure_subtitles(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Configure a language-specific subtitle variant and karaoke presentation."""
    if len(context.args) > 5:
        await update.effective_message.reply_text(
            "Nutzung: /subtitles [tiktok|bold|minimal] [bottom|center|top] "
            "[none|fade|pop|word-pop|word-fade|word-bounce] [de|en|...] [karaoke|plain]\n"
            "Beispiel: /subtitles bold center word-pop de karaoke"
        )
        return
    current = context.user_data.get("subtitle_options", {})
    values = {
        "style": context.args[0].lower() if len(context.args) > 0 else current.get("style", "tiktok"),
        "position": context.args[1].lower() if len(context.args) > 1 else current.get("position", "bottom"),
        "animation": context.args[2].lower() if len(context.args) > 2 else current.get("animation", "fade"),
        "language": context.args[3].lower() if len(context.args) > 3 else current.get("language", "de"),
        "karaoke": (context.args[4].lower() == "karaoke") if len(context.args) > 4 else current.get("karaoke", True),
    }
    if len(context.args) > 4 and context.args[4].lower() not in ("karaoke", "plain"):
        await update.effective_message.reply_text("Der letzte Wert muss karaoke oder plain sein.")
        return
    try:
        build_ass(
            "1\n00:00:00,000 --> 00:00:01,000\nPreview",
            style=values["style"], position=values["position"],
            animation=values["animation"], language=values["language"],
        )
    except ValueError as exc:
        await update.effective_message.reply_text(f"❌ {exc}")
        return
    context.user_data["subtitle_options"] = values
    await update.effective_message.reply_text(
        "✅ Profil für Sprachfassung "
        f"{values['language']}: {values['style']} · {values['position']} · "
        f"{values['animation']} · {'Karaoke' if values['karaoke'] else 'normal'}.\n"
        "Sende jetzt die passende .srt- oder .vtt-Datei. Du kannst bis zu fünf Sprachfassungen hochladen."
    )


async def receive_subtitles(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Validate and stage one SRT/WebVTT track for a language-specific MP4 variant."""
    message = update.effective_message
    document = message.document
    filename = (document.file_name or "").lower() if document else ""
    suffix = Path(filename).suffix
    if suffix not in (".srt", ".vtt"):
        await message.reply_text("Bitte sende eine .srt- oder .vtt-Datei als Dokument.")
        return
    if document.file_size is not None and document.file_size > 1024 * 1024:
        await message.reply_text("Die Untertiteldatei darf höchstens 1 MiB groß sein.")
        return
    options = context.user_data.get("subtitle_options", {})
    language = options.get("language", "de")
    target = VIDEO_DIR / f"subtitles_{update.effective_user.id}_{language}_{uuid.uuid4().hex}{suffix}"
    try:
        await download_telegram_file(context.bot, document.file_id, target)
        if target.is_symlink() or not target.is_file() or target.stat().st_size > 1024 * 1024:
            raise ValueError("Die Untertiteldatei ist ungültig oder zu groß.")
        raw = target.read_bytes()
        subtitle_format = "vtt" if suffix == ".vtt" else "srt"
        preview = build_subtitle_preview_text(raw, format=subtitle_format)
    except (OSError, ValueError, BadRequest) as exc:
        target.unlink(missing_ok=True)
        await message.reply_text(f"❌ Untertitel konnten nicht übernommen werden: {exc}")
        return

    tracks = context.user_data.setdefault("subtitle_tracks", {})
    previous = tracks.get(language)
    if previous:
        remove_temporary_upload(previous, VIDEO_DIR)
    if language not in tracks and len(tracks) >= 5:
        target.unlink(missing_ok=True)
        await message.reply_text("Es sind maximal fünf Sprachfassungen pro Schnitt erlaubt.")
        return
    tracks[language] = str(target)
    context.user_data["subtitle_formats"] = context.user_data.get("subtitle_formats", {})
    context.user_data["subtitle_formats"][language] = subtitle_format
    await message.reply_text(
        f"✅ Untertitelvorschau · {language} · {len(parse_subtitles(raw, subtitle_format))} Cues\n"
        f"{preview}\n\nSende weitere Sprachfassungen oder starte /analyze."
    )


async def receive_audio(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Stage an independently timed music, voice-over, or SFX input for TikTok export."""
    message = update.effective_message
    media = message.audio or message.voice or message.document
    if media is None:
        await message.reply_text("Bitte sende eine Audiodatei oder Sprachnachricht.")
        return
    if media.file_size is not None and media.file_size > MAX_AUDIO_SIZE:
        await message.reply_text("Audiospuren dürfen höchstens 19 MiB groß sein.")
        return

    filename = getattr(media, "file_name", None) or ""
    suffix = Path(filename).suffix.lower()
    supported_suffixes = {
        ".mp3", ".wav", ".m4a", ".aac", ".ogg", ".opus", ".flac", ".aiff", ".wma",
    }
    mime_type = getattr(media, "mime_type", None)
    if suffix and suffix not in supported_suffixes:
        await message.reply_text("Unterstützte Audioformate: MP3, WAV, M4A, AAC, OGG, OPUS, FLAC, AIFF und WMA.")
        return
    if mime_type and not mime_type.startswith("audio/") and suffix not in supported_suffixes:
        await message.reply_text("Die Datei muss ein unterstütztes Audioformat enthalten.")
        return
    if not suffix:
        suffix = ".ogg" if message.voice else ".audio"

    try:
        layer_options = parse_audio_layer_caption(message.caption)
    except ValueError as exc:
        await message.reply_text(
            f"❌ {exc}\nBeispiele: music start=0 gain=-6 fadein=0.5 fadeout=0.5 · "
            "voice start=2.5 gain=-2 · sfx start=4.2 gain=-8 · music loop=true"
        )
        return

    layers = context.user_data.setdefault("audio_layers", [])
    if not isinstance(layers, list) or len(layers) >= MAX_STAGED_AUDIO_LAYERS:
        await message.reply_text("Es sind maximal zwölf Audio-Layer pro Schnitt erlaubt.")
        return

    target = VIDEO_DIR / f"audio_{uuid.uuid4().hex}{suffix}"
    registered = False
    try:
        await download_telegram_file(context.bot, media.file_id, target)
        if target.is_symlink() or not target.is_file() or target.stat().st_size > MAX_AUDIO_SIZE:
            raise ValueError("Die heruntergeladene Audiodatei ist ungültig oder zu groß.")
        metadata = await probe_video(target)
        audio_streams = [
            stream for stream in metadata.get("streams", [])
            if stream.get("codec_type") == "audio"
        ]
        if len(audio_streams) != 1:
            raise ValueError("Jeder Audio-Layer muss genau eine Audiospur enthalten.")
        raw_duration = audio_streams[0].get("duration") or metadata.get("format", {}).get("duration")
        duration = float(raw_duration)
        if not math.isfinite(duration) or not 0 < duration <= 600:
            raise ValueError("Die Audiospur muss länger als 0 und höchstens 600 Sekunden sein.")

        database.register_staged_upload(update.effective_user.id, target)
        registered = True
        layer = {"path": str(target), **layer_options}
        layers.append(layer)
        await message.reply_text(
            f"✅ Audio-Layer {len(layers)}/{MAX_STAGED_AUDIO_LAYERS} gespeichert: "
            f"{layer['role']} · Start {layer['start_seconds']:.2f}s · "
            f"Gain {layer['gain_db']:+.1f} dB · "
            f"{'Ducking aktiv' if layer['ducking'] else 'ohne Ducking'} · "
            f"{'Wiederholung aktiv' if layer['loop'] else 'einmalig'}. "
            "Mit /analyze wird die Spur in den TikTok-Mix übernommen."
        )
    except asyncio.CancelledError:
        if registered:
            database.release_staged_upload(target, update.effective_user.id)
        remove_temporary_upload(target, VIDEO_DIR)
        raise
    except (OSError, ValueError, RuntimeError, TypeError) as exc:
        if registered:
            database.release_staged_upload(target, update.effective_user.id)
        remove_temporary_upload(target, VIDEO_DIR)
        await message.reply_text(f"❌ Audio-Layer konnte nicht übernommen werden: {exc}")


async def clear_audio_layers(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Release every staged audio input owned by this Telegram user."""
    layers = context.user_data.pop("audio_layers", [])
    removed = 0
    for layer in layers if isinstance(layers, list) else []:
        path = layer.get("path") if isinstance(layer, dict) else None
        if not isinstance(path, str):
            continue
        database.release_staged_upload(path, update.effective_user.id)
        if remove_temporary_upload(path, VIDEO_DIR):
            removed += 1
    await update.effective_message.reply_text(
        f"Audio-Layer entfernt: {removed}. Du kannst neue Musik-, Voice-over- oder SFX-Spuren senden."
    )


async def analyze_video(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Analyze the staged upload and return scene previews plus an edit plan."""
    message = update.effective_message
    video_path = context.user_data.get("video_path")
    if not video_path:
        await message.reply_text(
            "Sende zuerst ein Video und starte danach /analyze. "
            "Dein Video bleibt anschließend für einen normalen Bearbeitungs-Prompt verfügbar."
        )
        return

    if len(context.args) > 4:
        await message.reply_text(
            "Nutzung: /analyze [Schwellenwert] [Dauer 5–60s] [Szenen 1–10] [auto|720p|1080p]"
        )
        return
    threshold, target_duration, max_plan_scenes, resolution = 0.30, 20.0, 8, "auto"
    try:
        if len(context.args) >= 1:
            threshold = float(context.args[0].replace(",", "."))
        if len(context.args) >= 2:
            target_duration = float(context.args[1].replace(",", "."))
        if len(context.args) >= 3:
            max_plan_scenes = int(context.args[2])
        if len(context.args) >= 4:
            resolution = context.args[3].lower()
    except (TypeError, ValueError, OverflowError):
        await message.reply_text(
            "Ungültige Parameter. Beispiel: /analyze 0.30 20 8 auto"
        )
        return
    if not math.isfinite(threshold) or not 0.05 <= threshold <= 0.95:
        await message.reply_text("Der Schwellenwert muss zwischen 0.05 und 0.95 liegen.")
        return
    if not math.isfinite(target_duration) or not 5 <= target_duration <= 60:
        await message.reply_text("Die TikTok-Dauer muss zwischen 5 und 60 Sekunden liegen.")
        return
    if not 1 <= max_plan_scenes <= 10:
        await message.reply_text("Die Szenenzahl muss zwischen 1 und 10 liegen.")
        return
    if resolution not in ("auto", "720p", "1080p"):
        await message.reply_text("Die Auflösung muss auto, 720p oder 1080p sein.")
        return

    source = Path(video_path)
    if not source.is_file():
        context.user_data.pop("video_path", None)
        await message.reply_text(
            "Dein vorgemerktes Video ist nicht mehr verfügbar. Bitte sende es erneut."
        )
        return

    status_message = await message.reply_text(
        "🔎 Ich analysiere Szenen, erstelle Segment-Vorschauen und plane einen TikTok-Schnitt. "
        "Das läuft lokal mit FFmpeg."
    )
    try:
        report = await analyze_scenes(
            source,
            threshold=threshold,
            max_scenes=MAX_PREVIEW_SCENES - 1,
        )
        with tempfile.TemporaryDirectory(
            prefix="scene-analysis-", dir=VIDEO_DIR
        ) as preview_dir:
            assets = await create_scene_previews(
                source,
                report,
                preview_dir,
                target_duration_seconds=target_duration,
                max_plan_scenes=max_plan_scenes,
                resolution=resolution,
            )
            formatted = (
                format_scene_report(report)
                + "\n\n"
                + format_scene_segments(assets["segments"])
                + "\n\n"
                + format_tiktok_cut_plan(assets["tiktok_plan"])
                + "\n\nDein Video ist weiterhin vorgemerkt. "
                "Du kannst jetzt wie gewohnt deinen Bearbeitungs-Prompt senden."
            )
            await status_message.edit_text(formatted)

            timeline = assets.get("tracking_timeline_preview", {})
            timeline_path = timeline.get("path") if timeline.get("status") == "rendered" else None
            if isinstance(timeline_path, str):
                timeline_file = Path(timeline_path)
                if timeline_file.is_file() and not timeline_file.is_symlink():
                    try:
                        with open(timeline_file, "rb") as tracking_video:
                            await context.bot.send_video(
                                chat_id=message.chat_id,
                                video=tracking_video,
                                supports_streaming=True,
                                caption=(
                                    "📍 Zeitliche Tracking-Vorschau · Boxen, temporäre IDs und "
                                    "Geschwindigkeitsverlauf. IDs sind geometrische Kurzzeit-Zuordnungen, "
                                    "keine bestätigten Objektidentitäten."
                                ),
                            )
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        logger.exception("Zeitliche Tracking-Vorschau konnte nicht zugestellt werden")
                        await message.reply_text(
                            "Die zeitliche Tracking-Vorschau konnte nicht gesendet werden; "
                            "Szenenbilder und Schnittplan bleiben verfügbar."
                        )

            previews = assets["previews"]
            for offset in range(0, len(previews), 10):
                batch = previews[offset:offset + 10]
                with ExitStack() as stack:
                    if len(batch) == 1:
                        await context.bot.send_photo(
                            chat_id=message.chat_id,
                            photo=stack.enter_context(open(batch[0], "rb")),
                            caption=f"Szenen-Vorschau {offset + 1}",
                        )
                    else:
                        media = [
                            InputMediaPhoto(
                                media=stack.enter_context(open(path, "rb")),
                                caption=f"Szenen-Vorschauen {offset + 1}–{offset + len(batch)}"
                                if index == 0 else None,
                            )
                            for index, path in enumerate(batch)
                        ]
                        await context.bot.send_media_group(
                            chat_id=message.chat_id,
                            media=media,
                        )

            try:
                tracks = context.user_data.get("subtitle_tracks", {})
                if not tracks and context.user_data.get("subtitle_path"):
                    tracks = {context.user_data.get("subtitle_options", {}).get("language", "und"): context.user_data["subtitle_path"]}
                variants = list(tracks.items()) if tracks else [("und", None)]
                if len(variants) > 5:
                    raise ValueError("Es sind maximal fünf Sprachfassungen erlaubt.")
                for language, subtitle_file in variants:
                    render_path = Path(preview_dir) / f"tiktok_{language}.mp4"
                    options = context.user_data.get("subtitle_options", {})
                    rendered = await export_tiktok_video(
                        source, assets["tiktok_plan"], render_path,
                        subtitle_path=subtitle_file,
                        subtitle_style=options.get("style", "tiktok"),
                        subtitle_position=options.get("position", "bottom"),
                        subtitle_animation=options.get("animation", "fade"),
                        subtitle_language=language,
                        subtitle_format=context.user_data.get("subtitle_formats", {}).get(language, "auto"),
                        karaoke=options.get("karaoke", True),
                        audio_layers=context.user_data.get("audio_layers", []),
                    )
                    with open(rendered["output_path"], "rb") as rendered_file:
                        await context.bot.send_video(
                            chat_id=message.chat_id,
                            video=rendered_file,
                            supports_streaming=True,
                            caption=(
                                f"🎬 TikTok-Sprachfassung {language} · "
                                f"{rendered['duration_seconds']:.1f}s · "
                                f"{rendered['width']}×{rendered['height']} · "
                                f"{rendered['size_bytes'] / (1024 * 1024):.1f} MiB"
                            ),
                        )
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("TikTok-Render oder Telegram-Zustellung fehlgeschlagen")
                await message.reply_text(
                    "Szenenliste, Vorschauen und Schnittplan sind fertig. "
                    "Das TikTok-Rendering oder der Versand ist fehlgeschlagen; "
                    "dein Originalvideo bleibt erhalten."
                )
    except asyncio.CancelledError:
        raise
    except (OSError, RuntimeError, ValueError, KeyError, TypeError):
        logger.exception("Szenen-Analyse oder Vorschau-Erstellung fehlgeschlagen")
        await status_message.edit_text(
            "❌ Die Szenen-Analyse konnte nicht vollständig abgeschlossen werden. "
            "Bitte prüfe das Video und versuche es erneut."
        )
        return
    except Exception:
        logger.exception("Szenen-Vorschauen konnten nicht an Telegram gesendet werden")
        await message.reply_text(
            "Der Schnittplan wurde erstellt, aber die Vorschaubilder konnten nicht "
            "vollständig zugestellt werden."
        )


async def capabilities(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "🧰 AI VIDEO MONSTER – Funktionen\n\n"
        "✅ Aktuell verfügbar (lokale Videobearbeitung):\n"
        "• Zuschneiden und vollständiges Einpassen mit Balken\n"
        "• Auflösung: 720p und 1080p; 9:16, 2:3, 3:4, 4:5, 1:1, 4:3, 3:2 und 16:9\n"
        "• Bildrate: 24, 30 oder 60 FPS\n"
        "• Geschwindigkeit, Rückwärtswiedergabe und Drehen\n"
        "• Horizontal/vertikal spiegeln und Video trimmen\n"
        "• Helligkeit, Kontrast, Sättigung und Farbtemperatur\n"
        "• Sepia/Retro, Ein- und Ausblenden\n"
        "• Ton stummschalten, Lautstärke und Normalisierung\n"
        "• Qualitätsprofile und Dateigrößen-Optimierung\n\n"
        "🛠️ Noch nicht als echte KI-Funktion verfügbar:\n"
        "• Objekte/Fahrzeuge umbauen oder Personen verfolgen\n"
        "• Hintergrund per KI austauschen oder entfernen\n"
        "• Musik, Soundeffekte und KI-Sprecher erzeugen\n"
        "• Automatische KI-Übersetzung (lokale Worterkennung ist optional über /subtitle_align verfügbar)\n"
        "• KI-Video verlängern, Szenen generieren oder Lip-Sync\n"
        "• KI-Upscaling, Stabilisierung und Zwischenbilder\n\n"
        + format_text_to_video_availability(
            os.getenv("AGNES_API_KEY"),
            os.getenv("AGNES_ALLOW_PAID"),
        )
        + "Wenn freigegeben: Text-zu-Video unterstützt 4–12 ganze Sekunden, "
        "720p/1080p und 9:16, 16:9 oder 1:1. Nicht unterstützte lokale "
        "Filter/FPS werden nicht stillschweigend ignoriert.\n"
        "Mit /status siehst du deine Auftragsübersicht und die letzten Aufträge.\n"
        "Mit /health prüfst du den Systemstatus und freien Speicher.\n"
        "Mit /analyze [Schwelle] [Dauer 5–60s] [Szenen 1–10] [auto|720p|1080p] "
        "erhältst du Szenen-Vorschauen und ein fertig gerendertes TikTok. "
        "Beispiel: /analyze 0.30 20 8 auto."
    )


async def subtitle_align_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Create real word timestamps with an explicitly configured local Whisper model."""
    message = update.effective_message
    source = context.user_data.get("video_path")
    if not source or not Path(source).is_file():
        await message.reply_text("Sende zuerst ein Video und starte danach /subtitle_align.")
        return
    if len(context.args) > 2:
        await message.reply_text("Nutzung: /subtitle_align [de|en|fr|...] [faster|cpp]")
        return
    language = context.args[0].lower() if context.args else None
    backend = context.args[1].lower() if len(context.args) > 1 else os.getenv("MONSTER_WHISPER_BACKEND", "faster").lower()
    if backend not in ("faster", "cpp"):
        await message.reply_text("Backend muss faster oder cpp sein.")
        return
    model_env = "MONSTER_WHISPER_CPP_MODEL" if backend == "cpp" else "MONSTER_WHISPER_MODEL"
    model_path = os.getenv(model_env)
    if not model_path:
        await message.reply_text(f"Lokales Modell fehlt: setze {model_env} auf einen bereits lokal vorhandenen Modellpfad. Es erfolgt kein Download.")
        return
    cpu_threads = 2
    try:
        cpu_threads = int(os.getenv("MONSTER_WHISPER_CPU_THREADS", "2"))
        status = await message.reply_text(
            f"🎙️ Offline-Worterkennung auf CPU · Backend {backend}. Keine API/Downloads."
        )
        result = (
            await transcribe_whisper_cpp_with_fallback(source, model_path, language=language or "de", cpu_threads=cpu_threads)
            if backend == "cpp"
            else await transcribe_local_words(source, model_path, language=language, cpu_threads=cpu_threads)
        )
        selected_language = language or context.user_data.get("subtitle_options", {}).get("language") or result.language
        if not re.fullmatch(r"[a-z]{2,3}", selected_language):
            raise ValueError("Die erkannte Sprache hat einen ungültigen Sprachcode.")
        tracks = context.user_data.setdefault("subtitle_tracks", {})
        if selected_language not in tracks and len(tracks) >= 5:
            raise ValueError("Es sind maximal fünf Sprachfassungen pro Schnitt erlaubt.")
        existing_track = tracks.get(selected_language)
        aligned_words = result.words
        alignment_note = "ASR-Wortzeitmarken"
        if existing_track and Path(existing_track).is_file():
            existing_format = context.user_data.get("subtitle_formats", {}).get(selected_language, "auto")
            existing_cues = parse_subtitles(
                Path(existing_track).read_bytes(), format=existing_format
            )
            transcript = " ".join(cue.text for cue in existing_cues)
            aligned_words = align_transcript_words(transcript, result.words)
            if not aligned_words:
                raise ValueError(
                    "Die vorhandenen Untertitel konnten nicht sicher mit der Spracherkennung abgeglichen werden."
                )
            alignment_note = "Wortweiser Audio-Abgleich der vorhandenen Untertitel mit erkannten Audio-Wortzeiten"
        target = VIDEO_DIR / (
            f"subtitles_{update.effective_user.id}_{selected_language}_{uuid.uuid4().hex}.vtt"
        )
        write_word_vtt(aligned_words, target)
        previous = tracks.get(selected_language)
        if previous:
            remove_temporary_upload(previous, VIDEO_DIR)
        tracks[selected_language] = str(target)
        formats = context.user_data.setdefault("subtitle_formats", {})
        formats[selected_language] = "vtt"
        options = context.user_data.get("subtitle_options", {})
        options["language"] = selected_language
        context.user_data["subtitle_options"] = options
        preview_text = build_subtitle_preview_text(target.read_bytes(), format="vtt")
        await status.edit_text(
            f"✅ {len(aligned_words)} echte Wortzeitmarken · Sprache {selected_language} · "
            f"{alignment_note} · Backend {result.backend}\n\n{preview_text}\n\n"
            "Die Wortzeiten stammen aus der lokalen Audioanalyse. Du kannst einzelne Wörter "
            "mit /subtitle_edit korrigieren oder /subtitle_preview aufrufen."
        )
        with tempfile.TemporaryDirectory(prefix="subtitle-preview-", dir=VIDEO_DIR) as directory:
            preview = await render_subtitle_preview(
                source, target, Path(directory) / "word-preview.jpg",
                timestamp_seconds=1.0,
                subtitle_style=options.get("style", "tiktok"),
                subtitle_position=options.get("position", "bottom"),
                subtitle_animation=options.get("animation", "word-pop"),
                subtitle_language=selected_language,
                subtitle_format="vtt",
                karaoke=True,
            )
            with open(preview["output_path"], "rb") as photo:
                await message.reply_photo(photo=photo, caption="Visuelle Untertitelvorschau · lokale Wortzeiten")
    except asyncio.CancelledError:
        raise
    except (OSError, RuntimeError, ValueError, TypeError) as exc:
        logger.exception("Lokale Worterkennung fehlgeschlagen")
        await message.reply_text(f"❌ Lokale Worterkennung nicht abgeschlossen: {exc}")


async def subtitle_preview_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Render a visual preview from the selected staged language track."""
    message = update.effective_message
    if len(context.args) > 1:
        await message.reply_text("Nutzung: /subtitle_preview [Sekunde]")
        return
    try:
        timestamp = float(context.args[0].replace(",", ".")) if context.args else 1.0
        source = context.user_data.get("video_path")
        tracks = context.user_data.get("subtitle_tracks", {})
        language = context.user_data.get("subtitle_options", {}).get("language", "de")
        subtitle_file = tracks.get(language)
        if not source or not subtitle_file:
            raise ValueError("Sende zuerst ein Video und eine Untertiteldatei für das aktive Sprachprofil.")
        options = context.user_data.get("subtitle_options", {})
        with tempfile.TemporaryDirectory(prefix="subtitle-preview-", dir=VIDEO_DIR) as directory:
            preview = await render_subtitle_preview(
                source, subtitle_file, Path(directory) / "preview.jpg",
                timestamp_seconds=timestamp,
                subtitle_style=options.get("style", "tiktok"),
                subtitle_position=options.get("position", "bottom"),
                subtitle_animation=options.get("animation", "word-pop"),
                subtitle_language=language,
                subtitle_format=context.user_data.get("subtitle_formats", {}).get(language, "auto"),
                karaoke=options.get("karaoke", True),
            )
            with open(preview["output_path"], "rb") as photo:
                await message.reply_photo(
                    photo=photo,
                    caption=f"Untertitelvorschau · {language} · {preview['timestamp_seconds']:.2f}s",
                )
    except (OSError, RuntimeError, ValueError, TypeError) as exc:
        await message.reply_text(f"❌ Vorschau konnte nicht erstellt werden: {exc}")


async def subtitle_edit_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Edit a cue by number, start/end time and text; write atomically as SRT."""
    message = update.effective_message
    if len(context.args) < 5:
        await message.reply_text(
            "Nutzung: /subtitle_edit SPRACHE NUMMER HH:MM:SS.mmm HH:MM:SS.mmm Neuer Untertiteltext"
        )
        return
    language = context.args[0].lower()
    try:
        if not re.fullmatch(r"[a-z]{2,3}", language):
            raise ValueError("Ungültiger Sprachcode.")
        cue_number = int(context.args[1])
        tracks = context.user_data.get("subtitle_tracks", {})
        subtitle_file = tracks.get(language)
        if not subtitle_file:
            raise ValueError("Für diese Sprache wurde noch keine Untertiteldatei hochgeladen.")
        edited = edit_subtitle_cue(
            subtitle_file, cue_number, context.args[2], context.args[3],
            " ".join(context.args[4:]),
        )
        tracks[language] = str(edited)
        context.user_data.setdefault("subtitle_formats", {})[language] = "srt"
        options = context.user_data.get("subtitle_options", {})
        options["language"] = language
        context.user_data["subtitle_options"] = options
        await message.reply_text(
            f"✅ Untertitel {cue_number} in {language} wurde sicher gespeichert. "
            "Die Datei wurde atomar aktualisiert. Starte /subtitle_preview zur Kontrolle."
        )
    except SubtitlePathDetachedError as exc:
        await message.reply_text(
            "⚠️ Die SRT-Datei wurde im ursprünglichen Verzeichnis veröffentlicht, "
            "aber dessen Pfad wurde während der Bearbeitung ausgetauscht. "
            "Die VTT-Quelldatei blieb erhalten. Es wurde keine automatische "
            "Wiederholung gestartet; bitte das Verzeichnis prüfen, bevor du "
            "den Befehl erneut ausführst."
        )
    except (OSError, ValueError, TypeError) as exc:
        await message.reply_text(f"❌ Untertitelkorrektur fehlgeschlagen: {exc}")


async def receive_video(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
):
    message = update.message
    video = message.video or message.document

    try:
        validate_video_metadata(
            getattr(video, "mime_type", None),
            getattr(video, "file_size", None),
            MAX_VIDEO_SIZE,
        )
    except ValueError:
        await message.reply_text(
            "❌ Bitte sende ein gültiges Video mit maximal 19 MB."
        )
        return

    old_path = context.user_data.get("video_path")

    video_path = VIDEO_DIR / f"{uuid.uuid4().hex}.mp4"
    staged_registered = False

    try:
        await download_telegram_file(context.bot, video.file_id, video_path)
        validate_downloaded_video(video_path, MAX_VIDEO_SIZE)
        # user_data is local to one Application process. The durable DB lease
        # makes this staged video visible to cleanup running in other instances.
        database.register_staged_upload(message.from_user.id, video_path)
        staged_registered = True

        context.user_data["video_path"] = str(video_path)
        if old_path and old_path != str(video_path):
            database.release_staged_upload(old_path, message.from_user.id)
            if not remove_temporary_upload(old_path, VIDEO_DIR):
                logger.warning("Altes temporäres Video bleibt zur Prüfung erhalten: %s", old_path)

        await message.reply_text(
            "✅ Video empfangen!\n\n"
            "Schreibe jetzt deinen Bearbeitungs-Prompt."
        )

    except asyncio.CancelledError:
        if context.user_data.get("video_path") == str(video_path):
            context.user_data.pop("video_path", None)
        if staged_registered:
            database.release_staged_upload(video_path, message.from_user.id)
        remove_temporary_upload(video_path, VIDEO_DIR)
        raise
    except Exception:
        logger.exception("Video-Download/Bestätigung fehlgeschlagen")
        if staged_registered:
            database.release_staged_upload(video_path, message.from_user.id)
        # Do not leave a dangling staged path if the confirmation failed.
        if context.user_data.get("video_path") == str(video_path):
            context.user_data.pop("video_path", None)
        remove_temporary_upload(video_path, VIDEO_DIR)

        await message.reply_text(
            "❌ Video konnte nicht vollständig empfangen/bestätigt werden. "
            "Bitte sende es erneut."
        )



async def receive_prompt(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
):
    message = update.message
    prompt = (message.text or "").strip()

    if not prompt:
        await message.reply_text("Bitte schreibe einen Prompt.")
        return

    if len(prompt) > MAX_PROMPT_LENGTH:
        await message.reply_text(
            "Dein Prompt darf maximal 4000 Zeichen haben."
        )
        return

    video_path = context.user_data.get("video_path")

    if not video_path or not Path(video_path).is_file():
        video_path = None

    if video_path is None and not os.getenv("AGNES_API_KEY"):
        await message.reply_text(
            "❌ Text-zu-Video ist aktuell nicht eingerichtet. "
            "Sende zuerst ein Video, wenn du eine vorhandene Aufnahme bearbeiten möchtest."
        )
        return

    # Reject paid generation before creating a queued job. The processor uses
    # the same shared gate, so the bot cannot promise work it must later reject.
    if video_path is None and not is_paid_generation_allowed(os.getenv("AGNES_ALLOW_PAID")):
        availability = format_text_to_video_availability(
            os.getenv("AGNES_API_KEY"),
            os.getenv("AGNES_ALLOW_PAID"),
        )
        await message.reply_text(
            "❌ " + availability.strip() + "\n"
            "Für externe KI-Videoerstellung muss der Betreiber "
            "AGNES_ALLOW_PAID=true ausdrücklich in der lokalen .env freigeben."
        )
        return

    try:
        job_id = database.create_job(
            user_id=message.from_user.id,
            prompt=prompt,
            input_path=video_path,
            require_staged_upload=bool(video_path),
        )
    except database.DatabaseError as exc:
        logger.exception("Job konnte nicht erstellt werden")
        if "Maximal 10 offene Jobs pro Benutzer erlaubt" in str(exc):
            await message.reply_text(
                "⏳ Du hast bereits 10 offene Videoaufträge. "
                "Warte, bis mindestens einer abgeschlossen ist, "
                "oder brich einen wartenden Auftrag mit /canceljob AUFTRAGSNUMMER ab. "
                "Deine neue Anfrage wurde nicht gespeichert."
            )
        else:
            await message.reply_text(
                "Auftrag konnte nicht gespeichert werden. Bitte versuche es später erneut."
            )
        return
    except Exception:
        logger.exception("Unerwarteter Fehler beim Erstellen des Jobs")
        await message.reply_text(
            "Auftrag konnte nicht gespeichert werden. Bitte versuche es später erneut."
        )
        return

    if video_path:
        context.user_data.pop("video_path", None)
        job_type = "Videobearbeitung"
    else:
        job_type = "KI-Videoerstellung"

    # The DB commit is authoritative. Do not report "not saved" if Telegram's
    # confirmation reply itself fails after the job was already persisted.
    await message.reply_text(
        "Auftrag erfolgreich gespeichert!\n\n"
        f"Auftragsnummer: {job_id[:12]}\n"
        f"Art: {job_type}\n"
        "Status: Warteschlange\n\n"
        "Du erhältst dein Video automatisch hier im Chat."
    )


async def health(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
):
    """Show database, worker and disk health without exposing internal paths."""
    app = context.application
    database_ok = True
    try:
        database.initialize()
        database.list_jobs(user_id=update.effective_user.id, limit=1)
    except Exception:
        database_ok = False
        logger.exception("Systemstatus: Datenbankprüfung fehlgeschlagen")

    worker = app.bot_data.get("worker")
    delivery_worker = app.bot_data.get("delivery_worker")
    maintenance_task = app.bot_data.get("maintenance_task")

    try:
        free_bytes = shutil.disk_usage(VIDEO_DIR).free
    except OSError:
        free_bytes = None

    report = format_runtime_health(
        database_ok=database_ok,
        processing_worker=bool(worker and worker.running),
        delivery_worker=bool(delivery_worker and delivery_worker.running),
        maintenance_task=bool(maintenance_task and not maintenance_task.done()),
        free_bytes=free_bytes,
    )
    await update.effective_message.reply_text(report)


async def status(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
):
    user_id = update.effective_user.id
    jobs = database.list_jobs(user_id=user_id, limit=5)
    summary = database.get_job_summary(user_id)
    from engines.job_status import format_job_status, format_job_summary

    report = format_job_summary(summary) + "\n\n" + format_job_status(jobs)
    await update.effective_message.reply_text(report)


async def retry_delivery_command(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
):
    if len(context.args) not in (1, 2):
        await update.effective_message.reply_text(
            "Nutzung: /retrydelivery AUFTRAGSNUMMER [DUPLICATE_RISK]"
        )
        return

    job_id = context.args[0].strip()
    if not 12 <= len(job_id) <= 32 or any(
        character not in "0123456789abcdef"
        for character in job_id.lower()
    ):
        await update.effective_message.reply_text(
            "Bitte gib eine gültige Auftragsnummer an."
        )
        return

    if len(context.args) == 2:
        if context.args[1] != "DUPLICATE_RISK":
            await update.effective_message.reply_text(
                "Für eine Quarantäne-Wiederholung musst du exakt DUPLICATE_RISK bestätigen."
            )
            return
        retried = database.retry_quarantined_delivery_by_prefix(
            job_id_prefix=job_id, user_id=update.effective_user.id,
            confirmation=context.args[1],
        )
    else:
        retried = database.retry_failed_delivery_by_prefix(
            job_id_prefix=job_id, user_id=update.effective_user.id,
        )
    if retried:
        await update.effective_message.reply_text(
            "✅ Der Versand wurde erneut eingereiht.\n\n"
            "⚠️ Falls Telegram den vorherigen Upload bereits angenommen hatte, "
            "kann eine erneute Zustellung ein Duplikat erzeugen. "
            "Bei einem unklaren Abbruch bitte zuerst deinen Chat auf das Video prüfen."
        )
    elif len(context.args) == 1 and database.has_quarantined_delivery_by_prefix(
        job_id, update.effective_user.id
    ):
        await update.effective_message.reply_text(
            "⚠️ Dieser Versand ist quarantänisiert, weil Telegram ihn möglicherweise bereits angenommen hat. "
            "Prüfe zuerst deinen Chat und warte, bis kein alter Upload mehr läuft. "
            "Nur wenn du das Duplikatrisiko bewusst akzeptierst: "
            f"/retrydelivery {job_id} DUPLICATE_RISK"
        )
    else:
        await update.effective_message.reply_text(
            "Kein fehlgeschlagener oder bestätigbarer quarantänisierter Versand mit dieser Auftragsnummer gefunden."
        )


async def cancel_job_command(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
):
    if not context.args:
        await update.effective_message.reply_text(
            "Nutzung: /canceljob AUFTRAGSNUMMER"
        )
        return

    job_id = context.args[0].strip()
    if not 12 <= len(job_id) <= 32 or any(
        character not in "0123456789abcdef"
        for character in job_id.lower()
    ):
        await update.effective_message.reply_text(
            "Bitte gib eine gültige Auftragsnummer an."
        )
        return

    cancelled = database.cancel_job_by_prefix(
        job_id_prefix=job_id,
        user_id=update.effective_user.id,
    )
    if cancelled:
        await update.effective_message.reply_text(
            "Auftrag wurde abgebrochen."
        )
    else:
        await update.effective_message.reply_text(
            "Auftrag nicht gefunden oder nicht mehr abbrechbar."
        )


async def cancel(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
):
    old_path = context.user_data.pop("video_path", None)
    if old_path:
        database.release_staged_upload(old_path, update.effective_user.id)
    subtitle_path = context.user_data.pop("subtitle_path", None)
    if subtitle_path:
        remove_temporary_upload(subtitle_path, VIDEO_DIR)
    for staged_path in context.user_data.pop("subtitle_tracks", {}).values():
        remove_temporary_upload(staged_path, VIDEO_DIR)
    context.user_data.pop("subtitle_formats", None)
    for layer in context.user_data.pop("audio_layers", []):
        path = layer.get("path") if isinstance(layer, dict) else None
        if isinstance(path, str):
            database.release_staged_upload(path, update.effective_user.id)
            remove_temporary_upload(path, VIDEO_DIR)
    context.user_data.pop("prompt", None)

    cleanup_failed = bool(old_path) and not remove_temporary_upload(old_path, VIDEO_DIR)

    message = "Vorgang abgebrochen. Du kannst ein neues Video senden."
    if cleanup_failed:
        message += (
            "\nDie temporäre Datei konnte nicht sofort gelöscht werden "
            "und wird bei der nächsten Bereinigung erneut geprüft."
        )
    await update.message.reply_text(message)


async def process_video_and_notify(app: Application, job: dict) -> str:
    try:
        output_path = await process_video_job(job)

        if not output_path or not Path(output_path).is_file():
            raise RuntimeError("Ausgabedatei fehlt")

        return output_path

    except Exception as exc:
        logger.exception("Videoverarbeitung fehlgeschlagen: %s", job["id"])

        attempts = job.get("attempts", 1)
        max_attempts = job.get("max_attempts", 3)

        if attempts >= max_attempts or isinstance(exc, PermanentJobError):
            try:
                await app.bot.send_message(
                    chat_id=job["user_id"],
                    text=format_processing_failure(exc),
                )
            except Exception:
                logger.exception("Fehlernachricht konnte nicht gesendet werden")

        raise


async def send_delivery(app: Application, job: dict) -> None:
    output_path = Path(job["output_path"])

    try:
        video_file = output_path.open("rb")
    except OSError as exc:
        raise PermanentDeliveryError(
            f"Videodatei konnte vor dem Telegram-Upload nicht geöffnet werden: {exc}"
        ) from exc

    with video_file:
        try:
            metadata = os.fstat(video_file.fileno())
        except OSError as exc:
            raise PermanentDeliveryError(
                f"Videodatei konnte vor dem Telegram-Upload nicht geprüft werden: {exc}"
            ) from exc
        if not stat.S_ISREG(metadata.st_mode):
            raise PermanentDeliveryError(
                "Telegram-Versand benötigt eine reguläre Videodatei"
            )
        if metadata.st_size > MAX_UPLOAD_BYTES:
            raise PermanentDeliveryError(
                f"Videodatei überschreitet das Versandlimit von {MAX_UPLOAD_BYTES} Bytes"
            )

        try:
            await app.bot.send_video(
                chat_id=job["user_id"],
                video=video_file,
                caption="🔥 Dein Video ist fertig!",
                supports_streaming=True,
                # Large uploads on mobile networks need a generous write timeout;
                # the default request timeout can expire before Telegram receives the file.
                connect_timeout=30,
                write_timeout=600,
                read_timeout=120,
                pool_timeout=30,
            )
        except RetryAfter as exc:
            retry_after = exc.retry_after
            if hasattr(retry_after, "total_seconds"):
                retry_after = retry_after.total_seconds()
            try:
                delay = max(1, min(86400, math.ceil(float(retry_after))))
            except (TypeError, ValueError, OverflowError):
                delay = 60
            raise RetryableDeliveryError(
                f"Telegram verlangt eine Versandpause von {delay} Sekunden: {exc}",
                retry_after_seconds=delay,
            ) from exc
        except (BadRequest, Forbidden) as exc:
            raise PermanentDeliveryError(
                f"Telegram lehnt den Video-Versand dauerhaft ab: {exc}"
            ) from exc


async def maintenance_loop(app: Application):
    """Periodically remove expired uploads and already-delivered output files."""
    interval_seconds = 6 * 60 * 60
    while True:
        await asyncio.sleep(interval_seconds)
        try:
            removed_uploads = cleanup_stale_uploads(
                VIDEO_DIR, protected_paths=database.active_input_paths()
            )
            output_dir = VIDEO_DIR / "output"
            removed_outputs = cleanup_delivered_outputs(
                output_dir,
                database.delivered_output_paths_older_than(),
            )
            removed_delivery_copies = cleanup_stale_delivery_artifacts(
                output_dir,
                protected_paths=database.active_delivery_output_paths(),
            )
            removed_render_artifacts = 0
            with database.render_maintenance_guard() as render_idle:
                if render_idle:
                    removed_render_artifacts = cleanup_stale_render_artifacts(output_dir)
                else:
                    logger.debug(
                        "Render-Artefakt-Bereinigung übersprungen: andere Bot-Instanz rendert aktiv"
                    )
            if (
                removed_uploads or removed_outputs or removed_delivery_copies
                or removed_render_artifacts
            ):
                logger.info(
                    "Wartung: %s Uploads, %s zugestellte Videos, %s verwaiste Versandkopien "
                    "und %s verwaiste Renderdateien entfernt",
                    removed_uploads,
                    removed_outputs,
                    removed_delivery_copies,
                    removed_render_artifacts,
                )
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Regelmäßige Dateibereinigung fehlgeschlagen")


async def post_init(app: Application):
    database.initialize()
    removed_uploads = cleanup_stale_uploads(
        VIDEO_DIR, protected_paths=database.active_input_paths()
    )
    if removed_uploads:
        logger.info("%s abgelaufene Upload-Dateien entfernt", removed_uploads)
    output_dir = VIDEO_DIR / "output"
    removed_outputs = cleanup_delivered_outputs(
        output_dir, database.delivered_output_paths_older_than()
    )
    removed_delivery_copies = cleanup_stale_delivery_artifacts(
        output_dir, protected_paths=database.active_delivery_output_paths()
    )
    with database.render_maintenance_guard() as render_idle:
        if render_idle:
            removed_render_artifacts = cleanup_stale_render_artifacts(output_dir)
        else:
            removed_render_artifacts = 0
            logger.info(
                "Startup-Renderbereinigung übersprungen: andere Bot-Instanz rendert aktiv"
            )
    if removed_outputs or removed_delivery_copies or removed_render_artifacts:
        logger.info(
            "%s zugestellte Videos, %s verwaiste Versandkopien und "
            "%s verwaiste Renderdateien bereinigt",
            removed_outputs, removed_delivery_copies, removed_render_artifacts,
        )

    worker = create_worker(
        processor=lambda job: process_video_and_notify(app, job)
    )
    delivery_worker = DeliveryWorker(
        sender=lambda job: send_delivery(app, job)
    )

    app.bot_data["worker"] = worker
    app.bot_data["delivery_worker"] = delivery_worker

    app.bot_data["worker_task"] = asyncio.create_task(worker.start())
    app.bot_data["delivery_worker_task"] = asyncio.create_task(
        delivery_worker.start()
    )
    app.bot_data["maintenance_task"] = asyncio.create_task(
        maintenance_loop(app)
    )

    logger.info("Video-, Versand- und Wartungs-Worker gestartet")


async def post_shutdown(app: Application):
    workers = (
        ("worker", "worker_task"),
        ("delivery_worker", "delivery_worker_task"),
    )

    for worker_key, task_key in workers:
        worker = app.bot_data.get(worker_key)
        task = app.bot_data.get(task_key)

        if worker:
            worker.stop()

        if task:
            try:
                await asyncio.wait_for(task, timeout=15)
            except asyncio.TimeoutError:
                logger.warning("%s wird beendet", worker_key)
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    maintenance_task = app.bot_data.get("maintenance_task")
    if maintenance_task:
        maintenance_task.cancel()
        await asyncio.gather(maintenance_task, return_exceptions=True)


def main():
    app = (
        Application.builder()
        .token(TOKEN)
        .post_init(post_init)
        .post_shutdown(post_shutdown)
        .build()
    )

    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("cancel", cancel))
    app.add_handler(CommandHandler("canceljob", cancel_job_command))
    app.add_handler(CommandHandler("retrydelivery", retry_delivery_command))
    app.add_handler(CommandHandler("status", status))
    app.add_handler(CommandHandler("health", health))
    app.add_handler(CommandHandler("capabilities", capabilities))
    app.add_handler(CommandHandler("analyze", analyze_video))
    app.add_handler(CommandHandler("subtitles", configure_subtitles))
    app.add_handler(CommandHandler("subtitle_align", subtitle_align_command))
    app.add_handler(CommandHandler("subtitle_preview", subtitle_preview_command))
    app.add_handler(CommandHandler("subtitle_edit", subtitle_edit_command))
    app.add_handler(CommandHandler("audio_clear", clear_audio_layers))
    app.add_handler(MessageHandler(
        filters.Document.FileExtension("srt") | filters.Document.FileExtension("vtt"),
        receive_subtitles,
    ))
    app.add_handler(
        MessageHandler(filters.AUDIO | filters.VOICE | filters.Document.AUDIO, receive_audio)
    )

    app.add_handler(
        MessageHandler(
            filters.VIDEO | filters.Document.VIDEO,
            receive_video,
        )
    )

    app.add_handler(
        MessageHandler(
            filters.TEXT & ~filters.COMMAND,
            receive_prompt,
        )
    )

    print("🔥 AI VIDEO MONSTER läuft!")
    app.run_polling()


if __name__ == "__main__":
    main()
