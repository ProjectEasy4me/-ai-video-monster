from __future__ import annotations

import logging
import math
import os
import re
import uuid
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from typing import Any

from engines.video_engine import probe_video, render_video
from engines.prompt_engine import parse_prompt
from engines.errors import PermanentJobError
from engines.user_messages import is_paid_generation_allowed

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "videos" / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def _remove_partial_output(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        logger.warning(
            "Unvollständige Ausgabedatei konnte nicht entfernt werden: %s",
            path,
            exc_info=True,
        )


def _validate_input_metadata(metadata: Any) -> dict[str, Any]:
    """Reject malformed ffprobe results as permanent input errors."""
    if not isinstance(metadata, dict):
        raise PermanentJobError("FFprobe lieferte ungültige Eingabemetadaten.")
    streams = metadata.get("streams")
    format_info = metadata.get("format")
    if (
        not isinstance(streams, list)
        or any(
            not isinstance(stream, dict)
            or (
                "codec_type" in stream
                and not isinstance(stream["codec_type"], str)
            )
            for stream in streams
        )
        or not isinstance(format_info, dict)
    ):
        raise PermanentJobError(
            "FFprobe lieferte ungültige Eingabe- oder Stream-Metadaten."
        )
    return metadata



def _is_attached_picture(stream: dict[str, Any]) -> bool:
    """Identify FFprobe cover-art streams, which are video-coded but not motion."""
    disposition = stream.get("disposition")
    if not isinstance(disposition, dict):
        return False
    value = disposition.get("attached_pic", 0)
    return value is True or value == 1 or value == "1"


def _active_video_streams(metadata: dict[str, Any]) -> list[dict[str, Any]]:
    """Return motion-video streams while excluding embedded cover artwork."""
    return [
        stream
        for stream in metadata.get("streams", [])
        if stream.get("codec_type") == "video" and not _is_attached_picture(stream)
    ]


def _select_primary_video_stream(metadata: dict[str, Any]) -> dict[str, Any]:
    """Select the sole real video stream, ignoring attached cover-art images."""
    video_streams = _active_video_streams(metadata)
    if not video_streams:
        raise PermanentJobError("Die Eingabedatei enthält keinen Videostream.")
    if len(video_streams) != 1:
        raise PermanentJobError(
            "Die Eingabedatei enthält mehrere aktive Videostreams; "
            "eine eindeutige Hauptbildspur kann nicht sicher ausgewählt werden."
        )
    return video_streams[0]

def _validate_generated_video_duration(metadata: Any) -> float:
    """Require a finite, positive and bounded duration for generated artifacts."""
    if not isinstance(metadata, dict):
        raise RuntimeError("Agnes lieferte keine gültige Videodauer (Metadaten ungültig).")
    format_info = metadata.get("format")
    raw_duration = format_info.get("duration") if isinstance(format_info, dict) else None
    if isinstance(raw_duration, bool) or not isinstance(raw_duration, (str, int, float)):
        raise RuntimeError("Agnes lieferte keine gültige Videodauer.")
    if isinstance(raw_duration, str) and not re.fullmatch(r"[0-9]+(?:[.][0-9]+)?", raw_duration):
        raise RuntimeError("Agnes lieferte keine gültige Videodauer.")
    try:
        duration = float(raw_duration)
    except (TypeError, ValueError, OverflowError):
        raise RuntimeError("Agnes lieferte keine gültige Videodauer.")
    if not math.isfinite(duration) or not 0 < duration <= 600:
        raise RuntimeError("Agnes lieferte keine gültige Videodauer.")
    return duration


def _validate_generated_video_frame_rate(stream: dict[str, Any]) -> None:
    """Validate an FFprobe average frame rate when the provider exposes it."""
    if "avg_frame_rate" not in stream:
        return
    raw_rate = stream["avg_frame_rate"]
    if not isinstance(raw_rate, (str, int, float)) or isinstance(raw_rate, bool):
        raise RuntimeError("Agnes lieferte eine ungültige Bildrate.")
    try:
        rate = float(Fraction(str(raw_rate)))
    except (ValueError, ZeroDivisionError, OverflowError):
        raise RuntimeError("Agnes lieferte eine ungültige Bildrate.")
    if not math.isfinite(rate) or not 1.0 <= rate <= 120.0:
        raise RuntimeError("Agnes lieferte eine nicht unterstützte Bildrate.")


def _validate_generated_video_aspect_ratio(
    width: int, height: int, expected_ratio: str
) -> None:
    """Reject generated clips whose actual display geometry contradicts the request."""
    supported_ratios = {
        "9:16": 9 / 16,
        "16:9": 16 / 9,
        "1:1": 1.0,
    }
    expected = supported_ratios.get(expected_ratio)
    if expected is None:
        raise RuntimeError("Agnes lieferte ein nicht unterstütztes Ziel-Seitenverhältnis.")
    actual = width / height
    if not math.isclose(actual, expected, rel_tol=0.02, abs_tol=0.0):
        raise RuntimeError(
            "Agnes lieferte ein Video mit falschem Seitenverhältnis."
        )


def _validate_output_audio(metadata: dict[str, Any], expected_audio: bool) -> None:
    if not isinstance(metadata, dict):
        raise RuntimeError("FFprobe lieferte ungültige Ausgabemetadaten.")
    streams = metadata.get("streams")
    if not isinstance(streams, list) or any(
        not isinstance(stream, dict)
        or ("codec_type" in stream and not isinstance(stream["codec_type"], str))
        for stream in streams
    ):
        raise RuntimeError("FFprobe lieferte ungültige Audio-/Videostreams.")

    has_audio = any(stream.get("codec_type") == "audio" for stream in streams)
    if expected_audio and not has_audio:
        raise RuntimeError("Die Audiospur fehlt in der fertigen Ausgabe.")
    if not expected_audio and has_audio:
        raise RuntimeError("Die Ausgabe enthält unerwartet eine Audiospur.")


def _text_to_video_duration(prompt: str) -> int:
    """Liest ausdrücklich angegebene Generierungsdauer (4–12 Sekunden)."""
    duration_pattern = (
        r"(?<![\d.,])(\d+(?:[.,]\d+)?)\s*[- ]?"
        r"(sekunden?|sek\.?|seconds?|sec\.?|s|"
        r"minuten?|min\.?|minutes?|min)\b"
    )
    requested = set()
    for match in re.finditer(duration_pattern, prompt.lower()):
        try:
            amount = Decimal(match.group(1).replace(",", "."))
        except InvalidOperation as exc:
            raise PermanentJobError(
                "Die angeforderte Videodauer ist ungültig."
            ) from exc
        unit = match.group(2)
        seconds = amount * 60 if unit.startswith(("min",)) else amount
        requested.add(seconds)

    if len(requested) > 1:
        raise PermanentJobError(
            "Mehrere unterschiedliche Videodauern im selben Auftrag sind widersprüchlich."
        )
    if not requested:
        return 12

    duration = next(iter(requested))
    if not duration.is_finite() or duration != duration.to_integral_value() or not 4 <= duration <= 12:
        raise PermanentJobError(
            "Text-zu-Video unterstützt aktuell ausdrücklich angeforderte Dauern "
            "von 4 bis 12 ganzen Sekunden."
        )
    return int(duration)


async def process_video_job(job: dict[str, Any]) -> str:
    job_id = str(job["id"])
    prompt = str(job.get("prompt", "")).strip()

    if not prompt:
        raise PermanentJobError("Der Bearbeitungsauftrag ist leer.")

    raw_input_path = str(job.get("input_path") or "").strip()

    # Text-zu-Video über Agnes
    if not raw_input_path:
        if not os.getenv("AGNES_API_KEY"):
            raise PermanentJobError(
                "Text-zu-Video ist nicht eingerichtet: AGNES_API_KEY fehlt."
            )

        from engines.agnes_engine import generate_video

        output_path = OUTPUT_DIR / f"{uuid.uuid4().hex}.mp4"

        # Text-zu-Video nutzt dieselbe Format-Erkennung wie die lokale
        # Bearbeitung. Das Flash-Modell akzeptiert maximal 12 Sekunden.
        options = parse_prompt(prompt)
        if options["unsupported"]:
            raise PermanentJobError(
                "Text-zu-Video kann diese Vorgaben aktuell nicht zuverlässig umsetzen: "
                + "; ".join(options["unsupported"])
            )

        generation_seconds = _text_to_video_duration(prompt)

        # Agnes übernimmt nur Prompt, Seitenverhältnis und die Modellauflösung.
        # Lokale FFmpeg-Bearbeitungen dürfen bei Text-zu-Video nicht unbemerkt
        # als ausgeführt gelten.
        local_only_requested = (
            bool(options["video_filters"])
            or bool(options["audio_filters"])
            or options["speed"] != 1.0
            or options["remove_audio"]
            or options["trim_start_seconds"] != 0
            or options["trim_end_seconds"] is not None
            or options.get("trim_last_seconds") is not None
            or any(item.endswith("FPS") for item in options["recognized"])
            or options["fit_mode"] != "crop"
            or options["pad_color"] != "black"
            or options["crf"] != 19
        )
        if local_only_requested:
            raise PermanentJobError(
                "Diese Bearbeitung wird bei Text-zu-Video noch nicht unterstützt. "
                "Agnes kann hier nur den Textprompt, das Seitenverhältnis und 720p/1080p umsetzen."
            )

        # Explizite Seitenverhältnisse müssen vor der Parser-Standardauswahl
        # geprüft werden. Unbekannte Formate dürfen nicht versehentlich als
        # Hochformat interpretiert werden.
        explicit_ratio = re.search(
            r"(?<!\d)(\d{1,2})\s*:\s*(\d{1,2})(?!\d)",
            prompt,
        )
        if explicit_ratio:
            requested_width = int(explicit_ratio.group(1))
            requested_height = int(explicit_ratio.group(2))
            if requested_width <= 0 or requested_height <= 0:
                raise PermanentJobError("Das angeforderte Seitenverhältnis ist ungültig.")
            ratio_divisor = math.gcd(requested_width, requested_height)
            requested_ratio = (
                requested_width // ratio_divisor,
                requested_height // ratio_divisor,
            )
            if requested_ratio not in {(16, 9), (9, 16), (1, 1)}:
                raise PermanentJobError(
                    "Text-zu-Video unterstützt aktuell nur 16:9, 9:16 oder 1:1. "
                    "Das ausdrücklich angeforderte Seitenverhältnis wird nicht verändert."
                )

        ratio = (options["width"], options["height"])
        supported_ratios = {
            (16, 9): "16:9",
            (9, 16): "9:16",
            (1, 1): "1:1",
        }
        divisor = math.gcd(*ratio)
        normalized_ratio = (ratio[0] // divisor, ratio[1] // divisor)
        aspect_ratio = supported_ratios.get(normalized_ratio)
        if aspect_ratio is None:
            raise PermanentJobError(
                "Text-zu-Video unterstützt aktuell nur 16:9, 9:16 oder 1:1. "
                "Das angeforderte Ausgabeformat wird nicht automatisch verändert."
            )

        # Kein versehentlicher API-Verbrauch: externe Generierung bleibt
        # standardmäßig gesperrt, bis der Betreiber sie ausdrücklich freigibt.
        if not is_paid_generation_allowed(os.getenv("AGNES_ALLOW_PAID")):
            raise PermanentJobError(
                "Text-zu-Video ist aus Kostenschutz standardmäßig deaktiviert. "
                "Eine externe Agnes-Generierung wird erst nach ausdrücklicher "
                "Freigabe über AGNES_ALLOW_PAID=true gestartet. "
                "Lokale Videobearbeitung bleibt verfügbar."
            )

        logger.info(
            "Job %s: Starte Agnes-Text-zu-Video im Format %s",
            job_id,
            aspect_ratio,
        )

        try:
            generated_path = await generate_video(
                prompt=prompt,
                output_path=output_path,
                model=(
                    "agnes-video-2.5"
                    if "1080p-Ausgabe" in options["recognized"]
                    else "agnes-video-2.5-flash"
                ),
                seconds=generation_seconds,
                aspect_ratio=aspect_ratio,
                size=(
                    "1080P"
                    if "1080p-Ausgabe" in options["recognized"]
                    else "720P"
                ),
            )
            # Treat a successful API response as insufficient until a usable
            # local artifact exists; otherwise delivery would queue a dead path.
            if not isinstance(generated_path, (str, os.PathLike)):
                raise RuntimeError("Agnes lieferte keinen gültigen Ausgabepfad.")
            generated_file = Path(generated_path)
            if generated_file != output_path:
                raise RuntimeError(
                    "Agnes lieferte einen unerwarteten Ausgabepfad."
                )
            if generated_file.is_symlink() or not generated_file.is_file() or generated_file.stat().st_size <= 0:
                raise PermanentJobError(
                    "Agnes meldete Erfolg, aber die Videodatei fehlt, ist leer oder kein reguläres Artefakt."
                )
            generated_metadata = _validate_input_metadata(
                await probe_video(generated_file)
            )
            _validate_generated_video_duration(generated_metadata)
            generated_video_streams = _active_video_streams(generated_metadata)
            if not generated_video_streams:
                raise PermanentJobError(
                    "Agnes lieferte eine Datei ohne gültigen Videostream."
                )
            if len(generated_video_streams) != 1:
                raise RuntimeError(
                    "Agnes lieferte eine unerwartete Anzahl von Video-Ausgabespuren."
                )
            generated_stream = generated_video_streams[0]
            generated_width = generated_stream.get("width")
            generated_height = generated_stream.get("height")
            if not (
                isinstance(generated_width, int)
                and not isinstance(generated_width, bool)
                and isinstance(generated_height, int)
                and not isinstance(generated_height, bool)
                and 0 < generated_width <= 7680
                and 0 < generated_height <= 7680
                and generated_width * generated_height <= 33_177_600
            ):
                raise RuntimeError(
                    "Agnes lieferte ungültige oder übergroße Videodimensionen."
                )
            _validate_generated_video_aspect_ratio(
                generated_width, generated_height, aspect_ratio
            )
            _validate_generated_video_frame_rate(generated_stream)
            return str(generated_file)
        except PermanentJobError:
            _remove_partial_output(output_path)
            raise
        except Exception as exc:
            # Provider generation may already have incurred a charge. Invalid
            # downloaded/probed artifacts must not trigger a fresh paid job.
            _remove_partial_output(output_path)
            raise PermanentJobError(
                "Agnes-Ausgabe ist ungültig oder unvollständig; "
                "aus Kostenschutz wird sie nicht automatisch neu generiert."
            ) from exc
        except BaseException:
            # Cancellation and shutdown still clean partial output immediately.
            _remove_partial_output(output_path)
            raise

    # Normale Videobearbeitung über FFmpeg
    raw_input = Path(raw_input_path)
    if raw_input.is_symlink():
        raise PermanentJobError(
            "Symbolische Links sind als Eingabevideo nicht erlaubt."
        )
    input_path = raw_input.resolve()

    if not input_path.is_file():
        raise FileNotFoundError(
            f"Eingabevideo nicht gefunden: {input_path}"
        )

    try:
        input_metadata = await probe_video(input_path)
    except Exception as exc:
        raise PermanentJobError(
            "Die Eingabedatei ist kein lesbares Video oder beschädigt."
        ) from exc

    input_metadata = _validate_input_metadata(input_metadata)

    video_stream = _select_primary_video_stream(input_metadata)
    width = video_stream.get("width")
    height = video_stream.get("height")
    if not (
        isinstance(width, int)
        and not isinstance(width, bool)
        and isinstance(height, int)
        and not isinstance(height, bool)
        and width > 0
        and height > 0
        and width <= 7680
        and height <= 7680
        and width * height <= 33_177_600
    ):
        raise PermanentJobError(
            "Die Eingabedatei enthält ungültige oder zu große Dimensionen."
        )

    format_info = input_metadata["format"]
    raw_duration = format_info.get("duration")
    if (
        isinstance(raw_duration, bool)
        or not isinstance(raw_duration, (str, int, float))
        or (
            isinstance(raw_duration, str)
            and not re.fullmatch(r"[0-9]+(?:[.][0-9]+)?", raw_duration)
        )
    ):
        raise PermanentJobError(
            "Die Videodauer konnte nicht sicher ermittelt werden."
        )
    try:
        duration = float(raw_duration)
    except (TypeError, ValueError, OverflowError):
        raise PermanentJobError(
            "Die Videodauer konnte nicht sicher ermittelt werden."
        )
    if not math.isfinite(duration) or not (0 < duration <= 600):
        raise PermanentJobError(
            "Das Eingabevideo muss länger als 0 und höchstens 600 Sekunden sein."
        )

    options = parse_prompt(prompt)

    has_audio_stream = any(
        stream.get("codec_type") == "audio"
        for stream in input_metadata.get("streams", [])
    )
    if options["audio_filters"] and not has_audio_stream:
        # Rückwärtswiedergabe funktioniert auch bei stummen Clips. Nur der
        # optionale Audio-Reverse-Filter entfällt; echte Audio-Bearbeitungen
        # bleiben bei fehlender Tonspur ein klarer Eingabefehler.
        if options["audio_filters"] == ["areverse"] and "reverse" in options["video_filters"]:
            options["audio_filters"] = []
            options["recognized"] = [
                item for item in options["recognized"]
                if item != "Ton rückwärts abspielen"
            ]
        else:
            raise PermanentJobError(
                "Der Auftrag benötigt eine Audiospur, aber das Eingabevideo enthält keine."
            )

    logger.info(
        "Prompt %s: Status=%s erkannt=%s nicht_verfügbar=%s",
        job_id,
        options["status"],
        options["recognized"],
        options["unsupported"],
    )

    if options["status"] in ("empty", "unrecognized", "unsupported"):
        raise PermanentJobError(
            "Keine ausführbare Bearbeitung erkannt. "
            f"Nicht verfügbare Funktionen: "
            f"{', '.join(options['unsupported']) or 'keine'}"
        )

    if options["unsupported"]:
        raise PermanentJobError(
            "Der Auftrag enthält nicht verfügbare KI-Funktionen: "
            + ", ".join(options["unsupported"])
            + ". Es wurde kein unvollständiges Video erstellt."
        )

    if not options["recognized"]:
        raise PermanentJobError(
            "Es wurde keine ausführbare Bearbeitung erkannt."
        )

    trim_start = options["trim_start_seconds"]
    trim_end = options["trim_end_seconds"]
    trim_last = options.get("trim_last_seconds")
    if trim_last is not None:
        if trim_last > duration:
            raise PermanentJobError(
                "Der gewünschte letzte Schnittbereich ist länger als das Eingabevideo."
            )
        trim_start = duration - trim_last
        trim_end = duration
    if trim_start >= duration or (
        trim_end is not None and (trim_end > duration or trim_end <= trim_start)
    ):
        raise PermanentJobError(
            "Der gewünschte Schnittbereich liegt außerhalb des Eingabevideos."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / f"{uuid.uuid4().hex}.mp4"

    try:
        result = await render_video(
            input_path=input_path,
            output_path=output_path,
            width=options["width"],
            height=options["height"],
            fps=options["fps"],
            crf=options["crf"],
            video_filters=options["video_filters"],
            audio_filters=options["audio_filters"],
            speed=options["speed"],
            remove_audio=options["remove_audio"],
            expected_audio=has_audio_stream and not options["remove_audio"],
            trim_start_seconds=trim_start,
            trim_end_seconds=trim_end,
            fit_mode=options["fit_mode"],
            pad_color=options["pad_color"],
        )

        if not isinstance(result, dict):
            raise RuntimeError(
                "Video-Renderer lieferte eine ungültige Rückmeldung."
            )
        if result.get("success") is not True:
            error = result.get("error")
            if not isinstance(error, str) or not error.strip():
                error = "Videoverarbeitung fehlgeschlagen"
            raise RuntimeError(error[:1000])

        if not output_path.is_file() or output_path.stat().st_size == 0:
            raise RuntimeError("Rendering lieferte keine gültige Ausgabedatei")


        output_metadata = result.get("metadata") or {}
        _validate_output_audio(
            output_metadata,
            expected_audio=has_audio_stream and not options["remove_audio"],
        )

        return str(output_path)
    except BaseException:
        output_path.unlink(missing_ok=True)
        raise
