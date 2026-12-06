from __future__ import annotations

import asyncio
import json
import math
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from engines.speech_alignment import AlignmentResult, RecognizedWord, _validate_video, write_word_vtt

MAX_CLI_TIMEOUT_SECONDS = 600


def _timestamp_seconds(value: Any) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        result = float(value) / 1000.0
    elif isinstance(value, str):
        parts = value.split(":")
        try:
            result = sum(float(part) * factor for part, factor in zip(parts, (3600, 60, 1)))
        except (ValueError, OverflowError) as exc:
            raise ValueError("whisper.cpp lieferte eine ungültige Zeitmarke.") from exc
    else:
        raise ValueError("whisper.cpp lieferte eine ungültige Zeitmarke.")
    if not math.isfinite(result) or result < 0:
        raise ValueError("whisper.cpp lieferte eine ungültige Zeitmarke.")
    return result


def _token_times(token: dict[str, Any]) -> tuple[float, float]:
    offsets = token.get("offsets")
    if isinstance(offsets, dict) and "from" in offsets and "to" in offsets:
        start, end = _timestamp_seconds(offsets["from"]), _timestamp_seconds(offsets["to"])
    else:
        stamps = token.get("timestamps")
        if not isinstance(stamps, dict) or "from" not in stamps or "to" not in stamps:
            raise ValueError("whisper.cpp JSON enthält keine Token-Zeitmarken.")
        start, end = _timestamp_seconds(stamps["from"]), _timestamp_seconds(stamps["to"])
    if end <= start:
        raise ValueError("whisper.cpp lieferte leere oder rückläufige Token-Zeitmarken.")
    return start, end


def parse_whisper_cpp_full_json(payload: str, language: str) -> AlignmentResult:
    """Parse whisper.cpp -ojf token offsets (milliseconds) into word timestamps.

    BPE tokens are joined until whitespace starts the next word. Punctuation
    stays attached to the preceding token. Special/control tokens are ignored.
    """
    if len(payload.encode("utf-8")) > 16 * 1024 * 1024:
        raise ValueError("whisper.cpp JSON-Ausgabe überschreitet 16 MiB.")
    try:
        root = json.loads(payload)
    except (json.JSONDecodeError, UnicodeError) as exc:
        raise ValueError("whisper.cpp erzeugte kein gültiges JSON.") from exc
    segments = root.get("transcription") if isinstance(root, dict) else None
    if not isinstance(segments, list):
        raise ValueError("whisper.cpp JSON enthält keine transcription-Segmente.")
    words: list[RecognizedWord] = []
    current_text = ""
    current_start: float | None = None
    current_end = 0.0

    def flush() -> None:
        nonlocal current_text, current_start, current_end
        text = current_text.strip()
        if text and current_start is not None and current_end > current_start:
            words.append(RecognizedWord(text, current_start, current_end))
        current_text, current_start, current_end = "", None, 0.0

    for segment in segments:
        tokens = segment.get("tokens", []) if isinstance(segment, dict) else []
        if not isinstance(tokens, list):
            raise ValueError("whisper.cpp Tokenliste ist ungültig.")
        for token in tokens:
            if not isinstance(token, dict):
                continue
            token_text = token.get("text")
            if not isinstance(token_text, str) or not token_text or token_text.startswith("[_"):
                continue
            # Whisper token strings preserve leading spaces as word boundaries.
            boundary = token_text[:1].isspace()
            if boundary and current_text:
                flush()
            text = token_text.strip()
            if not text:
                continue
            start, end = _token_times(token)
            if current_start is None:
                current_start = start
            current_end = max(current_end, end)
            current_text += (" " if boundary and current_text else "") + text
            if len(words) >= 500:
                raise ValueError("whisper.cpp-Ausgabe überschreitet 500 Wort-Cues.")
    flush()
    if not words:
        raise ValueError("whisper.cpp lieferte keine verwertbaren Wortzeitmarken.")
    # Reject large time reversals; tiny token boundary overlaps are clipped on VTT export.
    previous = 0.0
    for word in words:
        if word.start_seconds < previous - 0.08:
            raise ValueError("whisper.cpp-Wortzeitmarken sind nicht chronologisch.")
        previous = word.start_seconds
    detected = language
    result = root.get("result", {}) if isinstance(root, dict) else {}
    if isinstance(result, dict) and isinstance(result.get("language"), str):
        detected = result["language"]
    return AlignmentResult(tuple(words), detected, None, backend="whisper.cpp-local")


async def transcribe_whisper_cpp(
    video_path: str | Path,
    model_path: str | Path,
    *,
    language: str,
    cpu_threads: int = 2,
    executable: str | None = None,
    timeout_seconds: int = MAX_CLI_TIMEOUT_SECONDS,
) -> AlignmentResult:
    source = _validate_video(video_path)
    model = Path(model_path)
    if model.is_symlink() or not model.is_file() or model.stat().st_size <= 0 or model.stat().st_size > 2 * 1024**3:
        raise ValueError("whisper.cpp benötigt eine vorhandene GGML-Datei bis 2 GiB.")
    if not (2 <= len(language) <= 3 and language.isalpha() and language.islower()):
        raise ValueError("Ungültiger Sprachcode.")
    if type(cpu_threads) is not int or not 1 <= cpu_threads <= 4:
        raise ValueError("CPU-Threads müssen zwischen 1 und 4 liegen.")
    if type(timeout_seconds) is not int or not 1 <= timeout_seconds <= MAX_CLI_TIMEOUT_SECONDS:
        raise ValueError("Timeout muss zwischen 1 und 600 Sekunden liegen.")
    cli = executable or os.getenv("MONSTER_WHISPER_CPP_BIN", "whisper-cli")
    resolved = shutil.which(cli)
    if not resolved:
        raise RuntimeError("whisper.cpp CLI fehlt. Setze MONSTER_WHISPER_CPP_BIN auf whisper-cli.")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg ist für die lokale Audioextraktion erforderlich.")

    with tempfile.TemporaryDirectory(prefix="monster-whisper-cpp-") as temp:
        audio = Path(temp) / "mono-16k.wav"
        output_prefix = Path(temp) / "result"
        extract = await asyncio.create_subprocess_exec(
            ffmpeg, "-nostdin", "-v", "error", "-y", "-i", str(source),
            "-t", "600", "-vn", "-ac", "1", "-ar", "16000",
            "-c:a", "pcm_s16le", str(audio),
            stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE,
        )
        try:
            _, err = await asyncio.wait_for(extract.communicate(), timeout=90)
        except asyncio.TimeoutError:
            extract.kill()
            await extract.wait()
            raise RuntimeError("FFmpeg-Audioextraktion überschritt 90 Sekunden.")
        if extract.returncode:
            raise RuntimeError("FFmpeg konnte Audio nicht extrahieren: " + err.decode("utf-8", "replace")[-1200:])
        if not audio.is_file() or audio.stat().st_size > 256 * 1024**2:
            raise ValueError("Extrahiertes Audio fehlt oder überschreitet 256 MiB.")

        proc = await asyncio.create_subprocess_exec(
            resolved, "-m", str(model.resolve()), "-f", str(audio), "-l", language,
            "-t", str(cpu_threads), "-ojf", "-of", str(output_prefix), "-np",
            stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE,
        )
        try:
            _, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout_seconds)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            raise RuntimeError(f"whisper.cpp wurde nach {timeout_seconds}s aus Sicherheitsgründen beendet.")
        if proc.returncode:
            raise RuntimeError("whisper.cpp fehlgeschlagen: " + stderr.decode("utf-8", "replace")[-1200:])
        json_path = output_prefix.with_suffix(".json")
        if not json_path.is_file() or json_path.stat().st_size > 16 * 1024**2:
            raise RuntimeError("whisper.cpp-Ausgabe fehlt oder ist zu groß.")
        result = parse_whisper_cpp_full_json(json_path.read_text(encoding="utf-8"), language)
        probe = await asyncio.create_subprocess_exec(
            shutil.which("ffprobe"), "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(source),
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        try:
            probe_out, probe_err = await asyncio.wait_for(probe.communicate(), timeout=20)
        except asyncio.TimeoutError:
            probe.kill()
            await probe.wait()
            raise RuntimeError("ffprobe-Dauerprüfung überschritt 20 Sekunden.")
        if probe.returncode:
            raise RuntimeError("ffprobe konnte die Quelldauer nicht bestimmen.")
        try:
            source_duration = float(probe_out.decode().strip())
        except (ValueError, UnicodeError) as exc:
            raise ValueError("ffprobe lieferte eine ungültige Quelldauer.") from exc
        if not math.isfinite(source_duration) or not 0 < source_duration <= 600:
            raise ValueError("Video muss eine Laufzeit zwischen 0 und 600 Sekunden haben.")
        if any(word.end_seconds > source_duration + 0.05 for word in result.words):
            raise ValueError("whisper.cpp-Wortzeitmarken liegen außerhalb der ffprobe-Quelldauer.")
        return result


async def transcribe_whisper_cpp_with_fallback(
    video_path: str | Path,
    model_path: str | Path,
    *,
    language: str,
    cpu_threads: int = 2,
    executable: str | None = None,
    timeout_seconds: int = MAX_CLI_TIMEOUT_SECONDS,
) -> AlignmentResult:
    """Prefer whisper.cpp; fall back only for backend setup failures, never bad media."""
    cli = executable or os.getenv("MONSTER_WHISPER_CPP_BIN", "whisper-cli")
    model = Path(model_path)
    setup_problem = (
        model.is_symlink() or not model.is_file()
        or model.stat().st_size <= 0 or model.stat().st_size > 2 * 1024**3
        or shutil.which(cli) is None
    )
    if setup_problem:
        fallback_model = os.getenv("MONSTER_WHISPER_MODEL")
        if fallback_model and Path(fallback_model).is_dir() and not Path(fallback_model).is_symlink():
            from engines.speech_alignment import transcribe_local_words
            return await transcribe_local_words(
                video_path, fallback_model, language=language, cpu_threads=cpu_threads
            )
        if shutil.which(cli) is None:
            raise RuntimeError("whisper.cpp CLI fehlt; kein gültiges faster-whisper-Modell für Offline-Fallback konfiguriert.")
        raise ValueError("GGML-Modell ungültig; kein gültiges faster-whisper-Modell für Offline-Fallback konfiguriert.")
    return await transcribe_whisper_cpp(
        video_path, model_path, language=language, cpu_threads=cpu_threads,
        executable=executable, timeout_seconds=timeout_seconds,
    )
