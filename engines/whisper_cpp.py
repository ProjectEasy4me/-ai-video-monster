from __future__ import annotations

import asyncio
import json
import math
import os
import re
import shutil
import tempfile
import unicodedata
import wave
from pathlib import Path
from typing import Any

from engines.speech_alignment import AlignmentResult, RecognizedWord, _validate_video, normalize_word_timestamps, write_word_vtt
from engines.ffmpeg_resources import ffmpeg_process_slot
from engines.video_engine import _terminate_subprocess, _stream_duration_seconds

MAX_CLI_TIMEOUT_SECONDS = 600
MAX_TOTAL_RUNTIME_SECONDS = 900
MAX_JSON_SEGMENTS = 10_000
MAX_JSON_ENTRIES = 100_000
MAX_JSON_NESTING_DEPTH = 128
MAX_INFERENCE_CHUNKS = 600
MAX_WORD_CUES = 500
MAX_TOTAL_WORD_CUES = 4000


class _DuplicateJSONKeyError(ValueError):
    pass

async def _communicate_with_limits(
    process: asyncio.subprocess.Process,
    *,
    stage_timeout: float,
    deadline: float,
    stage: str,
) -> tuple[bytes, bytes]:
    """Communicate with a child while enforcing stage and total budgets.

    Cancellation and either timeout always reap the child before propagating.
    """
    loop = asyncio.get_running_loop()
    remaining = deadline - loop.time()
    if remaining <= 0:
        await _terminate_subprocess(process)
        raise RuntimeError(f"whisper.cpp überschritt das Gesamtzeitlimit ({stage}).")
    effective = min(float(stage_timeout), remaining)
    async def read_bounded(reader, limit: int, stream_name: str) -> bytes:
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = await reader.read(min(64 * 1024, limit - total + 1))
            if not chunk:
                return b"".join(chunks)
            total += len(chunk)
            if total > limit:
                raise RuntimeError(f"whisper.cpp {stream_name} überschreitet das {limit // (1024 * 1024)}-MiB-Limit.")
            chunks.append(chunk)

    try:
        stdout_reader, stderr_reader = getattr(process, "stdout", None), getattr(process, "stderr", None)
        if stdout_reader is None and stderr_reader is None:
            # Compatibility adapters without StreamReaders can only be checked
            # after communicate(); real subprocesses with one DEVNULL stream
            # still use the bounded reader for the captured pipe below.
            stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=effective)
            stdout = b"" if stdout is None else stdout
            stderr = b"" if stderr is None else stderr
            if not isinstance(stdout, bytes) or not isinstance(stderr, bytes):
                raise RuntimeError("whisper.cpp lieferte ungültige Prozessausgabedaten.")
            if len(stdout) > 16 * 1024**2:
                raise RuntimeError("whisper.cpp stdout überschreitet das 16-MiB-Limit.")
            if len(stderr) > 8 * 1024**2:
                raise RuntimeError("whisper.cpp stderr überschreitet das 8-MiB-Limit.")
            return stdout, stderr
        # asyncio subprocesses expose None for DEVNULL. Do not fall back to
        # communicate() when only one pipe is captured: it would buffer that
        # pipe without a bound before checking its output ceiling.
        readers = [
            asyncio.create_task(
                read_bounded(stdout_reader, 16 * 1024**2, "stdout")
                if stdout_reader is not None else asyncio.sleep(0, result=b"")
            ),
            asyncio.create_task(
                read_bounded(stderr_reader, 8 * 1024**2, "stderr")
                if stderr_reader is not None else asyncio.sleep(0, result=b"")
            ),
        ]
        done, _ = await asyncio.wait(readers, timeout=effective, return_when=asyncio.FIRST_EXCEPTION)
        # Preserve a completed reader's real error when its sibling remains
        # blocked; otherwise output-limit failures are mislabeled as timeouts.
        for task in done:
            if not task.cancelled() and task.exception() is not None:
                task.result()
        if len(done) != len(readers):
            # FIRST_EXCEPTION may return a successful EOF task while its sibling
            # pipe remains blocked; never gather an unfinished reader unboundedly.
            raise asyncio.TimeoutError
        for task in done:
            task.result()
        result = await asyncio.gather(*readers)
        # EOF on both pipes does not prove the child exited: a native process
        # can close descriptors and continue hanging. Bound reap by the same
        # remaining stage/overall deadline instead of awaiting forever.
        wait_budget = min(stage_timeout, deadline - loop.time())
        if wait_budget <= 0:
            raise asyncio.TimeoutError
        await asyncio.wait_for(process.wait(), timeout=wait_budget)
        return result[0], result[1]
    except asyncio.CancelledError:
        await _terminate_subprocess(process)
        raise
    except asyncio.TimeoutError as exc:
        await _terminate_subprocess(process)
        for task in locals().get("readers", []):
            if not task.done(): task.cancel()
        await asyncio.gather(*locals().get("readers", []), return_exceptions=True)
        if loop.time() >= deadline:
            raise RuntimeError(f"whisper.cpp überschritt das Gesamtzeitlimit ({stage}).") from exc
        raise RuntimeError(f"whisper.cpp-Stufenzeitlimit überschritten ({stage}, {stage_timeout:g}s).") from exc
    except BaseException:
        await _terminate_subprocess(process)
        for task in locals().get("readers", []):
            if not task.done(): task.cancel()
        await asyncio.gather(*locals().get("readers", []), return_exceptions=True)
        raise



async def _run_native_media_process(
    command: list[str],
    *,
    stage_timeout: float,
    deadline: float,
    stage: str,
    capture_stdout: bool = True,
) -> tuple[bytes, bytes, int | None]:
    """Run FFmpeg/ffprobe/whisper.cpp under the shared mobile media budget."""
    if deadline <= asyncio.get_running_loop().time():
        raise RuntimeError(f"whisper.cpp überschritt das Gesamtzeitlimit ({stage}).")
    async with ffmpeg_process_slot():
        process = await asyncio.create_subprocess_exec(
            *command,
            stdout=asyncio.subprocess.PIPE if capture_stdout else asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=(os.name == "posix"),
        )
        stdout, stderr = await _communicate_with_limits(
            process, stage_timeout=stage_timeout, deadline=deadline, stage=stage
        )
        return stdout, stderr, process.returncode


def _timestamp_seconds(value: Any) -> float:
    if isinstance(value, bool):
        raise ValueError("whisper.cpp lieferte eine ungültige Zeitmarke.")
    elif isinstance(value, (int, float)):
        try:
            result = float(value) / 1000.0
        except (OverflowError, TypeError, ValueError) as exc:
            raise ValueError("whisper.cpp lieferte eine ungültige Zeitmarke.") from exc
    elif isinstance(value, str):
        parts = value.split(":")
        # Colon-formatted clocks are HH:MM:SS(.fraction) or MM:SS(.fraction).
        # Do not silently accept exponent notation or fractional hour/minute
        # fields, which can turn malformed CLI timestamps into huge offsets.
        if (not 1 <= len(parts) <= 3
                or any(not part for part in parts)
                or any(not part.isdigit() for part in parts[:-1])
                or not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", parts[-1])):
            raise ValueError("whisper.cpp lieferte eine ungültige Zeitmarke.")
        try:
            numbers = [float(part) for part in parts]
        except (ValueError, OverflowError) as exc:
            raise ValueError("whisper.cpp lieferte eine ungültige Zeitmarke.") from exc
        if any(not math.isfinite(part) or part < 0 for part in numbers):
            raise ValueError("whisper.cpp lieferte eine ungültige Zeitmarke.")
        # Decimal fields are parsed as float for fractional seconds; reject
        # pathological magnitudes before hours/minutes multiplication can
        # overflow into a non-finite intermediate.
        if any(part > 1e12 for part in numbers):
            raise ValueError("whisper.cpp lieferte eine ungültige Zeitmarke.")
        if len(numbers) == 2 and numbers[1] >= 60:
            raise ValueError("whisper.cpp Zeitmarke hat ungültige Minuten.")
        if len(numbers) == 3 and (numbers[1] >= 60 or numbers[2] >= 60):
            raise ValueError("whisper.cpp Zeitmarke hat ungültige Minuten oder Sekunden.")
        result = numbers[0] if len(numbers) == 1 else (
            numbers[0] * 60 + numbers[1] if len(numbers) == 2
            else numbers[0] * 3600 + numbers[1] * 60 + numbers[2]
        )
    else:
        raise ValueError("whisper.cpp lieferte eine ungültige Zeitmarke.")
    if not math.isfinite(result) or result < 0:
        raise ValueError("whisper.cpp lieferte eine ungültige Zeitmarke.")
    return result


def _plan_chunk_starts(
    duration: float, *, window_seconds: float = 120.0,
    overlap_seconds: float = 2.0, minimum_final_window: float = 15.0,
) -> list[float]:
    """Plan bounded inference windows while preserving continuous source coverage."""
    values = (duration, window_seconds, overlap_seconds, minimum_final_window)
    # bool is an int in Python; reject it and non-numeric inputs explicitly so
    # public planner calls never leak TypeError/OverflowError from math.isfinite.
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in values):
        raise ValueError("Chunkplanung benötigt endliche numerische Zeitwerte.")
    try:
        values = tuple(float(value) for value in values)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError("Chunkplanung benötigt endliche numerische Zeitwerte.") from exc
    if any(not math.isfinite(value) for value in values):
        raise ValueError("Chunkplanung benötigt endliche Zeitwerte.")
    duration, window_seconds, overlap_seconds, minimum_final_window = values
    if duration <= 0 or duration > 600 or window_seconds < 1.0 or window_seconds > 120 or overlap_seconds < 0:
        raise ValueError("Chunk-Zeitparameter liegen außerhalb des 600-s/1–120-s Ressourcenlimits.")
    # Keep the stride >= 1 s so a valid-looking near-total overlap cannot
    # amplify a 10-minute input into hundreds of thousands of subprocesses.
    if overlap_seconds >= window_seconds or window_seconds - overlap_seconds < 1.0 or not 0 < minimum_final_window <= window_seconds:
        raise ValueError("Ungültige Überlappung oder Mindestfenstergröße.")
    stride = window_seconds - overlap_seconds
    starts = [0.0]
    while starts[-1] + window_seconds < duration:
        next_start = starts[-1] + stride
        remaining = duration - next_start
        if remaining < minimum_final_window:
            next_start = max(starts[-1] + 1.0, duration - minimum_final_window)
        if next_start <= starts[-1] or next_start >= duration:
            break
        starts.append(next_start)
    # The worst permitted configuration (1 s stride over a 10-minute source)
    # still has a hard, explicit cap on spawned FFmpeg/Whisper subprocesses.
    if len(starts) > MAX_INFERENCE_CHUNKS:
        raise ValueError("Chunkplanung überschreitet das Limit von 600 Inferenz-Fenstern.")
    # The preceding window must reach the next window start; shift the tail must reach the next window start; shift the tail
    # backward if minimum-tail policy would otherwise create an uncovered gap.
    if len(starts) > 1:
        last = starts[-1]
        previous_end = starts[-2] + window_seconds
        if last > previous_end:
            starts[-1] = max(starts[-2] + 1.0, previous_end)
    return starts



def _select_primary_video_stream(streams: Any) -> dict[str, Any]:
    """Ignore attached cover art and require one unambiguous motion-video stream."""
    if not isinstance(streams, list):
        raise ValueError("ffprobe lieferte ungültige Video-Streamliste.")
    active = []
    for stream in streams:
        if not isinstance(stream, dict):
            raise ValueError("ffprobe lieferte ungültige Streammetadaten.")
        if stream.get("codec_type") != "video":
            continue
        disposition = stream.get("disposition")
        if not isinstance(disposition, dict) or "attached_pic" not in disposition:
            raise ValueError("ffprobe lieferte keine prüfbare Streamdisposition.")
        attached_pic = disposition.get("attached_pic")
        if type(attached_pic) is not int or attached_pic not in (0, 1):
            raise ValueError("ffprobe lieferte ungültige Cover-Art-Disposition.")
        if not attached_pic:
            active.append(stream)
    if len(active) != 1:
        raise ValueError(
            "Video muss genau eine aktive Bildspur ohne Cover-Art enthalten."
        )
    return active[0]


def _validate_extracted_pcm(path: str | Path) -> float:
    """Validate FFmpeg's intermediate PCM against the inference resource budget."""
    # Check the on-disk bound before readframes(): a hostile or corrupt RIFF
    # header must never make the decoder allocate an unbounded PCM payload.
    pcm_size_limit = 600 * 16000 * 2 + 65536
    try:
        size = Path(path).stat().st_size
    except OSError as exc:
        raise ValueError("Extrahierte PCM-Datei ist nicht zugreifbar.") from exc
    if size > pcm_size_limit:
        raise ValueError("Extrahiertes PCM überschreitet das absolute 600-s Ressourcenlimit.")
    try:
        pcm_file = wave.open(str(path), "rb")
    except (wave.Error, EOFError, OSError, ValueError) as exc:
        raise ValueError("FFmpeg-Ausgabe ist keine vollständige PCM-WAV-Datei.") from exc
    try:
        with pcm_file as pcm:
            channels, sample_width, sample_rate = (
                pcm.getnchannels(), pcm.getsampwidth(), pcm.getframerate()
            )
            frame_count = pcm.getnframes()
            if channels != 1 or sample_width != 2 or sample_rate != 16000:
                raise ValueError("FFmpeg-PCM muss mono, 16-bit und 16 kHz sein.")
            audio_duration = frame_count / sample_rate if sample_rate else 0.0
            if (frame_count <= 0 or not math.isfinite(audio_duration)
                    or not 0 < audio_duration <= 600.0):
                raise ValueError("Extrahierte Audio-Laufzeit liegt außerhalb 0–600 Sekunden.")
            # Validate the declared payload in 64-KiB slices. The old
            # readframes(frame_count) materialized up to 19.2 MB at once on
            # Android before Whisper allocated its model and inference buffers.
            remaining_frames = frame_count
            bytes_read = 0
            frames_per_read = 32 * 1024
            while remaining_frames:
                requested_frames = min(frames_per_read, remaining_frames)
                chunk = pcm.readframes(requested_frames)
                expected_bytes = requested_frames * channels * sample_width
                if len(chunk) != expected_bytes:
                    raise ValueError("PCM-WAV-Daten sind abgeschnitten (Frame-Payload unvollständig).")
                bytes_read += len(chunk)
                remaining_frames -= requested_frames
    except (wave.Error, EOFError, OSError) as exc:
        raise ValueError("FFmpeg-Ausgabe ist keine vollständige PCM-WAV-Datei.") from exc
    # Mono s16le at 16 kHz: 19.2 MB maximum decoded payload + bounded RIFF header.
    if frame_count > 600 * 16000 or size > pcm_size_limit:
        raise ValueError("Extrahiertes PCM überschreitet das absolute 600-s Ressourcenlimit.")
    if bytes_read != frame_count * channels * sample_width:
        raise ValueError("PCM-WAV-Daten sind abgeschnitten (Frame-Payload unvollständig).")
    return audio_duration



def _validate_pcm_chunk(path: str | Path, expected_seconds: float) -> float:
    """Reject truncated, malformed, or oversized per-window WAVs before inference."""
    # Do not let bools (which are ints in Python), strings, or enormous
    # integers leak TypeError/OverflowError from math.isfinite into callers.
    if isinstance(expected_seconds, bool) or not isinstance(expected_seconds, (int, float)):
        raise ValueError("Ungültige erwartete Chunk-Laufzeit.")
    try:
        expected_seconds = float(expected_seconds)
    except (OverflowError, ValueError) as exc:
        raise ValueError("Ungültige erwartete Chunk-Laufzeit.") from exc
    if not math.isfinite(expected_seconds) or not 0 < expected_seconds <= 120.0:
        raise ValueError("Ungültige erwartete Chunk-Laufzeit.")
    chunk_size_limit = 120 * 16000 * 2 + 65536
    try:
        size = Path(path).stat().st_size
    except OSError as exc:
        raise ValueError("FFmpeg-Chunk ist nicht zugreifbar.") from exc
    if size > chunk_size_limit:
        raise ValueError("FFmpeg-Chunk überschreitet das 120-s Ressourcenlimit.")
    try:
        with wave.open(str(path), "rb") as pcm:
            channels, width, rate = pcm.getnchannels(), pcm.getsampwidth(), pcm.getframerate()
            frames = pcm.getnframes()
            if (channels, width, rate) != (1, 2, 16000):
                raise ValueError("FFmpeg-Chunk muss mono, 16-bit und 16 kHz sein.")
            bytes_read = 0
            remaining_frames = frames
            # A full 120-second chunk is 3.84 MiB. Validate in 32K-frame
            # slices so Android never allocates the entire decoded chunk again.
            while remaining_frames:
                requested_frames = min(32 * 1024, remaining_frames)
                payload = pcm.readframes(requested_frames)
                expected_bytes = requested_frames * channels * width
                if len(payload) != expected_bytes:
                    raise ValueError("PCM-Chunk-Payload unvollständig (Frame-Daten abgeschnitten).")
                bytes_read += len(payload)
                remaining_frames -= requested_frames
    except (wave.Error, EOFError, OSError) as exc:
        raise ValueError("FFmpeg-Chunk ist keine vollständige PCM-WAV-Datei.") from exc
    if bytes_read != frames * channels * width:
        raise ValueError("PCM-Chunk-Payload unvollständig (Frame-Daten abgeschnitten).")
    actual = frames / rate if rate else 0.0
    # AAC priming/padding can shift decoded endpoints by several frames; tolerate 250 ms,
    # while the separate 120 s hard cap and final source-duration clamp remain strict.
    if frames <= 0 or not math.isfinite(actual) or actual < expected_seconds - 0.25 or actual > expected_seconds + 0.25:
        raise ValueError("FFmpeg-Chunk ist unerwartet abgeschnitten oder zu lang.")
    if frames > 120 * 16000 or size > chunk_size_limit:
        raise ValueError("FFmpeg-Chunk überschreitet das 120-s Ressourcenlimit.")
    return actual


def _validate_chunk_word_bounds(words: tuple[RecognizedWord, ...], duration_seconds: float) -> None:
    """Reject unbounded or malformed cue sequences before global offsetting."""
    if not isinstance(words, (tuple, list)) or len(words) > MAX_WORD_CUES:
        raise ValueError(f"whisper.cpp-Chunk überschreitet das Limit von {MAX_WORD_CUES} Wort-Cues.")
    if isinstance(duration_seconds, bool) or not isinstance(duration_seconds, (int, float)):
        raise ValueError("Ungültige Whisper-Chunk-Laufzeit für Zeitmarkenprüfung.")
    try:
        duration = float(duration_seconds)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError("Ungültige Whisper-Chunk-Laufzeit für Zeitmarkenprüfung.") from exc
    if not math.isfinite(duration) or not 0 < duration <= 120.0:
        raise ValueError("Ungültige Whisper-Chunk-Laufzeit für Zeitmarkenprüfung.")
    # Whisper timestamp rounding may drift by a few frames; permit 250 ms only.
    tolerance = 0.25
    previous_end = 0.0
    previous_start = -1.0
    for word in words:
        try:
            raw_start, raw_end = word.start_seconds, word.end_seconds
        except AttributeError as exc:
            raise ValueError("whisper.cpp-Wortzeit liegt außerhalb des Audio-Chunks.") from exc
        if (isinstance(raw_start, bool) or isinstance(raw_end, bool)
                or not isinstance(raw_start, (int, float))
                or not isinstance(raw_end, (int, float))):
            raise ValueError("whisper.cpp-Wortzeit liegt außerhalb des Audio-Chunks.")
        try:
            start, end = float(raw_start), float(raw_end)
        except (OverflowError, TypeError, ValueError) as exc:
            raise ValueError("whisper.cpp-Wortzeit liegt außerhalb des Audio-Chunks.") from exc
        if (not math.isfinite(start) or not math.isfinite(end)
            or start < 0 or end <= start
            or start > duration + tolerance
            or end > duration + tolerance
            or start < previous_end - 0.08
            or start < previous_start - 0.08):
            raise ValueError("whisper.cpp-Wortzeit liegt außerhalb des Audio-Chunks oder ist nicht monoton.")
        previous_start = start
        previous_end = max(previous_end, end)
def _validate_total_word_cues(words: tuple[RecognizedWord, ...] | list[RecognizedWord]) -> None:
    """Bound the merged 10-minute transcript separately from each 120-s chunk."""
    if not isinstance(words, (tuple, list)) or len(words) > MAX_TOTAL_WORD_CUES:
        raise ValueError(
            f"whisper.cpp-Gesamtausgabe überschreitet {MAX_TOTAL_WORD_CUES} Wort-Cues."
        )


def _shift_word(word: RecognizedWord, offset_seconds: float) -> RecognizedWord:
    """Shift chunk-local timestamps without discarding model confidence."""
    return RecognizedWord(
        word.text, word.start_seconds + offset_seconds,
        word.end_seconds + offset_seconds, word.probability,
    )


def _overlap_word_key(text: str) -> str:
    """Normalize spelling/punctuation without conflating contractions and words."""
    normalized = unicodedata.normalize("NFKC", text).casefold().translate(str.maketrans({"‘": "'", "’": "'", "ʼ": "'", "＇": "'"}))
    # Keep internal apostrophes (we're != were), but ignore edge punctuation.
    return "".join(
        character for index, character in enumerate(normalized)
        if character.isalnum()
        or (character == "'" and index > 0 and index + 1 < len(normalized)
            and normalized[index - 1].isalnum() and normalized[index + 1].isalnum())
    )


def _find_overlap_duplicate(
    merged: list[RecognizedWord], merged_window_indices: list[int], *,
    current_window_index: int, normalized_text: str, shifted: RecognizedWord,
    window_start: float, overlap_end: float,
    unavailable_indices: set[int] | None = None,
) -> int | None:
    """Match a repeated lexical item to its nearest prior-window occurrence.

    Selecting the first matching spelling collapses adjacent repetitions
    (e.g. 'go, go') into one cue when several candidates share the overlap.
    Temporal nearest-neighbour matching preserves distinct utterance instances.
    """
    if not normalized_text or current_window_index <= 0:
        return None
    eligible = [
        (abs(old.start_seconds - shifted.start_seconds), old.start_seconds, idx)
        for idx, old in enumerate(merged)
        if (unavailable_indices is None or idx not in unavailable_indices)
        and merged_window_indices[idx] == current_window_index - 1
        and normalized_text == _overlap_word_key(old.text)
        and old.end_seconds > window_start - 0.7
        and old.start_seconds < overlap_end + 0.7
        and shifted.end_seconds > window_start - 0.7
        and shifted.start_seconds < overlap_end + 0.7
        and abs(old.start_seconds - shifted.start_seconds) <= 2.5
        and (
            abs(old.start_seconds - shifted.start_seconds) <= 0.75
            or overlap_end - old.end_seconds <= 1.5
            or shifted.start_seconds - window_start <= 1.5
        )
    ]
    return min(eligible)[2] if eligible else None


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


def parse_whisper_cpp_full_json(
    payload: str, language: str, *, allow_empty: bool = False,
) -> AlignmentResult:
    """Parse whisper.cpp -ojf token offsets (milliseconds) into word timestamps.

    BPE tokens are joined until whitespace starts the next word. Punctuation
    stays attached to the preceding token. Special/control tokens are ignored.
    """
    if not isinstance(payload, str):
        raise ValueError("whisper.cpp JSON-Ausgabe muss Text sein.")
    try:
        payload_size = len(payload.encode("utf-8", errors="strict"))
    except UnicodeEncodeError as exc:
        raise ValueError("whisper.cpp JSON-Ausgabe enthält ungültiges Unicode.") from exc
    if payload_size > 16 * 1024 * 1024:
        raise ValueError("whisper.cpp JSON-Ausgabe überschreitet 16 MiB.")
    # json.loads can recurse deeply before its typed validators run. Scan only
    # structural delimiters outside quoted strings first, and fail closed at a
    # bounded depth (including malformed-but-deep server payloads).
    depth = 0
    in_string = False
    escaped = False
    for character in payload:
        if in_string:
            if escaped:
                escaped = False
            elif character == chr(92):
                escaped = True
            elif character == '"':
                in_string = False
            continue
        if character == '"':
            in_string = True
        elif character in "[{":
            depth += 1
            if depth > MAX_JSON_NESTING_DEPTH:
                raise ValueError("whisper.cpp erzeugte kein gültiges JSON (Verschachtelungslimit).")
        elif character in "]}":
            depth -= 1

    def reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise _DuplicateJSONKeyError(key)
            result[key] = value
        return result

    try:
        def parse_bounded_int(value: str) -> int:
            # Bound a single numeric lexeme independently of the 16 MiB document
            # cap: huge integer tokens otherwise consume disproportionate CPU.
            if len(value) > 128:
                # Avoid constructing attacker-sized Python integers. Infinity is
                # a bounded sentinel; typed timestamp/confidence validators below
                # reject it or downgrade an unusable confidence to None.
                return math.inf
            try:
                return int(value)
            except (ValueError, OverflowError) as exc:
                raise ValueError("whisper.cpp JSON enthält eine ungültige Ganzzahl.") from exc

        def parse_finite_float(value: str) -> float:
            # Bound token length before conversion; document size alone does not
            # prevent one pathological decimal from monopolizing parser time.
            if len(value) > 128:
                return math.inf
            # Exponent overflow becomes a non-finite sentinel, then typed
            # timestamp/confidence validation decides whether it is acceptable.
            try:
                number = float(value)
            except (ValueError, OverflowError):
                return math.inf
            return number

        def reject_nonfinite_constant(value: str) -> float:
            # Preserve the non-finite sentinel for field-level validation:
            # malformed timestamps fail closed, while invalid token confidence
            # is intentionally ignored by the word-confidence aggregator.
            return {"NaN": math.nan, "Infinity": math.inf, "-Infinity": -math.inf}[value]

        root = json.loads(
            payload,
            object_pairs_hook=reject_duplicate_keys,
            parse_int=parse_bounded_int,
            parse_float=parse_finite_float,
            parse_constant=reject_nonfinite_constant,
        )
    except _DuplicateJSONKeyError as exc:
        raise ValueError("whisper.cpp JSON enthält doppelte Objekt-Schlüssel.") from exc
    except (json.JSONDecodeError, UnicodeError, RecursionError) as exc:
        raise ValueError("whisper.cpp erzeugte kein gültiges JSON.") from exc
    if not isinstance(root, dict):
        raise ValueError("whisper.cpp JSON-Wurzel ist ungültig.")

    # Official whisper.cpp server.cpp verbose_json response: {language,
    # segments:[{words:[{word,start,end,probability}]}]}. Its times are
    # floating-point seconds, unlike CLI -ojf token offsets in milliseconds.
    server_segments = root.get("segments")
    if isinstance(server_segments, list):
        if len(server_segments) > MAX_JSON_SEGMENTS:
            raise ValueError("whisper.cpp JSON überschreitet 10.000 Segmente.")
        raw_word_count = sum(len(segment.get("words", [])) for segment in server_segments
                             if isinstance(segment, dict) and isinstance(segment.get("words", []), list))
        if raw_word_count > MAX_JSON_ENTRIES:
            raise ValueError("whisper.cpp JSON überschreitet 100.000 Rohdatensätze.")
        server_words: list[RecognizedWord] = []
        previous_server_segment_start = None
        previous_server_segment_end = None
        for segment in server_segments:
            if not isinstance(segment, dict):
                raise ValueError("whisper.cpp Server-Segment ist ungültig.")
            segment_start, segment_end = segment.get("start"), segment.get("end")
            has_segment_bounds = segment_start is not None or segment_end is not None
            if has_segment_bounds:
                if (isinstance(segment_start, bool) or isinstance(segment_end, bool)
                    or not isinstance(segment_start, (int, float))
                    or not isinstance(segment_end, (int, float))):
                    raise ValueError("whisper.cpp Server-Segmentgrenzen sind ungültig.")
                try:
                    segment_start, segment_end = float(segment_start), float(segment_end)
                except (OverflowError, TypeError, ValueError) as exc:
                    raise ValueError("whisper.cpp Server-Segmentgrenzen sind ungültig.") from exc
                if (not math.isfinite(segment_start) or not math.isfinite(segment_end)
                    or segment_start < 0 or segment_end <= segment_start):
                    raise ValueError("whisper.cpp Server-Segmentgrenzen sind ungültig.")
                # Preserve source segment order even when a segment has no word cues;
                # otherwise malformed empty segments evade word-level chronology checks.
                if (previous_server_segment_start is not None
                    and segment_start < previous_server_segment_start - 0.08):
                    raise ValueError("whisper.cpp Server-Segmente sind nicht chronologisch.")
                if (previous_server_segment_end is not None
                    and segment_end < previous_server_segment_end - 0.08):
                    raise ValueError("whisper.cpp Server-Segmentenden sind nicht chronologisch.")
                previous_server_segment_start = segment_start
                previous_server_segment_end = segment_end
            entries = segment.get("words", [])
            if not isinstance(entries, list):
                raise ValueError("whisper.cpp Server-Wortliste ist ungültig.")
            previous_segment_word_end = None
            for entry in entries:
                if not isinstance(entry, dict):
                    raise ValueError("whisper.cpp Server-Worteintrag ist ungültig.")
                text = entry.get("word")
                start, end = entry.get("start"), entry.get("end")
                probability = entry.get("probability")
                if not isinstance(text, str) or not text.strip() or len(text) > 4096:
                    raise ValueError("whisper.cpp Server-Worteintrag enthält keinen gültigen Text (max. 4096 Zeichen).")
                try:
                    text.encode("utf-8", errors="strict")
                except UnicodeEncodeError as exc:
                    raise ValueError("whisper.cpp Server-Wort enthält ungültige Unicode-Surrogate.") from exc
                if (isinstance(start, bool) or isinstance(end, bool)
                    or not isinstance(start, (int, float)) or not isinstance(end, (int, float))):
                    raise ValueError("whisper.cpp Server lieferte ungültige Sekunden-Zeitmarken.")
                try:
                    start_seconds, end_seconds = float(start), float(end)
                except (OverflowError, TypeError, ValueError) as exc:
                    raise ValueError("whisper.cpp Server lieferte ungültige Sekunden-Zeitmarken.") from exc
                if (not math.isfinite(start_seconds) or not math.isfinite(end_seconds)
                    or start_seconds < 0 or end_seconds <= start_seconds):
                    raise ValueError("whisper.cpp Server lieferte ungültige Sekunden-Zeitmarken.")
                # Validate each word against its enclosing server segment when
                # bounds are provided; tolerate small timestamp rounding drift.
                if has_segment_bounds and (
                    start_seconds < segment_start - 0.25 or end_seconds > segment_end + 0.25
                ):
                    raise ValueError("whisper.cpp Server-Wortzeit liegt außerhalb des Segments.")
                if (previous_segment_word_end is not None
                    and start_seconds < previous_segment_word_end - 0.08):
                    raise ValueError("whisper.cpp Server-Wörter innerhalb des Segments sind nicht chronologisch.")
                previous_segment_word_end = end_seconds
                confidence = None
                if probability is not None and not isinstance(probability, bool) and isinstance(probability, (int, float)):
                    try:
                        candidate = float(probability)
                    except (OverflowError, TypeError, ValueError):
                        candidate = math.nan
                    if math.isfinite(candidate) and 0 <= candidate <= 1:
                        confidence = candidate
                server_words.append(RecognizedWord(unicodedata.normalize("NFC", text.strip()), start_seconds, end_seconds, confidence))
                if len(server_words) > 500:
                    raise ValueError("whisper.cpp-Ausgabe überschreitet 500 Wort-Cues.")
        if not server_words:
            if allow_empty:
                server_language = root.get("language")
                return AlignmentResult((),
                    server_language if isinstance(server_language, str) else language,
                    None, backend="whisper.cpp-server")
            raise ValueError("whisper.cpp Server lieferte keine Wortzeitmarken.")
        previous_end = 0.0
        for word in server_words:
            if word.start_seconds < previous_end - 0.08:
                raise ValueError("whisper.cpp Server-Zeitmarken sind nicht chronologisch.")
            previous_end = word.end_seconds
        server_language = root.get("language")
        return AlignmentResult(tuple(server_words),
            server_language if isinstance(server_language, str) else language,
            None, backend="whisper.cpp-server")

    segments = root.get("transcription")
    if not isinstance(segments, list):
        raise ValueError("whisper.cpp JSON enthält weder Server-verbose_json-Wörter noch transcription-Token.")
    if len(segments) > MAX_JSON_SEGMENTS:
        raise ValueError("whisper.cpp JSON überschreitet 10.000 Segmente.")
    raw_token_count = sum(len(segment.get("tokens", [])) for segment in segments
                          if isinstance(segment, dict) and isinstance(segment.get("tokens", []), list))
    if raw_token_count > MAX_JSON_ENTRIES:
        raise ValueError("whisper.cpp JSON überschreitet 100.000 Rohdatensätze.")
    words: list[RecognizedWord] = []
    current_text = ""
    current_start: float | None = None
    current_end = 0.0
    current_probabilities: list[tuple[float, int]] = []
    current_confidence_token_count = 0

    def flush() -> None:
        nonlocal current_text, current_start, current_end, current_probabilities, current_confidence_token_count
        text = unicodedata.normalize("NFC", current_text.strip())
        if text and current_start is not None and current_end > current_start:
            probability = (sum(value * weight for value, weight in current_probabilities)
                           / sum(weight for _value, weight in current_probabilities)
                           if current_probabilities and len(current_probabilities) == current_confidence_token_count else None)
            words.append(RecognizedWord(text, current_start, current_end, probability))
        current_text, current_start, current_end, current_probabilities, current_confidence_token_count = "", None, 0.0, [], 0

    for segment in segments:
        if not isinstance(segment, dict):
            raise ValueError("whisper.cpp Segment ist ungültig.")
        tokens = segment.get("tokens", [])
        if not isinstance(tokens, list):
            raise ValueError("whisper.cpp Tokenliste ist ungültig.")
        for token in tokens:
            if not isinstance(token, dict):
                raise ValueError("whisper.cpp Token-Eintrag ist ungültig.")
            token_text = token.get("text")
            if not isinstance(token_text, str) or len(token_text) > 4096:
                raise ValueError("whisper.cpp Token enthält keinen gültigen Text (max. 4096 Zeichen).")
            try:
                token_text.encode("utf-8", errors="strict")
            except UnicodeEncodeError as exc:
                raise ValueError("whisper.cpp Token enthält ungültige Unicode-Surrogate.") from exc
            if not token_text or token_text.strip().startswith("[_"):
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
            if len(current_text) > 8192:
                raise ValueError("whisper.cpp Worttext überschreitet das 8192-Zeichen-Limit.")
            # whisper.cpp full JSON exposes per-token probability as "p".
            # Preserve a conservative word-level mean instead of discarding it.
            current_confidence_token_count += 1
            token_probability = token.get("p")
            if (not isinstance(token_probability, bool)
                and isinstance(token_probability, (int, float))):
                try:
                    candidate_probability = float(token_probability)
                except (OverflowError, TypeError, ValueError):
                    candidate_probability = math.nan
                if math.isfinite(candidate_probability) and 0 <= candidate_probability <= 1:
                    current_probabilities.append((candidate_probability, len(text)))
            if len(words) >= 500:
                raise ValueError("whisper.cpp-Ausgabe überschreitet 500 Wort-Cues.")
    flush()
    if not words:
        if allow_empty:
            result = root.get("result", {})
            detected = result.get("language") if isinstance(result, dict) else None
            return AlignmentResult((), detected if isinstance(detected, str) else language,
                                   None, backend="whisper.cpp-local")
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


def _read_whisper_json_bounded(path: str | Path, limit: int = 16 * 1024**2) -> str:
    """Read at most limit+1 bytes so a changing file cannot bypass stat checks."""
    if type(limit) is not int or limit <= 0:
        raise ValueError("Whisper-JSON-Limit muss eine positive Ganzzahl sein.")
    with Path(path).open("rb") as source:
        payload = source.read(limit + 1)
    if len(payload) > limit:
        raise RuntimeError("whisper.cpp-Chunk-JSON fehlt oder ist zu groß.")
    try:
        return payload.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise RuntimeError("whisper.cpp-Chunk-JSON enthält ungültiges UTF-8.") from exc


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
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise RuntimeError("ffprobe ist für die sichere Laufzeitprüfung der Quelldatei erforderlich.")

    loop = asyncio.get_running_loop()
    deadline = loop.time() + MAX_TOTAL_RUNTIME_SECONDS

    with tempfile.TemporaryDirectory(prefix="monster-whisper-cpp-") as temp:
        audio = Path(temp) / "mono-16k.wav"
        output_prefix = Path(temp) / "result"
        _, err, extract_returncode = await _run_native_media_process(
            [ffmpeg, "-nostdin", "-v", "error", "-y", "-i", str(source),
             "-t", "600", "-vn", "-ac", "1", "-ar", "16000",
             "-c:a", "pcm_s16le", str(audio)],
            stage_timeout=90.0, deadline=deadline, stage="Audioextraktion",
            capture_stdout=False,
        )
        if extract_returncode:
            raise RuntimeError("FFmpeg konnte Audio nicht extrahieren: " + err.decode("utf-8", "replace")[-1200:])
        if not audio.is_file():
            raise ValueError("FFmpeg erzeugte keine PCM-Audiodatei.")

        # Probe container duration for final timestamp bounds. Chunk planning
        # below deliberately uses the decoded PCM duration: video-only tails,
        # missing audio streams, and muxed A/V duration mismatches must not
        # create empty inference chunks or silently truncate speech.
        probe_out, _probe_err, probe_returncode = await _run_native_media_process(
            [ffprobe, "-v", "error", "-show_entries",
             "format=duration:stream=codec_type,duration,duration_ts,time_base:stream_disposition=attached_pic",
             "-of", "json", str(source)],
            stage_timeout=20.0, deadline=deadline, stage="ffprobe",
        )
        if probe_returncode:
            raise RuntimeError("ffprobe konnte die Quelldauer nicht bestimmen.")
        try:
            probe_data = json.loads(probe_out.decode("utf-8"))
            if not isinstance(probe_data, dict):
                raise ValueError("ffprobe root must be an object")
            primary_video_stream = _select_primary_video_stream(probe_data["streams"])
            video_duration = _stream_duration_seconds(primary_video_stream)
            format_data = probe_data.get("format")
            if format_data is not None and not isinstance(format_data, dict):
                raise ValueError("ffprobe format metadata must be an object")
            raw_source_duration = format_data.get("duration") if format_data else None
            # Finite containers can omit format.duration while still exposing
            # exact video duration_ts/time_base. Do not reject those valid
            # files: use the primary motion-video stream as the duration bound.
            source_duration = (
                video_duration if raw_source_duration is None
                else float(raw_source_duration)
            )
        except (KeyError, TypeError, ValueError, OverflowError, UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError("ffprobe lieferte ungültige Video-Laufzeitmetadaten.") from exc
        if (not math.isfinite(source_duration) or not 0 < source_duration <= 600
                or video_duration is None or not math.isfinite(video_duration)
                or not 0 < video_duration <= 600):
            raise ValueError("Video muss eine verifizierbare Laufzeit zwischen 0 und 600 Sekunden haben.")

        audio_duration = _validate_extracted_pcm(audio)

        window_seconds, overlap_seconds = 120.0, 2.0
        starts = _plan_chunk_starts(audio_duration, window_seconds=window_seconds,
            overlap_seconds=overlap_seconds, minimum_final_window=15.0)
        merged: list[RecognizedWord] = []
        merged_window_indices: list[int] = []
        for index, window_start in enumerate(starts):
            window_duration = min(window_seconds, audio_duration - window_start)
            window_audio = Path(temp) / f"window-{index:03d}.wav"
            _, cut_err, cut_returncode = await _run_native_media_process(
                [ffmpeg, "-nostdin", "-v", "error", "-y", "-ss", f"{window_start:.3f}",
                 "-i", str(audio), "-t", f"{window_duration:.3f}", "-ac", "1",
                 "-ar", "16000", "-c:a", "pcm_s16le", str(window_audio)],
                stage_timeout=45.0, deadline=deadline, stage="Chunk-Erzeugung",
                capture_stdout=False,
            )
            if cut_returncode or not window_audio.is_file():
                raise RuntimeError("FFmpeg konnte einen Audio-Chunk nicht sicher erzeugen.")
            try:
                _validate_pcm_chunk(window_audio, window_duration)
            except ValueError as exc:
                raise RuntimeError(f"FFmpeg erzeugte einen ungültigen Whisper-Chunk: {exc}") from exc
            prefix = Path(temp) / f"chunk-{index:03d}"
            _, stderr, inference_returncode = await _run_native_media_process(
                [resolved, "-m", str(model.resolve()), "-f", str(window_audio), "-l", language,
                 "-t", str(cpu_threads), "-ojf", "-of", str(prefix), "-np"],
                stage_timeout=float(timeout_seconds), deadline=deadline,
                stage="whisper.cpp-Inferenz", capture_stdout=False,
            )
            if inference_returncode:
                raise RuntimeError("whisper.cpp fehlgeschlagen: " + stderr.decode("utf-8", "replace")[-1200:])
            json_path = prefix.with_suffix(".json")
            if not json_path.is_file():
                raise RuntimeError("whisper.cpp-Chunk-JSON fehlt oder ist zu groß.")
            # A quiet chunk is valid in a longer recording. Keep the public
            # parser strict by default, but allow an empty per-window result;
            # the final merged transcript still fails if every chunk is silent.
            local = parse_whisper_cpp_full_json(
                _read_whisper_json_bounded(json_path), language, allow_empty=True
            )
            _validate_chunk_word_bounds(local.words, window_duration)
            # One old cue may deduplicate only one new cue; otherwise a single
            # prior 'go' can absorb both tokens in an incoming 'go go'.
            consumed_overlap_indices: set[int] = set()
            for word in local.words:
                shifted = _shift_word(word, window_start)
                normalized = _overlap_word_key(shifted.text)
                actual_overlap_end = min(
                    starts[index - 1] + window_seconds,
                    window_start + window_duration,
                ) if index > 0 else window_start
                duplicate_idx = _find_overlap_duplicate(
                    merged, merged_window_indices, current_window_index=index,
                    normalized_text=normalized, shifted=shifted,
                    window_start=window_start, overlap_end=actual_overlap_end,
                    unavailable_indices=consumed_overlap_indices,
                )
                if duplicate_idx is None:
                    merged.append(shifted)
                    merged_window_indices.append(index)
                else:
                    consumed_overlap_indices.add(duplicate_idx)
                    old = merged[duplicate_idx]
                    # Prefer the recognition farther from a chunk edge, where context is fuller.
                    old_offset = starts[merged_window_indices[duplicate_idx]]
                    old_margin = min(old.start_seconds - old_offset, old_offset + window_seconds - old.end_seconds)
                    new_margin = min(word.start_seconds, window_duration - word.end_seconds)
                    if new_margin > old_margin:
                        merged[duplicate_idx] = shifted
                        merged_window_indices[duplicate_idx] = index
            window_audio.unlink(missing_ok=True)
            json_path.unlink(missing_ok=True)
            _validate_total_word_cues(merged)
        merged.sort(key=lambda word: (word.start_seconds, word.end_seconds))
        if not merged:
            raise ValueError("whisper.cpp lieferte keine verwertbaren Wortzeitmarken.")
        # Captions must fit both decoded audio and the actual video stream.
        # Container duration alone can be dominated by a longer audio stream.
        media_duration = min(audio_duration, video_duration, source_duration)
        result = AlignmentResult(
            normalize_word_timestamps(merged, duration_seconds=media_duration),
            language, None, backend="whisper.cpp-local",
        )
        if any(word.end_seconds > media_duration + 0.02 for word in result.words):
            raise ValueError("whisper.cpp-Wortzeitmarken liegen außerhalb der Video-/Audiodauer.")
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
