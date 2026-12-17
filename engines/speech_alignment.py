from __future__ import annotations

import asyncio
import math
import os
import re
import tempfile
import threading
from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from engines.atomic_files import durable_replace_with_lease
from typing import Iterable

MAX_ALIGNMENT_VIDEO_BYTES = 512 * 1024 * 1024
MAX_ALIGNMENT_DURATION_SECONDS = 600.0
MAX_ALIGNMENT_WORDS = 4000
MAX_TRANSCRIPT_ALIGNMENT_WORDS = 500
MAX_LOCAL_MODEL_BYTES = 2 * 1024 * 1024 * 1024
MAX_LOCAL_MODEL_FILES = 128
DEFAULT_CPU_THREADS = 2
_LANGUAGE = re.compile(r"^[a-z]{2,3}$")


@dataclass(frozen=True)
class RecognizedWord:
    text: str
    start_seconds: float
    end_seconds: float
    probability: float | None = None


@dataclass(frozen=True)
class AlignmentResult:
    words: tuple[RecognizedWord, ...]
    language: str
    language_probability: float | None
    backend: str = "faster-whisper-local"


def _normalize_word(value: str) -> str:
    return re.sub(r"[^\w]+", "", value.casefold(), flags=re.UNICODE)


def align_transcript_words(
    transcript: str,
    recognized_words: Iterable[RecognizedWord],
    *,
    minimum_similarity: float = 0.62,
) -> tuple[RecognizedWord, ...]:
    """Monotonically match supplied caption words to ASR word timestamps.

    The recognizer supplies actual audio timestamps. Sequence matching tolerates
    punctuation and small transcription differences; unmatched caption words
    remain unaligned rather than receiving fabricated timings.
    """
    if not isinstance(transcript, str) or len(transcript) > 20_000:
        raise ValueError("Der Transkripttext muss eine Zeichenkette mit höchstens 20.000 Zeichen sein.")
    caption_words = re.findall(r"\S+", transcript)
    if len(caption_words) > MAX_TRANSCRIPT_ALIGNMENT_WORDS:
        raise ValueError("Für die Wortausrichtung sind höchstens 500 Wörter erlaubt.")
    spoken: list[RecognizedWord] = []
    for item in recognized_words:
        if len(spoken) >= MAX_TRANSCRIPT_ALIGNMENT_WORDS:
            raise ValueError("Für die Wortausrichtung sind höchstens 500 Wörter erlaubt.")
        spoken.append(item)
    # Validate the recognizer boundary explicitly: malformed plugin/model output
    # should become a deterministic ValueError, not AttributeError or bad cues.
    previous_start = -1.0
    for item in spoken:
        if not isinstance(item, RecognizedWord) or not isinstance(item.text, str) or not item.text.strip() or len(item.text) > 120:
            raise ValueError("Die Erkennung lieferte einen ungültigen Wortdatensatz (maximal 120 Zeichen).")
        if any(
            isinstance(value, bool) or not isinstance(value, (int, float))
            for value in (item.start_seconds, item.end_seconds)
        ):
            raise ValueError("Erkannte Wortzeitmarken müssen endliche Zahlen sein.")
        try:
            start, end = float(item.start_seconds), float(item.end_seconds)
        except (OverflowError, TypeError, ValueError) as exc:
            raise ValueError("Erkannte Wortzeitmarken müssen endliche Zahlen sein.") from exc
        if not math.isfinite(start) or not math.isfinite(end):
            raise ValueError("Erkannte Wortzeitmarken müssen endliche Zahlen sein.")
        if start < 0 or end <= start or start < previous_start:
            raise ValueError("Erkannte Wortzeitmarken sind ungültig oder nicht chronologisch.")
        if item.probability is not None:
            if isinstance(item.probability, bool) or not isinstance(item.probability, (int, float)):
                raise ValueError("Die erkannte Wortwahrscheinlichkeit ist ungültig.")
            try:
                probability = float(item.probability)
            except (OverflowError, TypeError, ValueError) as exc:
                raise ValueError("Die erkannte Wortwahrscheinlichkeit ist ungültig.") from exc
            if not math.isfinite(probability) or not 0 <= probability <= 1:
                raise ValueError("Die erkannte Wortwahrscheinlichkeit ist ungültig.")
        previous_start = start
    if isinstance(minimum_similarity, bool) or not isinstance(minimum_similarity, (int, float)) or not 0 <= minimum_similarity <= 1:
        raise ValueError("Die Mindestähnlichkeit muss zwischen 0 und 1 liegen.")
    if not caption_words or not spoken:
        return ()
    # Punctuation-only tokens normalize to an empty string. Feeding those
    # empty tokens to SequenceMatcher makes unrelated punctuation appear as
    # an exact word match ("" == ""), assigning real speech timestamps to
    # captions that contain no spoken word. Keep original indices while
    # matching only tokens with lexical content.
    caption_entries = [
        (index, word, normalized)
        for index, word in enumerate(caption_words)
        if (normalized := _normalize_word(word))
    ]
    spoken_entries = [
        (index, word, normalized)
        for index, word in enumerate(spoken)
        if (normalized := _normalize_word(word.text))
    ]
    if not caption_entries or not spoken_entries:
        return ()
    # If a token is repeated on one side but occurs a different number of
    # times on the other, SequenceMatcher may choose an arbitrary occurrence.
    # Its timestamps are then ambiguous (e.g. "go go home" vs "go home").
    # Leave every occurrence of that token unaligned rather than assigning a
    # plausible-looking but unsupported timestamp.
    caption_counts = Counter(entry[2] for entry in caption_entries)
    spoken_counts = Counter(entry[2] for entry in spoken_entries)
    ambiguous_tokens = {
        token
        for token in caption_counts.keys() | spoken_counts.keys()
        if max(caption_counts[token], spoken_counts[token]) > 1
    }
    if ambiguous_tokens:
        caption_entries = [
            entry for entry in caption_entries if entry[2] not in ambiguous_tokens
        ]
        spoken_entries = [
            entry for entry in spoken_entries if entry[2] not in ambiguous_tokens
        ]
    if not caption_entries or not spoken_entries:
        return ()
    left = [entry[2] for entry in caption_entries]
    right = [entry[2] for entry in spoken_entries]
    matcher = SequenceMatcher(a=left, b=right, autojunk=False)
    aligned: list[RecognizedWord] = []
    for tag, a0, a1, b0, b1 in matcher.get_opcodes():
        pairs: list[tuple[int, int]] = []
        if tag == "equal":
            pairs = list(zip(range(a0, a1), range(b0, b1)))
        elif tag == "replace":
            cursor = b0
            for caption_index in range(a0, a1):
                candidates = [
                    (
                        SequenceMatcher(
                            a=left[caption_index], b=right[index], autojunk=False
                        ).ratio(),
                        index,
                    )
                    for index in range(cursor, b1)
                ]
                if candidates:
                    score, best_index = max(candidates)
                    if score >= float(minimum_similarity):
                        pairs.append((caption_index, best_index))
                        cursor = best_index + 1
        for caption_index, spoken_index in pairs:
            _original_index, caption_word, _normalized = caption_entries[caption_index]
            _spoken_index, source_word, _spoken_normalized = spoken_entries[spoken_index]
            aligned.append(
                RecognizedWord(
                    caption_word, source_word.start_seconds,
                    source_word.end_seconds, source_word.probability,
                )
            )
    return tuple(aligned)


def normalize_word_timestamps(
    words: Iterable[RecognizedWord],
    *,
    duration_seconds: float | None = None,
    max_overlap_seconds: float = 0.08,
) -> tuple[RecognizedWord, ...]:
    """Normalize tiny boundary jitter; fail closed on invalid/regressing times."""
    # Convert only after type checks and catch float overflow from arbitrary-size
    # Python integers; public validation must never leak OverflowError.
    if isinstance(max_overlap_seconds, bool) or not isinstance(max_overlap_seconds, (int, float)):
        raise ValueError("Die erlaubte Zeitüberlappung muss 0 bis 250 ms betragen.")
    try:
        max_overlap_seconds = float(max_overlap_seconds)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError("Die erlaubte Zeitüberlappung muss 0 bis 250 ms betragen.") from exc
    if not math.isfinite(max_overlap_seconds) or not 0 <= max_overlap_seconds <= 0.25:
        raise ValueError("Die erlaubte Zeitüberlappung muss 0 bis 250 ms betragen.")
    if duration_seconds is not None:
        if isinstance(duration_seconds, bool) or not isinstance(duration_seconds, (int, float)):
            raise ValueError("Die Audiodauer muss positiv und endlich sein.")
        try:
            duration_seconds = float(duration_seconds)
        except (OverflowError, TypeError, ValueError) as exc:
            raise ValueError("Die Audiodauer muss positiv und endlich sein.") from exc
        if not math.isfinite(duration_seconds) or duration_seconds <= 0:
            raise ValueError("Die Audiodauer muss positiv und endlich sein.")
    normalized: list[RecognizedWord] = []
    previous_end = 0.0
    input_count = 0
    for word in words:
        input_count += 1
        if input_count > MAX_ALIGNMENT_WORDS:
            raise ValueError("Die Wortausrichtung überschreitet 4.000 Wörter.")
        if not isinstance(word, RecognizedWord):
            raise ValueError("Wortdatensatz ist ungültig.")
        if not isinstance(word.text, str) or not word.text.strip():
            raise ValueError("Worttext darf nicht leer sein.")
        values = (word.start_seconds, word.end_seconds)
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in values):
            raise ValueError("Wortzeitmarken müssen endliche Zahlen sein.")
        try:
            start, end = float(word.start_seconds), float(word.end_seconds)
        except (OverflowError, TypeError, ValueError) as exc:
            raise ValueError("Wortzeitmarken müssen endliche Zahlen sein.") from exc
        if not math.isfinite(start) or not math.isfinite(end):
            raise ValueError("Wortzeitmarken müssen endliche Zahlen sein.")
        if start < 0 or end <= start or start < previous_end - float(max_overlap_seconds):
            raise ValueError("Wortzeitmarken sind nicht monoton oder überlappen zu stark.")
        if duration_seconds is not None and end > float(duration_seconds) + 0.02:
            raise ValueError("Wortzeitmarke liegt außerhalb der Audiodauer.")
        probability = word.probability
        if probability is not None:
            if isinstance(probability, bool) or not isinstance(probability, (int, float)):
                raise ValueError("Wortwahrscheinlichkeit ist ungültig.")
            try:
                probability = float(probability)
            except (OverflowError, TypeError, ValueError) as exc:
                raise ValueError("Wortwahrscheinlichkeit ist ungültig.") from exc
            if not math.isfinite(probability) or not 0 <= probability <= 1:
                raise ValueError("Wortwahrscheinlichkeit ist ungültig.")
        start = max(start, previous_end)
        if end <= start:
            continue
        normalized.append(RecognizedWord(word.text.strip(), start, end, probability))
        previous_end = end
    return tuple(normalized)


def _validate_video(path: str | Path) -> Path:
    source = Path(path)
    if source.is_symlink() or not source.is_file():
        raise ValueError("Die Audio-/Videoquelle muss eine reguläre Datei sein.")
    if source.stat().st_size <= 0 or source.stat().st_size > MAX_ALIGNMENT_VIDEO_BYTES:
        raise ValueError("Die Quelle muss zwischen 1 Byte und 512 MiB groß sein.")
    return source



def _validate_local_model_directory(model_path: str | Path) -> Path:
    model_dir = Path(model_path)
    if model_dir.is_symlink() or not model_dir.is_dir():
        raise FileNotFoundError(
            "Kein lokales Whisper-Modell gefunden. Setze MONSTER_WHISPER_MODEL auf einen vorhandenen Modellordner."
        )
    total_bytes = 0
    file_count = 0
    for item in model_dir.rglob("*"):
        if item.is_symlink():
            raise ValueError("Das lokale Whisper-Modell darf keine symbolischen Links enthalten.")
        if item.is_file():
            file_count += 1
            total_bytes += item.stat().st_size
            if file_count > MAX_LOCAL_MODEL_FILES or total_bytes > MAX_LOCAL_MODEL_BYTES:
                raise ValueError("Das lokale Whisper-Modell überschreitet 2 GiB oder 128 Dateien.")
    if file_count == 0:
        raise ValueError("Der lokale Whisper-Modellordner ist leer.")
    return model_dir



def _load_local_model(model_path: str | Path, cpu_threads: int):
    model_dir = _validate_local_model_directory(model_path)
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError(
            "Lokale Spracherkennung ist optional. Installiere faster-whisper separat."
        ) from exc
    # Passing a local directory (never a model registry name) prevents downloads.
    return WhisperModel(
        str(model_dir.resolve()),
        device="cpu",
        compute_type="int8",
        cpu_threads=cpu_threads,
        num_workers=1,
    )


def _transcribe_sync(
    source: Path,
    model_path: str | Path,
    language: str | None,
    cpu_threads: int,
    cancelled: threading.Event,
) -> AlignmentResult:
    model = _load_local_model(model_path, cpu_threads)
    segments, info = model.transcribe(
        str(source),
        language=language,
        task="transcribe",
        beam_size=1,
        best_of=1,
        word_timestamps=True,
        vad_filter=True,
        condition_on_previous_text=False,
    )
    words: list[RecognizedWord] = []
    for segment in segments:
        if cancelled.is_set():
            raise asyncio.CancelledError()
        for word in (getattr(segment, "words", None) or ()):
            if cancelled.is_set():
                raise asyncio.CancelledError()
            start = float(word.start)
            end = float(word.end)
            token = str(word.word).strip()
            probability = getattr(word, "probability", None)
            if token and math.isfinite(start) and math.isfinite(end) and 0 <= start < end:
                words.append(
                    RecognizedWord(
                        token,
                        start,
                        end,
                        float(probability) if probability is not None else None,
                    )
                )
                if len(words) > MAX_ALIGNMENT_WORDS:
                    raise ValueError("Die Erkennung überschreitet 4.000 Wörter.")
    if not words:
        raise RuntimeError("Die lokale Spracherkennung hat keine Wortzeitmarken geliefert.")
    detected_language = str(getattr(info, "language", language or "und"))
    probability = getattr(info, "language_probability", None)
    return AlignmentResult(
        normalize_word_timestamps(words),
        detected_language,
        float(probability) if probability is not None else None,
    )


async def transcribe_local_words(
    video_path: str | Path,
    model_path: str | Path,
    *,
    language: str | None = None,
    cpu_threads: int = DEFAULT_CPU_THREADS,
    max_duration_seconds: float = MAX_ALIGNMENT_DURATION_SECONDS,
) -> AlignmentResult:
    """Run offline CPU/int8 Whisper with bounded input and cooperative cancellation."""
    source = _validate_video(video_path)
    if type(cpu_threads) is not int or not 1 <= cpu_threads <= 4:
        raise ValueError("CPU-Threads müssen zwischen 1 und 4 liegen.")
    if language is not None and not _LANGUAGE.fullmatch(language):
        raise ValueError("Der Sprachcode muss aus 2 bis 3 Kleinbuchstaben bestehen.")
    if (
        isinstance(max_duration_seconds, bool)
        or not isinstance(max_duration_seconds, (int, float))
    ):
        raise ValueError("Die maximale Erkennungsdauer muss zwischen 1 und 600 Sekunden liegen.")
    try:
        max_duration_value = float(max_duration_seconds)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError("Die maximale Erkennungsdauer muss zwischen 1 und 600 Sekunden liegen.") from exc
    if (
        not math.isfinite(max_duration_value)
        or not 1 <= max_duration_value <= MAX_ALIGNMENT_DURATION_SECONDS
    ):
        raise ValueError("Die maximale Erkennungsdauer muss zwischen 1 und 600 Sekunden liegen.")

    # Probe via ffprobe before allocating the model or decoding audio. Prefer
    # exact primary-video stream ticks when a container omits format.duration.
    from engines.video_engine import _stream_duration_seconds, probe_video
    from engines.whisper_cpp import _select_primary_video_stream
    metadata = await probe_video(source)
    try:
        if not isinstance(metadata, dict):
            raise ValueError("ffprobe root must be an object")
        format_data = metadata.get("format")
        if format_data is not None and not isinstance(format_data, dict):
            raise ValueError("ffprobe format metadata must be an object")
        raw_duration = format_data.get("duration") if format_data else None
        if raw_duration is not None:
            if isinstance(raw_duration, bool):
                raise ValueError("invalid format duration")
            duration = float(raw_duration)
        else:
            video_stream = _select_primary_video_stream(metadata.get("streams"))
            duration = _stream_duration_seconds(video_stream)
            if duration is None:
                raise ValueError("missing verifiable video duration")
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Die Videodauer für die Spracherkennung ist ungültig.") from exc
    if not math.isfinite(duration) or not 0 < duration <= max_duration_value:
        raise ValueError("Die lokale Spracherkennung ist auf maximal 10 Minuten begrenzt.")

    stop = threading.Event()
    task = asyncio.create_task(
        asyncio.to_thread(
            _transcribe_sync, source, model_path, language, cpu_threads, stop
        )
    )
    try:
        return await task
    except asyncio.CancelledError:
        # The current native inference call cannot be interrupted safely. Stop
        # between Whisper segments and keep the worker thread from continuing.
        stop.set()
        raise


def write_word_vtt(words: Iterable[RecognizedWord], destination: str | Path) -> Path:
    """Write a standards-compliant WebVTT track with word-level cue timestamps."""
    target = Path(destination)
    if target.suffix.lower() != ".vtt" or target.is_symlink():
        raise ValueError("Das Ausgabedokument muss eine reguläre VTT-Datei sein.")
    rows = ["WEBVTT", ""]
    count = 0
    previous_end = 0.0
    input_count = 0
    for word in words:
        input_count += 1
        if input_count > MAX_ALIGNMENT_WORDS:
            raise ValueError("Die Ausgabe überschreitet 4.000 Wörter.")
        if not isinstance(word, RecognizedWord):
            raise ValueError("Der Wortdatensatz ist ungültig.")
        if not isinstance(word.text, str):
            raise ValueError("Der erkannte Worttext muss eine Zeichenkette sein.")
        numeric_values = (word.start_seconds, word.end_seconds)
        if any(isinstance(value, bool) or not isinstance(value, (int, float))
               for value in numeric_values):
            raise ValueError("Die Wortzeitmarken müssen endliche Zahlen sein.")
        try:
            start_seconds, end_seconds = (float(value) for value in numeric_values)
        except (OverflowError, TypeError, ValueError) as exc:
            raise ValueError("Die Wortzeitmarken müssen endliche Zahlen sein.") from exc
        if not math.isfinite(start_seconds) or not math.isfinite(end_seconds):
            raise ValueError("Die Wortzeitmarken müssen endliche Zahlen sein.")
        if word.probability is not None:
            probability = word.probability
            if isinstance(probability, bool) or not isinstance(probability, (int, float)):
                raise ValueError("Die Wortwahrscheinlichkeit muss endlich zwischen 0 und 1 liegen.")
            try:
                probability = float(probability)
            except (OverflowError, TypeError, ValueError) as exc:
                raise ValueError("Die Wortwahrscheinlichkeit muss endlich zwischen 0 und 1 liegen.") from exc
            if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
                raise ValueError("Die Wortwahrscheinlichkeit muss endlich zwischen 0 und 1 liegen.")
        if count >= MAX_ALIGNMENT_WORDS:
            raise ValueError("Die Ausgabe überschreitet 4.000 Wörter.")
        if (
            start_seconds < 0
            or end_seconds <= start_seconds
            or start_seconds < previous_end - 0.08
        ):
            raise ValueError("Die Wortzeitmarken sind ungültig oder überlappen.")
        # Whisper can produce tiny boundary overlaps. Clip only this small
        # numerical overlap; larger overlaps are rejected rather than guessed.
        start_ms = round(max(start_seconds, previous_end) * 1000)
        end_ms = round(end_seconds * 1000)
        if end_ms <= start_ms:
            continue
        def stamp(ms: int) -> str:
            hours, remainder = divmod(ms, 3_600_000)
            minutes, remainder = divmod(remainder, 60_000)
            seconds, millis = divmod(remainder, 1000)
            return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{millis:03d}"
        safe_text = re.sub(r"[\r\n\x00]", " ", word.text).strip()
        # Prevent literal transcript text from being parsed as WebVTT markup.
        safe_text = safe_text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        if not safe_text or len(safe_text) > 120:
            raise ValueError("Ein erkanntes Wort ist leer oder zu lang.")
        rows.extend([f"{stamp(start_ms)} --> {stamp(end_ms)}", safe_text, ""])
        previous_end = end_seconds
        count += 1
    if not count:
        raise ValueError("Es gibt keine Wortzeitmarken zum Exportieren.")
    temporary_name = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n",
            prefix=f".{target.name}.", suffix=".tmp",
            dir=str(target.parent), delete=False,
        ) as handle:
            temporary_name = handle.name
            handle.write("\n".join(rows))
            handle.flush()
            os.fsync(handle.fileno())
        durable_replace_with_lease(temporary_name, target)
        temporary_name = None
    finally:
        if temporary_name is not None:
            try:
                os.unlink(temporary_name)
            except FileNotFoundError:
                pass
    return target
