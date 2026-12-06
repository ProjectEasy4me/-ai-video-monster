from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

MAX_SRT_BYTES = 1 * 1024 * 1024
MAX_CUES = 500
MAX_CUE_CHARS = 500
_TIMESTAMP = re.compile(
    r"^(?P<h>\d{1,2}):(?P<m>[0-5]\d):(?P<s>[0-5]\d)[,.](?P<ms>\d{1,3})$"
)
_TIMING = re.compile(
    r"^\s*(\d{1,2}:[0-5]\d:[0-5]\d[,.]\d{1,3})\s*-->\s*"
    r"(\d{1,2}:[0-5]\d:[0-5]\d[,.]\d{1,3})(?:\s+.*)?$"
)

STYLES = {
    "tiktok": {"font": "DejaVu Sans", "size": 64, "primary": "&H00FFFFFF",
               "outline": "&H00000000", "back": "&H90000000", "bold": -1,
               "outline_width": 4, "margin_v": 170},
    "bold": {"font": "DejaVu Sans", "size": 72, "primary": "&H0000FFFF",
             "outline": "&H00000000", "back": "&H90000000", "bold": -1,
             "outline_width": 5, "margin_v": 190},
    "minimal": {"font": "DejaVu Sans", "size": 52, "primary": "&H00FFFFFF",
                "outline": "&H00000000", "back": "&H00000000", "bold": 0,
                "outline_width": 2, "margin_v": 120},
}
POSITIONS = {"bottom": 2, "center": 5, "top": 8}
ANIMATIONS = {"none", "fade", "pop"}


@dataclass(frozen=True)
class Cue:
    start_ms: int
    end_ms: int
    text: str


def _timestamp_ms(value: str) -> int:
    match = _TIMESTAMP.fullmatch(value.strip())
    if not match:
        raise ValueError("Ungültiger SRT-Zeitstempel.")
    parts = match.groupdict()
    fraction = parts["ms"].ljust(3, "0")
    return (
        int(parts["h"]) * 3_600_000
        + int(parts["m"]) * 60_000
        + int(parts["s"]) * 1000
        + int(fraction)
    )


def parse_srt(source: str | bytes, *, max_bytes: int = MAX_SRT_BYTES) -> list[Cue]:
    """Parse bounded SRT input; reject malformed, overlapping and unsafe cue data."""
    if isinstance(source, bytes):
        if len(source) > max_bytes:
            raise ValueError("Die Untertiteldatei ist größer als 1 MiB.")
        try:
            text = source.decode("utf-8-sig")
        except UnicodeDecodeError:
            try:
                text = source.decode("utf-16")
            except UnicodeDecodeError as exc:
                raise ValueError("SRT muss UTF-8 oder UTF-16 kodiert sein.") from exc
    elif isinstance(source, str):
        text = source.lstrip("\ufeff")
        if len(text.encode("utf-8")) > max_bytes:
            raise ValueError("Die Untertiteldatei ist größer als 1 MiB.")
    else:
        raise ValueError("SRT-Inhalt muss Text oder Bytes sein.")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    blocks = re.split(r"\n\s*\n", text.strip()) if text.strip() else []
    if not blocks or len(blocks) > MAX_CUES:
        raise ValueError("SRT muss zwischen 1 und 500 Untertitel enthalten.")
    cues: list[Cue] = []
    previous_end = -1
    for block in blocks:
        lines = block.split("\n")
        if len(lines) < 2:
            raise ValueError("Ein SRT-Block enthält keine Zeitzeile.")
        timing_index = 1 if lines[0].strip().isdigit() else 0
        if timing_index >= len(lines):
            raise ValueError("Ein SRT-Block ist unvollständig.")
        match = _TIMING.fullmatch(lines[timing_index])
        if not match:
            raise ValueError("Ungültige SRT-Zeitzeile.")
        start, end = (_timestamp_ms(match.group(1)), _timestamp_ms(match.group(2)))
        body = "\n".join(lines[timing_index + 1:]).strip()
        if not body or len(body) > MAX_CUE_CHARS or start >= end:
            raise ValueError("Untertiteltext oder Zeitbereich ist ungültig.")
        if start < previous_end:
            raise ValueError("SRT-Untertitel dürfen sich nicht überlappen.")
        # Strip HTML-like tags; ASS override blocks are neutralized during serialization.
        body = re.sub(r"<[^>]{0,80}>", "", body)
        body = body.replace("{", "｛").replace("}", "｝").replace("\\", "／")
        body = body.replace("\x00", "").replace("\r", "")
        if not body.strip():
            raise ValueError("Untertiteltext ist nach der Bereinigung leer.")
        cues.append(Cue(start, end, body))
        previous_end = end
    return cues


def _ass_time(milliseconds: int) -> str:
    centiseconds = max(0, milliseconds // 10)
    hours, remainder = divmod(centiseconds, 360_000)
    minutes, remainder = divmod(remainder, 6_000)
    seconds, fraction = divmod(remainder, 100)
    return f"{hours}:{minutes:02d}:{seconds:02d}.{fraction:02d}"


def build_ass(
    srt: str | bytes,
    *,
    style: str = "tiktok",
    position: str = "bottom",
    animation: str = "fade",
    language: str = "und",
) -> str:
    """Create ASS from SRT using allowlisted styles, positions and per-cue animations."""
    if style not in STYLES:
        raise ValueError("Unbekannter Untertitelstil.")
    if position not in POSITIONS:
        raise ValueError("Unbekannte Untertitelposition.")
    if animation not in ANIMATIONS:
        raise ValueError("Unbekannte Untertitelanimation.")
    if not re.fullmatch(r"[A-Za-z0-9-]{2,16}", language):
        raise ValueError("Ungültiger Sprachcode.")
    cues = parse_srt(srt)
    selected = STYLES[style]
    alignment = POSITIONS[position]
    lines = [
        "[Script Info]", "ScriptType: v4.00+", "PlayResX: 1080",
        "PlayResY: 1920", "ScaledBorderAndShadow: yes", "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        "Style: Default,{font},{size},{primary},&H000000FF,{outline},{back},{bold},0,0,0,100,100,0,0,1,{outline_width},1,{alignment},60,60,{margin_v},1".format(
            **selected, alignment=alignment
        ),
        "", "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    for cue in cues:
        text = cue.text.replace("\n", r"\N")
        if animation == "fade":
            text = r"{\fad(120,120)}" + text
        elif animation == "pop":
            text = r"{\fscx85\fscy85\t(0,120,\fscx100\fscy100)}" + text
        lines.append(
            f"Dialogue: 0,{_ass_time(cue.start_ms)},{_ass_time(cue.end_ms)},"
            f"Default,{language},0,0,0,,{text}"
        )
    return "\n".join(lines) + "\n"


def write_ass(
    srt_path: str | Path,
    ass_path: str | Path,
    **options,
) -> Path:
    source = Path(srt_path)
    target = Path(ass_path)
    if source.is_symlink() or not source.is_file() or source.suffix.lower() != ".srt":
        raise ValueError("Untertitelquelle muss eine reguläre SRT-Datei sein.")
    if target.is_symlink() or target.suffix.lower() != ".ass":
        raise ValueError("ASS-Ziel muss eine reguläre ASS-Datei sein.")
    raw = source.read_bytes()
    target.write_text(build_ass(raw, **options), encoding="utf-8")
    return target


def _format_srt_time(milliseconds: int) -> str:
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds, fraction = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{fraction:03d}"


def remap_srt_to_timeline(
    srt: str | bytes,
    selections: list[dict],
    transition_seconds: float,
) -> str:
    """Map source-time SRT cues onto the actual edited timeline, dropping cut material."""
    if not isinstance(selections, list) or not 1 <= len(selections) <= 10:
        raise ValueError("Für die Untertitel-Zeitzuordnung ist der Schnittplan ungültig.")
    if isinstance(transition_seconds, bool) or not isinstance(transition_seconds, (int, float)):
        raise ValueError("Die Übergangsdauer für Untertitel ist ungültig.")
    if not 0 <= float(transition_seconds) <= 0.18:
        raise ValueError("Die Übergangsdauer für Untertitel ist ungültig.")
    source_cues = parse_srt(srt)
    mapped: list[Cue] = []
    output_cursor = 0.0
    previous_duration = 0.0
    for index, selection in enumerate(selections):
        source_start = float(selection["source_start_seconds"])
        source_end = float(selection["source_end_seconds"])
        clip_duration = source_end - source_start
        overlap = 0.0
        if index:
            overlap = min(
                float(transition_seconds),
                previous_duration / 3.0,
                clip_duration / 3.0,
            )
        clip_output_start = max(0.0, output_cursor - overlap)
        clip_start_ms = round(source_start * 1000)
        clip_end_ms = round(source_end * 1000)
        for cue in source_cues:
            start = max(cue.start_ms, clip_start_ms)
            end = min(cue.end_ms, clip_end_ms)
            if start >= end:
                continue
            mapped_start = round(clip_output_start * 1000) + start - clip_start_ms
            mapped_end = round(clip_output_start * 1000) + end - clip_start_ms
            mapped.append(Cue(mapped_start, mapped_end, cue.text))
        output_cursor += clip_duration
        if index:
            output_cursor -= overlap
        previous_duration = clip_duration
    mapped.sort(key=lambda cue: (cue.start_ms, cue.end_ms))
    # ASS can overlap, but deterministic trimming prevents duplicate stacked captions
    # at a crossfade boundary from obscuring the screen.
    normalized: list[Cue] = []
    previous_end = -1
    for cue in mapped:
        start = max(cue.start_ms, previous_end)
        if start < cue.end_ms:
            normalized.append(Cue(start, cue.end_ms, cue.text))
            previous_end = cue.end_ms
    if not normalized:
        raise ValueError("Keine SRT-Untertitel liegen innerhalb der ausgewählten Szenen.")
    blocks = [
        f"{index}\n{_format_srt_time(cue.start_ms)} --> {_format_srt_time(cue.end_ms)}\n{cue.text}"
        for index, cue in enumerate(normalized, start=1)
    ]
    return "\n\n".join(blocks) + "\n"
