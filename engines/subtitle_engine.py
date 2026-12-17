from __future__ import annotations

import re
import os
import errno
import stat
import uuid
from dataclasses import dataclass
from pathlib import Path
from engines.atomic_files import durable_replace, destination_writer_leases, _fsync_directory_fd, _fsync_fd, _close_fd_preserving_exception, _assert_pinned_directory_path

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
ANIMATIONS = {"none", "fade", "pop", "word-pop", "word-fade", "word-bounce"}
MAX_VTT_BYTES = MAX_SRT_BYTES


class SubtitlePathDetachedError(OSError):
    """SRT was committed to the pinned directory, but its pathname was exchanged."""

    def __init__(self, path: str | Path):
        super().__init__(
            getattr(errno, "ESTALE", errno.EIO),
            "SRT wurde veröffentlicht, aber das Untertitelverzeichnis wurde "
            "während des Vorgangs ausgetauscht; die ursprüngliche VTT-Datei "
            "wurde beibehalten. Keine automatische Wiederholung.",
            os.fspath(path),
        )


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
    karaoke: bool = False,
) -> str:
    """Create ASS from SRT using allowlisted styles, positions and animations."""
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
        "Style: Default,{font},{size},{primary},&H0000FFFF,{outline},{back},{bold},0,0,0,100,100,0,0,1,{outline_width},1,{alignment},60,60,{margin_v},1".format(
            **selected, alignment=alignment
        ),
        "", "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    for cue in cues:
        text = cue.text.replace("\n", r"\N")
        if karaoke:
            text = _karaoke_text(cue)
        if animation == "fade":
            text = r"{\fad(120,120)}" + text
        elif animation in ("pop", "word-pop"):
            text = r"{\fscx85\fscy85\t(0,120,\fscx100\fscy100)}" + text
        elif animation == "word-fade":
            text = r"{\fad(80,0)}" + text
        elif animation == "word-bounce":
            text = r"{\fscx75\fscy75\t(0,100,\fscx115\fscy115)\t(100,220,\fscx100\fscy100)}" + text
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



def edit_subtitle_cue(
    path: str | Path,
    cue_number: int,
    start_time: str,
    end_time: str,
    replacement_text: str,
) -> Path:
    """Edit a subtitle under ordered leases for both the source and SRT target."""
    source = Path(path)
    canonical_source = source.parent.resolve() / source.name
    target = canonical_source.with_suffix(".srt")
    target_key = str(target.parent.resolve() / target.name)
    with destination_writer_leases(canonical_source, target) as lease_fds:
        return _edit_subtitle_cue_locked(
            canonical_source, cue_number, start_time, end_time, replacement_text,
            directory_fd=lease_fds[target_key],
        )


def _edit_subtitle_cue_locked(
    path: str | Path,
    cue_number: int,
    start_time: str,
    end_time: str,
    replacement_text: str,
    *,
    directory_fd: int,
) -> Path:
    """Safely edit one cue and atomically normalize the staged track to SRT."""
    source = Path(path)
    if source.suffix.lower() not in (".srt", ".vtt"):
        raise ValueError("Die zu bearbeitende Datei muss eine reguläre SRT- oder VTT-Datei sein.")
    source_fd = os.open(source.name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=directory_fd)
    try:
        if not stat.S_ISREG(os.fstat(source_fd).st_mode):
            raise ValueError("Die zu bearbeitende Datei muss eine reguläre SRT- oder VTT-Datei sein.")
        with os.fdopen(source_fd, "rb", closefd=False) as handle:
            source_bytes = handle.read(MAX_SRT_BYTES + 1)
    finally:
        _close_fd_preserving_exception(source_fd)
    if type(cue_number) is not int or cue_number < 1:
        raise ValueError("Die Untertitelnummer muss mindestens 1 sein.")
    if not isinstance(replacement_text, str) or not replacement_text.strip() or len(replacement_text) > MAX_CUE_CHARS:
        raise ValueError("Der korrigierte Text muss 1 bis 500 Zeichen enthalten.")
    cues = parse_subtitles(source_bytes, format=source.suffix.lower().lstrip("."))
    if cue_number > len(cues):
        raise ValueError(f"Es gibt nur {len(cues)} Untertitel in dieser Sprachfassung.")
    start_ms = _timestamp_ms(start_time.replace(".", ","))
    end_ms = _timestamp_ms(end_time.replace(".", ","))
    if start_ms >= end_ms:
        raise ValueError("Die Startzeit muss vor der Endzeit liegen.")
    updated = list(cues)
    updated[cue_number - 1] = Cue(start_ms, end_ms, replacement_text.strip())
    blocks = [
        f"{index}\n{_format_srt_time(cue.start_ms)} --> {_format_srt_time(cue.end_ms)}\n{cue.text}"
        for index, cue in enumerate(updated, start=1)
    ]
    normalized = "\n\n".join(blocks) + "\n"
    # Re-parse before touching the original; this rejects overlaps and unsafe text.
    parse_srt(normalized)
    target = source.with_suffix(".srt")
    temporary_name = f".{source.stem}.{uuid.uuid4().hex}.tmp"
    descriptor = os.open(
        temporary_name,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
        0o600,
        dir_fd=directory_fd,
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(normalized)
            handle.flush()
            _fsync_fd(handle.fileno())
        _assert_pinned_directory_path(source.parent, directory_fd)
        durable = durable_replace(
            Path(temporary_name), Path(target.name), directory_fd=directory_fd
        )
        if not durable:
            import logging
            logging.getLogger(__name__).warning(
                "SRT was published, but directory fsync did not confirm crash durability"
            )
        path_detached = False
        try:
            _assert_pinned_directory_path(source.parent, directory_fd)
        except OSError:
            # SRT publication has already committed to the pinned directory,
            # but the requested pathname now resolves elsewhere. Preserve the
            # original VTT and report the detached result instead of returning
            # a path that does not identify the published SRT.
            path_detached = True
            import logging
            logging.getLogger(__name__).warning(
                "SRT was published, but its parent pathname no longer resolves "
                "to the pinned directory; source VTT is preserved",
                exc_info=True,
            )
        if target.name != source.name and not path_detached and durable:
            # Keep the original VTT as a recovery copy unless the SRT directory
            # entry was successfully fsynced. Otherwise a crash could lose both.
            try:
                os.unlink(source.name, dir_fd=directory_fd)
            except FileNotFoundError:
                pass
            except OSError:
                # The SRT is already atomically published. A retained VTT is
                # a safe duplicate, not a failed edit that should be retried.
                import logging
                logging.getLogger(__name__).warning(
                    "SRT was published but the source VTT could not be removed",
                    exc_info=True,
                )
            else:
                try:
                    directory_synced = _fsync_directory_fd(directory_fd, target.parent)
                    if not directory_synced:
                        import logging
                        logging.getLogger(__name__).warning(
                            "SRT was published and VTT removed, but directory fsync "
                            "did not confirm crash durability"
                        )
                except OSError:
                    import logging
                    logging.getLogger(__name__).warning(
                        "SRT was published and VTT removed, but directory fsync failed",
                        exc_info=True,
                    )
        if path_detached:
            raise SubtitlePathDetachedError(source.parent)
    except BaseException:
        try:
            os.unlink(temporary_name, dir_fd=directory_fd)
        except OSError:
            pass
        raise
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
    format: str = "srt",
) -> str:
    """Map source-time SRT/WebVTT cues onto the edited timeline, dropping cut material."""
    if not isinstance(selections, list) or not 1 <= len(selections) <= 10:
        raise ValueError("Für die Untertitel-Zeitzuordnung ist der Schnittplan ungültig.")
    if isinstance(transition_seconds, bool) or not isinstance(transition_seconds, (int, float)):
        raise ValueError("Die Übergangsdauer für Untertitel ist ungültig.")
    if not 0 <= float(transition_seconds) <= 0.18:
        raise ValueError("Die Übergangsdauer für Untertitel ist ungültig.")
    source_cues = parse_subtitles(srt, format=format)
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
    # A crossfade can place cues from adjacent source clips on top of each
    # other. Give the later-starting cue the visible tail of the overlap:
    # shorten the earlier cue instead of silently deleting a short word cue
    # that is completely covered by it.
    normalized: list[Cue] = []
    for cue in mapped:
        while normalized and normalized[-1].end_ms > cue.start_ms:
            previous = normalized.pop()
            if previous.start_ms < cue.start_ms:
                normalized.append(Cue(previous.start_ms, cue.start_ms, previous.text))
        if cue.start_ms < cue.end_ms:
            normalized.append(cue)
    if not normalized:
        raise ValueError("Keine SRT-Untertitel liegen innerhalb der ausgewählten Szenen.")
    blocks = [
        f"{index}\n{_format_srt_time(cue.start_ms)} --> {_format_srt_time(cue.end_ms)}\n{cue.text}"
        for index, cue in enumerate(normalized, start=1)
    ]
    return "\n\n".join(blocks) + "\n"


def _decode_subtitle(source: str | bytes, max_bytes: int = MAX_SRT_BYTES) -> str:
    if isinstance(source, bytes):
        if len(source) > max_bytes:
            raise ValueError("Die Untertiteldatei ist größer als 1 MiB.")
        try:
            return source.decode("utf-8-sig")
        except UnicodeDecodeError:
            try:
                return source.decode("utf-16")
            except UnicodeDecodeError as exc:
                raise ValueError("Untertitel müssen UTF-8 oder UTF-16 kodiert sein.") from exc
    if not isinstance(source, str):
        raise ValueError("Untertitelinhalt muss Text oder Bytes sein.")
    if len(source.encode("utf-8")) > max_bytes:
        raise ValueError("Die Untertiteldatei ist größer als 1 MiB.")
    return source.lstrip("\ufeff")


def parse_vtt(source: str | bytes, *, max_bytes: int = MAX_VTT_BYTES) -> list[Cue]:
    """Parse bounded WebVTT cues; ignore metadata blocks and reject invalid timing."""
    text = _decode_subtitle(source, max_bytes).replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")
    if not lines or not re.fullmatch(r"WEBVTT(?:[ \t].*)?", lines[0].strip()):
        raise ValueError("WebVTT-Datei muss mit WEBVTT beginnen.")
    blocks = re.split(r"\n\s*\n", "\n".join(lines[1:]).strip())
    cues: list[Cue] = []
    previous_end = -1
    for block in blocks:
        raw = block.strip()
        if not raw or re.match(r"^(?:NOTE|STYLE|REGION)(?:[ \t]|$)", raw):
            continue
        rows = raw.split("\n")
        timing_index = next((i for i, row in enumerate(rows[:2]) if "-->" in row), -1)
        if timing_index < 0:
            raise ValueError("WebVTT-Block enthält keine Zeitzeile.")
        timing = rows[timing_index].split("-->", 1)
        if len(timing) != 2:
            raise ValueError("Ungültige WebVTT-Zeitzeile.")
        start_text = timing[0].strip()
        end_tokens = timing[1].strip().split()
        if not end_tokens:
            raise ValueError("WebVTT-Zeitzeile enthält keine Endzeit.")
        end_text = end_tokens[0]
        def parse_time(value: str) -> int:
            parts = value.split(":")
            if len(parts) == 2:
                value = "00:" + value
            return _timestamp_ms(value.replace(".", ","))
        start, end = parse_time(start_text), parse_time(end_text)
        body = "\n".join(rows[timing_index + 1:]).strip()
        body = re.sub(r"<\d{2}:\d{2}(?::\d{2})?\.\d{3}>", "", body)
        body = re.sub(r"</?(?:v|c|i|b|u)(?:\.[^ >]+)?(?:\s+[^>]*)?>", "", body)
        body = re.sub(r"<[^>]{0,80}>", "", body)
        body = body.replace("{", "｛").replace("}", "｝").replace("\\", "／")
        body = body.replace("\x00", "").strip()
        if not body or len(body) > MAX_CUE_CHARS or start >= end:
            raise ValueError("WebVTT-Text oder Zeitbereich ist ungültig.")
        if start < previous_end:
            raise ValueError("WebVTT-Untertitel dürfen sich nicht überlappen.")
        cues.append(Cue(start, end, body))
        if len(cues) > MAX_CUES:
            raise ValueError("WebVTT darf höchstens 500 Untertitel enthalten.")
        previous_end = end
    if not cues:
        raise ValueError("WebVTT enthält keine gültigen Untertitel.")
    return cues


def parse_subtitles(source: str | bytes, format: str = "srt") -> list[Cue]:
    if format == "srt":
        return parse_srt(source)
    if format == "vtt":
        return parse_vtt(source)
    if format == "auto":
        header = source[:32] if isinstance(source, bytes) else source[:32].encode("utf-8")
        return parse_vtt(source) if header.lstrip(b"\xef\xbb\xbf").startswith(b"WEBVTT") else parse_srt(source)
    raise ValueError("Untertitelformat muss srt, vtt oder auto sein.")


def _karaoke_text(cue: Cue) -> str:
    """Assign deterministic character-weighted word timings inside a cue."""
    words = re.findall(r"\S+", cue.text)
    if not words:
        return ""
    weights = [max(1, len(re.sub(r"\W", "", word))) for word in words]
    total_weight = sum(weights)
    total_cs = max(0, (cue.end_ms - cue.start_ms) // 10)
    elapsed_cs = 0
    elapsed_weight = 0
    result: list[str] = []
    for index, (word, weight) in enumerate(zip(words, weights)):
        elapsed_weight += weight
        boundary = (
            total_cs if index == len(words) - 1
            else round(total_cs * elapsed_weight / total_weight)
        )
        duration = max(0, boundary - elapsed_cs)
        elapsed_cs = boundary
        result.append(r"{\kf" + str(duration) + "}" + word)
    return " ".join(result)


def build_karaoke_ass(
    source: str | bytes,
    *,
    format: str = "srt",
    style: str = "tiktok",
    position: str = "bottom",
    animation: str = "word-pop",
    language: str = "und",
) -> str:
    """Build word-highlighted ASS from SRT or WebVTT, using FFmpeg/libass karaoke tags."""
    cues = parse_subtitles(source, format=format)
    normalized = "\n\n".join(
        f"{index}\n{_format_srt_time(cue.start_ms)} --> {_format_srt_time(cue.end_ms)}\n{cue.text}"
        for index, cue in enumerate(cues, start=1)
    )
    return build_ass(
        normalized, style=style, position=position, animation=animation,
        language=language, karaoke=True,
    )


def _format_srt_time(milliseconds: int) -> str:
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds, fraction = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{fraction:03d}"


def build_subtitle_preview_text(source: str | bytes, format: str = "srt") -> str:
    """Return a short plain-text preview suitable for Telegram messages."""
    cues = parse_subtitles(source, format=format)
    preview = []
    for cue in cues[:5]:
        start = cue.start_ms / 1000
        end = cue.end_ms / 1000
        preview.append(f"{start:05.2f}s–{end:05.2f}s  {cue.text}")
    if len(cues) > 5:
        preview.append(f"… und {len(cues) - 5} weitere Untertitel")
    return "\n".join(preview)
