from __future__ import annotations

import asyncio
import math
import os
import re
import shutil
import stat
import tempfile
import uuid
from fractions import Fraction
from pathlib import Path
from typing import Any

from engines.video_engine import _terminate_subprocess, probe_video
from engines.ffmpeg_resources import ffmpeg_process_slot
from engines.atomic_files import durable_replace_with_lease

FFMPEG = "ffmpeg"
MAX_ANALYSIS_DURATION = 600.0
MAX_SCENES = 100
_TIMESTAMP = re.compile(r"\bpts_time:([0-9]+(?:\.[0-9]+)?)")
_BLACK_INTERVAL = re.compile(
    r"black_start:([-+]?[0-9]+(?:\.[0-9]+)?)\s+"
    r"black_end:([-+]?[0-9]+(?:\.[0-9]+)?)\s+"
    r"black_duration:([-+]?[0-9]+(?:\.[0-9]+)?)"
)
_VISUAL_FRAME = re.compile(r"frame:\s*\d+\s+pts:\s*-?\d+\s+pts_time:([-+0-9.eE]+)")
_VISUAL_VALUE = re.compile(r"lavfi\.signalstats\.(YAVG|SATAVG|YDIF)=([-+0-9.eE]+)")


def _parse_scene_timestamps(log: str, duration: float, limit: int) -> list[float]:
    """Extract bounded, strictly increasing timestamps emitted by FFmpeg showinfo."""
    if (isinstance(duration, bool) or not isinstance(duration, (int, float))
            or isinstance(limit, bool) or not isinstance(limit, int)
            or not 1 <= limit <= MAX_SCENES):
        raise ValueError("Ungültige Grenzen für die Szenen-Zeitstempel.")
    try:
        duration_value = float(duration)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError("Die Szenen-Dauer muss endlich und positiv sein.") from exc
    if not math.isfinite(duration_value) or duration_value <= 0:
        raise ValueError("Die Szenen-Dauer muss endlich und positiv sein.")
    if not isinstance(log, str):
        raise ValueError("FFmpeg showinfo muss als Text vorliegen.")
    timestamps: list[float] = []
    previous_source = -1.0
    previous_output = -1.0
    for match in _TIMESTAMP.finditer(log):
        try:
            timestamp = float(match.group(1))
        except (OverflowError, TypeError, ValueError):
            continue
        if not math.isfinite(timestamp) or not 0 <= timestamp < duration_value:
            continue
        if timestamp <= previous_source + 1e-6:
            continue
        # The public report is millisecond-precision. Distinct source cuts can
        # collapse to the same rounded value (or to 0.000), which then violates
        # the report's strict ordering and can create an invalid scene boundary.
        reported_timestamp = round(timestamp, 3)
        if reported_timestamp <= previous_output:
            previous_source = timestamp
            continue
        if reported_timestamp <= 0.0:
            previous_source = timestamp
            continue
        timestamps.append(reported_timestamp)
        previous_source = timestamp
        previous_output = reported_timestamp
        if len(timestamps) >= limit:
            break
    return timestamps


def _parse_black_intervals(log: str, duration: float, *, minimum_seconds: float = 0.12) -> list[dict[str, float]]:
    """Parse, clamp, and merge FFmpeg blackdetect intervals."""
    if isinstance(duration, bool) or not isinstance(duration, (int, float)):
        raise ValueError("Die Videodauer für die Schwarzbildanalyse ist ungültig.")
    try:
        duration_value = float(duration)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError("Die Videodauer für die Schwarzbildanalyse ist ungültig.") from exc
    if not math.isfinite(duration_value) or duration_value <= 0:
        raise ValueError("Die Videodauer für die Schwarzbildanalyse ist ungültig.")
    if isinstance(minimum_seconds, bool) or not isinstance(minimum_seconds, (int, float)):
        raise ValueError("Die Mindestdauer für Schwarzbildintervalle ist ungültig.")
    try:
        minimum_value = float(minimum_seconds)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError("Die Mindestdauer für Schwarzbildintervalle ist ungültig.") from exc
    if not math.isfinite(minimum_value) or minimum_value < 0:
        raise ValueError("Die Mindestdauer für Schwarzbildintervalle ist ungültig.")
    intervals: list[tuple[float, float]] = []
    for match in _BLACK_INTERVAL.finditer(log):
        try:
            start, end, reported_duration = map(float, match.groups())
        except (TypeError, ValueError, OverflowError):
            continue
        if not all(math.isfinite(value) for value in (start, end, reported_duration)):
            continue
        start = max(0.0, min(duration_value, start))
        end = max(0.0, min(duration_value, end))
        if (end > start and reported_duration >= minimum_value
                and end - start >= minimum_value):
            intervals.append((start, end))
    merged: list[list[float]] = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1] + 0.01:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [{"start_seconds": round(start, 3), "end_seconds": round(end, 3)}
            for start, end in merged]


def _parse_visual_samples(log: str, duration: float, limit: int = 600) -> list[dict[str, float]]:
    """Parse low-resolution FFmpeg brightness, saturation, and frame-difference samples."""
    if isinstance(duration, bool) or not isinstance(duration, (int, float)):
        raise ValueError("Ungültige Grenzen für die visuelle Szenenbewertung.")
    try:
        duration_value = float(duration)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError("Ungültige Grenzen für die visuelle Szenenbewertung.") from exc
    if (not math.isfinite(duration_value) or duration_value <= 0
            or type(limit) is not int or not 1 <= limit <= 600
            or not isinstance(log, str)):
        raise ValueError("Ungültige Grenzen für die visuelle Szenenbewertung.")
    duration = duration_value
    samples: list[dict[str, float]] = []
    current_time: float | None = None
    current: dict[str, float] = {}

    def append_current() -> None:
        if current_time is None or not {"YAVG", "SATAVG", "YDIF"}.issubset(current) or len(samples) >= limit:
            return
        reported_time = round(current_time, 3)
        # FFmpeg metadata can contain repeated/non-monotonic PTS (notably with
        # malformed or variable-rate sources). A duplicate rounded timestamp
        # must not overweight a scene's visual score, and out-of-order frames
        # must not make the sampling timeline appear valid.
        if reported_time < 0 or (samples and reported_time <= samples[-1]["timestamp_seconds"]):
            return
        samples.append({"timestamp_seconds": reported_time, "brightness": current["YAVG"],
                       "saturation": current["SATAVG"], "motion": current["YDIF"]})

    for line in log.splitlines():
        frame = _VISUAL_FRAME.search(line)
        if frame:
            append_current()
            current = {}
            try:
                timestamp = float(frame.group(1))
            except (TypeError, ValueError, OverflowError):
                current_time = None
                continue
            current_time = timestamp if math.isfinite(timestamp) and 0 <= timestamp < duration else None
            continue
        value = _VISUAL_VALUE.search(line)
        if value and current_time is not None:
            try:
                number = float(value.group(2))
            except (TypeError, ValueError, OverflowError):
                continue
            if math.isfinite(number) and 0 <= number <= 255:
                current[value.group(1)] = number
    append_current()
    return samples


def _visual_segment_scores(segments: list[dict[str, float | int]],
                           samples: list[dict[str, float]]) -> dict[int, float]:
    """Average bounded exposure, color, and motion proxies for each source scene."""
    scores: dict[int, float] = {}
    for segment in segments:
        start, end = float(segment["start_seconds"]), float(segment["end_seconds"])
        matching = [sample for sample in samples if start <= sample["timestamp_seconds"] < end]
        if not matching:
            continue
        values = []
        for sample in matching:
            exposure = max(0.0, 1.0 - abs(sample["brightness"] - 112.0) / 112.0)
            color = min(1.0, sample["saturation"] / 80.0)
            motion = min(1.0, sample["motion"] / 24.0)
            values.append(0.35 * exposure + 0.20 * color + 0.45 * motion)
        scores[int(segment["index"])] = round(sum(values) / len(values), 3)
    return scores


async def _run_visual_metrics(input_path: Path, duration: float, timeout: float) -> list[dict[str, float]]:
    """Collect one tiny local frame sample per second; no network or model required."""
    command = [FFMPEG, "-nostdin", "-hide_banner", "-loglevel", "info", "-i", str(input_path),
               "-vf", "fps=1,scale=64:36:flags=area,signalstats,metadata=print",
               "-an", "-sn", "-dn", "-t", f"{duration:.3f}", "-f", "null", "-"]
    log = await _run_scene_detection(command, timeout)
    return _parse_visual_samples(log, duration)


# FFmpeg info/showinfo logs are parsed in memory. Keep a strict ceiling so
# long or pathological inputs cannot grow the analysis worker without bound.
MAX_SCENE_ANALYSIS_LOG_BYTES = 8 * 1024 * 1024


async def _read_scene_stderr_bounded(stream, limit: int) -> tuple[bytes, bool]:
    """Drain FFmpeg stderr while retaining at most limit bytes."""
    retained = bytearray()
    overflow = False
    while True:
        chunk = await stream.read(64 * 1024)
        if not chunk:
            break
        remaining = limit - len(retained)
        if remaining > 0:
            retained.extend(chunk[:remaining])
        if len(chunk) > remaining:
            overflow = True
    return bytes(retained), overflow


async def _run_scene_detection(command: list[str], timeout: float) -> str:
    if (isinstance(timeout, bool) or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout) or timeout <= 0):
        raise ValueError("Zeitlimit für die Szenen-Analyse muss endlich und positiv sein.")
    # Scene analysis competes with rendering, Whisper extraction and delivery
    # compression for decoder/filter memory. Hold the same mobile process slot
    # for the complete native child lifetime, including cancellation/reaping.
    async with ffmpeg_process_slot():
        return await _run_scene_detection_unlocked(command, timeout)


async def _run_scene_detection_unlocked(command: list[str], timeout: float) -> str:
    process = await asyncio.create_subprocess_exec(
        *command,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=(os.name == "posix"),
    )
    reader_task = asyncio.create_task(
        _read_scene_stderr_bounded(process.stderr, MAX_SCENE_ANALYSIS_LOG_BYTES)
    )
    wait_task = asyncio.create_task(process.wait())
    try:
        combined = asyncio.gather(reader_task, wait_task)
        (stderr, overflow), _returncode = await asyncio.wait_for(
            asyncio.shield(combined), timeout=float(timeout)
        )
    except asyncio.TimeoutError:
        await _terminate_subprocess(process)
        for task in (reader_task, wait_task):
            if not task.done():
                task.cancel()
        await asyncio.gather(reader_task, wait_task, return_exceptions=True)
        await asyncio.gather(combined, return_exceptions=True)
        raise RuntimeError("Zeitlimit für die Szenen-Analyse überschritten")
    except asyncio.CancelledError:
        await _terminate_subprocess(process)
        for task in (reader_task, wait_task):
            if not task.done():
                task.cancel()
        await asyncio.gather(reader_task, wait_task, return_exceptions=True)
        await asyncio.gather(combined, return_exceptions=True)
        raise
    except BaseException:
        # Pipe/transport errors are just as capable of orphaning FFmpeg as
        # cancellation. Reap the child before propagating the original error.
        await _terminate_subprocess(process)
        for task in (reader_task, wait_task):
            if not task.done():
                task.cancel()
        await asyncio.gather(reader_task, wait_task, return_exceptions=True)
        await asyncio.gather(combined, return_exceptions=True)
        raise

    if overflow:
        raise RuntimeError(
            f"FFmpeg-Szenenanalyse überschreitet das "
            f"{MAX_SCENE_ANALYSIS_LOG_BYTES // (1024 * 1024)}-MiB-Ausgabelimit; "
            "Ergebnis wird nicht unvollständig verwendet."
        )
    output = stderr.decode("utf-8", errors="replace") if stderr else ""
    if process.returncode != 0:
        raise RuntimeError(output[-4000:] or "FFmpeg-Szenen-Analyse fehlgeschlagen")
    return output


async def analyze_scenes(
    input_path: str | Path,
    threshold: float = 0.30,
    max_scenes: int = 100,
) -> dict[str, Any]:
    """Detect hard visual scene changes locally using FFmpeg's scene score."""
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise ValueError("Der Szenen-Schwellenwert muss eine Zahl sein.")
    try:
        threshold_value = float(threshold)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError("Der Szenen-Schwellenwert muss zwischen 0.05 und 0.95 liegen.") from exc
    if not math.isfinite(threshold_value) or not 0.05 <= threshold_value <= 0.95:
        raise ValueError("Der Szenen-Schwellenwert muss zwischen 0.05 und 0.95 liegen.")
    if type(max_scenes) is not int or not 1 <= max_scenes <= MAX_SCENES:
        raise ValueError(f"Die maximale Szenenzahl muss zwischen 1 und {MAX_SCENES} liegen.")

    raw_source = Path(input_path)
    if raw_source.is_symlink():
        raise ValueError("Symbolische Links sind als Medienquelle nicht erlaubt.")
    try:
        mode = raw_source.lstat().st_mode
    except FileNotFoundError:
        raise FileNotFoundError(str(raw_source))
    if not stat.S_ISREG(mode):
        raise ValueError("Medienquelle muss eine reguläre Datei sein.")

    source = raw_source.resolve()
    metadata = await probe_video(source)
    streams = metadata.get("streams", [])
    active_video = [
        stream for stream in streams
        if stream.get("codec_type") == "video"
        and not (
            isinstance(stream.get("disposition"), dict)
            and stream["disposition"].get("attached_pic") in (True, 1, "1")
        )
    ]
    if len(active_video) != 1:
        raise ValueError(
            "Für die Szenen-Analyse wird genau eine aktive Videospur benötigt."
        )

    format_info = metadata.get("format")
    raw_duration = format_info.get("duration") if isinstance(format_info, dict) else None
    if isinstance(raw_duration, bool):
        raise ValueError("Die Videodauer für die Szenen-Analyse ist ungültig.")
    try:
        duration = float(raw_duration)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Die Videodauer für die Szenen-Analyse ist ungültig.") from exc
    if not math.isfinite(duration) or not 0 < duration <= MAX_ANALYSIS_DURATION:
        raise ValueError("Die Szenen-Analyse unterstützt Videos bis maximal 10 Minuten.")

    threshold_value = f"{float(threshold):.3f}"
    command = [
        FFMPEG, "-nostdin", "-hide_banner", "-loglevel", "info",
        "-i", str(source),
        "-vf", f"blackdetect=d=0.12:pix_th=0.10,select='gt(scene,{threshold_value})',showinfo",
        "-an", "-sn", "-dn",
        "-frames:v", str(max_scenes),
        "-fps_mode", "vfr",
        "-f", "null", "-",
    ]
    timeout = min(1800.0, max(60.0, duration * 3.0 + 30.0))
    log = await _run_scene_detection(command, timeout)
    scenes = _parse_scene_timestamps(log, duration, max_scenes)
    try:
        visual_samples = await _run_visual_metrics(source, duration, timeout)
        visual_analysis = "ffmpeg_signalstats"
    except (OSError, RuntimeError):
        visual_samples = []
        visual_analysis = "unavailable"
    from engines.vision_analysis import analyze_local_objects
    try:
        vision_report = await analyze_local_objects(source, duration, scenes)
    except (ImportError, OSError, RuntimeError, ValueError):
        # An absent optional runtime/model never blocks the established FFmpeg path.
        vision_report = {"status": "unavailable", "samples": []}
    return {
        "duration_seconds": round(duration, 3),
        "threshold": float(threshold),
        "scene_count": len(scenes),
        "scene_changes_seconds": scenes,
        "black_intervals": _parse_black_intervals(log, duration),
        "visual_samples": visual_samples,
        "visual_analysis": visual_analysis,
        "vision_samples": vision_report.get("samples", []),
        "vision_tracking": vision_report.get("tracking", vision_report.get("status", "unavailable")),
        "vision_track_count": vision_report.get("track_count", 0),
        "tracking_preview": vision_report.get("tracking_preview", {
            "scope": "temporary_within_scene_only",
            "identity_warning": "Keine bestätigte Objekt- oder Personenidentität.",
            "frame_count": 0, "track_count": 0, "frames": [], "tracks": [],
        }),
        "vision_analysis": vision_report.get("status", "unavailable"),
        "analysis": "ffmpeg_scene_score_blackdetect_signalstats_optional_onnx_vision",
    }


def format_scene_report(report: dict[str, Any], max_display: int = 20) -> str:
    """Format a compact, Telegram-safe German summary of a scene report."""
    if type(max_display) is not int or not 1 <= max_display <= 20:
        raise ValueError("Die Anzeigebegrenzung muss zwischen 1 und 20 liegen.")

    duration = float(report["duration_seconds"])
    threshold = float(report["threshold"])
    timestamps = report["scene_changes_seconds"]
    if not math.isfinite(duration) or duration < 0:
        raise ValueError("Ungültige Videodauer im Analysebericht.")
    if not math.isfinite(threshold):
        raise ValueError("Ungültiger Schwellenwert im Analysebericht.")

    def display_time(seconds: float) -> str:
        total_ms = max(0, round(seconds * 1000))
        hours, remainder = divmod(total_ms, 3_600_000)
        minutes, remainder = divmod(remainder, 60_000)
        whole_seconds, milliseconds = divmod(remainder, 1000)
        if hours:
            return f"{hours:02d}:{minutes:02d}:{whole_seconds:02d}.{milliseconds:03d}"
        return f"{minutes:02d}:{whole_seconds:02d}.{milliseconds:03d}"

    lines = [
        "🎬 Szenen-Analyse abgeschlossen",
        f"Videolänge: {display_time(duration)}",
        f"Erkannte Schnittpunkte: {len(timestamps)}",
        f"Empfindlichkeit: {threshold:.2f}",
        "",
    ]
    if not timestamps:
        lines.append("Keine deutlichen Szenenwechsel erkannt.")
    else:
        lines.append("Schnittzeitpunkte:")
        for index, timestamp in enumerate(timestamps[:max_display], start=1):
            value = float(timestamp)
            if not math.isfinite(value) or not 0 <= value < duration:
                continue
            lines.append(f"{index}. {display_time(value)}")
        remaining = max(0, len(timestamps) - max_display)
        if remaining:
            lines.append(f"… und {remaining} weitere Schnittpunkte.")
    preview = report.get("tracking_preview", {})
    tracks = preview.get("tracks", []) if isinstance(preview, dict) else []
    if tracks:
        lines.extend(["", "📍 Tracking-Vorschau (temporäre IDs):"])
        for track in tracks[:4]:
            path = " → ".join(
                f"({point['center'][0]:.2f},{point['center'][1]:.2f})"
                for point in track.get("trajectory", [])[:4]
            )
            lines.append(f"{track['track_id']} · {track['label']} · {track['observations']} Treffer · v̄ {track['average_speed']:.3f}/s")
            if path:
                lines.append(f"  Verlauf: {path}")
        lines.append("IDs sind geometrische Kurzzeit-Zuordnungen, kein Identitätsnachweis.")
    return "\n".join(lines)


MAX_PREVIEW_SCENES = 20
MAX_TIKTOK_PLAN_SCENES = 10


def build_scene_segments(
    duration: float,
    scene_changes: list[float],
) -> list[dict[str, float | int]]:
    """Convert detected cut timestamps into chronological scene intervals."""
    if isinstance(duration, bool) or not isinstance(duration, (int, float)):
        raise ValueError("Die Videodauer für die Segmentierung ist ungültig.")
    try:
        duration_value = float(duration)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError("Die Videodauer für die Segmentierung ist ungültig.") from exc
    if not math.isfinite(duration_value) or duration_value <= 0:
        raise ValueError("Die Videodauer für die Segmentierung ist ungültig.")
    duration = duration_value
    if not isinstance(scene_changes, list) or len(scene_changes) > MAX_SCENES:
        raise ValueError("Die Schnittpunktliste ist ungültig.")

    boundaries = [0.0]
    previous = 0.0
    for raw_value in scene_changes:
        if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
            raise ValueError("Ein erkannter Schnittzeitpunkt ist ungültig.")
        try:
            value = float(raw_value)
        except (OverflowError, TypeError, ValueError) as exc:
            raise ValueError("Ein erkannter Schnittzeitpunkt ist ungültig.") from exc
        if not math.isfinite(value) or not 0 < value < duration:
            raise ValueError("Ein erkannter Schnittzeitpunkt liegt außerhalb des Videos.")
        # Keep the final interval large enough to survive the public
        # millisecond rounding below; otherwise a cut almost at EOF can
        # serialize as a zero-duration scene.
        if value <= previous + 0.05 or duration - value < 0.05:
            continue
        boundaries.append(value)
        previous = value
    boundaries.append(float(duration))

    return [
        {
            "index": index,
            "start_seconds": round(start, 3),
            "end_seconds": round(end, 3),
            "duration_seconds": round(end - start, 3),
        }
        for index, (start, end) in enumerate(zip(boundaries, boundaries[1:]), start=1)
    ]


def build_tiktok_cut_plan(
    segments: list[dict[str, float | int]],
    max_scenes: int = MAX_TIKTOK_PLAN_SCENES,
    target_duration_seconds: float = 20.0,
    resolution: str = "auto",
    available_bytes: int | None = None,
    black_intervals: list[dict[str, float]] | None = None,
    visual_samples: list[dict[str, float]] | None = None,
    vision_samples: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build a bounded short-form edit with a transparent heuristic hook."""
    def finite_number(value: Any) -> float | None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        try:
            number = float(value)
        except (OverflowError, TypeError, ValueError):
            return None
        return number if math.isfinite(number) else None

    if type(max_scenes) is not int or not 1 <= max_scenes <= MAX_TIKTOK_PLAN_SCENES:
        raise ValueError("Die Planbegrenzung muss zwischen 1 und 10 liegen.")
    if isinstance(target_duration_seconds, bool) or not isinstance(target_duration_seconds, (int, float)):
        raise ValueError("Die TikTok-Zieldauer muss eine Zahl sein.")
    target_duration = finite_number(target_duration_seconds)
    if target_duration is None or not 5 <= target_duration <= 60:
        raise ValueError("Die TikTok-Zieldauer muss zwischen 5 und 60 Sekunden liegen.")
    if resolution not in ("auto", "720p", "1080p"):
        raise ValueError("Die TikTok-Auflösung muss auto, 720p oder 1080p sein.")
    if available_bytes is not None and (
        type(available_bytes) is not int or available_bytes < 0
    ):
        raise ValueError("Der verfügbare Speicherwert ist ungültig.")
    if resolution == "auto":
        # Reserve headroom for the temporary render and the existing source.
        resolution = "1080p" if available_bytes is None or available_bytes >= 512 * 1024 * 1024 else "720p"

    if not isinstance(segments, list) or len(segments) > MAX_SCENES:
        raise ValueError("Die Szenen-Segmentliste ist ungültig oder überschreitet das Limit.")
    validated: list[dict[str, float | int]] = []
    seen_indices: set[int] = set()
    previous_end: float | None = None
    for segment in segments:
        if not isinstance(segment, dict):
            raise ValueError("Ein Szenen-Segment ist ungültig.")
        raw_index = segment.get("index")
        raw_start, raw_end = segment.get("start_seconds"), segment.get("end_seconds")
        if (type(raw_index) is not int or raw_index < 1 or raw_index in seen_indices
                or isinstance(raw_start, bool) or isinstance(raw_end, bool)
                or not isinstance(raw_start, (int, float))
                or not isinstance(raw_end, (int, float))):
            raise ValueError("Ein Szenen-Segment enthält ungültige oder doppelte Metadaten.")
        start, end = finite_number(raw_start), finite_number(raw_end)
        if start is None or end is None:
            raise ValueError("Ein Szenen-Segment enthält ungültige oder nicht endliche Zeitwerte.")
        available = end - start
        if start < 0 or not math.isfinite(available) or available <= 0:
            raise ValueError("Ein Szenen-Segment ist ungültig.")
        if previous_end is not None and start < previous_end - 0.001:
            raise ValueError("Szenen-Segmente müssen chronologisch und überlappungsfrei sein.")
        seen_indices.add(raw_index)
        previous_end = end
        validated.append({
            "index": raw_index,
            "start_seconds": start,
            "end_seconds": end,
            "duration_seconds": available,
        })
    if not validated:
        raise ValueError("Für den TikTok-Schnitt werden Szenen benötigt.")

    if black_intervals is None:
        black_intervals = []
    if not isinstance(black_intervals, list) or len(black_intervals) > MAX_SCENES:
        raise ValueError("Die Schwarzbildintervalle sind ungültig.")
    checked_black: list[tuple[float, float]] = []
    for interval in black_intervals:
        if not isinstance(interval, dict):
            raise ValueError("Ein Schwarzbildintervall ist ungültig.")
        start, end = interval.get("start_seconds"), interval.get("end_seconds")
        start_number, end_number = finite_number(start), finite_number(end)
        if (start_number is None or end_number is None
                or start_number < 0 or end_number <= start_number):
            raise ValueError("Ein Schwarzbildintervall enthält ungültige Zeitwerte.")
        checked_black.append((start_number, end_number))

    # Caller-supplied intervals may overlap (unlike our parser's merged output).
    # Union them before measuring coverage so duplicate detections cannot inflate
    # black-frame ratios and wrongly discard otherwise usable scenes.
    merged_black: list[list[float]] = []
    for start, end in sorted(checked_black):
        if merged_black and start <= merged_black[-1][1]:
            merged_black[-1][1] = max(merged_black[-1][1], end)
        else:
            merged_black.append([start, end])
    checked_black = [(start, end) for start, end in merged_black]

    def black_ratio(segment: dict[str, float | int]) -> float:
        start, end = float(segment["start_seconds"]), float(segment["end_seconds"])
        overlap = sum(max(0.0, min(end, black_end) - max(start, black_start))
                      for black_start, black_end in checked_black)
        return min(1.0, overlap / (end - start))

    usable = [segment for segment in validated if black_ratio(segment) < 0.60]
    excluded_black_scenes = len(validated) - len(usable)
    if not usable:
        usable = validated
        excluded_black_scenes = 0

    # Prefer an early, concise, self-contained shot as hook. The heuristic
    # rewards a 1.5–3.5s source scene and breaks ties by source order.
    if visual_samples is None:
        visual_samples = []
    if not isinstance(visual_samples, list) or len(visual_samples) > 600:
        raise ValueError("Die visuellen Messwerte sind ungültig.")
    checked_samples = []
    source_duration = max(float(segment["end_seconds"]) for segment in validated)
    previous_visual_timestamp = -1.0
    for sample in visual_samples:
        if not isinstance(sample, dict):
            raise ValueError("Ein visueller Messwert ist ungültig.")
        raw_values = (sample.get("timestamp_seconds"), sample.get("brightness"),
                      sample.get("saturation"), sample.get("motion"))
        values = tuple(finite_number(value) for value in raw_values)
        if any(value is None for value in values):
            raise ValueError("Ein visueller Messwert enthält ungültige Zahlen.")
        timestamp, brightness, saturation, motion = values
        if (timestamp < 0 or timestamp > source_duration
                or timestamp <= previous_visual_timestamp
                or any(v < 0 or v > 255 for v in (brightness, saturation, motion))):
            raise ValueError("Visuelle Messwerte müssen zeitlich eindeutig, chronologisch und innerhalb des Videos liegen.")
        previous_visual_timestamp = timestamp
        checked_samples.append({"timestamp_seconds": timestamp, "brightness": brightness,
                                 "saturation": saturation, "motion": motion})
    from engines.vision_analysis import _scene_vision_scores
    if vision_samples is None:
        vision_samples = []
    if not isinstance(vision_samples, list) or len(vision_samples) > 8:
        raise ValueError("Die Objekt-Erkennungsergebnisse sind ungültig.")
    previous_vision_timestamp = -1.0
    checked_vision_samples: list[dict[str, Any]] = []
    for sample in vision_samples:
        if not isinstance(sample, dict):
            raise ValueError("Ein Ergebnis der lokalen Objekterkennung ist ungültig.")
        vision_timestamp = finite_number(sample.get("timestamp_seconds"))
        composition_score = finite_number(sample.get("composition_score"))
        if (vision_timestamp is None or composition_score is None
                or vision_timestamp < 0 or vision_timestamp > source_duration
                or vision_timestamp <= previous_vision_timestamp
                or not 0 <= composition_score <= 1
                or not isinstance(sample.get("detections"), list)
                or len(sample["detections"]) > 20):
            raise ValueError("Ein Ergebnis der lokalen Objekterkennung ist ungültig.")
        previous_vision_timestamp = vision_timestamp
        normalized_sample = {
            **sample,
            "timestamp_seconds": vision_timestamp,
            "composition_score": composition_score,
        }
        checked_vision_samples.append(normalized_sample)
        for detection in sample["detections"]:
            if (not isinstance(detection, dict)
                    or detection.get("category") not in ("person", "vehicle", "object")
                    or not isinstance(detection.get("label"), str)
                    or len(detection["label"]) > 32
                    or detection.get("track_id") is not None
                    and (not isinstance(detection.get("track_id"), str)
                         or len(detection["track_id"]) > 16)):
                raise ValueError("Ein erkanntes Objekt enthält ungültige Angaben.")
    vision_scores = _scene_vision_scores(usable, checked_vision_samples)
    visual_scores = _visual_segment_scores(usable, checked_samples)
    hook_pool = list(enumerate(usable[:min(len(usable), max_scenes * 2)]))
    def hook_evidence(segment: dict[str, float | int]) -> dict[str, float]:
        scene_id = int(segment["index"])
        vision = vision_scores.get(scene_id, {})
        reliability = float(vision.get("tracking_reliability", 0.0))
        return {
            "visual": round(0.47 * visual_scores.get(scene_id, 0.0), 6),
            "composition": round(0.19 * vision.get("score", 0.0), 6),
            "reliable_tracking": round(0.14 * vision.get("tracking_score", 0.0) * reliability, 6),
            "positive_motion_trend": round(0.05 * max(0.0, vision.get("motion_trend_score", 0.0)) * reliability, 6),
            "duration_fit": round(0.15 * max(0.0, 1.0 - abs(float(segment["duration_seconds"]) - 2.5) / 5.0), 6),
        }

    hook_position, hook_segment = min(
        hook_pool,
        key=lambda pair: (-sum(hook_evidence(pair[1]).values()), pair[0]),
    )
    ordered = [hook_segment] + [
        segment for index, segment in enumerate(usable)
        if index != hook_position
    ]
    selections: list[dict[str, float | int | str]] = []
    elapsed = 0.0
    if target_duration <= 30 and max_scenes > 1:
        hook_target = 1.5
        per_scene_target = max(2.5, (target_duration - hook_target) / (max_scenes - 1))
    else:
        per_scene_target = max(2.5, target_duration / max_scenes)
        hook_target = per_scene_target
    for segment in ordered:
        if len(selections) >= max_scenes or elapsed >= target_duration - 0.05:
            break
        start = float(segment["start_seconds"])
        end = float(segment["end_seconds"])
        available = end - start
        clip_target = hook_target if not selections else per_scene_target
        clip_duration = min(available, clip_target, target_duration - elapsed)
        if clip_duration < 0.60:
            continue
        role = "Hook" if not selections else "Hauptszene"
        selections.append({
            "scene": int(segment["index"]),
            "source_start_seconds": round(start, 3),
            "source_end_seconds": round(start + clip_duration, 3),
            "duration_seconds": round(clip_duration, 3),
            "timeline_start_seconds": round(elapsed, 3),
            "timeline_end_seconds": round(elapsed + clip_duration, 3),
            "role": role,
            "source_scene_cut_before_seconds": round(start, 3) if start > 0 else None,
            "cut_decision": "scene_boundary" if start > 0 else "source_start",
            "hook_evidence": hook_evidence(segment),
            "hook_score": round(
                max(0.0, 1.0 - abs(available - 2.5) / 5.0)
                * (1.0 - 0.15 * hook_position / max(1, len(hook_pool))),
                3,
            ) if not selections else 0.0,
            "visual_score": visual_scores.get(int(segment["index"]), 0.0),
            "vision_score": vision_scores.get(int(segment["index"]), {}).get("score", 0.0),
            "tracking_score": vision_scores.get(int(segment["index"]), {}).get("tracking_score", 0.0),
            "tracking_reliability": vision_scores.get(int(segment["index"]), {}).get("tracking_reliability", 0.0),
            "tracking_samples": vision_scores.get(int(segment["index"]), {}).get("sample_count", 0),
            "uncertain_detections": vision_scores.get(int(segment["index"]), {}).get("uncertain_detections", 0),
            "average_track_speed": vision_scores.get(int(segment["index"]), {}).get("average_track_speed", 0.0),
            "motion_score": vision_scores.get(int(segment["index"]), {}).get("motion_score", 0.0),
            "motion_trend_score": vision_scores.get(int(segment["index"]), {}).get("motion_trend_score", 0.0),
            "motion_pattern": vision_scores.get(int(segment["index"]), {}).get("motion_pattern", "keine Messwerte"),
            "detected_categories": vision_scores.get(int(segment["index"]), {}).get("categories", {}),
            "detected_objects": vision_scores.get(int(segment["index"]), {}).get("labels", []),
            "detected_tracks": vision_scores.get(int(segment["index"]), {}).get("tracks", []),
        })
        elapsed += clip_duration
    if selections:
        selections[-1]["role"] = "Abschluss" if len(selections) > 1 else "Hook"
    width, height = (720, 1280) if resolution == "720p" else (1080, 1920)
    return {
        "format": "9:16",
        "resolution": f"{width}x{height}",
        "quality": resolution,
        "fps": 30,
        "target_duration_seconds": round(elapsed, 3),
        "requested_duration_seconds": round(target_duration, 3),
        "scene_count": len(selections),
        "max_scenes": max_scenes,
        "hook_scene": int(hook_segment["index"]),
        "hook_score_components": hook_evidence(hook_segment),
        "excluded_black_scenes": excluded_black_scenes,
        "hook_method": "FFmpeg-Bild-/Bewegungswerte, optional lokale Objekterkennung und Szenendauer",
        "transition_seconds": 0.18,
        "selections": selections,
        "note": (
            "Hook-Auswahl kombiniert lokale Helligkeits-, Farbsättigungs- und "
            "Bewegungsproxies, konservative Track-Kontinuität, Zuverlässigkeit der "
            "Zuordnungen, gemessene Beschleunigungs-/Bremsverläufe und Szenendauer. Positive "
            "Geschwindigkeitstrends erhalten nur bei zuverlässigen Zuordnungen einen kleinen Hook-Bonus. "
            "Unsichere Treffer reduzieren den Tracking-Beitrag. "
            "Track-IDs sind temporäre geometrische Zuordnungen, keine Identitätsaussagen. "
            "Das ist keine semantische KI-Bildverständnisbewertung. Fehlen Messwerte, "
            "gilt die Dauer-/Reihenfolge-Heuristik. Überwiegend schwarze Szenen werden gemieden."
        ),
    }


def format_tiktok_cut_plan(plan: dict[str, Any]) -> str:
    """Format the suggested TikTok timeline for a Telegram text message."""
    lines = [
        "📱 TikTok-Schnittplan (Vorschlag)",
        f"Format: {plan['format']} · {plan['resolution']} · {plan['fps']} FPS",
        f"Geplante Länge: {float(plan['target_duration_seconds']):.1f} Sekunden "
        f"(Ziel: max. {float(plan.get('requested_duration_seconds', plan['target_duration_seconds'])):.1f}s)",
        f"Szenen: {plan['scene_count']}/{plan.get('max_scenes', plan['scene_count'])} · "
        f"Hook: Szene {plan.get('hook_scene', plan['selections'][0]['scene'] if plan['selections'] else '–')}",
        "",
    ]
    for item in plan["selections"]:
        source_start = float(item["source_start_seconds"])
        source_end = float(item["source_end_seconds"])
        timeline_start = float(item["timeline_start_seconds"])
        timeline_end = float(item["timeline_end_seconds"])
        cut_label = (f"Szenenschnitt bei {float(item['source_scene_cut_before_seconds']):.2f}s"
                      if item.get("source_scene_cut_before_seconds") is not None
                      else "Videoanfang")
        lines.append(f"  Quelle: {cut_label} · Entscheidung: {item.get('cut_decision', 'heuristisch')}")
        if item.get("role") == "Hook" and isinstance(item.get("hook_evidence"), dict):
            evidence = item["hook_evidence"]
            lines.append("  Hook-Beiträge: " + ", ".join(
                f"{key}={float(value):.3f}" for key, value in evidence.items()
            ))
        lines.append(
            f"{item['role']} · Szene {item['scene']}: "
            f"{source_start:.2f}–{source_end:.2f}s "
            f"→ Timeline {timeline_start:.2f}–{timeline_end:.2f}s"
        )
        tracking_samples = int(item.get("tracking_samples", 0))
        if tracking_samples > 0:
            lines.append(
                f"  Messwerte: {tracking_samples} Frames · "
                f"Tracking {float(item.get('tracking_score', 0.0)):.2f} · "
                f"Zuverlässigkeit {float(item.get('tracking_reliability', 0.0)):.0%} · "
                f"Bewegung {float(item.get('motion_score', 0.0)):.2f} · "
                f"Ø Tempo {float(item.get('average_track_speed', 0.0)):.3f} norm/s · "
                f"Trend {item.get('motion_pattern', 'keine Messwerte')} "
                f"({float(item.get('motion_trend_score', 0.0)):+.2f})"
            )
            uncertain = int(item.get("uncertain_detections", 0))
            if uncertain:
                lines.append(f"  ⚠️ {uncertain} unsichere Zuordnung(en) nicht als Identität gewertet.")
        else:
            lines.append("  Tracking: keine Messwerte · Dauer-/Bildheuristik statt Objektzuordnung.")
    lines.extend([
        "",
        "Schnittidee: mit dem ausgewählten Hook starten, danach die übrigen "
        "Szenen chronologisch mit weichen Übergängen verbinden.",
        "Hinweis: Das ist ein Schnittvorschlag, noch kein fertig gerendertes TikTok.",
    ])
    return "\n".join(lines)



MAX_TRACKING_TIMELINE_FRAMES = 8
MAX_TRACKING_TIMELINE_TIMESTAMP_SECONDS = 6 * 60 * 60
MAX_TRACKING_TIMELINE_BYTES = 8 * 1024 * 1024


async def render_tracking_timeline_preview(
    input_path: str | Path,
    tracking_preview: dict[str, Any],
    output_path: str | Path,
) -> dict[str, Any]:
    """Render a tiny MP4 timeline from real source frames and bounded tracking samples."""
    source = Path(input_path)
    if source.is_symlink() or not source.is_file():
        raise ValueError("Die Medienquelle für die Tracking-Zeitachse ist ungültig.")
    target = Path(output_path)
    if target.is_symlink():
        raise ValueError("Die Tracking-Zeitachse darf kein symbolischer Link sein.")
    if not isinstance(tracking_preview, dict):
        raise ValueError("Die Tracking-Zeitachse ist ungültig.")
    frames = tracking_preview.get("frames", [])
    if not isinstance(frames, list) or len(frames) > MAX_TRACKING_TIMELINE_FRAMES:
        raise ValueError("Die Tracking-Zeitachse überschreitet das Frame-Limit.")
    if not frames:
        return {"status": "unavailable", "path": None, "frame_count": 0,
                "duration_seconds": 0.0, "tracks": [], "reason": "no_tracking_samples"}
    checked: list[dict[str, Any]] = []
    previous_time = -1.0
    histories: dict[str, list[tuple[float, float]]] = {}
    trajectories: dict[str, list[tuple[float, float, float]]] = {}
    previous_scene_index = 1
    # Preflight all timestamps before any source seek or output-side work.
    for frame in frames:
        if not isinstance(frame, dict):
            raise ValueError("Ein Tracking-Zeitachsenframe ist ungültig.")
        timestamp = frame.get("timestamp_seconds")
        if (isinstance(timestamp, bool) or not isinstance(timestamp, (int, float))
                or not math.isfinite(timestamp) or timestamp < 0
                or timestamp > MAX_TRACKING_TIMELINE_TIMESTAMP_SECONDS
                or timestamp <= previous_time):
            raise ValueError("Ein Tracking-Zeitachsenframe enthält ungültige Werte.")
        previous_time = float(timestamp)
    previous_time = -1.0
    for frame in frames:
        if not isinstance(frame, dict):
            raise ValueError("Ein Tracking-Zeitachsenframe ist ungültig.")
        timestamp = frame.get("timestamp_seconds")
        detections = frame.get("detections")
        if (isinstance(timestamp, bool) or not isinstance(timestamp, (int, float))
                or not math.isfinite(timestamp) or timestamp < 0
                or timestamp > MAX_TRACKING_TIMELINE_TIMESTAMP_SECONDS
                or timestamp <= previous_time or not isinstance(detections, list)
                or len(detections) > 20):
            raise ValueError("Ein Tracking-Zeitachsenframe enthält ungültige Werte.")
        previous_time = float(timestamp)
        safe_detections = []
        for detection in detections:
            if not isinstance(detection, dict):
                continue
            box = detection.get("box")
            if (not isinstance(box, list) or len(box) != 4
                    or any(isinstance(v, bool) or not isinstance(v, (int, float))
                           or not math.isfinite(v) for v in box)
                    or not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1)):
                continue
            track_id = detection.get("track_id")
            if track_id is not None and (
                    not isinstance(track_id, str)
                    or not re.fullmatch(r"obj-[0-9]{3}", track_id)):
                continue
            confidence = detection.get("confidence", 0.0)
            if (isinstance(confidence, bool) or not isinstance(confidence, (int, float))
                    or not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0):
                confidence = 0.0
            status = detection.get("tracking_status", "unknown")
            velocity = detection.get("velocity", [0.0, 0.0])
            speed = detection.get("speed", 0.0)
            if (not isinstance(velocity, list) or len(velocity) != 2
                    or any(isinstance(v, bool) or not isinstance(v, (int, float))
                           or not math.isfinite(v) or abs(v) > 1.1 for v in velocity)
                    or isinstance(speed, bool) or not isinstance(speed, (int, float))
                    or not math.isfinite(speed) or not 0 <= speed <= 1.1):
                velocity, speed = [0.0, 0.0], 0.0
            uncertain = (track_id is None or status in ("ambiguous", "capacity")
                         or confidence < 0.55)
            center_x = (float(box[0]) + float(box[2])) / 2.0
            center_y = (float(box[1]) + float(box[3])) / 2.0
            if not uncertain and isinstance(track_id, str):
                histories.setdefault(track_id, []).append((float(timestamp), round(float(speed), 4)))
                trajectories.setdefault(track_id, []).append((float(timestamp), center_x, center_y))
            safe_detections.append({
                "box": [float(v) for v in box], "track_id": track_id,
                "label": str(detection.get("label", "object"))[:24],
                "uncertain": uncertain, "velocity": [float(v) for v in velocity],
                "speed": float(speed), "center": [center_x, center_y],
            })
        scene_index = frame.get("scene_index", previous_scene_index)
        cut_before = frame.get("cut_before", False)
        if (isinstance(scene_index, bool) or not isinstance(scene_index, int)
                or not 1 <= scene_index <= 101 or not isinstance(cut_before, bool)
                or scene_index < previous_scene_index
                or (scene_index > previous_scene_index and not cut_before)):
            raise ValueError("Die Szenenschnitt-Markierung der Tracking-Zeitachse ist ungültig.")
        previous_scene_index = scene_index
        checked.append({
            "timestamp_seconds": float(timestamp), "detections": safe_detections,
            "scene_index": scene_index, "cut_before": cut_before,
        })
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.parent.is_symlink():
        raise ValueError("Das Tracking-Zeitachsenverzeichnis darf kein symbolischer Link sein.")
    target = target.parent.resolve() / target.name
    target.parent.mkdir(parents=True, exist_ok=True)
    spark_chars = "._:-=+*#@"

    def speed_sparkline(values: list[float]) -> str:
        if not values:
            return ""
        ceiling = max(max(values), 0.02)
        return "".join(spark_chars[min(len(spark_chars) - 1,
                                       round(value / ceiling * (len(spark_chars) - 1)))]
                       for value in values[-MAX_TRACKING_TIMELINE_FRAMES:])

    with tempfile.TemporaryDirectory(prefix=".tracking-timeline-", dir=target.parent) as temp_name:
        temp = Path(temp_name)
        for index, frame in enumerate(checked):
            filters = [
                "scale=480:480:force_original_aspect_ratio=decrease",
                "pad=480:480:(ow-iw)/2:(oh-ih)/2",
            ]
            # Breadcrumb markers are sampled from earlier source frames of this temporary track.
            for detection in frame["detections"]:
                track_id = detection["track_id"]
                if not detection["uncertain"] and isinstance(track_id, str):
                    prior_points = [point for point in trajectories.get(track_id, [])
                                    if point[0] < frame["timestamp_seconds"]]
                    for _point_time, point_x, point_y in prior_points[-MAX_TRACKING_TIMELINE_FRAMES:]:
                        filters.append(
                            f"drawbox=x={point_x:.4f}*iw-3:y={point_y:.4f}*ih-3:"
                            "w=6:h=6:color=yellow@0.85:t=fill"
                        )
                left, top, right, bottom = detection["box"]
                filters.append(
                    f"drawbox=x={left:.4f}*iw:y={top:.4f}*ih:"
                    f"w={right-left:.4f}*iw:h={bottom-top:.4f}*ih:"
                    f"color={'red' if detection['uncertain'] else 'lime'}@0.95:t=2"
                )
                track_id = detection["track_id"]
                if detection["uncertain"]:
                    label = "UNSICHER"
                else:
                    vx, vy = detection["velocity"]
                    if math.hypot(vx, vy) < 0.005:
                        direction = "->"
                    else:
                        direction = ("R" if abs(vx) >= abs(vy) and vx > 0 else
                                     "L" if abs(vx) >= abs(vy) else
                                     "D" if vy > 0 else "U")
                    label = f"{track_id} {direction} {detection['speed']:.3f} norm/s"
                filters.append(
                    f"drawtext=text='{label}':x={left:.4f}*w:"
                    f"y=max(0\\,{top:.4f}*h-22):fontsize=15:"
                    "fontcolor=white:box=1:boxcolor=black@0.75"
                )
            visible_traces = []
            for track_id, samples_for_track in sorted(histories.items()):
                observed = [value for sample_time, value in samples_for_track
                            if sample_time <= frame["timestamp_seconds"]]
                if observed:
                    visible_traces.append(f"{track_id} {speed_sparkline(observed)} {observed[-1]:.2f}")
                if len(visible_traces) >= 4:
                    break
            if visible_traces:
                trace = " | ".join(visible_traces)[:150]
                filters.append(
                    f"drawtext=text='SPEED CURVE {trace} norm/s':x=8:y=8:fontsize=12:"
                    "fontcolor=white:box=1:boxcolor=black@0.70"
                )
            if frame["cut_before"]:
                filters.extend([
                    "drawbox=x=0:y=0:w=iw:h=34:color=red@0.85:t=fill",
                    "drawtext=text='SCENE CUT | TRACKS RESET':x=8:y=8:fontsize=18:"
                    "fontcolor=white:box=1:boxcolor=black@0.0",
                ])
            filters.append(
                f"drawtext=text='SCENE {frame['scene_index']}  t={frame['timestamp_seconds']:.2f}s  frame {index+1}/{len(checked)}':"
                "x=8:y=h-24:fontsize=13:fontcolor=white:box=1:boxcolor=black@0.65"
            )
            image_path = temp / f"frame_{index:03d}.jpg"
            command = [
                FFMPEG, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                "-threads", "1", "-filter_threads", "1",
                "-ss", f"{frame['timestamp_seconds']:.3f}", "-i", str(source),
                "-frames:v", "1", "-an", "-sn", "-dn", "-vf", ",".join(filters),
                "-q:v", "5", "-update", "1", str(image_path),
            ]
            await _run_scene_detection(command, timeout=45.0)
            if (not image_path.is_file() or image_path.is_symlink()
                    or image_path.stat().st_size <= 0 or image_path.stat().st_size > 2 * 1024 * 1024):
                raise RuntimeError("Ein Tracking-Zeitachsenframe fehlt oder überschreitet 2 MiB.")
        # The encoded artifact must live beside the final target so its
        # rename is atomic on the same directory; frame intermediates stay
        # isolated in the temporary work directory.
        temporary_video = target.with_name(
            f".{target.stem}.{uuid.uuid4().hex}.processing.mp4"
        )
        encode = [
            FFMPEG, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
            "-threads", "1", "-filter_threads", "1",
            "-framerate", "2", "-start_number", "0",
            "-i", str(temp / "frame_%03d.jpg"),
            "-frames:v", str(len(checked)), "-an", "-sn", "-dn",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "28",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(temporary_video),
        ]
        try:
            await _run_scene_detection(encode, timeout=90.0)
            if (not temporary_video.is_file() or temporary_video.is_symlink()
                    or temporary_video.stat().st_size <= 0
                    or temporary_video.stat().st_size > MAX_TRACKING_TIMELINE_BYTES):
                raise RuntimeError("Die Tracking-Zeitachse fehlt oder überschreitet 8 MiB.")
            durable_replace_with_lease(temporary_video, target)
        finally:
            try:
                temporary_video.unlink(missing_ok=True)
            except OSError:
                logger.warning(
                    "Temporäre Tracking-Zeitachse konnte nicht entfernt werden: %s",
                    temporary_video, exc_info=True,
                )
    return {
        "status": "rendered", "path": str(target), "frame_count": len(checked),
        "duration_seconds": round(len(checked) / 2.0, 3),
        "tracks": [
            {"track_id": track_id,
             "speed_trace": [value for _timestamp, value in values],
             "average_speed": round(sum(value for _timestamp, value in values) / len(values), 4),
             "trajectory_points": len(trajectories.get(track_id, []))}
            for track_id, values in sorted(histories.items())
        ],
        "scene_cuts": [frame["timestamp_seconds"] for frame in checked if frame["cut_before"]],
        "identity_warning": "Temporäre geometrische IDs; bei Szenenschnitten wird die Zuordnung zurückgesetzt.",
    }

async def create_scene_previews(
    input_path: str | Path,
    report: dict[str, Any],
    output_dir: str | Path,
    target_duration_seconds: float = 20.0,
    max_plan_scenes: int = MAX_TIKTOK_PLAN_SCENES,
    resolution: str = "auto",
) -> dict[str, Any]:
    """Create one lightweight midpoint thumbnail for each detected scene."""
    source = Path(input_path)
    if source.is_symlink() or not source.is_file():
        raise ValueError("Die Medienquelle für Vorschaubilder ist ungültig.")

    raw_output = Path(output_dir)
    if raw_output.is_symlink():
        raise ValueError("Das Vorschaubild-Verzeichnis darf kein symbolischer Link sein.")
    raw_output.mkdir(parents=True, exist_ok=True)
    if not raw_output.is_dir():
        raise ValueError("Das Vorschaubild-Verzeichnis ist ungültig.")
    output = raw_output.resolve()

    duration = float(report["duration_seconds"])
    changes = report["scene_changes_seconds"]
    segments = build_scene_segments(duration, changes)
    if len(segments) > MAX_PREVIEW_SCENES:
        raise ValueError(
            f"Für Vorschaubilder sind maximal {MAX_PREVIEW_SCENES} Szenen erlaubt."
        )

    previews: list[str] = []
    vision_samples = report.get("vision_samples", [])
    if not isinstance(vision_samples, list) or len(vision_samples) > 8:
        raise ValueError("Die Tracking-Vorschau enthält zu viele Frames.")
    for segment in segments:
        start, end = float(segment["start_seconds"]), float(segment["end_seconds"])
        midpoint = (start + end) / 2.0
        matching_samples = [
            sample for sample in vision_samples
            if isinstance(sample, dict)
            and isinstance(sample.get("timestamp_seconds"), (int, float))
            and not isinstance(sample.get("timestamp_seconds"), bool)
            and start <= float(sample["timestamp_seconds"]) < end
        ]
        selected_sample = min(
            matching_samples,
            key=lambda sample: abs(float(sample["timestamp_seconds"]) - midpoint),
            default=None,
        )
        preview_time = float(selected_sample["timestamp_seconds"]) if selected_sample else midpoint
        filters = [
            "scale=480:480:force_original_aspect_ratio=decrease",
            "pad=480:480:(ow-iw)/2:(oh-ih)/2",
        ]
        if selected_sample is not None:
            detections = selected_sample.get("detections", [])
            if not isinstance(detections, list) or len(detections) > 20:
                raise ValueError("Die Tracking-Vorschau enthält zu viele Objekte.")
            for detection in detections:
                if not isinstance(detection, dict):
                    continue
                track_id, box = detection.get("track_id"), detection.get("box")
                if (track_id is not None
                        and (not isinstance(track_id, str)
                             or not re.fullmatch(r"obj-[0-9]{3}", track_id))):
                    continue
                if (not isinstance(box, list) or len(box) != 4
                        or any(isinstance(value, bool) or not isinstance(value, (int, float))
                               or not math.isfinite(value) for value in box)
                        or not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1)):
                    continue
                confidence = detection.get("confidence", 0.0)
                if (isinstance(confidence, bool) or not isinstance(confidence, (int, float))
                        or not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0):
                    confidence = 0.0
                status = detection.get("tracking_status", "unknown")
                uncertain = (track_id is None or status in ("ambiguous", "capacity")
                             or confidence < 0.55)
                left, top, right, bottom = map(float, box)
                filters.append(
                    f"drawbox=x={left:.4f}*iw:y={top:.4f}*ih:"
                    f"w={right-left:.4f}*iw:h={bottom-top:.4f}*ih:"
                    f"color={'red' if uncertain else 'lime'}@0.95:t=2"
                )
                velocity = detection.get("velocity", [0.0, 0.0])
                speed = detection.get("speed", 0.0)
                label = "UNSICHER"
                if (not uncertain and isinstance(velocity, list) and len(velocity) == 2
                        and all(not isinstance(value, bool) and isinstance(value, (int, float))
                                and math.isfinite(value) for value in velocity)
                        and not isinstance(speed, bool) and isinstance(speed, (int, float))
                        and math.isfinite(speed) and 0 <= speed <= 1.1):
                    vx, vy = float(velocity[0]), float(velocity[1])
                    if math.hypot(vx, vy) >= 0.005:
                        arrows = ("→", "↘", "↓", "↙", "←", "↖", "↑", "↗")
                        direction_index = int(round((math.atan2(vy, vx) % (2 * math.pi))
                                                     / (math.pi / 4))) % 8
                        arrow = arrows[direction_index]
                    else:
                        arrow = "·"
                    label = f"{track_id} {arrow} {float(speed):.3f} norm/s"
                elif not uncertain and isinstance(track_id, str):
                    label = f"{track_id} · 0.000 norm/s"
                filters.append(
                    f"drawtext=text='{label}':x={left:.4f}*w:"
                    f"y=max(0\\,{top:.4f}*h-22):fontsize=16:"
                    "fontcolor=white:box=1:boxcolor=black@0.7"
                )
        thumbnail = output / f"scene_{int(segment['index']):03d}.jpg"
        command = [
            FFMPEG, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
            "-threads", "1", "-filter_threads", "1",
            "-ss", f"{preview_time:.3f}", "-i", str(source),
            "-frames:v", "1", "-an", "-sn", "-dn",
            "-vf", ",".join(filters),
            "-q:v", "4", "-update", "1", str(thumbnail),
        ]
        await _run_scene_detection(command, timeout=45.0)
        if not thumbnail.is_file() or thumbnail.is_symlink() or thumbnail.stat().st_size <= 0:
            raise RuntimeError(f"Vorschaubild für Szene {segment['index']} fehlt.")
        previews.append(str(thumbnail))

    available_bytes = shutil.disk_usage(output).free
    plan = build_tiktok_cut_plan(
        segments,
        max_scenes=max_plan_scenes,
        target_duration_seconds=target_duration_seconds,
        resolution=resolution,
        available_bytes=available_bytes,
        black_intervals=report.get("black_intervals", []),
        visual_samples=report.get("visual_samples", []),
        vision_samples=report.get("vision_samples", []),
    )
    tracking_timeline = await render_tracking_timeline_preview(
        source, report.get("tracking_preview", {}), output / "tracking_timeline.mp4"
    )
    return {
        "segments": segments,
        "previews": previews,
        "tracking_timeline_preview": tracking_timeline,
        "tiktok_plan": plan,
    }



def format_scene_segments(
    segments: list[dict[str, float | int]],
) -> str:
    """Format the detected source intervals as a compact segment index."""
    if not isinstance(segments, list) or not 1 <= len(segments) <= MAX_PREVIEW_SCENES:
        raise ValueError("Die Segmentliste muss 1 bis 20 Szenen enthalten.")

    def display_time(seconds: float) -> str:
        milliseconds = round(seconds * 1000)
        minutes, remainder = divmod(milliseconds, 60_000)
        whole_seconds, fraction = divmod(remainder, 1000)
        return f"{minutes:02d}:{whole_seconds:02d}.{fraction:03d}"

    lines = ["✂️ Erkannte Szenen-Segmente:"]
    for expected_index, segment in enumerate(segments, start=1):
        if int(segment["index"]) != expected_index:
            raise ValueError("Die Segmentreihenfolge ist ungültig.")
        start = float(segment["start_seconds"])
        end = float(segment["end_seconds"])
        duration = float(segment["duration_seconds"])
        if (
            not all(math.isfinite(value) for value in (start, end, duration))
            or start < 0 or end <= start or abs((end - start) - duration) > 0.01
        ):
            raise ValueError("Ein Szenen-Segment enthält ungültige Zeitwerte.")
        lines.append(
            f"Szene {expected_index:02d}: {display_time(start)}–"
            f"{display_time(end)} ({duration:.2f}s)"
        )
    return "\n".join(lines)



async def render_subtitle_preview(
    input_path: str | Path,
    subtitle_path: str | Path,
    output_path: str | Path,
    *,
    timestamp_seconds: float = 1.0,
    subtitle_style: str = "tiktok",
    subtitle_position: str = "bottom",
    subtitle_animation: str = "word-pop",
    subtitle_language: str = "und",
    subtitle_format: str = "auto",
    karaoke: bool = True,
    max_output_bytes: int = 2 * 1024 * 1024,
) -> dict[str, Any]:
    """Render one bounded real FFmpeg frame with the selected subtitles burned in."""
    source = Path(input_path)
    captions = Path(subtitle_path)
    output_raw = Path(output_path)
    if source.is_symlink() or not source.is_file():
        raise ValueError("Die Medienquelle für die Untertitelvorschau ist ungültig.")
    if captions.is_symlink() or not captions.is_file() or captions.suffix.lower() not in (".srt", ".vtt"):
        raise ValueError("Die Vorschau benötigt eine reguläre SRT- oder VTT-Datei.")
    if captions.stat().st_size <= 0 or captions.stat().st_size > 1024 * 1024:
        raise ValueError("Die Untertiteldatei darf höchstens 1 MiB groß sein.")
    if output_raw.is_symlink() or output_raw.suffix.lower() not in (".jpg", ".jpeg"):
        raise ValueError("Das Vorschaubild-Ziel muss eine reguläre JPEG-Datei sein.")
    try:
        timestamp_value = float(timestamp_seconds)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError("Der Vorschau-Zeitpunkt ist ungültig.") from exc
    if (
        isinstance(timestamp_seconds, bool)
        or not isinstance(timestamp_seconds, (int, float))
        or not math.isfinite(timestamp_value)
        or not 0 <= timestamp_value <= MAX_ANALYSIS_DURATION
    ):
        raise ValueError("Der Vorschau-Zeitpunkt ist ungültig.")
    if type(max_output_bytes) is not int or not 1024 <= max_output_bytes <= 8 * 1024 * 1024:
        raise ValueError("Das Vorschau-Dateilimit ist ungültig.")

    metadata = await probe_video(source)
    try:
        duration = float(metadata.get("format", {}).get("duration"))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Die Videodauer für die Untertitelvorschau ist ungültig.") from exc
    if not math.isfinite(duration) or not 0 < duration <= MAX_ANALYSIS_DURATION:
        raise ValueError("Die Videodauer für die Untertitelvorschau ist ungültig.")
    timestamp = min(float(timestamp_seconds), max(0.0, duration - 0.05))

    from engines.subtitle_engine import build_ass, build_karaoke_ass
    raw = captions.read_bytes()
    detected_format = "vtt" if captions.suffix.lower() == ".vtt" else "srt"
    if subtitle_format not in ("auto", detected_format):
        raise ValueError("Das Untertitelformat stimmt nicht mit der Datei überein.")
    ass_content = (
        build_karaoke_ass(
            raw, format=detected_format, style=subtitle_style,
            position=subtitle_position, animation=subtitle_animation,
            language=subtitle_language,
        ) if karaoke else build_ass(
            raw, style=subtitle_style, position=subtitle_position,
            animation=subtitle_animation, language=subtitle_language,
        )
    )
    output_raw.parent.mkdir(parents=True, exist_ok=True)
    if output_raw.parent.is_symlink():
        raise ValueError("Das Vorschau-Verzeichnis darf kein symbolischer Link sein.")
    # Resolve only the parent. Resolving the leaf would follow a symlink
    # swapped in while probe_video() was awaited and could overwrite its target.
    output = output_raw.parent.resolve() / output_raw.name
    try:
        output_mode = output_raw.lstat().st_mode
    except FileNotFoundError:
        output_mode = None
    if output_mode is not None and stat.S_ISLNK(output_mode):
        raise ValueError("Das Vorschau-Ziel darf kein symbolischer Link sein.")
    if output_mode is not None and not stat.S_ISREG(output_mode):
        raise ValueError("Das Vorschau-Ziel muss eine reguläre JPEG-Datei sein.")
    ass_path = output.with_name(f"{output.stem}.{uuid.uuid4().hex}.preview.ass")
    temporary = output.with_name(f"{output.stem}.{uuid.uuid4().hex}.processing.jpg")
    escaped_ass = str(ass_path.resolve()).replace("\\\\", "\\\\\\\\")
    for character in (":", "'", ",", "[", "]"):
        escaped_ass = escaped_ass.replace(character, "\\\\" + character)
    try:
        ass_path.write_text(ass_content, encoding="utf-8")
        command = [
            FFMPEG, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(source.resolve()),
            "-vf", (
                f"scale=540:-2,subtitles=filename='{escaped_ass}',"
                f"select='gte(t,{timestamp:.3f})'"
            ),
            "-frames:v", "1", "-an", "-sn", "-dn",
            "-q:v", "4", "-f", "image2", str(temporary),
        ]
        await _run_scene_detection(command, timeout=45.0)
        if (
            not temporary.is_file() or temporary.is_symlink()
            or temporary.stat().st_size <= 0
            or temporary.stat().st_size > max_output_bytes
            or not temporary.read_bytes().startswith(bytes.fromhex("ffd8"))
        ):
            raise RuntimeError("FFmpeg hat kein gültiges JPEG innerhalb des Dateilimits erzeugt.")
        durable_replace_with_lease(temporary, output)
        return {
            "output_path": str(output),
            "size_bytes": output.stat().st_size,
            "timestamp_seconds": round(timestamp, 3),
        }
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    finally:
        ass_path.unlink(missing_ok=True)


MAX_TIKTOK_OUTPUT_BYTES = 45 * 1024 * 1024
MAX_TIKTOK_AUDIO_LAYERS = 12


async def _prepare_tiktok_audio_layers(
    audio_layers: list[dict[str, Any]] | None,
    timeline_duration: float,
) -> list[dict[str, Any]]:
    """Validate independent, offset audio sources before they enter an FFmpeg graph."""
    if audio_layers is None:
        return []
    if not isinstance(audio_layers, list) or len(audio_layers) > MAX_TIKTOK_AUDIO_LAYERS:
        raise ValueError("Es sind höchstens zwölf zusätzliche Audio-Layer erlaubt.")
    prepared: list[dict[str, Any]] = []
    allowed_fields = {
        "path", "role", "start_seconds", "source_start_seconds",
        "duration_seconds", "gain_db", "normalize", "ducking",
        "fade_in_seconds", "fade_out_seconds", "loop",
    }
    for index, layer in enumerate(audio_layers):
        if not isinstance(layer, dict) or set(layer) - allowed_fields:
            raise ValueError(f"Audio-Layer {index + 1} enthält ungültige Felder.")
        raw_path = layer.get("path")
        if not isinstance(raw_path, (str, Path)) or not str(raw_path).strip():
            raise ValueError(f"Audio-Layer {index + 1} benötigt einen Dateipfad.")
        path = Path(raw_path)
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Audio-Layer {index + 1} muss eine reguläre Datei sein.")
        path = path.resolve()
        role = layer.get("role")
        if role not in ("music", "voice", "sfx"):
            raise ValueError(f"Audio-Layer {index + 1} hat eine ungültige Rolle.")
        loop = layer.get("loop", False)
        if type(loop) is not bool or (loop and role != "music"):
            raise ValueError(f"Audio-Layer {index + 1}: loop ist nur für Musik boolesch erlaubt.")

        def finite_number(name: str, default: float | None = None) -> float:
            value = layer.get(name, default)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"Audio-Layer {index + 1}: {name} ist ungültig.")
            try:
                result = float(value)
            except (OverflowError, TypeError, ValueError) as exc:
                raise ValueError(f"Audio-Layer {index + 1}: {name} ist ungültig.") from exc
            if not math.isfinite(result):
                raise ValueError(f"Audio-Layer {index + 1}: {name} muss endlich sein.")
            return result

        timeline_start = finite_number("start_seconds")
        source_start = finite_number("source_start_seconds", 0.0)
        gain_db = finite_number("gain_db", 0.0)
        fade_in = finite_number("fade_in_seconds", 0.0)
        fade_out = finite_number("fade_out_seconds", 0.0)
        if not 0 <= timeline_start < timeline_duration:
            raise ValueError(f"Audio-Layer {index + 1} startet außerhalb der Timeline.")
        if source_start < 0 or not -60 <= gain_db <= 12:
            raise ValueError(f"Audio-Layer {index + 1} hat ungültigen Quellstart oder Gain.")
        if fade_in < 0 or fade_out < 0 or fade_in > 5 or fade_out > 5:
            raise ValueError(f"Audio-Layer {index + 1} hat ungültige Fade-Zeiten.")
        normalize = layer.get("normalize", True)
        ducking = layer.get("ducking", role == "music")
        if type(normalize) is not bool or type(ducking) is not bool:
            raise ValueError(f"Audio-Layer {index + 1}: normalize/ducking muss boolesch sein.")
        if role != "music" and ducking:
            raise ValueError("Ducking ist nur für Musik-Layer vorgesehen.")

        metadata = await probe_video(path)
        streams = metadata.get("streams", [])
        audio = [stream for stream in streams if stream.get("codec_type") == "audio"]
        if len(audio) != 1:
            raise ValueError(f"Audio-Layer {index + 1} muss genau eine Audiospur enthalten.")
        raw_duration = audio[0].get("duration") or metadata.get("format", {}).get("duration")
        if isinstance(raw_duration, bool):
            raise ValueError(f"Audio-Layer {index + 1} hat keine gültige Laufzeit.")
        try:
            source_duration = float(raw_duration)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Audio-Layer {index + 1} hat keine gültige Laufzeit.") from exc
        if not math.isfinite(source_duration) or source_duration <= source_start:
            raise ValueError(f"Audio-Layer {index + 1} beginnt hinter dem Quellende.")

        requested_duration = layer.get("duration_seconds")
        if requested_duration is None:
            duration = (timeline_duration - timeline_start if loop else
                        min(source_duration - source_start, timeline_duration - timeline_start))
        else:
            duration = finite_number("duration_seconds")
        if (
            duration <= 0
            or duration > timeline_duration - timeline_start + 0.001
            or (not loop and source_start + duration > source_duration + 0.05)
            or fade_in > duration or fade_out > duration
            or fade_in + fade_out > duration
        ):
            raise ValueError(f"Audio-Layer {index + 1} hat eine ungültige Laufzeit.")

        prepared.append({
            "path": str(path),
            "role": role,
            "start_seconds": timeline_start,
            "source_start_seconds": source_start,
            "duration_seconds": min(duration, timeline_duration - timeline_start),
            "gain_db": gain_db,
            "normalize": normalize,
            "ducking": ducking,
            "fade_in_seconds": fade_in,
            "fade_out_seconds": fade_out,
            "loop": loop,
        })
    return prepared


def _append_tiktok_audio_mix(
    filters: list[str],
    layers: list[dict[str, Any]],
    source_audio: bool,
    timeline_duration: float,
) -> str:
    """Create one bounded stereo mix with voice-triggered music ducking."""
    def add_bus(labels: list[str], name: str) -> str:
        if len(labels) == 1:
            filters.append(f"[{labels[0]}]anull[{name}]")
        else:
            inputs = "".join(f"[{label}]" for label in labels)
            filters.append(
                f"{inputs}amix=inputs={len(labels)}:duration=longest:"
                f"dropout_transition=0:normalize=0[{name}]"
            )
        return name

    labels_by_role: dict[str, list[str]] = {
        "music_duck": [], "music_plain": [], "voice": [], "sfx": [],
    }
    for index, layer in enumerate(layers, start=1):
        label = f"layer{index}"
        delay_ms = int(round(layer["start_seconds"] * 1000))
        gain = 10 ** (layer["gain_db"] / 20.0)
        if layer["loop"]:
            # A looping demuxer can restart packet timestamps at every pass.
            # Trim by decoded sample count, then rebuild a monotonic audio
            # timeline before fades/mixing so atrim and the muxer cannot run
            # forever on repeated PTS values.
            source_start_sample = int(round(layer["source_start_seconds"] * 48000))
            duration_samples = max(1, int(round(layer["duration_seconds"] * 48000)))
            chain = (
                f"[{index}:a:0]aresample=48000:async=1:first_pts=0,"
                f"atrim=start_sample={source_start_sample}:"
                f"end_sample={source_start_sample + duration_samples},"
                "asetpts=NB_CONSUMED_SAMPLES/SR/TB,"
                "aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo"
            )
        else:
            chain = (
                f"[{index}:a:0]asetpts=PTS-STARTPTS,"
                f"atrim=start={layer['source_start_seconds']:.6f}:"
                f"duration={layer['duration_seconds']:.6f},aresample=48000:async=1:first_pts=0,"
                "aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo"
            )
        if layer["normalize"]:
            chain += ",loudnorm=I=-18:TP=-2:LRA=11"
        if abs(gain - 1.0) > 1e-9:
            chain += f",volume={gain:.8f}"
        if delay_ms:
            chain += f",adelay={delay_ms}:all=1"
        # adelay and looping demuxers may leave timestamps discontinuous.
        # Derive PTS from the actual output sample count before time-based fades.
        chain += ",asetpts=NB_CONSUMED_SAMPLES/SR/TB"
        if layer["fade_in_seconds"]:
            chain += (
                f",afade=t=in:st={layer['start_seconds']:.6f}:"
                f"d={layer['fade_in_seconds']:.6f}"
            )
        if layer["fade_out_seconds"]:
            fade_start = (
                layer["start_seconds"] + layer["duration_seconds"]
                - layer["fade_out_seconds"]
            )
            chain += (
                f",afade=t=out:st={fade_start:.6f}:"
                f"d={layer['fade_out_seconds']:.6f}"
            )
        chain += (
            ",asetpts=NB_CONSUMED_SAMPLES/SR/TB,apad,"
            f"atrim=duration={timeline_duration:.6f},"
            f"asetpts=NB_CONSUMED_SAMPLES/SR/TB[{label}]"
        )
        filters.append(chain)
        if layer["role"] == "music":
            key = "music_duck" if layer["ducking"] else "music_plain"
        else:
            key = layer["role"]
        labels_by_role[key].append(label)

    voice_bus = add_bus(labels_by_role["voice"], "voicebus") if labels_by_role["voice"] else None
    voice_sidechain_bus = None
    if voice_bus and labels_by_role["music_duck"]:
        filters.append(f"[{voice_bus}]asplit=2[voice_mix][voice_sidechain]")
        voice_bus = "voice_mix"
        voice_sidechain_bus = "voice_sidechain"
    mix_inputs: list[str] = []
    if source_audio:
        filters.append(
            "[aout]aformat=sample_fmts=fltp:sample_rates=48000:"
            "channel_layouts=stereo[aoutstereo]"
        )
        mix_inputs.append("aoutstereo")
    if labels_by_role["music_duck"]:
        music_bus = add_bus(labels_by_role["music_duck"], "musicduckbus")
        if voice_sidechain_bus:
            filters.append(
                f"[{music_bus}][{voice_sidechain_bus}]sidechaincompress="
                "threshold=0.03:ratio=8:attack=20:release=350[duckedmusic]"
            )
            mix_inputs.append("duckedmusic")
        else:
            mix_inputs.append(music_bus)
    if labels_by_role["music_plain"]:
        mix_inputs.append(add_bus(labels_by_role["music_plain"], "musicplainbus"))
    if voice_bus:
        mix_inputs.append(voice_bus)
    if labels_by_role["sfx"]:
        mix_inputs.append(add_bus(labels_by_role["sfx"], "sfxbus"))

    if len(mix_inputs) == 1:
        filters.append(f"[{mix_inputs[0]}]alimiter=limit=0.95:level=0[aoutmix]")
    else:
        inputs = "".join(f"[{label}]" for label in mix_inputs)
        filters.append(
            f"{inputs}amix=inputs={len(mix_inputs)}:duration=longest:"
            "dropout_transition=0:normalize=0,"
            "alimiter=limit=0.95:level=0[aoutmix]"
        )
    fade_length = min(0.20, timeline_duration / 10)
    filters.append(
        f"[aoutmix]afade=t=out:st={max(0.0, timeline_duration - fade_length):.6f}:"
        f"d={fade_length:.6f}[aoutfinal]"
    )
    return "aoutfinal"


async def export_tiktok_video(
    input_path: str | Path,
    plan: dict[str, Any],
    output_path: str | Path,
    max_output_bytes: int = MAX_TIKTOK_OUTPUT_BYTES,
    subtitle_path: str | Path | None = None,
    subtitle_style: str = "tiktok",
    subtitle_position: str = "bottom",
    subtitle_animation: str = "fade",
    subtitle_language: str = "und",
    subtitle_format: str = "auto",
    karaoke: bool = False,
    audio_layers: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Render a real 1080x1920 TikTok MP4 from the selected source intervals."""
    source_raw = Path(input_path)
    output_raw = Path(output_path)
    if source_raw.is_symlink() or not source_raw.is_file():
        raise ValueError("Die Medienquelle für den TikTok-Export ist ungültig.")
    if output_raw.is_symlink():
        raise ValueError("Das TikTok-Ausgabeziel darf kein symbolischer Link sein.")
    if source_raw.resolve() == output_raw.resolve():
        raise ValueError("Ein- und Ausgabe dürfen nicht identisch sein.")
    if output_raw.suffix.lower() != ".mp4":
        raise ValueError("Der TikTok-Export benötigt eine MP4-Ausgabedatei.")
    if type(max_output_bytes) is not int or not 1 <= max_output_bytes <= 512 * 1024 * 1024:
        raise ValueError("Die maximale TikTok-Dateigröße ist ungültig.")
    if type(karaoke) is not bool:
        raise ValueError("Die Karaoke-Einstellung muss boolesch sein.")
    if subtitle_format not in ("auto", "srt", "vtt"):
        raise ValueError("Das Untertitelformat muss auto, srt oder vtt sein.")

    if not isinstance(plan, dict) or (
        plan.get("format") != "9:16"
        or plan.get("resolution") not in ("720x1280", "1080x1920")
        or plan.get("fps") != 30
    ):
        raise ValueError("Der Schnittplan hat kein unterstütztes TikTok-Zielformat.")
    width, height = (720, 1280) if plan["resolution"] == "720x1280" else (1080, 1920)
    video_bitrate = "5M" if width == 720 else "8M"
    transition_seconds = plan.get("transition_seconds", 0.18)
    try:
        transition_value = float(transition_seconds)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError("Die TikTok-Übergangsdauer ist ungültig.") from exc
    if (isinstance(transition_seconds, bool)
            or not isinstance(transition_seconds, (int, float))
            or not math.isfinite(transition_value)
            or not 0 <= transition_value <= 0.18):
        raise ValueError("Die TikTok-Übergangsdauer ist ungültig.")
    transition_seconds = transition_value
    selections = plan.get("selections")
    if not isinstance(selections, list) or not 1 <= len(selections) <= MAX_TIKTOK_PLAN_SCENES:
        raise ValueError("Der Schnittplan muss 1 bis 10 Szenen enthalten.")

    source_metadata = await probe_video(source_raw)
    source_duration_raw = source_metadata.get("format", {}).get("duration")
    if isinstance(source_duration_raw, bool):
        raise ValueError("Die Quelldauer für den TikTok-Export ist ungültig.")
    try:
        source_duration = float(source_duration_raw)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Die Quelldauer für den TikTok-Export ist ungültig.") from exc
    if not math.isfinite(source_duration) or not 0 < source_duration <= MAX_ANALYSIS_DURATION:
        raise ValueError("Die Quelldauer für den TikTok-Export ist ungültig.")

    streams = source_metadata.get("streams", [])
    active_video = [
        item for item in streams
        if item.get("codec_type") == "video"
        and not (
            isinstance(item.get("disposition"), dict)
            and item["disposition"].get("attached_pic") in (True, 1, "1")
        )
    ]
    audio_streams = [item for item in streams if item.get("codec_type") == "audio"]
    if len(active_video) != 1 or len(audio_streams) > 1:
        raise ValueError(
            "Für den TikTok-Export werden genau eine aktive Videospur "
            "und höchstens eine Audiospur benötigt."
        )

    normalized: list[tuple[float, float]] = []
    expected_timeline_start = 0.0
    for selection in selections:
        if not isinstance(selection, dict):
            raise ValueError("Der TikTok-Schnittplan enthält ungültige Szenendaten.")
        values = (
            selection.get("source_start_seconds"),
            selection.get("source_end_seconds"),
            selection.get("duration_seconds"),
            selection.get("timeline_start_seconds"),
            selection.get("timeline_end_seconds"),
        )
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in values):
            raise ValueError("Der TikTok-Schnittplan enthält ungültige Zeitwerte.")
        try:
            start, end, duration, timeline_start, timeline_end = map(float, values)
        except (OverflowError, TypeError, ValueError) as exc:
            raise ValueError("Der TikTok-Schnittplan enthält ungültige Zeitwerte.") from exc
        if not all(math.isfinite(value) for value in (start, end, duration, timeline_start, timeline_end)):
            raise ValueError("Der TikTok-Schnittplan enthält nicht endliche Zeitwerte.")
        if (
            start < 0 or end <= start or end > source_duration + 0.05
            or duration <= 0 or abs((end - start) - duration) > 0.02
            or abs(timeline_start - expected_timeline_start) > 0.02
            or abs((timeline_end - timeline_start) - duration) > 0.02
        ):
            raise ValueError("Der TikTok-Schnittplan enthält überlappende oder inkonsistente Schnitte.")
        clipped_end = min(end, source_duration)
        if any(
            start < prior_end - 0.001 and clipped_end > prior_start + 0.001
            for prior_start, prior_end in normalized
        ):
            raise ValueError("Der TikTok-Schnittplan enthält überlappende Quellintervalle.")
        normalized.append((start, clipped_end))
        expected_timeline_start = timeline_end

    plan_duration = plan.get("target_duration_seconds")
    try:
        plan_duration_value = float(plan_duration)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError("Die geplante TikTok-Gesamtdauer ist ungültig.") from exc
    if (
        isinstance(plan_duration, bool)
        or not isinstance(plan_duration, (int, float))
        or not math.isfinite(plan_duration_value)
        or abs(plan_duration_value - expected_timeline_start) > 0.05
        or not 0 < expected_timeline_start <= 60
    ):
        raise ValueError("Die geplante TikTok-Gesamtdauer ist ungültig.")

    output_raw.parent.mkdir(parents=True, exist_ok=True)
    if output_raw.parent.is_symlink():
        raise ValueError("Das TikTok-Ausgabeverzeichnis darf kein symbolischer Link sein.")
    # Do not use exists(): it follows links and reports False for dangling
    # symlinks. Resolve only the parent and keep the output leaf lexical.
    output = output_raw.parent.resolve() / output_raw.name
    try:
        output_mode = output_raw.lstat().st_mode
    except FileNotFoundError:
        output_mode = None
    if output_mode is not None and stat.S_ISLNK(output_mode):
        raise ValueError("Das TikTok-Ausgabeziel darf kein symbolischer Link sein.")
    if output_mode is not None and not stat.S_ISREG(output_mode):
        raise ValueError("Das TikTok-Ausgabeziel muss eine reguläre Datei sein.")
    temporary = output.with_name(
        f"{output.stem}.{uuid.uuid4().hex}.processing.mp4"
    )
    filters: list[str] = []
    clip_durations = [end - start for start, end in normalized]
    for index, (start, end) in enumerate(normalized):
        filters.append(
            f"[0:v:0]trim=start={start:.3f}:end={end:.3f},"
            "setpts=PTS-STARTPTS,"
            f"scale={width}:{height}:force_original_aspect_ratio=increase,"
            f"crop={width}:{height},setsar=1,fps=30,format=yuv420p"
            f"[v{index}]"
        )
        if audio_streams:
            filters.append(
                f"[0:a:0]atrim=start={start:.3f}:end={end:.3f},"
                "asetpts=PTS-STARTPTS,aresample=48000"
                f"[a{index}]"
            )

    if len(normalized) == 1:
        duration = clip_durations[0]
        if transition_seconds > 0:
            fade_length = min(transition_seconds, duration / 3)
            filters.append(
                f"[v0]fade=t=in:st=0:d={fade_length:.3f},"
                f"fade=t=out:st={max(0.0, duration - fade_length):.3f}:d={fade_length:.3f}[vout]"
            )
            if audio_streams:
                filters.append(
                    f"[a0]afade=t=in:st=0:d={fade_length:.3f},"
                    f"afade=t=out:st={max(0.0, duration - fade_length):.3f}:d={fade_length:.3f}[aout]"
                )
        else:
            filters.append("[v0]null[vout]")
            if audio_streams:
                filters.append("[a0]anull[aout]")
    else:
        previous_video = "v0"
        previous_audio = "a0"
        accumulated = clip_durations[0]
        actual_overlaps: list[float] = []
        for index in range(1, len(normalized)):
            overlap = min(transition_seconds, clip_durations[index - 1] / 3, clip_durations[index] / 3)
            actual_overlaps.append(overlap)
            if overlap <= 0:
                filters.append(
                    f"[{previous_video}][v{index}]concat=n=2:v=1:a=0[vx{index}]"
                )
                next_video = f"vx{index}"
            else:
                offset = max(0.0, accumulated - overlap)
                filters.append(
                    f"[{previous_video}][v{index}]xfade=transition=fade:"
                    f"duration={overlap:.3f}:offset={offset:.3f}[vx{index}]"
                )
                next_video = f"vx{index}"
            if audio_streams:
                if overlap <= 0:
                    filters.append(
                        f"[{previous_audio}][a{index}]concat=n=2:v=0:a=1[ax{index}]"
                    )
                else:
                    filters.append(
                        f"[{previous_audio}][a{index}]acrossfade=d={overlap:.3f}:"
                        "c1=tri:c2=tri"
                        f"[ax{index}]"
                    )
                previous_audio = f"ax{index}"
            previous_video = next_video
            accumulated += clip_durations[index] - overlap

        final_duration = accumulated
        fade_length = min(0.20, final_duration / 10)
        filters.append(
            f"[{previous_video}]fade=t=out:st={max(0.0, final_duration - fade_length):.3f}:"
            f"d={fade_length:.3f}[vout]"
        )
        if audio_streams:
            filters.append(
                f"[{previous_audio}]afade=t=out:st={max(0.0, final_duration - fade_length):.3f}:"
                f"d={fade_length:.3f}[aout]"
            )

    expected_output_duration = sum(clip_durations) - sum(actual_overlaps if len(normalized) > 1 else [])
    if expected_output_duration <= 0:
        raise ValueError("Die TikTok-Übergänge sind länger als die geplante Ausgabe.")
    prepared_audio_layers = await _prepare_tiktok_audio_layers(
        audio_layers, expected_output_duration
    )
    has_output_audio = bool(audio_streams or prepared_audio_layers)
    audio_output_label = "aout"
    if prepared_audio_layers:
        audio_output_label = _append_tiktok_audio_mix(
            filters, prepared_audio_layers, bool(audio_streams), expected_output_duration
        )

    subtitle_ass: Path | None = None
    if subtitle_path is not None:
        subtitle_source = Path(subtitle_path)
        if (subtitle_source.is_symlink() or not subtitle_source.is_file()
                or subtitle_source.suffix.lower() not in (".srt", ".vtt")):
            raise ValueError("Untertitel müssen eine reguläre SRT- oder WebVTT-Datei sein.")
        if subtitle_source.stat().st_size > 1 * 1024 * 1024:
            raise ValueError("Die Untertiteldatei ist größer als 1 MiB.")
        from engines.subtitle_engine import (
            build_ass, build_karaoke_ass, remap_srt_to_timeline,
        )
        subtitle_bytes = subtitle_source.read_bytes()
        detected_format = "vtt" if subtitle_source.suffix.lower() == ".vtt" else "srt"
        if subtitle_format not in ("auto", detected_format):
            raise ValueError("Das angegebene Untertitelformat stimmt nicht mit der Datei überein.")
        timeline_srt = remap_srt_to_timeline(
            subtitle_bytes, selections, transition_seconds, format=detected_format
        )
        subtitle_ass = output_raw.parent / f"{output_raw.stem}.{uuid.uuid4().hex}.subtitles.ass"
        ass_content = (
            build_karaoke_ass(
                timeline_srt, format="srt", style=subtitle_style,
                position=subtitle_position, animation=subtitle_animation,
                language=subtitle_language,
            ) if karaoke else build_ass(
                timeline_srt, style=subtitle_style,
                position=subtitle_position, animation=subtitle_animation,
                language=subtitle_language,
            )
        )
        subtitle_ass.write_text(ass_content, encoding="utf-8")
    audio_target_mbps = 0.16 if has_output_audio else 0.0
    size_budget_mbps = (
        max_output_bytes * 8 * 0.86 / expected_output_duration / 1_000_000
        - audio_target_mbps
    )
    target_video_mbps = min(
        5.0 if width == 720 else 8.0,
        max(0.8, size_budget_mbps),
    )
    target_video_bitrate = f"{target_video_mbps:.2f}M"
    video_output_label = "vout"
    if subtitle_ass is not None:
        # Escape filtergraph-special path characters; never interpolate user text into FFmpeg syntax.
        escaped_ass = str(subtitle_ass.resolve()).replace("\\", "\\\\")
        for character in (":", "'", ",", "[", "]"):
            escaped_ass = escaped_ass.replace(character, "\\" + character)
        filters.append(f"[vout]subtitles=filename='{escaped_ass}'[vsub]")
        video_output_label = "vsub"

    command = [
        FFMPEG, "-nostdin", "-hide_banner", "-loglevel", "error", "-filter_complex_threads", "2", "-y",
        "-i", str(source_raw.resolve()),
    ]
    for layer in prepared_audio_layers:
        if layer["loop"]:
            command.extend(["-stream_loop", "-1"])
        command.extend(["-i", layer["path"]])
    command.extend([
        "-filter_complex", ";".join(filters),
        "-map", f"[{video_output_label}]",
    ])
    if has_output_audio:
        command.extend(["-map", f"[{audio_output_label}]", "-c:a", "aac", "-b:a", "128k" if width == 720 else "160k", "-ar", "48000"])
    else:
        command.append("-an")
    command.extend([
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "21" if width == 720 else "20",
        "-b:v", target_video_bitrate, "-maxrate", target_video_bitrate,
        "-bufsize", "10M" if width == 720 else "16M",
        "-r", "30", "-fps_mode", "cfr", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", "-t", f"{expected_output_duration:.3f}",
        "-f", "mp4", str(temporary),
    ])

    try:
        await _run_scene_detection(command, timeout=900.0)
        if not temporary.is_file() or temporary.is_symlink() or temporary.stat().st_size <= 0:
            raise RuntimeError("FFmpeg hat keine gültige TikTok-MP4 erzeugt.")
        size_bytes = temporary.stat().st_size
        if size_bytes > max_output_bytes:
            raise RuntimeError(
                f"Das TikTok-Video überschreitet das Dateilimit von {max_output_bytes} Bytes."
            )

        rendered = await probe_video(temporary)
        rendered_format = rendered.get("format", {})
        format_names = rendered_format.get("format_name", "") if isinstance(rendered_format, dict) else ""
        if not isinstance(format_names, str) or "mp4" not in format_names.split(","):
            raise RuntimeError("Die TikTok-Ausgabe ist keine gültige MP4-Datei.")
        rendered_streams = rendered.get("streams", [])
        rendered_video = [
            item for item in rendered_streams if item.get("codec_type") == "video"
        ]
        rendered_audio = [
            item for item in rendered_streams if item.get("codec_type") == "audio"
        ]
        if len(rendered_video) != 1 or len(rendered_audio) != (1 if has_output_audio else 0):
            raise RuntimeError("Die TikTok-Ausgabe enthält unerwartete Medienstreams.")
        video = rendered_video[0]
        if video.get("width") != width or video.get("height") != height:
            raise RuntimeError("Die TikTok-Ausgabe hat nicht die geplante Hochformatauflösung.")
        raw_rate = video.get("avg_frame_rate")
        if raw_rate is not None:
            try:
                actual_rate = float(Fraction(str(raw_rate)))
            except (ValueError, ZeroDivisionError, OverflowError) as exc:
                raise RuntimeError("Die TikTok-Ausgabe hat eine ungültige Bildrate.") from exc
            if not math.isfinite(actual_rate) or abs(actual_rate - 30) > 0.6:
                raise RuntimeError("Die TikTok-Ausgabe hat nicht die erwarteten 30 FPS.")
        try:
            rendered_duration = float(rendered.get("format", {}).get("duration"))
        except (TypeError, ValueError, OverflowError) as exc:
            raise RuntimeError("Die TikTok-Ausgabe hat keine gültige Laufzeit.") from exc
        # A percentage allowance grows into whole seconds on long exports and can
        # silently accept audible A/V drift. Keep one bounded packet/frame tolerance.
        duration_tolerance = 0.25
        if (
            not math.isfinite(rendered_duration)
            or abs(rendered_duration - expected_output_duration) > duration_tolerance
        ):
            raise RuntimeError("Die Laufzeit der TikTok-Ausgabe stimmt nicht mit dem Schnittplan überein.")
        if "duration" in video:
            try:
                video_duration = float(video["duration"])
            except (TypeError, ValueError, OverflowError) as exc:
                raise RuntimeError("Die TikTok-Videospur hat eine ungültige Laufzeit.") from exc
            if not math.isfinite(video_duration) or abs(video_duration - rendered_duration) > duration_tolerance:
                raise RuntimeError("Die Laufzeit der TikTok-Videospur stimmt nicht.")
        for audio_stream in rendered_audio:
            try:
                sample_rate = int(audio_stream.get("sample_rate", 0))
            except (TypeError, ValueError, OverflowError) as exc:
                raise RuntimeError("Die TikTok-Audiospur hat eine ungültige Samplerate.") from exc
            if sample_rate != 48000:
                raise RuntimeError("Die TikTok-Audiospur hat nicht 48000 Hz.")
            if "duration" in audio_stream:
                try:
                    audio_duration = float(audio_stream["duration"])
                except (TypeError, ValueError, OverflowError) as exc:
                    raise RuntimeError("Die TikTok-Audiospur hat eine ungültige Laufzeit.") from exc
                if not math.isfinite(audio_duration) or abs(audio_duration - rendered_duration) > duration_tolerance:
                    raise RuntimeError(
                        "Die Laufzeit der TikTok-Audiospur stimmt nicht "
                        f"({audio_duration:.3f}s statt {rendered_duration:.3f}s)."
                    )
        if temporary.stat().st_size > max_output_bytes:
            raise RuntimeError("Die TikTok-Ausgabe überschreitet das Dateilimit.")

        durable_replace_with_lease(temporary, output)
        if subtitle_ass is not None and subtitle_ass != subtitle_source:
            subtitle_ass.unlink(missing_ok=True)
        return {
            "success": True,
            "output_path": str(output),
            "size_bytes": output.stat().st_size,
            "duration_seconds": round(rendered_duration, 3),
            "width": width,
            "height": height,
            "fps": 30,
            "audio": has_output_audio,
            "audio_layers": len(prepared_audio_layers),
            "segments": len(normalized),
        }
    except BaseException:
        if subtitle_ass is not None and "subtitle_source" in locals() and subtitle_ass != subtitle_source:
            try:
                subtitle_ass.unlink(missing_ok=True)
            except OSError:
                pass
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
        raise
