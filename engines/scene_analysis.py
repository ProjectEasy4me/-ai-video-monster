from __future__ import annotations

import asyncio
import math
import re
import stat
from pathlib import Path
from typing import Any

from engines.video_engine import _terminate_subprocess, probe_video

FFMPEG = "ffmpeg"
MAX_ANALYSIS_DURATION = 600.0
MAX_SCENES = 100
_TIMESTAMP = re.compile(r"\bpts_time:([0-9]+(?:\.[0-9]+)?)")


def _parse_scene_timestamps(log: str, duration: float, limit: int) -> list[float]:
    """Extract unique, in-range timestamps emitted by FFmpeg showinfo."""
    timestamps: list[float] = []
    previous = -1.0
    for match in _TIMESTAMP.finditer(log):
        timestamp = float(match.group(1))
        if not math.isfinite(timestamp) or not 0 <= timestamp < duration:
            continue
        if timestamp <= previous + 1e-6:
            continue
        timestamps.append(round(timestamp, 3))
        previous = timestamp
        if len(timestamps) >= limit:
            break
    return timestamps


async def _run_scene_detection(command: list[str], timeout: float) -> str:
    process = await asyncio.create_subprocess_exec(
        *command,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        _stdout, stderr = await asyncio.wait_for(
            process.communicate(), timeout=timeout
        )
    except asyncio.TimeoutError:
        await _terminate_subprocess(process)
        raise RuntimeError("Zeitlimit für die Szenen-Analyse überschritten")
    except asyncio.CancelledError:
        await _terminate_subprocess(process)
        raise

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
    if not math.isfinite(threshold) or not 0.05 <= threshold <= 0.95:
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
        FFMPEG, "-hide_banner", "-loglevel", "info",
        "-i", str(source),
        "-vf", f"select='gt(scene,{threshold_value})',showinfo",
        "-an", "-sn", "-dn",
        "-frames:v", str(max_scenes),
        "-fps_mode", "vfr",
        "-f", "null", "-",
    ]
    timeout = min(1800.0, max(60.0, duration * 3.0 + 30.0))
    log = await _run_scene_detection(command, timeout)
    scenes = _parse_scene_timestamps(log, duration, max_scenes)
    return {
        "duration_seconds": round(duration, 3),
        "threshold": float(threshold),
        "scene_count": len(scenes),
        "scene_changes_seconds": scenes,
        "analysis": "ffmpeg_scene_score",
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
    return "\n".join(lines)
