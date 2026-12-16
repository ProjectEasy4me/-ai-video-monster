from __future__ import annotations

import math
import os
import stat
import uuid
from pathlib import Path
from typing import Any

from engines.atomic_files import durable_replace
from engines.video_engine import (
    _run,
    _stream_duration_seconds,
    _verify_render_decode,
    probe_video,
)


MAX_TIMELINE_SCENES = 8
MAX_SCENE_SECONDS = 120.0
MAX_TIMELINE_SECONDS = 300.0
MIN_SCENE_SECONDS = 0.5


def _seconds(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} muss eine endliche Zahl sein")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} muss eine endliche Zahl sein") from exc
    if not math.isfinite(result):
        raise ValueError(f"{label} muss eine endliche Zahl sein")
    return result


def _time(value: float) -> str:
    return f"{value:.6f}".rstrip("0").rstrip(".") or "0"


def _regular_media(path: Path, label: str) -> Path:
    if path.is_symlink():
        raise ValueError(f"Symbolische Links sind als {label} nicht erlaubt")
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        raise FileNotFoundError(str(path))
    if not stat.S_ISREG(mode):
        raise ValueError(f"{label} muss eine reguläre Datei sein")
    return path.resolve()


async def render_timeline(
    scenes: list[dict[str, Any]],
    output_path: str | Path,
    *,
    width: int = 1080,
    height: int = 1920,
    fps: int = 30,
    crf: int = 19,
    transition_seconds: float = 0.5,
    encoder_preference: str = "software",
) -> dict[str, Any]:
    """Render a bounded, frame-normalized multi-scene timeline with real A/V crossfades.

    Each scene is {"path": ..., "duration_seconds": ...}. The first audio stream
    of every scene is crossfaded with the next scene's first audio stream.
    """
    if not isinstance(scenes, list) or not 2 <= len(scenes) <= MAX_TIMELINE_SCENES:
        raise ValueError(f"Eine Timeline benötigt 2 bis {MAX_TIMELINE_SCENES} Szenen")
    if any(type(value) is not int for value in (width, height, fps, crf)):
        raise ValueError("Auflösung, FPS und CRF müssen Ganzzahlen sein")
    if (width < 256 or height < 256 or width > 3840 or height > 3840
            or width % 2 or height % 2 or width * height > 8_294_400):
        raise ValueError("Ungültige Timeline-Auflösung")
    if not 1 <= fps <= 60 or not 16 <= crf <= 30:
        raise ValueError("Ungültige Timeline-FPS oder CRF")
    if encoder_preference != "software":
        raise ValueError("Multi-Szenen-Timeline benötigt aktuell den Software-Encoder")

    overlap = _seconds(transition_seconds, "Crossfade-Dauer")
    if not 0.05 <= overlap <= 5.0:
        raise ValueError("Crossfade-Dauer muss zwischen 0,05 und 5 Sekunden liegen")

    output_raw = Path(output_path)
    try:
        output_mode = output_raw.lstat().st_mode
    except FileNotFoundError:
        output_mode = None
    if output_mode is not None and stat.S_ISLNK(output_mode):
        raise ValueError("Symbolische Links sind als Timeline-Ausgabe nicht erlaubt")
    if output_mode is not None and not stat.S_ISREG(output_mode):
        raise ValueError("Timeline-Ausgabeziel muss eine reguläre Datei sein")
    output = output_raw.parent.resolve() / output_raw.name

    normalized: list[tuple[Path, float]] = []
    total = 0.0
    for index, scene in enumerate(scenes):
        if not isinstance(scene, dict) or set(scene) != {"path", "duration_seconds"}:
            raise ValueError(f"Szenenobjekt {index + 1} muss path und duration_seconds enthalten")
        raw_path = scene["path"]
        if not isinstance(raw_path, (str, Path)) or not str(raw_path).strip():
            raise ValueError(f"Ungültiger Medienpfad in Szene {index + 1}")
        source = _regular_media(Path(raw_path), f"Szene {index + 1}")
        if source == output:
            raise ValueError("Timeline-Ein- und Ausgabe dürfen nicht identisch sein")
        duration = _seconds(scene["duration_seconds"], f"Szenenlänge {index + 1}")
        if not MIN_SCENE_SECONDS <= duration <= MAX_SCENE_SECONDS:
            raise ValueError(f"Szenenlänge {index + 1} liegt außerhalb des sicheren Limits")
        metadata = await probe_video(source)
        videos = [
            stream for stream in metadata["streams"]
            if stream.get("codec_type") == "video"
            and not stream.get("disposition", {}).get("attached_pic", 0)
        ]
        audios = [stream for stream in metadata["streams"]
                  if stream.get("codec_type") == "audio"]
        if len(videos) != 1:
            raise ValueError(f"Szene {index + 1} benötigt genau einen echten Videostream")
        if not audios:
            raise ValueError(f"Audio fehlt in Szene {index + 1}")
        source_duration = _stream_duration_seconds(videos[0])
        if source_duration is None:
            try:
                source_duration = _seconds(metadata["format"]["duration"], "Quelldauer")
            except (KeyError, TypeError) as exc:
                raise ValueError(f"Quelldauer von Szene {index + 1} ist nicht prüfbar") from exc
        tolerance = max(0.1, 2.0 / fps)
        if duration > source_duration + tolerance:
            raise ValueError(f"Szenenlänge {index + 1} überschreitet die Quelldauer")
        audio_duration = _stream_duration_seconds(audios[0])
        audio_start = audios[0].get("start_time", "0")
        try:
            audio_start_value = _seconds(audio_start, "Audio-Startzeit")
        except ValueError as exc:
            raise ValueError(f"Audio-Startzeit in Szene {index + 1} ist ungültig") from exc
        if audio_duration is None or audio_start_value > tolerance or audio_duration + tolerance < duration:
            raise ValueError(f"Audio in Szene {index + 1} deckt die Szenenlänge nicht ab")
        normalized.append((source, duration))
        total += duration

    if overlap >= min(duration for _, duration in normalized) * 0.45:
        raise ValueError("Crossfade muss kürzer als 45 Prozent jeder Szenenlänge sein")
    expected_duration = total - overlap * (len(normalized) - 1)
    if expected_duration <= 0 or expected_duration > MAX_TIMELINE_SECONDS:
        raise ValueError("Gesamtdauer der Timeline liegt außerhalb des sicheren Limits")

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(
        output.stem + "." + uuid.uuid4().hex + ".processing" + output.suffix
    )
    command = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-filter_complex_threads", "2", "-threads", "2", "-y",
    ]
    for source, _ in normalized:
        command.extend(["-i", str(source)])

    graph: list[str] = []
    durations = [duration for _, duration in normalized]
    for index, duration in enumerate(durations):
        graph.append(
            f"[{index}:V:0]trim=duration={_time(duration)},"
            f"setpts=PTS-STARTPTS,fps={fps},"
            f"scale={width}:{height}:force_original_aspect_ratio=decrease:flags=lanczos,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=black,"
            f"setsar=1,format=yuv420p,settb=expr=1/{fps},setpts=N[v{index}]"
        )
        graph.append(
            f"[{index}:a:0]atrim=duration={_time(duration)},"
            "asetpts=PTS-STARTPTS,aresample=48000,"
            "aformat=sample_fmts=fltp:channel_layouts=stereo"
            f"[a{index}]"
        )

    current_video = "v0"
    elapsed = durations[0]
    for index in range(1, len(durations)):
        offset = elapsed - overlap
        next_label = f"vxf{index}"
        graph.append(
            f"[{current_video}][v{index}]xfade=transition=fade:"
            f"duration={_time(overlap)}:offset={_time(offset)}[{next_label}]"
        )
        current_video = next_label
        elapsed += durations[index] - overlap

    current_audio = "a0"
    for index in range(1, len(durations)):
        next_label = f"axf{index}"
        graph.append(
            f"[{current_audio}][a{index}]acrossfade=d={_time(overlap)}:"
            f"c1=tri:c2=tri[{next_label}]"
        )
        current_audio = next_label

    command.extend([
        "-filter_complex", ";".join(graph),
        "-map", f"[{current_video}]", "-map", f"[{current_audio}]",
        "-c:v", "libx264", "-preset", "fast", "-threads", "2",
        "-crf", str(crf), "-pix_fmt", "yuv420p",
        "-r", str(fps), "-fps_mode", "cfr",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
        "-t", _time(expected_duration), "-map_metadata", "-1",
        "-movflags", "+faststart", str(temporary),
    ])

    try:
        await _run(command, timeout=3600)
        mode = temporary.lstat().st_mode
        if not stat.S_ISREG(mode) or temporary.stat().st_size < 1024:
            raise RuntimeError("Timeline-Render erzeugte keine gültige Ausgabedatei")
        metadata = await probe_video(temporary)
        videos = [s for s in metadata["streams"] if s.get("codec_type") == "video"
                  and not s.get("disposition", {}).get("attached_pic", 0)]
        audios = [s for s in metadata["streams"] if s.get("codec_type") == "audio"]
        if len(videos) != 1 or len(audios) != 1:
            raise RuntimeError("Timeline-Ausgabe benötigt genau einen Video- und Audiostream")
        rendered_duration = _seconds(metadata["format"]["duration"], "Render-Dauer")
        tolerance = max(0.12, 2.0 / fps)
        if abs(rendered_duration - expected_duration) > tolerance:
            raise RuntimeError("Timeline-Ausgabedauer weicht von der geplanten Überlappung ab")
        if (videos[0].get("width"), videos[0].get("height")) != (width, height):
            raise RuntimeError("Timeline-Ausgabe hat eine falsche Auflösung")
        if videos[0].get("avg_frame_rate") != f"{fps}/1":
            raise RuntimeError("Timeline-Ausgabe hat eine falsche Bildrate")
        video_start = _seconds(videos[0].get("start_time", "0"), "Video-Startzeit")
        audio_start = _seconds(audios[0].get("start_time", "0"), "Audio-Startzeit")
        video_duration = _stream_duration_seconds(videos[0])
        audio_duration = _stream_duration_seconds(audios[0])
        if video_duration is None or audio_duration is None:
            raise RuntimeError("Timeline-Streams enthalten keine prüfbaren Zeitstempel")
        if abs(video_start - audio_start) > tolerance or abs(
            (video_start + video_duration) - (audio_start + audio_duration)
        ) > tolerance:
            raise RuntimeError("Timeline-Audio und Video sind zeitlich nicht synchron")
        if audios[0].get("sample_rate") != "48000":
            raise RuntimeError("Timeline-Audio hat nicht 48000 Hz")
        await _verify_render_decode(temporary)
        durable_replace(temporary, output)
        return {
            "success": True,
            "output_path": str(output),
            "size_bytes": output.stat().st_size,
            "duration_seconds": rendered_duration,
            "scene_count": len(normalized),
            "transition_count": len(normalized) - 1,
            "transition_seconds": overlap,
            "encoder": "libx264",
            "metadata": metadata,
        }
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
