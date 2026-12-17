from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
import stat
import sys
import uuid
from fractions import Fraction
from pathlib import Path
from engines.atomic_files import durable_replace_with_lease
from engines.ffmpeg_resources import ffmpeg_process_slot
from engines.process_control import terminate_process_tree
from typing import Any


FFMPEG = "ffmpeg"
FFPROBE = "ffprobe"

# Bound captured native-tool output before handing it to JSON parsers or callers.
MAX_PROCESS_STDOUT_BYTES = 16 * 1024 * 1024
MAX_PROCESS_STDERR_BYTES = 8 * 1024 * 1024
MAX_COMMAND_ARGUMENTS = 512
MAX_COMMAND_ARGUMENT_BYTES = 64 * 1024
MAX_COMMAND_TOTAL_BYTES = 256 * 1024
MAX_JSON_NESTING_DEPTH = 128

logger = logging.getLogger(__name__)


def _finite_numeric_parameter(value: Any, name: str) -> float:
    """Normalize public numeric settings without leaking int-to-float overflow."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} muss eine endliche Zahl sein")
    try:
        number = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"{name} muss eine endliche Zahl sein") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} muss eine endliche Zahl sein")
    return number


def _json_exceeds_nesting_limit(payload: str, limit: int = MAX_JSON_NESTING_DEPTH) -> bool:
    """Bound JSON structural depth without being confused by braces in strings."""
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
            if depth > limit:
                return True
        elif character in "]}":
            depth -= 1
    return False

# Nur vollständige, vom Prompt-Parser erzeugte Filter sind erlaubt.
# Präfix-Freigaben wären zu weit: Sie könnten unbekannte FFmpeg-Optionen
# oder zusätzliche Parameter durchreichen.
ALLOWED_VIDEO = (
    "eq=brightness=0.08",
    "eq=brightness=-0.08",
    "eq=contrast=0.85",
    "eq=contrast=1.20",
    "eq=saturation=1.25",
    "eq=saturation=0.75",
    "eq=contrast=1.15:saturation=1.12",
    "eq=contrast=1.18:saturation=1.16",
    "hue=s=0",
    "hflip",
    "reverse",
    "vflip",
    "transpose=1",
    "transpose=2",
    "colorchannelmixer=.393:.769:.189:0:.349:.686:.168:0:.272:.534:.131",
    *(f"VIDEO_FADE_IN_{seconds}S" for seconds in range(1, 6)),
    *(f"VIDEO_FADE_OUT_{seconds}S" for seconds in range(1, 6)),
    "unsharp=5:5:0.8:3:3:0",
    "gblur=sigma=2",
    "vignette",
    "colorbalance=rs=0.08:gs=0.02:bs=-0.08:rm=0.06:gm=0.01:bm=-0.06",
    "colorbalance=rs=0.08:gs=0.01:bs=-0.08:rm=0.05:gm=0.00:bm=-0.05",
    "colorbalance=rs=-0.06:gs=0.00:bs=0.08:rm=-0.04:gm=0.00:bm=0.05",
    "drawbox=x=0:y=0:w=iw:h=ih*0.10:color=black:t=fill",
    "drawbox=x=0:y=ih*0.90:w=iw:h=ih*0.10:color=black:t=fill",
)

ALLOWED_AUDIO = (
    "areverse",
    *(f"AUDIO_FADE_IN_{seconds}S" for seconds in range(1, 6)),
    *(f"AUDIO_FADE_OUT_{seconds}S" for seconds in range(1, 6)),
    "loudnorm=I=-16:TP=-1.5:LRA=11",
    "bass=g=4.5:f=100:width_type=q:width=1",
    "bass=g=-4:f=100:width_type=q:width=1",
    "treble=g=3:f=4000:width_type=q:width=1",
    "treble=g=-3:f=4000:width_type=q:width=1",
    "highpass=f=90",
    "treble=g=2.5:f=3500:width_type=q:width=1",
    "afftdn=nf=-25:tn=1",
    "aecho=0.8:0.88:60:0.4",
)



async def _terminate_subprocess(process, grace_seconds: float = 5) -> None:
    """Stop the complete FFmpeg/ffprobe process group and reap its leader."""
    await terminate_process_tree(process, grace_seconds=grace_seconds)


async def _run_unlocked(command: list[str], timeout: int = 1800) -> str:
    # Validate the execution contract before spawning a native process. In
    # particular bool is an int in Python, and NaN bypasses ordinary bounds.
    try:
        timeout_value = float(timeout)
    except (OverflowError, TypeError, ValueError):
        timeout_value = math.nan
    if (isinstance(timeout, bool) or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout_value) or not 0 < timeout_value <= 3600):
        raise ValueError("FFmpeg-Zeitlimit muss endlich zwischen 0 und 3600 Sekunden liegen")
    timeout = timeout_value
    if (not isinstance(command, (list, tuple)) or not command
            or any(not isinstance(argument, str) or not argument or "\x00" in argument
                   for argument in command)):
        raise ValueError("FFmpeg-Prozessargumente müssen eine nichtleere Stringliste ohne NUL sein")
    if len(command) > MAX_COMMAND_ARGUMENTS:
        raise ValueError("FFmpeg-Prozessargumente überschreiten das 512-Argument-Limit")
    try:
        argument_sizes = [len(argument.encode("utf-8")) for argument in command]
    except UnicodeEncodeError as exc:
        raise ValueError("FFmpeg-Prozessargumente müssen gültiges UTF-8 enthalten") from exc
    if any(size > MAX_COMMAND_ARGUMENT_BYTES for size in argument_sizes):
        raise ValueError("Ein FFmpeg-Prozessargument überschreitet das 64-KiB-Limit")
    if sum(argument_sizes) > MAX_COMMAND_TOTAL_BYTES:
        raise ValueError("FFmpeg-Prozessargumente überschreiten das Gesamtlimit von 256 KiB")
    started_at = asyncio.get_running_loop().time()
    process = await asyncio.create_subprocess_exec(
        *command,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=(os.name == "posix"),
    )

    async def read_bounded(reader, limit: int, stream_name: str) -> bytes:
        chunks: list[bytes] = []
        total = 0
        while True:
            # Read at most one byte beyond the limit; never accumulate an
            # unbounded native-tool pipe in communicate() before checking it.
            chunk = await reader.read(min(64 * 1024, limit - total + 1))
            if not chunk:
                return b"".join(chunks)
            total += len(chunk)
            if total > limit:
                raise RuntimeError(
                    f"FFmpeg/ffprobe {stream_name} überschreitet das "
                    f"{limit // (1024 * 1024)}-MiB-Ausgabelimit"
                )
            chunks.append(chunk)

    stdout_reader, stderr_reader = getattr(process, "stdout", None), getattr(process, "stderr", None)
    if stdout_reader is None or stderr_reader is None:
        # Compatibility for lightweight process adapters; real asyncio
        # subprocesses created above always expose bounded StreamReaders.
        try:
            stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=timeout)
        except asyncio.TimeoutError:
            await _terminate_subprocess(process)
            raise RuntimeError("Rendering-Zeitlimit überschritten")
        except asyncio.CancelledError:
            await _terminate_subprocess(process)
            raise
        except BaseException:
            await _terminate_subprocess(process)
            raise
        # DEVNULL and some compatibility process adapters legitimately
        # report None for an un-captured stream; normalize it before enforcing
        # byte limits, while rejecting unexpected non-byte payloads.
        stdout = b"" if stdout is None else stdout
        stderr = b"" if stderr is None else stderr
        if not isinstance(stdout, bytes) or not isinstance(stderr, bytes):
            raise RuntimeError("FFmpeg/ffprobe lieferte ungültige Prozessausgabedaten")
        if len(stdout) > MAX_PROCESS_STDOUT_BYTES:
            raise RuntimeError("FFmpeg/ffprobe stdout überschreitet das 16-MiB-Ausgabelimit")
        if len(stderr) > MAX_PROCESS_STDERR_BYTES:
            raise RuntimeError("FFmpeg/ffprobe stderr überschreitet das 8-MiB-Ausgabelimit")
    else:
        readers = [
            asyncio.create_task(read_bounded(stdout_reader, MAX_PROCESS_STDOUT_BYTES, "stdout")),
            asyncio.create_task(read_bounded(stderr_reader, MAX_PROCESS_STDERR_BYTES, "stderr")),
        ]
        try:
            done, _ = await asyncio.wait(
                readers, timeout=timeout, return_when=asyncio.FIRST_EXCEPTION
            )
            # Surface the reader's original error (notably output-limit
            # violations) before treating a pending sibling as a timeout.
            for task in done:
                if not task.cancelled() and task.exception() is not None:
                    task.result()
            if len(done) != len(readers):
                # A clean EOF on one pipe must not mask a stalled sibling.
                raise asyncio.TimeoutError
            # Output-limit exceptions wake FIRST_EXCEPTION immediately.
            for task in done:
                task.result()
            stdout, stderr = await asyncio.gather(*readers)
            # Native tools may close both pipes but leave the process alive;
            # bound the final wait by the original command timeout.
            remaining = timeout - (asyncio.get_running_loop().time() - started_at)
            if remaining <= 0:
                raise asyncio.TimeoutError
            await asyncio.wait_for(process.wait(), timeout=remaining)
        except asyncio.TimeoutError:
            await _terminate_subprocess(process)
            for task in readers:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*readers, return_exceptions=True)
            raise RuntimeError("Rendering-Zeitlimit überschritten")
        except asyncio.CancelledError:
            await _terminate_subprocess(process)
            for task in readers:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*readers, return_exceptions=True)
            raise
        except BaseException:
            await _terminate_subprocess(process)
            for task in readers:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*readers, return_exceptions=True)
            raise

    if process.returncode != 0:
        raise RuntimeError(
            stderr.decode("utf-8", errors="replace")[-4000:]
        )

    return stdout.decode("utf-8", errors="replace")


async def _run(command: list[str], timeout: int = 1800) -> str:
    """Run one FFmpeg/ffprobe child within the shared process budget."""
    async with ffmpeg_process_slot():
        return await _run_unlocked(command, timeout)


async def probe_video(path: str | Path) -> dict[str, Any]:
    raw_source = Path(path)
    if raw_source.is_symlink():
        raise ValueError("Symbolische Links sind als Medienquelle nicht erlaubt")
    try:
        mode = raw_source.lstat().st_mode
    except FileNotFoundError:
        raise FileNotFoundError(str(raw_source))
    if not stat.S_ISREG(mode):
        raise ValueError("Medienquelle muss eine reguläre Datei sein")
    source = raw_source.resolve()

    result = await _run([
        FFPROBE, "-v", "error",
        "-show_entries",
        "format=duration,size,format_name:"
        "stream=index,codec_type,codec_name,width,height,pix_fmt,"
        "avg_frame_rate,r_frame_rate,bit_rate,duration,duration_ts,time_base,"
        "start_time,start_pts,sample_rate,channels,channel_layout:stream_disposition=attached_pic",
        "-of", "json", str(source),
    ], timeout=60)

    if not isinstance(result, str) or _json_exceeds_nesting_limit(result):
        raise RuntimeError("FFprobe lieferte ungültige Metadaten")
    try:
        metadata = json.loads(result)
    except (TypeError, json.JSONDecodeError, RecursionError) as exc:
        raise RuntimeError("FFprobe lieferte ungültige Metadaten") from exc
    if not isinstance(metadata, dict) or not isinstance(metadata.get("streams"), list):
        raise RuntimeError("FFprobe-Metadaten haben ein ungültiges Format")
    if "format" in metadata and not isinstance(metadata["format"], dict):
        raise RuntimeError("FFprobe-Formatmetadaten sind ungültig")
    if any(not isinstance(stream, dict) for stream in metadata["streams"]):
        raise RuntimeError("FFprobe-Streammetadaten sind ungültig")
    for stream in metadata["streams"]:
        disposition = stream.get("disposition", {})
        if not isinstance(disposition, dict):
            raise RuntimeError("FFprobe-Streamdisposition ist ungültig")
        attached_pic = disposition.get("attached_pic", 0)
        if type(attached_pic) is not int or attached_pic not in (0, 1):
            raise RuntimeError("FFprobe-Cover-Art-Disposition ist ungültig")
    if any(
        "codec_type" in stream and not isinstance(stream["codec_type"], str)
        for stream in metadata["streams"]
    ):
        raise RuntimeError("FFprobe-Streamtypen sind ungültig")

    media_format = metadata.get("format", {})
    if "duration" in media_format:
        try:
            raw_duration = media_format["duration"]
            if isinstance(raw_duration, bool):
                raise ValueError("boolean duration")
            duration = float(raw_duration)
        except (OverflowError, TypeError, ValueError) as exc:
            raise RuntimeError("FFprobe-Videodauer ist ungültig") from exc
        if not math.isfinite(duration) or duration < 0:
            raise RuntimeError("FFprobe-Videodauer ist ungültig")
    if "size" in media_format:
        try:
            raw_size = media_format["size"]
            if isinstance(raw_size, bool):
                raise ValueError("boolean size")
            size_number = float(raw_size)
            if not math.isfinite(size_number) or not size_number.is_integer():
                raise ValueError("non-integer size")
            size = int(size_number)
        except (OverflowError, TypeError, ValueError) as exc:
            raise RuntimeError("FFprobe-Dateigröße ist ungültig") from exc
        if size < 0:
            raise RuntimeError("FFprobe-Dateigröße ist ungültig")
    for stream in metadata["streams"]:
        if "time_base" in stream:
            raw_time_base = stream["time_base"]
            if not isinstance(raw_time_base, str) or not raw_time_base or len(raw_time_base) > 64:
                raise RuntimeError("FFprobe-Timebase ist ungültig")
            try:
                parsed_time_base = Fraction(raw_time_base)
            except (TypeError, ValueError, ZeroDivisionError, OverflowError) as exc:
                raise RuntimeError("FFprobe-Timebase ist ungültig") from exc
            if parsed_time_base <= 0:
                raise RuntimeError("FFprobe-Timebase muss positiv sein")
        if "start_time" in stream:
            raw_start_time = stream["start_time"]
            try:
                if isinstance(raw_start_time, bool):
                    raise ValueError("boolean stream start time")
                start_time = float(raw_start_time)
            except (OverflowError, TypeError, ValueError) as exc:
                raise RuntimeError("Ungültige FFprobe-Startzeit (Streamstartzeit)") from exc
            if not math.isfinite(start_time):
                raise RuntimeError("Ungültige FFprobe-Startzeit (Streamstartzeit)")
        if stream.get("codec_type") == "video" and "pix_fmt" in stream:
            if not isinstance(stream["pix_fmt"], str) or not stream["pix_fmt"]:
                raise RuntimeError("FFprobe-Video-Pixelformat ist ungültig")
        if stream.get("codec_type") == "video" and "avg_frame_rate" in stream:
            raw_rate = stream["avg_frame_rate"]
            # FFprobe uses 0/0 to mean that the source rate is unavailable.
            if raw_rate != "0/0":
                if isinstance(raw_rate, bool) or not isinstance(
                    raw_rate, (str, int, float)
                ):
                    raise RuntimeError("FFprobe-Video-Bildrate ist ungültig")
                try:
                    frame_rate = float(Fraction(str(raw_rate)))
                except (ValueError, ZeroDivisionError, OverflowError) as exc:
                    raise RuntimeError("FFprobe-Video-Bildrate ist ungültig") from exc
                if not math.isfinite(frame_rate) or not 0 < frame_rate <= 1000:
                    raise RuntimeError("FFprobe-Video-Bildrate ist ungültig")
        for dimension in ("width", "height"):
            if dimension in stream and (
                type(stream[dimension]) is not int or stream[dimension] <= 0
            ):
                raise RuntimeError("FFprobe-Streamabmessungen sind ungültig")
        if stream.get("codec_type") == "audio":
            if "sample_rate" in stream:
                try:
                    raw_sample_rate = stream["sample_rate"]
                    if isinstance(raw_sample_rate, bool):
                        raise ValueError("boolean sample rate")
                    sample_rate = int(raw_sample_rate)
                    if str(sample_rate) != str(raw_sample_rate) or sample_rate <= 0:
                        raise ValueError("invalid sample rate")
                except (OverflowError, TypeError, ValueError) as exc:
                    raise RuntimeError("FFprobe-Audio-Samplerate ist ungültig") from exc
            if "channels" in stream and (
                type(stream["channels"]) is not int or stream["channels"] <= 0
            ):
                raise RuntimeError("FFprobe-Audio-Kanalzahl ist ungültig")
            if "channel_layout" in stream and not isinstance(stream["channel_layout"], str):
                raise RuntimeError("FFprobe-Audio-Kanallayout ist ungültig")
    return metadata




def _stream_duration_seconds(stream: dict[str, Any]) -> float | None:
    """Prefer exact duration ticks; use decimal duration only as a fallback."""
    if not isinstance(stream, dict):
        return None
    raw_ticks = stream.get("duration_ts")
    raw_time_base = stream.get("time_base")
    if (not isinstance(raw_ticks, bool) and raw_ticks is not None
            and not isinstance(raw_time_base, bool) and raw_time_base is not None):
        try:
            if isinstance(raw_ticks, int):
                ticks = raw_ticks
            elif isinstance(raw_ticks, str) and raw_ticks.isdecimal():
                ticks = int(raw_ticks)
            else:
                ticks = 0
            if ticks > 0:
                exact_duration = float(ticks * Fraction(str(raw_time_base)))
                if math.isfinite(exact_duration) and exact_duration > 0:
                    return exact_duration
        except (TypeError, ValueError, ZeroDivisionError, OverflowError):
            # Some containers expose a useful decimal duration but omit or
            # corrupt their tick metadata. Preserve that safe fallback.
            pass
    raw_duration = stream.get("duration")
    if raw_duration is None or isinstance(raw_duration, bool):
        return None
    try:
        duration = float(raw_duration)
    except (TypeError, ValueError, OverflowError):
        return None
    return duration if math.isfinite(duration) and duration > 0 else None


def _stream_start_seconds(
    stream: dict[str, Any], *, default: float | None = None
) -> float | None:
    """Read a stream start timestamp, preferring FFprobe's exact PTS/time-base pair."""
    if not isinstance(stream, dict):
        return default
    raw_start = stream.get("start_time")
    if raw_start is not None:
        try:
            if isinstance(raw_start, bool):
                raise ValueError("boolean stream start time")
            value = float(raw_start)
        except (TypeError, ValueError, OverflowError) as exc:
            raise RuntimeError("Ungültige FFprobe-Startzeit (Streamstartzeit)") from exc
        if not math.isfinite(value):
            raise RuntimeError("Ungültige FFprobe-Startzeit (Streamstartzeit)")
        return value

    raw_pts = stream.get("start_pts")
    raw_time_base = stream.get("time_base")
    if raw_pts is None and raw_time_base is None:
        return default
    if (isinstance(raw_pts, bool) or raw_pts is None
            or isinstance(raw_time_base, bool) or raw_time_base is None):
        raise RuntimeError("FFprobe-Startzeit oder Timebase ist unvollständig")
    try:
        if type(raw_pts) is int:
            ticks = raw_pts
        elif isinstance(raw_pts, str) and re.fullmatch(r"-?\d+", raw_pts):
            ticks = int(raw_pts)
        else:
            raise ValueError("invalid start PTS")
        value = float(ticks * Fraction(str(raw_time_base)))
    except (TypeError, ValueError, ZeroDivisionError, OverflowError) as exc:
        raise RuntimeError("FFprobe-Startzeit oder Timebase ist ungültig") from exc
    if not math.isfinite(value):
        raise RuntimeError("FFprobe-Startzeit oder Timebase ist ungültig")
    return value


def _validate_audio_video_start_sync(
    video_streams: list[dict[str, Any]],
    audio_streams: list[dict[str, Any]],
    tolerance: float,
) -> None:
    """Validate timestamp metadata without rejecting intentional per-track offsets.

    Separate audio tracks may legitimately begin at different presentation times.
    Their end times are checked against the video timeline during render validation.
    """
    if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)):
        raise ValueError("A/V-Synchronisationstoleranz ist ungültig")
    try:
        tolerance = float(tolerance)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError("A/V-Synchronisationstoleranz ist ungültig") from exc
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("A/V-Synchronisationstoleranz ist ungültig")
    if not video_streams:
        return
    starts = [_stream_start_seconds(video_streams[0], default=None)]
    starts.extend(_stream_start_seconds(stream, default=None) for stream in audio_streams)
    if all(value is None for value in starts):
        return
    if any(value is None for value in starts):
        raise RuntimeError(
            "A/V-Startzeit fehlt für eine der Ausgabespuren; Synchronisation nicht prüfbar"
        )

    # Later audio starts are valid (music cues / voice-over), but they must
    # remain inside the video's presentation window.
    video_start = starts[0]
    video_duration = _stream_duration_seconds(video_streams[0])
    video_end = (
        video_start + video_duration if video_start is not None
        and video_duration is not None else None
    )
    for audio_start in starts[1:]:
        if video_start is not None and audio_start < video_start - tolerance:
            raise RuntimeError("Audio-Ausgabespur beginnt vor der Video-Zeitachse")
        if video_end is not None and audio_start > video_end + tolerance:
            raise RuntimeError("Audio-Ausgabespur beginnt nach dem Videoende")


async def _verify_render_decode(path: str | Path) -> None:
    """Decode every output stream before publishing the rendered artifact.

    ffprobe validates container metadata, but it does not prove that every
    encoded packet can be decoded. FFmpeg's error-exit flags make corrupt
    frames/packets fail the render before the atomic publication step.
    """
    source = Path(path)
    if source.is_symlink() or not source.is_file():
        raise RuntimeError("Render-Ausgabe ist keine reguläre Videodatei")
    await _run([
        FFMPEG,
        "-nostdin",
        "-hide_banner",
        "-loglevel", "error",
        "-xerror",
        "-err_detect", "explode",
        "-i", str(source),
        "-map", "0:V:0",
        "-map", "0:a?",
        "-f", "null",
        "-",
    ], timeout=1800)


def _hardware_video_bitrate_mbps(
    width: int, height: int, fps: int, crf: int
) -> int:
    """Approximate x264 CRF bitrate while scaling for pixels and frame rate.

    The reference point is 1080x1920 at 30 fps. Hardware encoders do not
    implement x264 CRF, so this is a bounded target rather than a quality
    equivalence guarantee; real-device benchmarks remain authoritative.
    """
    pixel_scale = (width * height) / (1080 * 1920)
    frame_scale = fps / 30
    quality_scale = 2 ** ((19 - crf) / 6)
    return max(1, min(30, round(10 * pixel_scale * frame_scale * quality_scale)))


def _build_command(
    source: Path,
    temporary: Path,
    filters: list[str],
    audio_filters: list[str],
    width: int,
    height: int,
    fps: int,
    speed: float,
    remove_audio: bool,
    encoder: str,
    crf: int,
    trim_start_seconds: float,
    trim_duration_seconds: float | None,
) -> list[str]:

    command = [
        FFMPEG,
        "-nostdin",
        "-hide_banner",
        "-loglevel", "error",
        # Bound libavfilter worker fan-out on memory-constrained Android devices.
        "-filter_threads", "2",
        # Cap input decoder fan-out as well as filter workers on small devices.
        "-threads:v:0", "2",
        "-y",
    ]

    # Seeking and duration are input options: trim the source timeline first,
    # then let setpts/atempo change the duration of the selected segment.
    if trim_start_seconds > 0:
        command.extend(["-ss", f"{trim_start_seconds:.3f}".rstrip("0").rstrip(".")])
    if trim_duration_seconds is not None:
        command.extend(["-t", f"{trim_duration_seconds:.3f}".rstrip("0").rstrip(".")])
    command.extend(["-i", str(source)])

    # Uppercase V excludes attached-picture streams (e.g. MP4 cover art),
    # which FFmpeg's lowercase v selector may otherwise choose as the first video.
    command.extend([
        "-map", "0:V:0",
        "-vf", ",".join(filters),
    ])

    if encoder == "h264_mediacodec":
        # MediaCodec unterstützt kein x264-CRF. Nähern wir die festen
        # Qualitätsprofile deshalb über eine CRF-basierte Bitrate an.
        hardware_bitrate = _hardware_video_bitrate_mbps(
            width, height, fps, crf
        )
        command.extend([
            "-c:v", "h264_mediacodec",
            "-b:v", f"{hardware_bitrate}M",
            "-g", str(fps),
            "-pix_fmt", "yuv420p",
        ])
    else:
        command.extend([
            "-c:v", "libx264",
            "-threads", "2",
            "-preset", "fast",
            "-crf", str(crf),
            "-profile:v", "high",
            "-pix_fmt", "yuv420p",
        ])

    command.extend(["-fps_mode", "cfr"])

    if remove_audio:
        command.append("-an")
    else:
        command.extend(["-map", "0:a?"])

        # _build_command wird beim Hardware-Fallback erneut aufgerufen.
        # Die Eingabeliste darf dabei nicht durch atempo-Filter anwachsen.
        effective_audio_filters = list(audio_filters)
        if speed != 1.0:
            remaining = speed
            tempo_filters = []
            while remaining < 0.5:
                tempo_filters.append("atempo=0.5")
                remaining /= 0.5
            while remaining > 2.0:
                tempo_filters.append("atempo=2.0")
                remaining /= 2.0
            if abs(remaining - 1.0) > 1e-9:
                tempo_filters.append(f"atempo={remaining:.6f}".rstrip("0").rstrip("."))
            effective_audio_filters[0:0] = tempo_filters

        # Compensate timestamp drift after tempo/effect processing instead of
        # allowing long renders to accumulate audible A/V desynchronization.
        effective_audio_filters.append("aresample=async=1")
        command.extend(["-af", ",".join(effective_audio_filters)])

        command.extend([
            "-c:a", "aac",
            "-b:a", "192k",
            "-ar", "48000",
        ])

    command.extend([
        "-map_metadata", "0",
        "-movflags", "+faststart",
        str(temporary),
    ])

    return command


async def render_video(
    input_path: str | Path,
    output_path: str | Path,
    width: int = 1080,
    height: int = 1920,
    fps: int = 30,
    crf: int = 19,
    video_filters: list[str] | None = None,
    audio_filters: list[str] | None = None,
    speed: float = 1.0,
    remove_audio: bool = False,
    expected_audio: bool | None = None,
    trim_start_seconds: float = 0.0,
    trim_end_seconds: float | None = None,
    fit_mode: str = "crop",
    pad_color: str = "black",
    encoder_preference: str = "auto",
) -> dict[str, Any]:

    raw_source = Path(input_path)
    raw_output = Path(output_path)
    if raw_source.is_symlink():
        raise ValueError("Symbolische Links sind als Eingabe nicht erlaubt")
    try:
        source_mode = raw_source.lstat().st_mode
    except FileNotFoundError:
        raise FileNotFoundError(str(raw_source))
    if not stat.S_ISREG(source_mode):
        raise ValueError("Eingabe muss eine reguläre Videodatei sein")
    try:
        output_mode = raw_output.lstat().st_mode
    except FileNotFoundError:
        output_mode = None
    if output_mode is not None and stat.S_ISLNK(output_mode):
        raise ValueError("Symbolische Links sind als Ausgabe nicht erlaubt")
    if output_mode is not None and not stat.S_ISREG(output_mode):
        raise ValueError("Ausgabeziel muss eine reguläre Datei sein")

    source = raw_source.resolve()
    # Resolve only the parent directory, never the leaf: a concurrent symlink
    # swap at the output name must be replaced as a directory entry, not followed
    # to an attacker-selected target.
    output = raw_output.parent.resolve() / raw_output.name

    if source == output:
        raise ValueError("Ein- und Ausgabe dürfen nicht identisch sein")

    # Exakte Typen verhindern boolesche Werte (True == 1) und Floats
    # in Parametern, die als ganzzahlige Encoder-Optionen gedacht sind.
    integer_settings = (width, height, fps, crf)
    if any(type(value) is not int for value in integer_settings):
        raise ValueError("Auflösung, FPS und CRF müssen Ganzzahlen sein")
    if (
        width < 256
        or height < 256
        or width > 7680
        or height > 7680
        or width % 2
        or height % 2
        or width * height > 33_177_600
    ):
        raise ValueError("Ungültige Videoauflösung")
    if type(remove_audio) is not bool:
        raise ValueError("remove_audio muss ein boolescher Wert sein")
    if expected_audio is not None and type(expected_audio) is not bool:
        raise ValueError("expected_audio muss bool oder None sein")
    if remove_audio and expected_audio is True:
        raise ValueError("expected_audio=True widerspricht remove_audio=True")
    if expected_audio is False and audio_filters and not remove_audio:
        raise ValueError("Audiofilter widersprechen expected_audio=False ohne remove_audio=True")
    if fit_mode not in ("crop", "fit"):
        raise ValueError("fit_mode muss crop oder fit sein")
    if pad_color not in ("black", "white", "gray"):
        raise ValueError("pad_color ist nicht erlaubt")
    if encoder_preference not in ("auto", "hardware", "software"):
        raise ValueError("encoder_preference muss auto, hardware oder software sein")

    if not 1 <= fps <= 60 or not 16 <= crf <= 30:
        raise ValueError("Ungültige FPS- oder CRF-Einstellung")

    speed = _finite_numeric_parameter(speed, "Geschwindigkeit")
    trim_start_seconds = _finite_numeric_parameter(
        trim_start_seconds, "Startzeitpunkt für den Schnitt"
    )
    if trim_end_seconds is not None:
        trim_end_seconds = _finite_numeric_parameter(
            trim_end_seconds, "Endzeitpunkt für den Schnitt"
        )
    if not 0.1 <= speed <= 4.0:
        raise ValueError("Geschwindigkeit außerhalb des Limits")
    if not 0 <= trim_start_seconds <= 600:
        raise ValueError("Ungültiger Startzeitpunkt für den Schnitt")
    if trim_end_seconds is not None and (
        trim_end_seconds <= trim_start_seconds or trim_end_seconds > 600
    ):
        raise ValueError("Ungültiger Endzeitpunkt für den Schnitt")

    # Require the documented container type rather than silently iterating
    # strings/tuples into filter fragments; reject before creating output dirs.
    if video_filters is not None and not isinstance(video_filters, list):
        raise ValueError("video_filters muss eine Liste sein")
    if audio_filters is not None and not isinstance(audio_filters, list):
        raise ValueError("audio_filters muss eine Liste sein")
    vf = list(video_filters or [])
    af = list(audio_filters or [])

    # Filtergraph-Steuerzeichen duerfen nicht aus Benutzereingaben stammen.
    # FFmpeg nutzt Kommas, Semikolons und Klammern zur Filterverkettung.
    def is_safe_filter(value: str, allowed: tuple[str, ...]) -> bool:
        if not isinstance(value, str) or not value:
            return False
        forbidden = (",", ";", "[", "]", "\r", "\n", chr(0))
        if any(char in value for char in forbidden):
            return False
        if value in allowed:
            return True
        if allowed is ALLOWED_AUDIO and value.startswith("volume="):
            match = re.fullmatch(r"volume=(0|[01](?:\.\d+)?|2(?:\.0+)?)", value)
            if not match:
                return False
            try:
                volume = float(match.group(1))
            except ValueError:
                return False
            return math.isfinite(volume) and 0.0 <= volume <= 2.0
        return False

    if any(not is_safe_filter(value, ALLOWED_VIDEO) for value in vf):
        raise ValueError("Nicht erlaubter Videoeffekt")

    if any(not is_safe_filter(value, ALLOWED_AUDIO) for value in af):
        raise ValueError("Nicht erlaubter Audioeffekt")

    output.parent.mkdir(parents=True, exist_ok=True)
    # The leaf was checked above; do not re-stat it here. Publication uses
    # os.replace on the directory entry, so a post-check symlink swap is replaced
    # atomically rather than followed. Rechecking would reopen a TOCTOU window.

    # Jede Render-Instanz bekommt eine eigene temporäre Datei. So können
    # parallele Jobs mit gleichem Ziel sich nicht gegenseitig überschreiben.
    temporary = output.with_name(
        output.stem + "." + uuid.uuid4().hex + ".processing" + output.suffix
    )

    trim_duration = (
        trim_end_seconds - trim_start_seconds
        if trim_end_seconds is not None else None
    )

    # Fade-out braucht die tatsächliche Medienlänge. Die Prompt-Engine
    # liefert deshalb nur feste Marker, niemals frei zusammengesetzte Filter.
    fade_markers = [
        item for item in (*vf, *af)
        if re.fullmatch(r"(?:VIDEO|AUDIO)_FADE_(?:IN|OUT)_[1-5]S", item)
    ]
    expected_output_duration = None
    needs_source_duration = (
        bool(fade_markers)
        or speed != 1.0
        or trim_start_seconds > 0
        or trim_end_seconds is not None
    )
    if needs_source_duration:
        source_metadata = await probe_video(source)
        try:
            source_duration = float(source_metadata["format"]["duration"])
        except (KeyError, TypeError, ValueError) as exc:
            message = (
                "Videodauer für Fade-out nicht ermittelbar"
                if fade_markers else
                "Videodauer für Schnitt oder Zeitänderung nicht ermittelbar"
            )
            raise ValueError(message) from exc
        if not math.isfinite(source_duration) or source_duration <= 0:
            message = (
                "Ungültige Videodauer für Fade-out"
                if fade_markers else
                "Ungültige Quelldauer für Schnitt oder Zeitänderung"
            )
            raise ValueError(message)
        effective_duration = max(0.0, source_duration - trim_start_seconds)
        if trim_duration is not None:
            effective_duration = min(effective_duration, trim_duration)
        if effective_duration <= 0:
            raise ValueError("Schnittbereich liegt außerhalb des Videos")
        expected_output_duration = effective_duration / speed

    if fade_markers:
        # Fade-Zeit liegt auf der Ausgabe-Timeline (Geschwindigkeit inklusive).
        output_duration = expected_output_duration

        def resolve_fade(marker: str, prefix: str, filter_name: str) -> str:
            match = re.fullmatch(rf"{prefix}_FADE_(IN|OUT)_([1-5])S", marker)
            if not match:
                return marker
            direction, seconds = match.groups()
            fade_duration = min(float(seconds), output_duration)
            fade_start = 0.0 if direction == "IN" else max(0.0, output_duration - fade_duration)
            start_text = f"{fade_start:.3f}".rstrip("0").rstrip(".") or "0"
            duration_text = f"{fade_duration:.3f}".rstrip("0").rstrip(".") or "0"
            return f"{filter_name}=t={direction.lower()}:st={start_text}:d={duration_text}"

        vf = [resolve_fade(item, "VIDEO", "fade") for item in vf]
        af = [resolve_fade(item, "AUDIO", "afade") for item in af]

    # Rotationsfilter müssen vor Skalierung und Crop laufen, damit
    # Quer-/Hochformat nach der Drehung korrekt zugeschnitten wird.
    rotation_filters = [
        item for item in vf if item.startswith("transpose=")
    ]
    remaining_filters = [
        item for item in vf if not item.startswith("transpose=")
    ]
    if fit_mode == "fit":
        framing_filters = [
            f"scale={width}:{height}:flags=lanczos:force_original_aspect_ratio=decrease",
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color={pad_color}",
        ]
    else:
        framing_filters = [
            f"scale={width}:{height}:flags=lanczos:force_original_aspect_ratio=increase",
            f"crop={width}:{height}",
        ]

    # Zeitbasierte Video-Fades müssen auf der Ausgabetimeline laufen.
    # setpts verändert zuerst die Geschwindigkeit; erst danach werden Fade-
    # Start und -Dauer angewendet. Sonst enden Fades bei Zeitraffer zu früh.
    video_fade_filters = [
        item for item in remaining_filters if item.startswith("fade=")
    ]
    remaining_filters = [
        item for item in remaining_filters if not item.startswith("fade=")
    ]

    filters = [
        *rotation_filters,
        *framing_filters,
        "setsar=1",
        *remaining_filters,
    ]

    if speed != 1.0:
        filters.append(f"setpts=PTS/{speed}")

    filters.extend(video_fade_filters)
    filters.extend([f"fps={fps}", "format=yuv420p"])

    # Auto keeps the safe hardware-first fallback. Explicit preferences are
    # useful for controlled device benchmarks and never silently switch modes.
    if encoder_preference == "hardware":
        encoders = ["h264_mediacodec"]
    elif encoder_preference == "software":
        encoders = ["libx264"]
    else:
        encoders = ["h264_mediacodec", "libx264"]
    errors: list[str] = []

    try:
        for encoder in encoders:
            command = _build_command(
                source=source,
                temporary=temporary,
                filters=filters,
                audio_filters=list(af),
                width=width,
                height=height,
                fps=fps,
                speed=speed,
                remove_audio=remove_audio,
                encoder=encoder,
                crf=crf,
                trim_start_seconds=trim_start_seconds,
                trim_duration_seconds=trim_duration,
            )

            try:
                logger.info("Rendering startet mit %s", encoder)
                await _run(command)

                # Validate the render artifact without following a symlink.
                try:
                    artifact_mode = temporary.lstat().st_mode
                except FileNotFoundError as exc:
                    raise RuntimeError("Ungültige Ausgabedatei") from exc
                if (
                    not stat.S_ISREG(artifact_mode)
                    or temporary.stat().st_size < 1024
                ):
                    raise RuntimeError("Ungültige Ausgabedatei")

                metadata = await probe_video(temporary)
                try:
                    rendered_duration = float(metadata["format"]["duration"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise RuntimeError("Render-Ausgabe enthält keine gültige Dauer") from exc
                if not math.isfinite(rendered_duration) or rendered_duration <= 0:
                    raise RuntimeError("Render-Ausgabe enthält keine gültige Dauer")

                if expected_output_duration is not None:
                    # Container-/AAC-Zeitstempel können geringfügig abweichen.
                    # Größere Differenzen deuten auf verlorenen Schnitt oder
                    # nicht angewandte Geschwindigkeitsänderung hin.
                    # A percentage allowance scales into seconds on
                    # long videos (12 s at 10 min), hiding real truncation or
                    # drift. Keep the tolerance tied to frame cadence and a
                    # small fixed container/encoder timestamp allowance.
                    duration_tolerance = max(0.5, 2.0 / fps)
                    if abs(rendered_duration - expected_output_duration) > duration_tolerance:
                        raise RuntimeError("Falsche Ausgabe-Dauer nach Schnitt oder Zeitänderung")

                video_streams = [
                    stream
                    for stream in metadata.get("streams", [])
                    if stream.get("codec_type") == "video"
                    and not stream.get("disposition", {}).get("attached_pic", 0)
                ]

                if not video_streams:
                    raise RuntimeError("Videostream fehlt")
                if len(video_streams) != 1:
                    raise RuntimeError("Unerwartete Anzahl von Video-Ausgabespuren")

                # The fps filter is part of the render graph; verify that the
                # encoded artifact actually retained the requested cadence.
                output_rate = video_streams[0].get("avg_frame_rate")
                if output_rate is not None:
                    try:
                        actual_fps = float(Fraction(str(output_rate)))
                    except (ValueError, ZeroDivisionError, OverflowError) as exc:
                        raise RuntimeError("Ungültige Bildrate der Video-Ausgabe") from exc
                    fps_tolerance = max(0.5, fps * 0.02)
                    if (
                        not math.isfinite(actual_fps)
                        or actual_fps <= 0
                        or abs(actual_fps - fps) > fps_tolerance
                    ):
                        raise RuntimeError(
                            "Bildrate der Video-Ausgabe weicht vom Render-Ziel ab"
                        )

                audio_streams = [
                    stream
                    for stream in metadata.get("streams", [])
                    if stream.get("codec_type") == "audio"
                ]
                _validate_audio_video_start_sync(
                    video_streams, audio_streams, max(0.25, 2.0 / fps)
                )
                if remove_audio and audio_streams:
                    raise RuntimeError("Audio sollte entfernt werden, ist aber noch vorhanden")
                if expected_audio is True and not audio_streams:
                    raise RuntimeError("Die erwartete Audiospur fehlt in der Render-Ausgabe")
                if expected_audio is False and audio_streams:
                    raise RuntimeError("Die Ausgabe enthält unerwartet eine Audiospur")

                # Some containers expose a per-stream duration even when the
                # overall file duration looks correct. Catch truncated or
                # badly desynchronized audio before publishing the artifact.
                # Stream duration drift is a synchronization error, not a
                # percentage-of-runtime allowance. A 2% tolerance would
                # silently accept 12 seconds of A/V drift on a 10-minute clip.
                stream_duration_tolerance = max(0.25, 2.0 / fps)
                video_start = _stream_start_seconds(video_streams[0], default=0.0)
                video_duration = _stream_duration_seconds(video_streams[0])
                if video_duration is None:
                    video_duration = rendered_duration
                video_end = video_start + video_duration
                for audio_stream in audio_streams:
                    if "sample_rate" in audio_stream:
                        raw_sample_rate = audio_stream["sample_rate"]
                        try:
                            if isinstance(raw_sample_rate, bool):
                                raise ValueError("boolean sample rate")
                            sample_rate = int(raw_sample_rate)
                            if str(sample_rate) != str(raw_sample_rate) or sample_rate <= 0:
                                raise ValueError("invalid sample rate")
                        except (OverflowError, TypeError, ValueError) as exc:
                            raise RuntimeError("Ungültige Samplerate der Audio-Ausgabespur") from exc
                        if sample_rate != 48000:
                            raise RuntimeError(
                                "Audio-Ausgabe hat nicht die erwartete Samplerate von 48000 Hz"
                            )
                    audio_duration = _stream_duration_seconds(audio_stream)
                    if audio_duration is None:
                        has_duration_metadata = any(
                            key in audio_stream for key in ("duration", "duration_ts", "time_base")
                        )
                        if has_duration_metadata or rendered_duration >= 60.0:
                            raise RuntimeError("Audio-Ausgabespur enthält keine prüfbare Dauer")
                        # Short legacy containers may omit all per-stream
                        # timing fields; malformed fields must never be ignored.
                        continue
                    audio_start = _stream_start_seconds(audio_stream, default=video_start)
                    audio_end = audio_start + audio_duration
                    # Shorter voice/music tracks are valid; only audio that
                    # extends beyond the video timeline is an A/V duration error.
                    if audio_end > video_end + stream_duration_tolerance:
                        raise RuntimeError("Audio-Ausgabespur endet nach dem Videoende")

                # Validate the video track itself as well as the container.
                # A muxed file can report a plausible overall duration while
                # its primary video stream ends substantially earlier.
                for video_stream in video_streams:
                    video_duration = _stream_duration_seconds(video_stream)
                    if video_duration is None:
                        has_duration_metadata = any(
                            key in video_stream for key in ("duration", "duration_ts", "time_base")
                        )
                        if has_duration_metadata or rendered_duration >= 60.0:
                            raise RuntimeError("Video-Ausgabespur enthält keine prüfbare Dauer")
                        # Short legacy containers may omit all per-stream
                        # timing fields; malformed fields must never be ignored.
                        continue
                    if abs(video_duration - rendered_duration) > stream_duration_tolerance:
                        raise RuntimeError("Video-/Container-Dauer der Ausgabe weicht zu stark ab")

                stream = video_streams[0]

                # yuv420p is the broadly compatible delivery format used by
                # both software and hardware encoder profiles.
                if "pix_fmt" in stream and stream["pix_fmt"] != "yuv420p":
                    raise RuntimeError("Nicht kompatibles Ausgabe-Pixelformat")

                if (
                    stream.get("width") != width
                    or stream.get("height") != height
                ):
                    raise RuntimeError("Falsche Ausgabeauflösung")

                # Verify every encoded stream before atomic publication.
                await _verify_render_decode(temporary)

                durable_replace_with_lease(temporary, output)

                logger.info(
                    "Rendering erfolgreich mit %s: %s",
                    encoder,
                    output,
                )

                return {
                    "success": True,
                    "output_path": str(output),
                    "size_bytes": output.stat().st_size,
                    "encoder": encoder,
                    "metadata": metadata,
                }

            except Exception as exc:
                errors.append(f"{encoder}: {type(exc).__name__}: {exc}")
                logger.warning(
                    "Encoder %s fehlgeschlagen: %s",
                    encoder,
                    exc,
                )
                temporary.unlink(missing_ok=True)

        raise RuntimeError(
            "Alle Video-Encoder fehlgeschlagen:\n" + "\n".join(errors)
        )

    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


async def main():
    if len(sys.argv) != 3:
        raise SystemExit("EINGABE AUSGABE erforderlich")

    result = await render_video(sys.argv[1], sys.argv[2])
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
