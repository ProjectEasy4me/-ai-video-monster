#!/usr/bin/env python3
"""Zero-cost local FFmpeg benchmark for Android/Termux and desktop devices."""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import re
import sys
import tempfile
import time
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engines.video_engine import probe_video, render_video  # noqa: E402


def _read_text(path: str | Path, limit: int = 65536) -> str:
    try:
        with open(path, "rb") as handle:
            return handle.read(limit).decode("utf-8", errors="replace")
    except OSError:
        return ""


def _parse_meminfo(payload: str) -> dict[str, int]:
    values: dict[str, int] = {}
    for line in payload.splitlines():
        match = re.fullmatch(r"([A-Za-z_()]+):\s+(\d+)\s+kB", line.strip())
        if match:
            values[match.group(1)] = int(match.group(2)) * 1024
    return values


def _thermal_temperature_celsius(raw: str) -> float | None:
    try:
        value = int(raw.strip())
    except (TypeError, ValueError):
        return None
    if not -50000 <= value <= 200000:
        return None
    return round(value / 1000.0, 1)


def _device_diagnostics() -> dict:
    """Collect optional read-only device facts; ANDROID_ROOT is not root access."""
    geteuid = getattr(os, "geteuid", None)
    is_root = bool(geteuid() == 0) if callable(geteuid) else None
    device: dict = {
        "platform": sys.platform,
        "is_root": is_root,
        "android_root_env_present": bool(os.environ.get("ANDROID_ROOT")),
    }
    properties = {}
    for line in _read_text("/system/build.prop").splitlines():
        if line.startswith(("ro.product.model=", "ro.product.brand=")):
            key, value = line.split("=", 1)
            properties[key] = value.strip()
    model = os.environ.get("ANDROID_MODEL") or properties.get("ro.product.model")
    brand = os.environ.get("ANDROID_BRAND") or properties.get("ro.product.brand")
    if model:
        device["model"] = model[:100]
    if brand:
        device["brand"] = brand[:60]

    meminfo = _parse_meminfo(_read_text("/proc/meminfo"))
    if "MemTotal" in meminfo:
        device["memory_total_bytes"] = meminfo["MemTotal"]
    if "MemAvailable" in meminfo:
        device["memory_available_bytes"] = meminfo["MemAvailable"]

    for line in _read_text("/proc/cpuinfo", 256 * 1024).splitlines():
        key, separator, value = line.partition(":")
        if separator and key.strip().lower() in {"hardware", "model name", "processor"} and value.strip():
            device["cpu"] = value.strip()[:120]
            break

    thermal = []
    try:
        zones = sorted(Path("/sys/class/thermal").glob("thermal_zone*/temp"))[:8]
    except OSError:
        zones = []
    for temp_path in zones:
        temperature = _thermal_temperature_celsius(_read_text(temp_path, 64))
        if temperature is None:
            continue
        zone_type = _read_text(temp_path.parent / "type", 128).strip()
        thermal.append({
            "zone": temp_path.parent.name,
            "type": zone_type[:80] or "unknown",
            "temperature_c": temperature,
        })
    if thermal:
        device["thermal_zones"] = thermal
    return device


def _max_thermal_temperature(zones: object) -> float | None:
    if not isinstance(zones, list):
        return None
    values = []
    for zone in zones:
        if not isinstance(zone, dict):
            continue
        value = zone.get("temperature_c")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        try:
            numeric = float(value)
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(numeric) and -50.0 <= numeric <= 200.0:
            values.append(numeric)
    return max(values) if values else None


def _thermal_change(before: float | None, after: float | None) -> float | None:
    if before is None or after is None:
        return None
    return round(after - before, 1)


def _parse_psnr_stats(payload: str) -> list[float]:
    values = []
    for line in payload.splitlines():
        for field in line.split():
            if field.startswith("psnr_avg:"):
                try:
                    value = float(field.split(":", 1)[1])
                except (TypeError, ValueError, OverflowError):
                    continue
                if math.isfinite(value):
                    values.append(value)
    return values


def _profile_checks(
    preference: str, rendered: dict, video: dict, audio: dict | None,
    output_duration: float, expected_duration: float,
    psnr_frames: int, average_psnr: float | None,
    width: int, height: int, fps: int,
) -> dict[str, bool]:
    expected_encoder = "h264_mediacodec" if preference == "hardware" else "libx264"
    try:
        actual_fps = float(Fraction(str(video.get("avg_frame_rate", "0/1"))))
    except (ValueError, ZeroDivisionError, OverflowError):
        actual_fps = math.nan
    try:
        # Missing stream timing must not be silently replaced with container
        # values: that would make an unverified A/V stream look synchronized.
        video_start = float(video["start_time"])
        audio_start = float(audio["start_time"]) if audio else math.nan
        raw_rate = audio["sample_rate"] if audio else 0
        if isinstance(raw_rate, bool) or str(int(raw_rate)) != str(raw_rate):
            raise ValueError("invalid audio sample rate")
        audio_rate = int(raw_rate)
        video_duration = float(video["duration"])
        audio_duration = float(audio["duration"]) if audio else math.nan
    except (KeyError, TypeError, ValueError, OverflowError):
        video_start = audio_start = video_duration = audio_duration = math.nan
        audio_rate = 0
    sync_delta = abs(video_start - audio_start)
    duration_tolerance = max(0.1, 2.0 / fps)
    expected_frames = max(1, math.floor(fps * expected_duration * 0.9))
    return {
        "expected_encoder_selected": rendered.get("encoder") == expected_encoder,
        "h264_codec": video.get("codec_name") == "h264",
        "target_resolution": video.get("width") == width and video.get("height") == height,
        "target_frame_rate": math.isfinite(actual_fps) and abs(actual_fps - fps) <= max(0.5, fps * 0.02),
        "compatible_pixel_format": video.get("pix_fmt") == "yuv420p",
        "audio_present": audio is not None,
        "audio_48khz": audio_rate == 48000,
        "audio_video_start_sync": math.isfinite(sync_delta) and sync_delta <= duration_tolerance,
        "duration_preserved": math.isfinite(output_duration) and abs(output_duration - expected_duration) <= duration_tolerance,
        "audio_video_duration_sync": math.isfinite(video_duration) and math.isfinite(audio_duration) and abs(video_duration - audio_duration) <= duration_tolerance,
        "video_container_duration_sync": math.isfinite(video_duration) and abs(video_duration - output_duration) <= duration_tolerance,
        "audio_container_duration_sync": math.isfinite(audio_duration) and abs(audio_duration - output_duration) <= duration_tolerance,
        "psnr_measured": psnr_frames >= expected_frames,
        "psnr_quality_floor": average_psnr is not None and average_psnr >= 30.0,
    }


async def run_benchmark(
    width: int, height: int, fps: int, duration: int, repeat: int = 3,
) -> dict:
    if isinstance(repeat, bool) or not isinstance(repeat, int) or not 1 <= repeat <= 5:
        raise ValueError("Benchmark-Wiederholungen müssen zwischen 1 und 5 liegen.")
    results = {
        "device": _device_diagnostics(),
        "source": {"width": width, "height": height, "fps": fps, "duration": duration},
        "profiles": [],
    }
    with tempfile.TemporaryDirectory(prefix="monster-benchmark-") as directory:
        root = Path(directory)
        source = root / "benchmark-source.mp4"
        create = await asyncio.create_subprocess_exec(
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi",
            "-i", f"testsrc2=size={width}x{height}:rate={fps}:duration={duration}",
            "-f", "lavfi",
            "-i", f"sine=frequency=440:sample_rate=48000:duration={duration}",
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "libx264", "-threads", "2", "-preset", "ultrafast",
            "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-shortest", str(source),
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        _, error = await asyncio.wait_for(create.communicate(), timeout=300)
        if create.returncode != 0:
            raise RuntimeError(error.decode(errors="replace")[-3000:])

        for preference in ("hardware", "software"):
            baseline_elapsed = None
            for repetition in range(repeat):
                    output = root / f"{preference}-{repetition + 1}.mp4"
                    thermal_before = _max_thermal_temperature(
                        _device_diagnostics().get("thermal_zones", [])
                    )
                    started = time.perf_counter()
                try:
                    rendered = await render_video(
                        source, output, width=width, height=height, fps=fps, crf=19,
                        encoder_preference=preference,
                    )
                    elapsed = time.perf_counter() - started
                    if baseline_elapsed is None:
                        baseline_elapsed = elapsed
                    elapsed_vs_first = round(elapsed / baseline_elapsed, 3) if baseline_elapsed else None
                    thermal_after = _max_thermal_temperature(
                        _device_diagnostics().get("thermal_zones", [])
                    )
                    metadata = await probe_video(output)
                    video = next(
                        item for item in metadata["streams"]
                        if item.get("codec_type") == "video"
                        and not item.get("disposition", {}).get("attached_pic", 0)
                    )
                    audio = next(
                        (item for item in metadata["streams"]
                         if item.get("codec_type") == "audio"), None,
                    )
                    stats = root / f"{preference}-{repetition + 1}-psnr.log"
                    compare = await asyncio.create_subprocess_exec(
                        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                        "-i", str(source), "-i", str(output),
                        "-lavfi", f"[0:v:0][1:v:0]psnr=stats_file={stats}",
                        "-f", "null", "-",
                        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
                    )
                    _, compare_error = await asyncio.wait_for(compare.communicate(), timeout=180)
                    if compare.returncode != 0:
                        raise RuntimeError(
                            "PSNR-Vergleich fehlgeschlagen: "
                            + compare_error.decode(errors="replace")[-800:]
                        )
                    psnr_values = _parse_psnr_stats(stats.read_text(encoding="utf-8"))
                    average_psnr = round(sum(psnr_values) / len(psnr_values), 3) if psnr_values else None
                    output_duration = float(metadata["format"]["duration"])
                    checks = _profile_checks(
                        preference, rendered, video, audio, output_duration, duration,
                        len(psnr_values), average_psnr, width, height, fps,
                    )
                    results["profiles"].append({
                        "requested_encoder": preference,
                        "repeat_index": repetition + 1,
                        "elapsed_vs_first_run": elapsed_vs_first,
                        "thermal_before_c": thermal_before,
                        "thermal_after_c": thermal_after,
                        "thermal_delta_c": _thermal_change(thermal_before, thermal_after),
                        "average_psnr_db": average_psnr,
                        "psnr_frames": len(psnr_values),
                        "success": all(checks.values()),
                        "validation": checks,
                        "selected_encoder": rendered["encoder"],
                        "elapsed_seconds": round(elapsed, 3),
                        "size_bytes": output.stat().st_size,
                        "duration_seconds": output_duration,
                        "video_codec": video.get("codec_name"),
                        "pixel_format": video.get("pix_fmt"),
                        "frame_rate": video.get("avg_frame_rate"),
                        "audio_sample_rate": audio.get("sample_rate") if audio else None,
                        "audio_video_start_delta_seconds": (
                            round(abs(float(video.get("start_time", 0))
                                      - float(audio.get("start_time", 0))), 4)
                            if audio else None
                        ),
                    })
                except Exception as exc:
                    results["profiles"].append({
                        "requested_encoder": preference,
                        "repeat_index": repetition + 1,
                        "thermal_before_c": thermal_before,
                        "thermal_after_c": _max_thermal_temperature(
                            _device_diagnostics().get("thermal_zones", [])
                        ),
                        "success": False,
                        "elapsed_seconds": round(time.perf_counter() - started, 3),
                        "error": f"{type(exc).__name__}: {exc}"[:1200],
                    })
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=1080)
    parser.add_argument("--height", type=int, default=1920)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--duration", type=int, default=4)
    parser.add_argument("--repeat", type=int, default=3,
                        help="Wiederholungen je Encoder zur Erkennung von Leistungsabfall (1–5)")
    args = parser.parse_args()
    if (args.width < 256 or args.height < 256 or args.width % 2
            or args.height % 2 or not 1 <= args.fps <= 60
            or not 1 <= args.duration <= 30 or not 1 <= args.repeat <= 5):
        parser.error("Resolution, FPS oder Dauer liegt außerhalb der erlaubten Grenzen.")
    result = asyncio.run(run_benchmark(
        args.width, args.height, args.fps, args.duration, repeat=args.repeat
    ))
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if not result["profiles"] or not all(item["success"] for item in result["profiles"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
