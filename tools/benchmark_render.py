#!/usr/bin/env python3
"""Zero-cost local FFmpeg benchmark for Android/Termux and desktop devices.

Run from the repository root:
    python tools/benchmark_render.py
Optional:
    python tools/benchmark_render.py --duration 6 --width 720 --height 1280
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engines.video_engine import probe_video, render_video  # noqa: E402


async def run_benchmark(width: int, height: int, fps: int, duration: int) -> dict:
    results = {
        "device": {
            "platform": sys.platform,
            "android_root": bool(__import__("os").environ.get("ANDROID_ROOT")),
        },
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
            output = root / f"{preference}.mp4"
            started = time.perf_counter()
            try:
                rendered = await render_video(
                    source, output, width=width, height=height, fps=fps, crf=19,
                    encoder_preference=preference,
                )
                elapsed = time.perf_counter() - started
                metadata = await probe_video(output)
                video = next(
                    item for item in metadata["streams"]
                    if item.get("codec_type") == "video"
                )
                audio = next(
                    (item for item in metadata["streams"]
                     if item.get("codec_type") == "audio"),
                    None,
                )
                results["profiles"].append({
                    "requested_encoder": preference,
                    "success": True,
                    "selected_encoder": rendered["encoder"],
                    "elapsed_seconds": round(elapsed, 3),
                    "size_bytes": output.stat().st_size,
                    "duration_seconds": float(metadata["format"]["duration"]),
                    "video_codec": video.get("codec_name"),
                    "pixel_format": video.get("pix_fmt"),
                    "frame_rate": video.get("avg_frame_rate"),
                    "audio_sample_rate": audio.get("sample_rate") if audio else None,
                })
            except Exception as exc:
                results["profiles"].append({
                    "requested_encoder": preference,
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
    args = parser.parse_args()
    if (args.width < 256 or args.height < 256 or args.width % 2
            or args.height % 2 or not 1 <= args.fps <= 60
            or not 1 <= args.duration <= 30):
        parser.error("Resolution, FPS oder Dauer liegt außerhalb der erlaubten Grenzen.")
    result = asyncio.run(run_benchmark(args.width, args.height, args.fps, args.duration))
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if not any(item["success"] for item in result["profiles"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
