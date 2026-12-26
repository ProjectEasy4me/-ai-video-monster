"""SD-Turbo wrapper via sd-cli. Local, free, no API."""
from __future__ import annotations
import asyncio, os, shutil
from pathlib import Path

SD_CLI = os.environ.get("SD_CLI", "sd-cli")
SD_MODEL = os.environ.get(
    "SD_MODEL",
    os.path.expanduser("~/models/sd/sd-turbo.safetensors"),
)
SD_TIMEOUT = int(os.environ.get("SD_TIMEOUT", "180"))

def is_available() -> bool:
    return bool(shutil.which(SD_CLI)) and Path(SD_MODEL).is_file()

async def generate_image(prompt, output_path, width=512, height=512,
                         seed=42, steps=2, cfg_scale=1.0,
                         sampler="euler_a", timeout=None):
    out = Path(output_path)
    # Termux: /tmp ist nicht beschreibbar -> auf ~/tmp umleiten
    if str(out).startswith("/tmp/"):
        out = Path.home() / "tmp" / out.name
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        try: out.unlink()
        except Exception: pass
    if not is_available():
        return False
    args = [
        SD_CLI, "-m", SD_MODEL,
        "-p", prompt,
        "-n", "blurry, low quality, ugly, distorted, watermark, text",
        "-o", str(out),
        "-W", str(width), "-H", str(height),
        "--steps", str(steps),
        "--cfg-scale", str(cfg_scale),
        "--sampling-method", sampler,
        "--seed", str(seed),
        "--mmap",
    ]
    try:
        proc = await asyncio.create_subprocess_exec(
            *args,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            await asyncio.wait_for(
                proc.communicate(),
                timeout=timeout or SD_TIMEOUT,
            )
        except asyncio.TimeoutError:
            try: proc.kill()
            except Exception: pass
            return False
        if proc.returncode != 0:
            return False
        return out.is_file() and out.stat().st_size > 50_000
    except Exception:
        return False
