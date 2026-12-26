"""SD-Turbo wrapper via sd-cli. Local, free, no API."""
from __future__ import annotations
import asyncio, os, shutil
from pathlib import Path

SD_CLI = os.environ.get("SD_CLI", "sd-cli")
SD_MODEL = os.environ.get(
    "SD_MODEL",
    os.path.expanduser("~/models/sd/sd-turbo.safetensors"),
)
SD_TIMEOUT = int(os.environ.get("SD_TIMEOUT", "600"))

def is_available() -> bool:
    return bool(shutil.which(SD_CLI)) and Path(SD_MODEL).is_file()

async def generate_image(prompt, output_path, width=512, height=512,
                         seed=42, steps=2, cfg_scale=1.0,
                         sampler="euler_a", timeout=None):
    log_path = Path.home() / "tmp" / "sd_debug.log"
    out = Path(output_path)
    # Termux: /tmp ist nicht beschreibbar -> auf ~/tmp umleiten
    if str(out).startswith("/tmp/"):
        out = Path.home() / "tmp" / out.name
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        try: out.unlink()
        except Exception: pass
    
    avail = is_available()
    with open(log_path, "a") as f:
        f.write(f"[sd_turbo] prompt={prompt!r}, out={out}, is_available={avail}\n")
        f.write(f"[sd_turbo] SD_CLI={SD_CLI!r}, SD_MODEL={SD_MODEL!r}\n")
        f.write(f"[sd_turbo] shutil.which(SD_CLI)={shutil.which(SD_CLI)!r}\n")
        f.write(f"[sd_turbo] Path(SD_MODEL).exists()={Path(SD_MODEL).is_file()}\n")

    if not avail:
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
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(),
                timeout=timeout or SD_TIMEOUT,
            )
            with open(log_path, "a") as f:
                f.write(f"[sd_turbo] proc finished with rc={proc.returncode}\n")
                if proc.returncode != 0:
                    f.write(f"[sd_turbo] stderr={stderr.decode(errors='ignore')[-500:]}\n")
        except asyncio.TimeoutError:
            with open(log_path, "a") as f:
                f.write("[sd_turbo] TIMEOUT\n")
            try: proc.kill()
            except Exception: pass
            return False
        if proc.returncode != 0:
            return False
        res = out.is_file() and out.stat().st_size > 50_000
        with open(log_path, "a") as f:
            f.write(f"[sd_turbo] result={res}, size={out.stat().st_size if out.exists() else 0}\n")
        return res
    except Exception as exc:
        with open(log_path, "a") as f:
            f.write(f"[sd_turbo] EXCEPTION: {exc!r}\n")
        return False
