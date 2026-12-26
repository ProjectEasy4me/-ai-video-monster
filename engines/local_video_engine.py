"""Lokale, kostenlose 1:1-Ersetzung für agnes_engine.generate_video().
Stage 1 (FFmpeg) + Stage 2e (SD-Turbo-Bilder via sd-cli) + Ken-Burns."""
from __future__ import annotations
import asyncio, hashlib, os, re, tempfile, uuid
from pathlib import Path
from typing import Optional

# Termux: /tmp nicht beschreibbar -> ~/tmp
if not tempfile.tempdir or not os.access(tempfile.tempdir, os.W_OK):
    _tmp = os.path.join(os.path.expanduser("~"), "tmp")
    os.makedirs(_tmp, exist_ok=True)
    tempfile.tempdir = _tmp

_FONTS = ["/system/fonts/Roboto-Regular.ttf", "/system/fonts/DroidSans.ttf"]

def _font():
    for p in _FONTS:
        if os.path.isfile(p):
            return p
    return None

def _color(text):
    pal = ["0x2c3e50","0x34495e","0x7f8c8d","0x8e44ad","0x2980b9",
           "0x16a085","0xc0392b","0xd35400","0x27ae60"]
    return pal[int(hashlib.md5(text.encode()).hexdigest(), 16) % len(pal)]

def _sanitize(t):
    return (t.replace("\\","\\\\").replace("'","\u2019")
             .replace(":"," -").replace(","," ")
             .replace("[","(").replace("]",")"))

def _res(aspect, size):
    short = 1080 if "1080" in size.upper() else 720
    if aspect == "16:9": return int(short*16/9), short
    if aspect == "1:1": return short, short
    return short, int(short*16/9)

def _scene_count(seconds):
    """1 Bild pro 12s, max 6 – konfigurierbar via SD_SCENE_SEC/SD_SCENE_MAX."""
    import os
    scene_sec = int(os.environ.get("SD_SCENE_SEC", "12"))
    scene_max = int(os.environ.get("SD_SCENE_MAX", "6"))
    return min(max(1, int(seconds // scene_sec)), scene_max)

async def _ff(args):
    proc = await asyncio.create_subprocess_exec(
        os.environ.get("FFMPEG_BIN","ffmpeg"),
        "-hide_banner","-loglevel","error", *args,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    _, err = await proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg rc={proc.returncode}: {err.decode(errors='ignore')[-2000:]}")

async def _try_sd(prompt, img_out, w, h, seed):
    log_path = Path.home() / "tmp" / "sd_debug.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import shutil
        from engines.backends.sd_turbo import generate_image, is_available, SD_CLI, SD_MODEL
        avail = is_available()
        with open(log_path, "a") as f:
            f.write(f"[_try_sd] prompt={prompt!r}, img_out={img_out}, w={w}, h={h}, seed={seed}\n")
            f.write(f"[_try_sd] is_available()={avail}, SD_CLI={SD_CLI!r}, which={shutil.which(SD_CLI)!r}, SD_MODEL={SD_MODEL!r}, model_exists={Path(SD_MODEL).is_file()}\n")
            f.write(f"[_try_sd] PATH={os.environ.get('PATH')!r}\n")
        if not generate_image:
            with open(log_path, "a") as f:
                f.write("[_try_sd] generate_image is falsy\n")
            return False
        res = await generate_image(prompt, img_out, width=w, height=h, seed=seed)
        with open(log_path, "a") as f:
            f.write(f"[_try_sd] generate_image result={res}\n")
        return res
    except Exception as exc:
        with open(log_path, "a") as f:
            f.write(f"[_try_sd] EXCEPTION: {exc!r}\n")
        return False

async def _color_scene(text, dur, out, w, h, font):
    c = _color(text)
    a = ["-y","-f","lavfi","-i",f"color=c={c}:s={w}x{h}:r=30:d={dur:.3f}",
         "-c:v","libx264","-preset","fast","-crf","23","-pix_fmt","yuv420p","-r","30"]
    if font and text:
        a += ["-vf", f"drawtext=fontfile={font}:text={_sanitize(text)}:"
                      f"fontcolor=white:fontsize={h//18}:x=(w-text_w)/2:y=(h-text_h)/2:"
                      f"borderw=3:bordercolor=black"]
    a += [str(out)]
    await _ff(a)

async def _kenburns(img_path, dur, out, w, h):
    d = int(dur * 30)
    vf = (
        f"scale={w*2}:{h*2}:force_original_aspect_ratio=decrease,"
        f"pad={w*2}:{h*2}:(ow-iw)/2:(oh-ih)/2,"
        f"zoompan=z='min(zoom+0.0005,1.15)':d={d}:s={w}x{h}:fps=30,"
        f"setsar=1"
    )
    await _ff([
        "-y", "-loop", "1", "-t", f"{dur:.3f}", "-i", str(img_path),
        "-vf", vf, "-c:v", "libx264", "-preset", "fast", "-crf", "23",
        "-pix_fmt", "yuv420p", "-r", "30", "-t", f"{dur:.3f}",
        str(out),
    ])

async def _scene(text, dur, out, w, h, font, seed=42, use_sd=True):
    log_path = Path.home() / "tmp" / "sd_debug.log"
    if use_sd:
        img = out.with_suffix(".png")
        # SD-Turbo auf 512 begrenzen (Termux-RAM/Zeit), Ken-Burns skaliert hoch
        sd_w, sd_h = (512, 512)  # fest 512x512
        ok = await _try_sd(text, img, sd_w, sd_h, seed)
        if ok:
            try:
                with open(log_path, "a") as f:
                    f.write(f"[_scene] SD OK. Calling _kenburns(img={img}, dur={dur}, out={out}, w={w}, h={h})\n")
                    f.write(f"[_scene] img exists: {img.exists()}\n")
                await _kenburns(img, dur, out, w, h)
                with open(log_path, "a") as f:
                    f.write(f"[_scene] _kenburns OK. out exists: {out.exists()}\n")
                return
            except Exception as exc:
                with open(log_path, "a") as f:
                    f.write(f"[_scene] _kenburns FAILED: {exc!r}\n")
                pass
    with open(log_path, "a") as f:
        f.write(f"[_scene] Falling back to _color_scene\n")
    await _color_scene(text, dur, out, w, h, font)

async def _compose(files, out):
    if len(files) == 1:
        await _ff(["-y","-i",str(files[0]),"-c","copy",str(out)])
        return
    lst = out.parent / f".concat_{uuid.uuid4().hex}.txt"
    with open(lst,"w") as f:
        for sf in files:
            f.write(f"file '{sf.absolute()}'\n")
    try:
        await _ff(["-y","-f","concat","-safe","0","-i",str(lst),
                   "-c:v","libx264","-preset","medium","-crf","23",
                   "-pix_fmt","yuv420p","-r","30",str(out)])
    finally:
        try: os.unlink(lst)
        except Exception: pass

async def generate_video(prompt, output_path, model="local-ffmpeg",
                         seconds=5, aspect_ratio="9:16",
                         size="720P", timeout=1200):
    out = Path(output_path)
    if out.suffix.lower() != ".mp4":
        out = out.with_suffix(".mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    w, h = _res(aspect_ratio, size)
    font = _font()
    n = max(1, min(_scene_count(seconds), 12))
    per = seconds / n
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        files = []
        for i in range(n):
            sf = td_path / f"scene_{i:03d}.mp4"
            await _scene(prompt.strip(), per, sf, w, h, font,
                         seed=42 + i, use_sd=True)
            files.append(sf)
        await _compose(files, out)
    return str(out)
