from __future__ import annotations
import asyncio, hashlib, os, re, tempfile, uuid
from pathlib import Path
from typing import Optional

# TMPDIR-Fix für Termux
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

def _split(prompt, maxn=12):
    parts = [p.strip() for p in re.split(r"[.!?]+", prompt) if p.strip()]
    if len(parts) < 2:
        parts = [p.strip() for p in re.split(r"[,;]+", prompt) if p.strip()]
    return (parts or [prompt.strip() or "Szene"])[:maxn]

def _res(aspect, size):
    short = 1080 if "1080" in size.upper() else 720
    if aspect == "16:9": return int(short*16/9), short
    if aspect == "1:1": return short, short
    return short, int(short*16/9)

async def _ff(args):
    proc = await asyncio.create_subprocess_exec(
        os.environ.get("FFMPEG_BIN","ffmpeg"),
        "-hide_banner","-loglevel","error", *args,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    _, err = await proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg rc={proc.returncode}: {err.decode(errors='ignore')[-2000:]}")

async def _scene(text, dur, out, w, h, font):
    c = _color(text)
    a = ["-y","-f","lavfi","-i",f"color=c={c}:s={w}x{h}:r=30:d={dur:.3f}",
         "-c:v","libx264","-preset","fast","-crf","23","-pix_fmt","yuv420p","-r","30"]
    if font and text:
        a += ["-vf", f"drawtext=fontfile={font}:text={_sanitize(text)}:"
              f"fontcolor=white:fontsize={h//18}:x=(w-text_w)/2:y=(h-text_h)/2:"
              f"borderw=3:bordercolor=black"]
    a += [str(out)]
    await _ff(a)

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
        except: pass

async def generate_video(prompt, output_path, model="local-ffmpeg",
                          seconds=5, aspect_ratio="9:16",
                          size="720P", timeout=1200):
    out = Path(output_path)
    if out.suffix.lower() != ".mp4":
        out = out.with_suffix(".mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    w, h = _res(aspect_ratio, size)
    font = _font()
    parts = _split(prompt)
    n = max(1, min(len(parts), max(1, int(seconds // 6))))
    per = seconds / n
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        files, durs = [], []
        for i, sc in enumerate(parts[:n]):
            sf = td_path / f"scene_{i:03d}.mp4"
            await _scene(sc, per, sf, w, h, font)
            files.append(sf); durs.append(per)
        await _compose(files, out)
    return str(out)
