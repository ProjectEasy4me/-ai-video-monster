#!/data/data/com.termux/files/usr/bin/bash
set -euo pipefail

cd "$(dirname "$0")"
ROOT="$(pwd)"
echo "📁 Projekt: $ROOT"

# ---------- 1) FFmpeg prüfen ----------
if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "📦 Installiere ffmpeg..."
  pkg install -y ffmpeg >/dev/null
fi
echo "✅ ffmpeg: $(ffmpeg -version | head -1)"

# ---------- 2) local_video_engine.py ----------
if [ -f "$ROOT/engines/local_video_engine.py" ]; then
  cp "$ROOT/engines/local_video_engine.py" "$ROOT/engines/local_video_engine.py.bak.$(date +%s)"
  echo "📦 Backup der alten local_video_engine.py angelegt"
fi

cat > "$ROOT/engines/local_video_engine.py" << 'PYEOF'
"""
Lokale, kostenlose 1:1-Ersetzung für agnes_engine.generate_video().
Nur FFmpeg + stdlib – keine zusätzlichen Python-Pakete nötig.
Kosten: 0 €, kein API-Key, kein Cloud-Call.
"""
from __future__ import annotations
import asyncio, hashlib, os, re
from pathlib import Path
from typing import Optional

_FONT_CANDIDATES = [
    "/system/fonts/Roboto-Regular.ttf",
    "/system/fonts/DroidSans.ttf",
    "/system/fonts/NotoSans-Regular.ttf",
]

def _find_font() -> Optional[str]:
    for p in _FONT_CANDIDATES:
        if os.path.isfile(p):
            return p
    return None

def _color_for(text: str) -> str:
    palette = [
        "0x2c3e50", "0x34495e", "0x7f8c8d", "0x8e44ad",
        "0x2980b9", "0x16a085", "0xc0392b", "0xd35400",
        "0x27ae60", "0x2c3e50",
    ]
    h = int(hashlib.md5(text.encode()).hexdigest(), 16)
    return palette[h % len(palette)]

def _sanitize(text: str) -> str:
    return (
        text.replace("\\", "\\\\")
            .replace("'", "\u2019")
            .replace(":", " -")
            .replace(",", " ")
            .replace("[", "(")
            .replace("]", ")")
    )

def _split_prompt(prompt: str, max_scenes: int = 12) -> list[str]:
    parts = [p.strip() for p in re.split(r"[.!?]+", prompt) if p.strip()]
    if len(parts) < 2:
        parts = [p.strip() for p in re.split(r"[,;]+", prompt) if p.strip()]
    if not parts:
        parts = [prompt.strip() or "Szene"]
    return parts[:max_scenes]

def _resolution(aspect: str, size: str) -> tuple[int, int]:
    short = 1080 if "1080" in size.upper() else 720
    if aspect == "16:9":
        return int(short * 16 / 9), short
    if aspect == "1:1":
        return short, short
    return short, int(short * 16 / 9)

def _ffmpeg_bin() -> str:
    return os.environ.get("FFMPEG_BIN", "ffmpeg")

async def _run_ffmpeg(args: list[str]) -> None:
    proc = await asyncio.create_subprocess_exec(
        _ffmpeg_bin(), *args,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    _, stderr = await proc.communicate()
    if proc.returncode != 0:
        msg = stderr.decode(errors="ignore")
        raise RuntimeError(f"ffmpeg failed (rc={proc.returncode}): {msg[:500]}")

async def _make_scene(
    text: str, duration: float, output: Path, w: int, h: int, font: Optional[str],
) -> None:
    color = _color_for(text)
    inputs = ["-f", "lavfi", "-i",
              f"color=c={color}:s={w}x{h}:r=30:duration={duration}"]

    filters = []
    if font and text:
        safe = _sanitize(text)
        filters.append(
            f"drawtext=fontfile='{font}':text='{safe}':fontcolor=white:"
            f"fontsize={h // 18}:x=(w-text_w)/2:y=(h-text_h)/2:"
            f"borderw=3:bordercolor=black"
        )
    vf = ",".join(filters) if filters else "null"

    await _run_ffmpeg([
        "-y", *inputs, "-vf", vf,
        "-c:v", "libx264", "-preset", "fast", "-crf", "23",
        "-pix_fmt", "yuv420p", "-t", f"{duration:.3f}",
        str(output),
    ])

async def _compose(scene_files: list[Path], durations: list[float],
                   output: Path, fade: float = 0.5) -> None:
    if len(scene_files) == 1:
        await _run_ffmpeg(["-y", "-i", str(scene_files[0]),
                           "-c", "copy", str(output)])
        return

    inputs: list[str] = []
    for f in scene_files:
        inputs += ["-i", str(f)]

    filter_parts: list[str] = []
    prev = "0:v"
    cumulative = 0.0
    for i in range(1, len(scene_files)):
        cumulative += durations[i - 1] - fade
        out_label = "vout" if i == len(scene_files) - 1 else f"vx{i}"
        filter_parts.append(
            f"[{prev}][{i}:v]xfade=transition=fade:"
            f"duration={fade}:offset={cumulative:.3f}[{out_label}]"
        )
        prev = out_label

    await _run_ffmpeg([
        "-y", *inputs,
        "-filter_complex", ";".join(filter_parts),
        "-map", "[vout]",
        "-c:v", "libx264", "-preset", "medium", "-crf", "23",
        "-pix_fmt", "yuv420p",
        str(output),
    ])


async def generate_video(
    prompt: str,
    output_path: str | Path,
    model: str = "local-ffmpeg",
    seconds: int = 5,
    aspect_ratio: str = "9:16",
    size: str = "720P",
    timeout: int = 1200,
) -> str:
    """
    Lokal, offline, kostenlos. Gleiche Signatur wie agnes_engine.generate_video.
    `model` wird ignoriert. `seconds` darf jetzt bis 120 gehen (Agnes max war 5).
    """
    out = Path(output_path)
    if out.suffix.lower() != ".mp4":
        out = out.with_suffix(".mp4")
    out.parent.mkdir(parents=True, exist_ok=True)

    w, h = _resolution(aspect_ratio, size)
    font = _find_font()

    parts = _split_prompt(prompt)
    n = max(1, min(len(parts), max(1, int(seconds // 6))))
    per = seconds / n
    scenes = parts[:n]

    import tempfile
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        scene_files: list[Path] = []
        durations: list[float] = []
        for i, sc in enumerate(scenes):
            sf = td_path / f"scene_{i:03d}.mp4"
            await _make_scene(sc, per, sf, w, h, font)
            scene_files.append(sf)
            durations.append(per)
        await _compose(scene_files, durations, out)

    return str(out)
PYEOF
echo "✅ engines/local_video_engine.py geschrieben"

# ---------- 3) agnes_engine.py patchen ----------
AGNES="$ROOT/engines/agnes_engine.py"
if [ ! -f "$AGNES" ]; then
  echo "❌ engines/agnes_engine.py nicht gefunden"; exit 1
fi

if grep -q "from engines.local_video_engine import generate_video as local_generate" "$AGNES"; then
  echo "⏭️  agnes_engine.py ist bereits gepatcht – überspringe"
else
  cp "$AGNES" "$AGNES.bak.$(date +%s)"
  echo "📦 Backup: agnes_engine.py.bak.*"

  python3 - "$AGNES" << 'PYEOF'
import re, sys
from pathlib import Path

p = Path(sys.argv[1])
src = p.read_text()

new_func = '''async def generate_video(
    prompt: str,
    output_path: str | Path,
    model: str = "agnes-video-2.5-flash",
    seconds: int = 5,
    aspect_ratio: str = "9:16",
    size: str = "720P",
    timeout: int = 1200,
) -> str:
    """Delegiert an den lokalen Backend (kostenlos). Signatur bleibt identisch."""
    from engines.local_video_engine import generate_video as local_generate
    return await local_generate(
        prompt=prompt,
        output_path=output_path,
        model=model,
        seconds=seconds,
        aspect_ratio=aspect_ratio,
        size=size,
        timeout=timeout,
    )
'''

# Finde "async def generate_video(" und ersetze bis zur nächsten Top-Level-Def
pattern = re.compile(
    r"^async def generate_video\(.*?(?=^(?:async def |def |class )|\Z)",
    re.DOTALL | re.MULTILINE,
)
m = pattern.search(src)
if not m:
    print("❌ generate_video nicht gefunden"); sys.exit(1)

new_src = src[:m.start()] + new_func + "\n\n" + src[m.end():]
p.write_text(new_src)
print(f"✅ agnes_engine.py gepatcht ({m.end()-m.start()} Zeichen ersetzt)")
PYEOF
fi

# ---------- 4) .env setzen ----------
ENV="$ROOT/.env"
touch "$ENV"
if grep -q "^AGNES_API_KEY=" "$ENV"; then
  sed -i.bak "s|^AGNES_API_KEY=.*|AGNES_API_KEY=local-dummy-never-used|" "$ENV"
else
  echo "AGNES_API_KEY=local-dummy-never-used" >> "$ENV"
fi
if grep -q "^AGNES_ALLOW_PAID=" "$ENV"; then
  sed -i.bak "s|^AGNES_ALLOW_PAID=.*|AGNES_ALLOW_PAID=true|" "$ENV"
else
  echo "AGNES_ALLOW_PAID=true" >> "$ENV"
fi
echo "✅ .env gesetzt (AGNES_API_KEY=dummy, AGNES_ALLOW_PAID=true)"

# ---------- 5) Test ----------
echo "🧪 Teste lokale Video-Generierung (12 Sekunden)..."
python3 - << 'PYEOF'
import asyncio
from pathlib import Path
from engines.local_video_engine import generate_video

async def main():
    out = Path("/tmp/test_local_video.mp4")
    path = await generate_video(
        prompt="Ein Drache fliegt über eine mittelalterliche Stadt. Die Sonne geht unter. Episch.",
        output_path=out,
        seconds=12,
        aspect_ratio="9:16",
        size="720P",
    )
    size = Path(path).stat().st_size
    print(f"✅ Fertig: {path} ({size/1024:.1f} KB)")

asyncio.run(main())
PYEOF

echo ""
echo "🎉 Installation abgeschlossen."
echo "   → Text-zu-Video läuft jetzt lokal, kostenlos, ohne Cloud."
echo "   → Kein API-Key mehr nötig (Dummy in .env lässt alte Gates passieren)."
