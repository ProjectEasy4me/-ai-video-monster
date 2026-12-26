#!/data/data/com.termux/files/usr/bin/bash
set -euo pipefail
cd "$(dirname "$0")"

# Backup
cp engines/local_video_engine.py "engines/local_video_engine.py.bak.$(date +%s)"
echo "📦 Backup angelegt"

# Ersetze _compose und _make_scene durch robustere Varianten
python3 - << 'PYEOF'
import re
from pathlib import Path

p = Path("engines/local_video_engine.py")
src = p.read_text()

# Robusteres _make_scene (ohne -t, mit CFR)
new_make_scene = '''async def _make_scene(
    text: str, duration: float, output: Path, w: int, h: int, font: Optional[str],
) -> None:
    color = _color_for(text)
    args = [
        "-y",
        "-f", "lavfi", "-i",
        f"color=c={color}:s={w}x{h}:r=30:d={duration:.3f}",
        "-c:v", "libx264", "-preset", "fast", "-crf", "23",
        "-pix_fmt", "yuv420p",
        "-r", "30",
    ]
    if font and text:
        safe = _sanitize(text)
        vf = (
            f"drawtext=fontfile={font}:text={safe}:fontcolor=white:"
            f"fontsize={h // 18}:x=(w-text_w)/2:y=(h-text_h)/2:"
            f"borderw=3:bordercolor=black"
        )
        args += ["-vf", vf]
    args += [str(output)]
    await _run_ffmpeg(args)
'''

# Robusteres _compose mit Timebase-Normalisierung + concat-Fallback
new_compose = '''async def _compose(scene_files: list[Path], durations: list[float],
                   output: Path, fade: float = 0.5) -> None:
    if len(scene_files) == 1:
        await _run_ffmpeg(["-y", "-i", str(scene_files[0]),
                           "-c", "copy", str(output)])
        return

    inputs: list[str] = []
    for f in scene_files:
        inputs += ["-i", str(f)]

    # Versuch 1: xfade mit Timebase-Normalisierung
    try:
        filter_parts: list[str] = []
        for i in range(len(scene_files)):
            filter_parts.append(
                f"[{i}:v]settb=AVTB,fps=30,format=yuv420p,"
                f"setpts=PTS-STARTPTS[n{i}]"
            )

        prev = "n0"
        cumulative = 0.0
        for i in range(1, len(scene_files)):
            cumulative += durations[i - 1] - fade
            out_label = "vout" if i == len(scene_files) - 1 else f"vx{i}"
            filter_parts.append(
                f"[{prev}][n{i}]xfade=transition=fade:"
                f"duration={fade}:offset={cumulative:.3f}[{out_label}]"
            )
            prev = out_label

        await _run_ffmpeg([
            "-y", *inputs,
            "-filter_complex", ";".join(filter_parts),
            "-map", "[vout]",
            "-c:v", "libx264", "-preset", "medium", "-crf", "23",
            "-pix_fmt", "yuv420p",
            "-r", "30",
            str(output),
        ])
        return
    except RuntimeError as e:
        # xfade fehlgeschlagen – Fallback: einfacher concat (kein Fade)
        pass

    # Fallback: concat-Filter (zuverlässiger, kein Fade)
    filter_parts = []
    for i in range(len(scene_files)):
        filter_parts.append(
            f"[{i}:v]settb=AVTB,fps=30,format=yuv420p,"
            f"setpts=PTS-STARTPTS[n{i}]"
        )
    concat_inputs = "".join(f"[n{i}]" for i in range(len(scene_files)))
    filter_parts.append(f"{concat_inputs}concat=n={len(scene_files)}:v=1:a=0[vout]")

    await _run_ffmpeg([
        "-y", *inputs,
        "-filter_complex", ";".join(filter_parts),
        "-map", "[vout]",
        "-c:v", "libx264", "-preset", "medium", "-crf", "23",
        "-pix_fmt", "yuv420p",
        "-r", "30",
        str(output),
    ])
'''

# Finde und ersetze _make_scene
p1 = re.compile(r"^async def _make_scene\(.*?(?=^async def |^def |^class |\Z)", re.DOTALL | re.MULTILINE)
src = p1.sub(new_make_scene + "\n\n", src, count=1)

# Finde und ersetze _compose
p2 = re.compile(r"^async def _compose\(.*?(?=^async def |^def |^class |\Z)", re.DOTALL | re.MULTILINE)
src = p2.sub(new_compose + "\n\n", src, count=1)

p.write_text(src)
print("✅ local_video_engine.py gepatcht (_make_scene + _compose)")
PYEOF

echo ""
echo "🧪 Teste lokal (12 Sekunden, 2 Szenen)..."
python3 - << 'PYEOF'
import asyncio
from pathlib import Path
from engines.local_video_engine import generate_video

async def main():
    out = Path("/tmp/test_local_video.mp4")
    path = await generate_video(
        prompt="Ein Drache fliegt über eine mittelalterliche Stadt. Die Sonne geht unter.",
        output_path=out,
        seconds=12,
        aspect_ratio="9:16",
        size="720P",
    )
    size = Path(path).stat().st_size
    print(f"✅ Fertig: {path} ({size/1024:.1f} KB)")

asyncio.run(main())
PYEOF
