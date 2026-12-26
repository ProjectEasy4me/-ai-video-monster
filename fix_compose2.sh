#!/data/data/com.termux/files/usr/bin/bash
set -euo pipefail
cd "$(dirname "$0")"

cp engines/local_video_engine.py "engines/local_video_engine.py.bak.$(date +%s)"
echo "📦 Backup angelegt"

python3 - << 'PYEOF'
import re
from pathlib import Path

p = Path("engines/local_video_engine.py")
src = p.read_text()

new_run_ffmpeg = '''async def _run_ffmpeg(args: list[str]) -> None:
    proc = await asyncio.create_subprocess_exec(
        _ffmpeg_bin(), "-hide_banner", "-loglevel", "error", *args,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    _, stderr = await proc.communicate()
    if proc.returncode != 0:
        msg = stderr.decode(errors="ignore")
        raise RuntimeError(f"ffmpeg failed (rc={proc.returncode}): {msg[-2000:]}")
'''

new_compose = '''async def _compose(scene_files: list[Path], durations: list[float],
                   output: Path, fade: float = 0.5) -> None:
    if len(scene_files) == 1:
        await _run_ffmpeg(["-y", "-i", str(scene_files[0]),
                           "-c", "copy", str(output)])
        return

    import tempfile
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt",
                                     delete=False) as f:
        for sf in scene_files:
            f.write(f"file '{sf.absolute()}'\\n")
        list_file = f.name

    try:
        try:
            await _run_ffmpeg([
                "-y", "-f", "concat", "-safe", "0",
                "-i", list_file, "-c", "copy",
                str(output),
            ])
            return
        except RuntimeError:
            pass

        await _run_ffmpeg([
            "-y", "-f", "concat", "-safe", "0",
            "-i", list_file,
            "-c:v", "libx264", "-preset", "medium", "-crf", "23",
            "-pix_fmt", "yuv420p",
            str(output),
        ])
    finally:
        try:
            os.unlink(list_file)
        except Exception:
            pass
'''

p1 = re.compile(r"^async def _run_ffmpeg\\(.*?(?=^async def |^def |^class |\\Z)", re.DOTALL | re.MULTILINE)
src = p1.sub(new_run_ffmpeg + "\n\n", src, count=1)

p2 = re.compile(r"^async def _compose\\(.*?(?=^async def |^def |^class |\\Z)", re.DOTALL | re.MULTILINE)
src = p2.sub(new_compose + "\n\n", src, count=1)

p.write_text(src)
print("✅ local_video_engine.py gepatcht")
PYEOF

echo ""
echo "🧪 Teste..."
python3 - << 'PYEOF'
import asyncio, traceback
from pathlib import Path

async def main():
    try:
        from engines.local_video_engine import generate_video
        out = Path.home() / "test_local_video.mp4"
        path = await generate_video(
            prompt="Ein Drache fliegt über eine mittelalterliche Stadt. Die Sonne geht unter.",
            output_path=out,
            seconds=12,
            aspect_ratio="9:16",
            size="720P",
        )
        size = Path(path).stat().st_size
        print(f"✅ Fertig: {path} ({size/1024:.1f} KB)")
    except Exception as e:
        print(f"❌ Fehler: {type(e).__name__}: {e}")
        traceback.print_exc()

asyncio.run(main())
PYEOF
