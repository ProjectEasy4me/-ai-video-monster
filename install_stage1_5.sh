#!/data/data/com.termux/files/usr/bin/bash
set -euo pipefail
cd "$(dirname "$0")"

cp engines/agnes_engine.py "engines/agnes_engine.py.bak.stage15.$(date +%s)"
echo "📦 Backup angelegt"

python3 - << 'PYEOF'
import re
from pathlib import Path

p = Path("engines/agnes_engine.py")
src = p.read_text()

if "Bezahlte Agnes-API ist deaktiviert" in src:
    print("⏭️  _request ist bereits gestubbt – nichts zu tun")
    raise SystemExit(0)

stub_request = '''async def _request(method, url, key, payload, timeout):
    """STAGE 1.5: Bezahlte Agnes-API deaktiviert. Kein HTTP, kein Geld.
    generate_video() delegiert an engines.local_video_engine und ruft _request NICHT.
    Tests mit patch.object(agnes_engine, "_request", ...) laufen weiter."""
    raise RuntimeError(
        "Bezahlte Agnes-API ist deaktiviert (Stage 1.5). "
        "Text-zu-Video läuft lokal über engines/local_video_engine. "
        "Wenn dieser Fehler auftritt, versucht ein Codepfad, Agnes direkt aufzurufen."
    )
'''

stub_download = '''def _download(url, destination, max_bytes=None):
    """STAGE 1.5: Download von Agnes-URLs deaktiviert."""
    raise RuntimeError(
        "Bezahlte Agnes-Downloads sind deaktiviert (Stage 1.5). "
        "Lokale Videos kommen aus engines/local_video_engine."
    )
'''

p1 = re.compile(r"^async def _request\(.*?(?=^(?:async def |def |class )|\Z)", re.DOTALL | re.MULTILINE)
m1 = p1.search(src)
if not m1:
    print("❌ _request nicht gefunden"); raise SystemExit(1)
src = src[:m1.start()] + stub_request + "\n\n" + src[m1.end():]
print(f"✅ _request gestubbt ({m1.end()-m1.start()} Zeichen ersetzt)")

p2 = re.compile(r"^(async )?def _download\(.*?(?=^(?:async def |def |class )|\Z)", re.DOTALL | re.MULTILINE)
m2 = p2.search(src)
if m2:
    src = src[:m2.start()] + stub_download + "\n\n" + src[m2.end():]
    print(f"✅ _download gestubbt ({m2.end()-m2.start()} Zeichen ersetzt)")
else:
    print("⚠️  _download nicht gefunden – überspringe")

p.write_text(src)
print("✅ agnes_engine.py gepatcht")
PYEOF

echo ""
echo "🧪 Test 1: generate_video delegiert weiter (lokal)"
python3 -c "
import asyncio
from pathlib import Path
async def main():
    from engines.agnes_engine import generate_video
    out = Path.home() / 'test_stage15.mp4'
    p = await generate_video(
        prompt='Ein Drache fliegt über eine Stadt. Die Sonne geht unter.',
        output_path=out, seconds=6, aspect_ratio='9:16', size='720P')
    print('✅ generate_video OK:', p, f'({Path(p).stat().st_size/1024:.1f} KB)')
asyncio.run(main())
"

echo ""
echo "🧪 Test 2: _request wirft (bezahlter Pfad tot)"
python3 -c "
import asyncio
from engines.agnes_engine import _request
async def main():
    try:
        await _request('GET', 'https://example.invalid/x', 'key', None, 1)
        print('❌ _request sollte werfen')
    except RuntimeError as e:
        print('✅ _request wirft:', str(e)[:80])
asyncio.run(main())
"

echo ""
echo "🎉 Stage 1.5 fertig. Bezahlter Pfad tot, lokaler Pfad läuft."
