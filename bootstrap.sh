#!/data/data/com.termux/files/usr/bin/bash
set -euo pipefail
cd "$(dirname "$0")"

USER="ProjectEasy4me"
REPO_URL="git@github.com:${USER}/ai-video-monster.git"

echo "=== 1. SSH-Host-Key (github.com) ==="
mkdir -p ~/.ssh
ssh-keyscan -t ed25519 github.com >> ~/.ssh/known_hosts 2>/dev/null || true
echo "OK"

echo "=== 2. Stage 1.5: Stub ==="
if grep -q "STAGE 1.5: Bezahlte Agnes-API" engines/agnes_engine.py; then
  echo "schon gestubbt"
else
  cat >> engines/agnes_engine.py << 'PYEOF'


# === STAGE 1.5: Bezahlte Agnes-API deaktiviert ===
async def _request(method, url, key, payload, timeout):
    raise RuntimeError(
        "Bezahlte Agnes-API ist deaktiviert (Stage 1.5). "
        "Text-zu-Video laeuft lokal ueber engines/local_video_engine."
    )

def _download(url, destination, max_bytes=None):
    raise RuntimeError("Bezahlte Agnes-Downloads sind deaktiviert (Stage 1.5).")
PYEOF
  echo "Stub angehaengt"
fi

echo "=== 3. Smoke-Test ==="
python3 -c "
import asyncio
from pathlib import Path
async def main():
    from engines.agnes_engine import generate_video, _request
    out = Path.home() / 'test_stage15.mp4'
    p = await generate_video(prompt='Test. Zweite Szene.', output_path=out, seconds=6, aspect_ratio='9:16', size='720P')
    print('OK generate_video:', p)
    try:
        await _request('GET', 'x', 'k', None, 1)
        raise SystemExit('ERROR: _request sollte werfen')
    except RuntimeError:
        print('OK _request wirft')
asyncio.run(main())
"

echo "=== 4. Git Setup ==="
cat > .gitignore << 'GIEOF'
__pycache__/
*.pyc
.env
*.bak
*.bak.*
.mypy_cache/
.pytest_cache/
tmp/
*.log
.DS_Store
GIEOF

if [ ! -d .git ]; then git init -b main; fi
if ! git remote get-url origin >/dev/null 2>&1; then
  git remote add origin "$REPO_URL"
fi

git add -A
git -c user.email="termux@local" -c user.name="termux" commit -m "bootstrap: stage 1.5 + git automation" || echo "(nichts zu committen)"

echo "=== 5. Push zu GitHub ==="
git push -u origin main

echo ""
echo "=== FERTIG ==="
echo "Repo: https://github.com/${USER}/ai-video-monster"
