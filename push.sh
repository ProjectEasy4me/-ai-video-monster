#!/data/data/com.termux/files/usr/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
MSG="${1:-update}"
git add -A
git -c user.email="termux@local" -c user.name="termux" commit -m "$MSG" || echo "(nichts zu committen)"
git push
echo "✅ Gepusht: $MSG"
