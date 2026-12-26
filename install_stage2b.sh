#!/data/data/com.termux/files/usr/bin/bash
set -euo pipefail
cd "$(dirname "$0")"

SDCPP="$HOME/stable-diffusion.cpp"

echo "=== Stage 2b: stable-diffusion.cpp bauen ==="

if [ -x "$SDCPP/build/bin/sd" ] || [ -x "$SDCPP/build/bin/sd-cli" ]; then
    echo "⏭️  schon gebaut:"
    ls -lh "$SDCPP/build/bin/" 2>/dev/null
    exit 0
fi

echo "→ Klone (mit Submodules)..."
if [ ! -d "$SDCPP" ]; then
    git clone --recursive --depth 1 https://github.com/leejet/stable-diffusion.cpp.git "$SDCPP"
fi

cd "$SDCPP"

echo "→ cmake configure..."
cmake -B build -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++

echo "→ build (kann 10-30 Min dauern, kein Input nötig)..."
NPROC=$(nproc)
echo "   nutze $NPROC Kerne"
cmake --build build -j"$NPROC"

echo ""
echo "=== Binaries ==="
find build -type f -executable \( -name "sd" -o -name "sd-cli" \) -ls 2>/dev/null

BIN=$(find build -type f -executable \( -name "sd" -o -name "sd-cli" \) 2>/dev/null | head -1)
echo ""
echo "=== Test: $BIN --help ==="
if [ -n "$BIN" ]; then
    "$BIN" --help 2>&1 | head -25 || true
fi

echo ""
echo "✅ Stage 2b fertig."
