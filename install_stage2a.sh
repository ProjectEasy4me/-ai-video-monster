#!/data/data/com.termux/files/usr/bin/bash
set -euo pipefail

echo "=== Stage 2a: Pakete installieren ==="

echo "→ python-numpy (Termux-Paket, besser als pip)"
pkg install -y python-numpy >/dev/null

echo "→ python-pillow (Termux-Paket)"
pkg install -y python-pillow >/dev/null || pip install Pillow

echo "→ onnxruntime (versuche Termux-Paket, sonst pip)"
pkg install -y python-onnxruntime 2>/dev/null || pip install onnxruntime

echo ""
echo "=== Test: Import ==="
python3 - << 'PYEOF'
import sys

results = {}
for name, mod in [("numpy", "numpy"), ("PIL", "PIL"), ("onnxruntime", "onnxruntime")]:
    try:
        m = __import__(mod)
        results[name] = f"✅ {getattr(m, '__version__', 'ok')}"
    except ImportError as e:
        results[name] = f"❌ {e}"

for k, v in results.items():
    print(f"  {k}: {v}")

if any("❌" in v for v in results.values()):
    print("\n⚠️  Nicht alle Pakete installiert.")
    print("    onnxruntime auf Termux ist manchmal tricky – wir schauen dann separat.")
    sys.exit(1)

print("\n=== Test: Einfache Operationen ===")
import numpy as np
arr = np.zeros((3, 3), dtype=np.float32)
print(f"  numpy: array shape={arr.shape} OK")

from PIL import Image
img = Image.new("RGB", (64, 64), color=(255, 0, 0))
print(f"  PIL: image size={img.size} mode={img.mode} OK")

import onnxruntime as ort
print(f"  onnxruntime: providers={ort.get_available_providers()}")

print("\n✅ Stage 2a: alle Pakete OK")
PYEOF
