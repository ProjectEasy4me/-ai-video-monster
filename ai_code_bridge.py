from pathlib import Path
from datetime import datetime
import subprocess
import shutil
import sys

ROOT = Path(__file__).resolve().parent
PATCH = ROOT / "incoming.patch"
BACKUPS = ROOT / ".git" / "bridge_backups"


def run(args):
    print("\n>>>", " ".join(args))
    result = subprocess.run(args, cwd=ROOT)
    return result.returncode == 0


def main():
    if not PATCH.is_file() or PATCH.stat().st_size == 0:
        print("FEHLER: incoming.patch fehlt oder ist leer.")
        return 1

    # Keine vorhandenen Änderungen überschreiben
    if not run(["git", "diff", "--quiet"]):
        print("ABBRUCH: Es gibt ungesicherte Änderungen.")
        return 1

    if not run(["git", "diff", "--cached", "--quiet"]):
        print("ABBRUCH: Es gibt vorgemerkte Änderungen.")
        return 1

    BACKUPS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = BACKUPS / f"patch_{stamp}.patch"
    shutil.copy2(PATCH, backup)

    if not run(["git", "apply", "--check", str(PATCH)]):
        print("FEHLER: Patch-Prüfung fehlgeschlagen.")
        return 1

    if not run(["git", "apply", str(PATCH)]):
        print("FEHLER: Patch konnte nicht angewendet werden.")
        return 1

    checks = [
        ["python", "-m", "py_compile", "bot.py",
         "engines/agnes_engine.py", "engines/database.py",
         "engines/delivery_worker.py", "engines/errors.py",
         "engines/processor.py", "engines/prompt_engine.py",
         "engines/video_engine.py", "engines/worker.py",
         "test_delivery.py", "test_processor.py", "test_worker.py"],
        ["python", "test_processor.py"],
        ["python", "test_worker.py"],
        ["python", "test_delivery.py"],
    ]

    for command in checks:
        if not run(command):
            print("\nTEST FEHLGESCHLAGEN – Änderung wird zurückgerollt.")
            if run(["git", "apply", "-R", str(PATCH)]):
                print("ROLLBACK ERFOLGREICH.")
            else:
                print("ACHTUNG: Automatischer Rollback fehlgeschlagen!")
                print("Sicherung:", backup)
            return 1

    PATCH.unlink()
    print("\nALLE PRÜFUNGEN BESTANDEN.")
    print("Patch-Sicherung:", backup)
    print("Änderungen sind angewendet, aber noch nicht committed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
