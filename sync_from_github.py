from pathlib import Path
from datetime import datetime
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def run(args):
    print("\n>>>", " ".join(map(str, args)), flush=True)
    return subprocess.run(args, cwd=ROOT).returncode == 0


def output(args):
    result = subprocess.run(
        args, cwd=ROOT, capture_output=True, text=True
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or "Befehl fehlgeschlagen")
    return result.stdout.strip()


def main():
    branch = output(["git", "branch", "--show-current"])
    if branch != "main":
        print("ABBRUCH: Bitte zuerst auf dem Branch main wechseln.")
        return 1

    if output(["git", "status", "--porcelain"]):
        print("ABBRUCH: Lokale Änderungen vorhanden. Erst sichern.")
        return 1

    if not run(["git", "fetch", "origin", "main"]):
        print("FEHLER: GitHub konnte nicht abgerufen werden.")
        return 1

    old = output(["git", "rev-parse", "HEAD"])
    remote = output(["git", "rev-parse", "origin/main"])

    if old == remote:
        print("\nAlles aktuell. Keine Änderungen vorhanden.")
        return 0

    if not run(["git", "merge-base", "--is-ancestor", old, remote]):
        print("ABBRUCH: Kein sicherer Fast-Forward möglich.")
        return 1

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = "backup/pre-sync-" + stamp

    if not run(["git", "branch", backup, old]):
        print("FEHLER: Sicherheitsbranch konnte nicht erstellt werden.")
        return 1

    if not run(["git", "merge", "--ff-only", "origin/main"]):
        print("FEHLER: Update konnte nicht übernommen werden.")
        return 1

    checks = [
        [sys.executable, "-m", "py_compile",
         "bot.py", "ai_code_bridge.py",
         "engines/agnes_engine.py", "engines/database.py",
         "engines/delivery_worker.py", "engines/errors.py",
         "engines/processor.py", "engines/prompt_engine.py",
         "engines/video_engine.py", "engines/worker.py",
         "test_delivery.py", "test_processor.py", "test_worker.py"],
        [sys.executable, "test_processor.py"],
        [sys.executable, "test_worker.py"],
        [sys.executable, "test_delivery.py"],
    ]

    for command in checks:
        if not run(command):
            print("\nTEST FEHLGESCHLAGEN – Update wird zurückgesetzt.")
            if run(["git", "reset", "--hard", old]):
                print("ROLLBACK ERFOLGREICH.")
                print("Sicherungsbranch:", backup)
            else:
                print("ACHTUNG: Rollback fehlgeschlagen!")
            return 1

    print("\nUPDATE ERFOLGREICH.")
    print("Alle Prüfungen bestanden.")
    print("Vorheriger Stand gesichert unter:", backup)
    return 0


if __name__ == "__main__":
    sys.exit(main())
