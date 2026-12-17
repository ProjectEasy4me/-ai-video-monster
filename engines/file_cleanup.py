from __future__ import annotations

import logging
import math
import re
import stat
import time
from pathlib import Path

logger = logging.getLogger(__name__)


def cleanup_stale_uploads(
    directory: str | Path,
    max_age_seconds: int = 24 * 60 * 60,
    now: float | None = None,
    protected_paths: set[str] | None = None,
) -> int:
    """Remove expired top-level uploads except files used by active jobs."""
    if type(max_age_seconds) is not int or max_age_seconds <= 0:
        raise ValueError("max_age_seconds muss eine positive ganze Zahl sein")
    if now is not None:
        if isinstance(now, bool) or not isinstance(now, (int, float)):
            raise ValueError("now muss ein endlicher Zeitstempel sein")
        try:
            finite_now = math.isfinite(now)
        except OverflowError:
            finite_now = False
        if not finite_now:
            raise ValueError("now muss ein endlicher Zeitstempel sein")

    root = Path(directory)
    if root.is_symlink() or not root.is_dir():
        return 0

    current_time = time.time() if now is None else float(now)
    cutoff = current_time - max_age_seconds
    protected = set()
    try:
        for item in protected_paths or set():
            protected.add(str(Path(item).resolve()))
    except (OSError, RuntimeError, TypeError, ValueError):
        logger.warning(
            "Geschützte Upload-Pfade konnten nicht sicher geprüft werden; "
            "Bereinigung wird übersprungen",
            exc_info=True,
        )
        return 0
    removed = 0

    for path in root.glob("*.mp4"):
        try:
            metadata = path.lstat()
            if (
                stat.S_ISREG(metadata.st_mode)
                and str(path.resolve()) not in protected
                and metadata.st_mtime < cutoff
            ):
                path.unlink()
                removed += 1
        except FileNotFoundError:
            continue
        except OSError:
            logger.warning(
                "Abgelaufener Upload konnte nicht gelöscht werden: %s", path
            )

    return removed


def cleanup_delivered_outputs(
    directory: str | Path,
    eligible_paths: set[str],
) -> int:
    """Delete only explicitly eligible, direct-child rendered output files."""
    configured_root = Path(directory)
    if configured_root.is_symlink() or not configured_root.is_dir():
        return 0
    try:
        root = configured_root.resolve()
    except (OSError, RuntimeError):
        logger.warning(
            "Ausgabeverzeichnis konnte nicht aufgelöst werden; "
            "Bereinigung wird übersprungen",
            exc_info=True,
        )
        return 0
    removed = 0
    for item in eligible_paths:
        candidate = Path(item)
        if candidate.suffix.lower() != ".mp4":
            continue
        try:
            if candidate.parent.resolve() != root:
                continue
            # lstat inspects the directory entry itself, never a symlink target.
            metadata = candidate.lstat()
            if not stat.S_ISREG(metadata.st_mode):
                continue
            path = candidate.resolve(strict=False)
            if path.parent != root:
                continue
            candidate.unlink()
            removed += 1
        except FileNotFoundError:
            continue
        except OSError:
            logger.warning("Zugestelltes Video konnte nicht gelöscht werden: %s", candidate)
    return removed


def cleanup_stale_delivery_artifacts(
    directory: str | Path,
    max_age_seconds: int = 24 * 60 * 60,
    now: float | None = None,
    protected_paths: set[str] | None = None,
) -> int:
    """Remove orphaned UUID delivery copies after a crash, never active ones."""
    if type(max_age_seconds) is not int or max_age_seconds <= 0:
        raise ValueError("max_age_seconds muss eine positive ganze Zahl sein")
    if now is not None:
        if isinstance(now, bool) or not isinstance(now, (int, float)):
            raise ValueError("now muss ein endlicher Zeitstempel sein")
        try:
            finite_now = math.isfinite(float(now))
        except (OverflowError, TypeError, ValueError):
            finite_now = False
        if not finite_now:
            raise ValueError("now muss ein endlicher Zeitstempel sein")

    configured_root = Path(directory)
    if configured_root.is_symlink() or not configured_root.is_dir():
        return 0
    try:
        root = configured_root.resolve()
        protected_stems = {Path(item).stem for item in (protected_paths or set())}
    except (OSError, RuntimeError, TypeError, ValueError):
        logger.warning("Aktive Delivery-Pfade nicht sicher prüfbar; Bereinigung übersprungen", exc_info=True)
        return 0

    cutoff = (time.time() if now is None else float(now)) - max_age_seconds
    removed = 0
    for candidate in root.glob("*.delivery.mp4"):
        if not re.fullmatch(r".+\.[0-9a-f]{32}\.delivery\.mp4", candidate.name):
            continue
        if any(candidate.name.startswith(stem + ".") for stem in protected_stems):
            continue
        try:
            metadata = candidate.lstat()
            if stat.S_ISREG(metadata.st_mode) and metadata.st_mtime < cutoff:
                candidate.unlink()
                removed += 1
        except FileNotFoundError:
            continue
        except OSError:
            logger.warning("Verwaiste komprimierte Versandkopie konnte nicht entfernt werden: %s", candidate, exc_info=True)
    return removed


def cleanup_stale_render_artifacts(
    directory: str | Path,
    max_age_seconds: int = 12 * 60 * 60,
    now: float | None = None,
) -> int:
    """Recover disk space from renderer-owned temp MP4s left by process death."""
    if type(max_age_seconds) is not int or max_age_seconds <= 0:
        raise ValueError("max_age_seconds muss eine positive ganze Zahl sein")
    if now is not None:
        if isinstance(now, bool) or not isinstance(now, (int, float)):
            raise ValueError("now muss ein endlicher Zeitstempel sein")
        try:
            if not math.isfinite(now):
                raise ValueError("now muss ein endlicher Zeitstempel sein")
        except OverflowError as exc:
            raise ValueError("now muss ein endlicher Zeitstempel sein") from exc

    root = Path(directory)
    if root.is_symlink() or not root.is_dir():
        return 0
    cutoff = (time.time() if now is None else float(now)) - max_age_seconds
    removed = 0
    for candidate in root.glob("*.processing.mp4"):
        if not re.fullmatch(r".+\.[0-9a-f]{32}\.processing\.mp4", candidate.name):
            continue
        try:
            info = candidate.lstat()
            if not stat.S_ISREG(info.st_mode) or info.st_mtime >= cutoff:
                continue
            candidate.unlink()
            removed += 1
        except FileNotFoundError:
            continue
        except OSError:
            logger.warning(
                "Verwaistes Render-Temporärartefakt konnte nicht entfernt werden: %s",
                candidate,
                exc_info=True,
            )
    return removed
