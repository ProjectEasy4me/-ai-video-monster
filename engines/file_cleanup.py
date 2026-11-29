from __future__ import annotations

import logging
import math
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
            if (
                not path.is_symlink()
                and str(path.resolve()) not in protected
                and path.is_file()
                and path.stat().st_mtime < cutoff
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
            # Never follow a symlink: cleanup must unlink only a regular file
            # that is itself a direct child of the configured output directory.
            if candidate.is_symlink():
                continue
            path = candidate.resolve(strict=False)
            if path.parent != root:
                continue
            if candidate.is_file():
                candidate.unlink()
                removed += 1
        except FileNotFoundError:
            continue
        except OSError:
            logger.warning("Zugestelltes Video konnte nicht gelöscht werden: %s", candidate)
    return removed
