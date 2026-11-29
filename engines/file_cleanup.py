from __future__ import annotations

import logging
import time
from pathlib import Path

logger = logging.getLogger(__name__)


def cleanup_stale_uploads(
    directory: str | Path,
    max_age_seconds: int = 24 * 60 * 60,
    now: float | None = None,
) -> int:
    """Remove expired top-level uploads without touching rendered output files."""
    if max_age_seconds <= 0:
        raise ValueError("max_age_seconds muss positiv sein")

    root = Path(directory)
    if not root.is_dir():
        return 0

    current_time = time.time() if now is None else float(now)
    cutoff = current_time - max_age_seconds
    removed = 0

    for path in root.glob("*.mp4"):
        try:
            if (\n                str(path.resolve()) not in protected\n                and path.is_file()\n                and path.stat().st_mtime < cutoff\n            ):
                path.unlink()
                removed += 1
        except FileNotFoundError:
            continue
        except OSError:
            logger.warning("Abgelaufener Upload konnte nicht gelöscht werden: %s", path)

    return removed
