from __future__ import annotations

import math
from datetime import datetime
from typing import Any

STATUS_LABELS = {
    "queued": "Warteschlange",
    "processing": "In Bearbeitung",
    "completed": "Verarbeitung fertig",
    "failed": "Fehlgeschlagen",
    "cancelled": "Abgebrochen",
}

DELIVERY_LABELS = {
    "not_ready": "Noch nicht versandbereit",
    "pending": "Wartet auf Versand",
    "sending": "Wird gesendet",
    "sent": "Zugestellt",
    "failed": "Versand fehlgeschlagen",
}


def _format_timestamp(value: Any) -> str:
    """Format a Unix timestamp without letting corrupt DB values break /status."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "Zeit unbekannt"
    try:
        if not math.isfinite(value):
            return "Zeit unbekannt"
        return datetime.fromtimestamp(value).astimezone().strftime(
            "%d.%m.%Y %H:%M"
        )
    except (OverflowError, OSError, ValueError):
        return "Zeit unbekannt"


def format_job_status(jobs: list[dict[str, Any]]) -> str:
    """Format the newest jobs for the Telegram /status command."""
    if not jobs:
        return "Du hast noch keine Videoaufträge."

    lines = ["📋 Deine letzten Aufträge:"]
    for job in jobs:
        job_id = str(job.get("id", ""))
        status = STATUS_LABELS.get(str(job.get("status", "")), "Unbekannt")
        delivery = DELIVERY_LABELS.get(
            str(job.get("delivery_status", "not_ready")),
            "Unbekannt",
        )
        created = _format_timestamp(job.get("created_at"))

        lines.extend([
            "",
            f"🆔 {job_id[:12] or 'Unbekannt'}",
            f"Status: {status}",
            f"Versand: {delivery}",
            f"Erstellt: {created}",
        ])

    return "\n".join(lines)
