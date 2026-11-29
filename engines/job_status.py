from __future__ import annotations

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
        created_at = job.get("created_at")
        if isinstance(created_at, (int, float)):
            created = datetime.fromtimestamp(created_at).astimezone().strftime(
                "%d.%m.%Y %H:%M"
            )
        else:
            created = "Zeit unbekannt"

        lines.extend([
            "",
            f"🆔 {job_id[:12] or 'Unbekannt'}",
            f"Status: {status}",
            f"Versand: {delivery}",
            f"Erstellt: {created}",
        ])

    return "\n".join(lines)
