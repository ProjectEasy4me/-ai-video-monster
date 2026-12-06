from __future__ import annotations

from typing import Optional


def _state(ok: bool) -> str:
    return "🟢 Aktiv" if ok else "🔴 Nicht aktiv"


def format_runtime_health(
    *,
    database_ok: bool,
    processing_worker: bool,
    delivery_worker: bool,
    maintenance_task: bool,
    free_bytes: Optional[int],
) -> str:
    """Build a compact, privacy-safe runtime report for the Telegram owner."""
    lines = [
        "🩺 AI VIDEO MONSTER – Systemstatus",
        "",
        f"Datenbank: {_state(database_ok)}",
        f"Video-Worker: {_state(processing_worker)}",
        f"Versand-Worker: {_state(delivery_worker)}",
        f"Dateiwartung: {_state(maintenance_task)}",
    ]

    if type(free_bytes) is int and free_bytes >= 0:
        free_gib = free_bytes / (1024 ** 3)
        lines.append(f"Freier Speicher: {free_gib:.1f} GB")
        if free_bytes < 1024 ** 3:
            lines.append("⚠️ Weniger als 1 GB Speicher frei.")
    else:
        lines.append("Freier Speicher: Unbekannt")

    components = (
        database_ok,
        processing_worker,
        delivery_worker,
        maintenance_task,
    )
    lines.extend([
        "",
        "Gesamtstatus: " + ("🟢 Betriebsbereit" if all(components) else "🟠 Prüfung nötig"),
    ])
    return "\n".join(lines)
