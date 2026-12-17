from __future__ import annotations

import math
from datetime import datetime
from typing import Any

SAFE_ERROR_TYPES = frozenset({
    "RuntimeError", "ValueError", "TypeError", "TimeoutError", "OSError",
    "FileNotFoundError", "PermissionError", "ConnectionError",
    "BadRequest", "Forbidden", "NetworkError", "RetryAfter",
})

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
    "quarantined": "Quarantäne · manuelle Prüfung",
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


def _safe_error_type(value: Any) -> str:
    """Expose an exception class, never provider text, paths, URLs or secrets."""
    if not isinstance(value, str) or not value.strip():
        return "Details ausgeblendet"
    error_type = value.split(":", 1)[0].strip()
    if error_type not in SAFE_ERROR_TYPES:
        return "Details ausgeblendet"
    return error_type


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

        attempts = job.get("attempts")
        max_attempts = job.get("max_attempts")
        if (
            type(attempts) is int
            and attempts >= 0
            and type(max_attempts) is int
            and max_attempts > 0
            and attempts <= max_attempts
        ):
            lines.append(f"Verarbeitungsversuche: {attempts}/{max_attempts}")

        delivery_attempts = job.get("delivery_attempts")
        max_delivery_attempts = job.get("max_delivery_attempts")
        if (
            type(delivery_attempts) is int
            and delivery_attempts >= 0
            and type(max_delivery_attempts) is int
            and max_delivery_attempts > 0
            and delivery_attempts <= max_delivery_attempts
        ):
            lines.append(
                f"Versandversuche: {delivery_attempts}/{max_delivery_attempts}"
            )

        retry_at = job.get("next_delivery_at")
        if delivery == DELIVERY_LABELS["pending"] and retry_at is not None:
            lines.append(f"Nächster Versandversuch: {_format_timestamp(retry_at)}")

        detail = job.get("error")
        if isinstance(detail, str) and detail.strip():
            lines.append(f"Fehler: {_safe_error_type(detail)}")

        delivery_error = job.get("delivery_error")
        if isinstance(delivery_error, str) and delivery_error.strip():
            lines.append(f"Versandfehler: {_safe_error_type(delivery_error)}")
            if (
                delivery == DELIVERY_LABELS["failed"]
                and 12 <= len(job_id) <= 32
                and all(character in "0123456789abcdef" for character in job_id.lower())
            ):
                lines.append(f"Versand erneut versuchen: /retrydelivery {job_id[:12]}")
            if "manuelle Prüfung vor erneutem Senden erforderlich" in delivery_error:
                if delivery == DELIVERY_LABELS["quarantined"]:
                    lines.append(
                        "⚠️ Telegram-Annahme unklar. Chat prüfen und laufenden Upload ausschließen; "
                        "bewusste Freigabe: /retrydelivery AUFTRAGSNUMMER DUPLICATE_RISK."
                    )
                else:
                    lines.append(
                        "⚠️ Unklar, ob Telegram das Video bereits erhalten hat. "
                        "Prüfe zuerst den Chat; erst danach /retrydelivery "
                        "AUFTRAGSNUMMER verwenden (Duplikat möglich)."
                    )

    return "\n".join(lines)


def format_job_summary(summary: dict[str, dict[str, int]]) -> str:
    """Format aggregate counts returned by database.get_job_summary."""
    jobs = summary.get("jobs", {}) if isinstance(summary, dict) else {}
    deliveries = summary.get("deliveries", {}) if isinstance(summary, dict) else {}

    def count(source: dict, key: str) -> int:
        value = source.get(key, 0)
        return value if type(value) is int and value >= 0 else 0

    return "\n".join([
        "📊 Auftragsübersicht:",
        f"⏳ Wartend: {count(jobs, 'queued')}",
        f"⚙️ In Bearbeitung: {count(jobs, 'processing')}",
        f"✅ Fertig verarbeitet: {count(jobs, 'completed')}",
        f"❌ Fehlgeschlagen: {count(jobs, 'failed')}",
        f"🚫 Abgebrochen: {count(jobs, 'cancelled')}",
        "",
        f"📨 Versand ausstehend: {count(deliveries, 'pending')}",
        f"📦 Zugestellt: {count(deliveries, 'sent')}",
        f"⚠️ Versand fehlgeschlagen: {count(deliveries, 'failed')}",
        f"🔒 In Versand-Quarantäne: {count(deliveries, 'quarantined')}",
    ])

