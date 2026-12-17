"""Safe, user-facing messages for failed video processing."""


def is_paid_generation_allowed(allow_paid: str | None) -> bool:
    """Return true only for an explicit, recognized paid-generation opt-in."""
    return isinstance(allow_paid, str) and allow_paid.strip().lower() in {
        "1", "true", "yes", "on",
    }


def format_text_to_video_availability(api_key: str | None, allow_paid: str | None) -> str:
    """Explain text-to-video availability without implying that an API key is free."""
    if not api_key:
        return "🤖 KI-Videoerstellung ist aktuell nicht eingerichtet.\n\n"

    allowed = is_paid_generation_allowed(allow_paid)
    if not allowed:
        return (
            "🤖 KI-Videoerstellung ist aus Kostenschutz standardmäßig deaktiviert. "
            "Ein API-Schlüssel allein reicht nicht.\n"
            "Lokale Videobearbeitung bleibt kostenlos nutzbar.\n\n"
        )

    return (
        "🤖 KI-Videoerstellung ist ausdrücklich freigegeben. "
        "Externe Anbietergebühren können anfallen.\n\n"
    )


def format_processing_failure(exc: BaseException) -> str:
    """Describe a processing failure without exposing provider response text."""
    error_type = type(exc).__name__
    if not error_type.isidentifier():
        error_type = "UnbekannterFehler"
    return (
        "❌ Dein Video konnte leider nicht verarbeitet werden.\n"
        f"Fehlerart: {error_type}"
    )
