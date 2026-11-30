"""Safe, user-facing messages for failed video processing."""


def format_processing_failure(exc: BaseException) -> str:
    """Describe a processing failure without exposing provider response text."""
    error_type = type(exc).__name__
    if not error_type.isidentifier():
        error_type = "UnbekannterFehler"
    return (
        "❌ Dein Video konnte leider nicht verarbeitet werden.\n"
        f"Fehlerart: {error_type}"
    )
