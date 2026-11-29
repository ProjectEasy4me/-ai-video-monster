from __future__ import annotations

from pathlib import Path


def _validate_limit(max_bytes: int) -> None:
    if not isinstance(max_bytes, int) or isinstance(max_bytes, bool) or max_bytes <= 0:
        raise ValueError("max_bytes muss eine positive Ganzzahl sein")


def validate_video_metadata(mime_type: str | None, file_size: int | None, max_bytes: int) -> None:
    _validate_limit(max_bytes)
    if not mime_type or not mime_type.lower().startswith("video/"):
        raise ValueError("Die Datei muss ein Video sein.")
    if file_size is not None:
        if not isinstance(file_size, int) or isinstance(file_size, bool) or file_size < 0:
            raise ValueError("Ungültige Videogröße.")
        if file_size > max_bytes:
            raise ValueError("Video zu groß.")


def validate_downloaded_video(path: str | Path, max_bytes: int) -> None:
    _validate_limit(max_bytes)
    file = Path(path)
    if not file.is_file():
        raise ValueError("Videodatei fehlt nach dem Download.")
    if file.stat().st_size <= 0:
        raise ValueError("Die Videodatei ist leer.")
    if file.stat().st_size > max_bytes:
        raise ValueError("Video überschreitet das Upload-Limit.")
