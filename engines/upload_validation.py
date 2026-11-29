from __future__ import annotations

from pathlib import Path


def validate_video_metadata(mime_type: str | None, file_size: int | None, max_bytes: int) -> None:
    if not mime_type or not mime_type.lower().startswith("video/"):
        raise ValueError("Die Datei muss ein Video sein.")
    if file_size is not None and file_size > max_bytes:
        raise ValueError("Video zu groß.")


def validate_downloaded_video(path: str | Path, max_bytes: int) -> None:
    file = Path(path)
    if not file.is_file():
        raise ValueError("Videodatei fehlt nach dem Download.")
    if file.stat().st_size <= 0:
        raise ValueError("Die Videodatei ist leer.")
    if file.stat().st_size > max_bytes:
        raise ValueError("Video überschreitet das Upload-Limit.")
