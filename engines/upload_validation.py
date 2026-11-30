from __future__ import annotations

from pathlib import Path
import re
import stat


def _validate_limit(max_bytes: int) -> None:
    if not isinstance(max_bytes, int) or isinstance(max_bytes, bool) or max_bytes <= 0:
        raise ValueError("max_bytes muss eine positive Ganzzahl sein")


# RFC-style media type token and parameter parsing. Quoted values may contain
# escaped characters, but raw control characters and malformed parameters fail.
_TOKEN = r"[A-Za-z0-9!#$%&'*+.^_`|~-]+"
_QUOTED = r'"(?:[	 !#-[]-~]|\\[	 -~])*"'
_VIDEO_MIME = re.compile(
    rf"video/{_TOKEN}(?:\s*;\s*{_TOKEN}\s*=\s*(?:{_TOKEN}|{_QUOTED}))*",
    re.ASCII,
)


def validate_video_metadata(
    mime_type: str | None,
    file_size: int | None,
    max_bytes: int,
) -> None:
    _validate_limit(max_bytes)

    header = mime_type.strip() if isinstance(mime_type, str) else ""
    if not header or not _VIDEO_MIME.fullmatch(header):
        raise ValueError("Die Datei muss ein Video sein.")

    if file_size is not None:
        if not isinstance(file_size, int) or isinstance(file_size, bool) or file_size < 0:
            raise ValueError("Ungültige Videogröße.")
        if file_size == 0:
            raise ValueError("Die Videodatei ist leer.")
        if file_size > max_bytes:
            raise ValueError("Video zu groß.")


def validate_downloaded_video(path: str | Path, max_bytes: int) -> None:
    _validate_limit(max_bytes)
    file = Path(path)
    try:
        metadata = file.lstat()
    except OSError as exc:
        raise ValueError(
            "Videodatei fehlt oder kann nicht geprüft werden."
        ) from exc
    if not stat.S_ISREG(metadata.st_mode):
        raise ValueError("Der Upload muss eine reguläre Videodatei sein.")
    if metadata.st_size <= 0:
        raise ValueError("Die Videodatei ist leer.")
    if metadata.st_size > max_bytes:
        raise ValueError("Video überschreitet das Upload-Limit.")


def remove_temporary_upload(path: str | Path, directory: str | Path) -> bool:
    """Remove only a regular, non-symlink file directly inside directory."""
    root_path = Path(directory)
    candidate = Path(path)
    try:
        if root_path.is_symlink() or candidate.parent.resolve() != root_path.resolve():
            return False
        metadata = candidate.lstat()
        if not stat.S_ISREG(metadata.st_mode):
            return False
        candidate.unlink()
        return True
    except FileNotFoundError:
        return True
    except (OSError, TypeError, ValueError, RuntimeError):
        return False
