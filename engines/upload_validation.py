from __future__ import annotations

from pathlib import Path
import os
import re
import stat


def _validate_limit(max_bytes: int) -> None:
    if not isinstance(max_bytes, int) or isinstance(max_bytes, bool) or max_bytes <= 0:
        raise ValueError("max_bytes muss eine positive Ganzzahl sein")


# Strict MIME media type and parameter syntax; malformed parameters and
# control characters are rejected rather than silently ignored.
_TOKEN = r"[A-Za-z0-9!#$%&'*+.^_\x60|~-]+"
_QUOTED = r'"(?:[^"\\\x00-\x1F\x7F]|\\[\t -~])*"'
_VIDEO_MIME = re.compile(
    rf"video/{_TOKEN}(?:[ \t]*;[ \t]*{_TOKEN}[ \t]*=[ \t]*(?:{_TOKEN}|{_QUOTED}))*",
    re.ASCII | re.IGNORECASE,
)


def validate_video_metadata(
    mime_type: str | None,
    file_size: int | None,
    max_bytes: int,
) -> None:
    _validate_limit(max_bytes)
    header = mime_type if isinstance(mime_type, str) else ""
    # Reject line breaks and DEL before trimming optional surrounding whitespace;
    # str.strip() alone would otherwise hide CR/LF injection at the edges.
    if any(char in header for char in ("\r", "\n", "\x7f")):
        raise ValueError("Die Datei muss ein Video sein.")
    header = header.strip()
    if not header or not _VIDEO_MIME.fullmatch(header):
        raise ValueError("Die Datei muss ein Video sein.")
    # Walk parameters so semicolons inside quoted values are not delimiters.
    subtype = re.match(_TOKEN, header[len("video/"):], flags=re.ASCII | re.IGNORECASE)
    position = len("video/") + subtype.end()
    parameter_names = set()
    while position < len(header):
        position += 1  # validated semicolon
        while position < len(header) and header[position] in " \t":
            position += 1
        name_match = re.match(_TOKEN, header[position:], flags=re.ASCII | re.IGNORECASE)
        name = name_match.group(0).casefold()
        if name in parameter_names:
            raise ValueError("Doppelte MIME-Parameter sind nicht zulässig.")
        parameter_names.add(name)
        position += len(name_match.group(0))
        while position < len(header) and header[position] in " \t":
            position += 1
        position += 1  # validated equals sign
        while position < len(header) and header[position] in " \t":
            position += 1
        if header[position] == '"':
            position += 1
            while position < len(header):
                if header[position] == "\\":
                    position += 2
                elif header[position] == '"':
                    position += 1
                    break
                else:
                    position += 1
        else:
            value_match = re.match(_TOKEN, header[position:], flags=re.ASCII | re.IGNORECASE)
            position += len(value_match.group(0))
        while position < len(header) and header[position] in " \t":
            position += 1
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
        raise ValueError("Videodatei fehlt oder kann nicht geprüft werden.") from exc
    if not stat.S_ISREG(metadata.st_mode):
        raise ValueError("Der Upload muss eine reguläre Videodatei sein.")
    if metadata.st_size <= 0:
        raise ValueError("Die Videodatei ist leer.")
    if metadata.st_size > max_bytes:
        raise ValueError("Video überschreitet das Upload-Limit.")


def remove_temporary_upload(path: str | Path, directory: str | Path) -> bool:
    """Remove only a regular, non-symlink file directly inside directory.

    Use a directory file descriptor and dir-relative operations so a path or
    symlink swap cannot redirect the final stat/unlink outside the upload dir.
    """
    root_path = Path(directory)
    candidate = Path(path)
    try:
        if candidate.name in ("", ".", ".."):
            return False
        if os.path.abspath(candidate.parent) != os.path.abspath(root_path):
            return False

        flags = os.O_RDONLY
        flags |= getattr(os, "O_DIRECTORY", 0)
        flags |= getattr(os, "O_NOFOLLOW", 0)
        directory_fd = os.open(root_path, flags)
        try:
            metadata = os.stat(candidate.name, dir_fd=directory_fd, follow_symlinks=False)
            if not stat.S_ISREG(metadata.st_mode):
                return False
            os.unlink(candidate.name, dir_fd=directory_fd)
            return True
        finally:
            os.close(directory_fd)
    except FileNotFoundError:
        return True
    except (OSError, TypeError, ValueError, RuntimeError):
        return False
