"""Crash-durable publication helpers for same-directory temporary files."""
from __future__ import annotations

import errno
import logging
import os
import stat
from pathlib import Path

logger = logging.getLogger(__name__)

_UNSUPPORTED_DIRECTORY_FSYNC_ERRNOS = frozenset(
    value
    for value in (
        errno.EINVAL,
        errno.EROFS,
        getattr(errno, "EOPNOTSUPP", None),
        getattr(errno, "ENOTSUP", None),
    )
    if value is not None
)


def _fsync_fd(descriptor: int) -> None:
    """Retry fsync when a signal interrupts the syscall (including on Bionic)."""
    while True:
        try:
            os.fsync(descriptor)
            return
        except InterruptedError as exc:
            if exc.errno not in (None, errno.EINTR):
                raise


def fsync_file(path: str | os.PathLike[str]) -> None:
    """Flush a regular file's data and metadata without following symlinks."""
    flags = os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags)
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise ValueError("Publication source must be a regular file")
        _fsync_fd(descriptor)
    finally:
        os.close(descriptor)


def fsync_directory(path: str | os.PathLike[str]) -> bool:
    """Persist directory-entry changes; False means the filesystem rejects directory fsync."""
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    descriptor = os.open(path, flags)
    try:
        try:
            _fsync_fd(descriptor)
        except OSError as exc:
            # Android's vold and some FUSE/filesystem implementations report
            # unsupported directory synchronization with EINVAL, EROFS,
            # EOPNOTSUPP or ENOTSUP. The rename has already happened, so report
            # degraded durability rather than misreporting publication failure.
            if exc.errno in _UNSUPPORTED_DIRECTORY_FSYNC_ERRNOS:
                logger.warning(
                    "Directory fsync unsupported for %s; publication is atomic but not fully crash-durable",
                    path,
                )
                return False
            raise
    finally:
        os.close(descriptor)
    return True


def durable_replace(source: str | os.PathLike[str], destination: str | os.PathLike[str]) -> bool:
    """Atomically publish synced bytes; False means directory durability is unconfirmed.

    Once os.replace succeeds, the destination is already published and the
    source no longer exists. A subsequent directory-fsync I/O error cannot
    roll that publication back. Report degraded crash durability instead of
    raising a false publication failure that would trigger an unsafe retry.
    """
    source_path, destination_path = Path(source), Path(destination)
    if source_path.parent.resolve() != destination_path.parent.resolve():
        raise ValueError("Durable replacement requires a same-directory temporary file")
    fsync_file(source_path)
    os.replace(source_path, destination_path)
    try:
        return fsync_directory(destination_path.parent)
    except OSError:
        logger.warning(
            "Datei wurde atomar veröffentlicht, aber Verzeichnis-fsync schlug fehl; "
            "Crash-Dauerhaftigkeit ist nicht bestätigt: %s",
            destination_path,
            exc_info=True,
        )
        return False
