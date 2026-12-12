"""Crash-durable publication helpers for same-directory temporary files."""
from __future__ import annotations

import errno
import os
import stat
from pathlib import Path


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


def fsync_directory(path: str | os.PathLike[str]) -> None:
    """Persist directory-entry changes after rename/link/unlink."""
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    descriptor = os.open(path, flags)
    try:
        _fsync_fd(descriptor)
    finally:
        os.close(descriptor)


def durable_replace(source: str | os.PathLike[str], destination: str | os.PathLike[str]) -> None:
    """Atomically replace a destination after syncing bytes and its parent."""
    source_path, destination_path = Path(source), Path(destination)
    if source_path.parent.resolve() != destination_path.parent.resolve():
        raise ValueError("Durable replacement requires a same-directory temporary file")
    fsync_file(source_path)
    os.replace(source_path, destination_path)
    fsync_directory(destination_path.parent)
