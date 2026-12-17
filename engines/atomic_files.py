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


def rename_exchange(
    source: str | os.PathLike[str],
    destination: str | os.PathLike[str],
) -> None:
    """Atomically exchange two same-filesystem names using Linux renameat2.

    RENAME_EXCHANGE (2) moves the old destination to source while publishing
    source at destination. It preserves both directory entries across the
    exchange, including symlinks as links. This is a primitive, not a
    compare-and-swap: callers must inspect the displaced source and must not
    assume a later rollback is race-free.

    Android/Bionic builds that do not export renameat2 fail closed with
    ENOSYS. No architecture-specific syscall-number fallback is attempted.
    """
    source_path, destination_path = Path(source), Path(destination)
    if source_path.parent.resolve() != destination_path.parent.resolve():
        raise ValueError("Atomic exchange requires a same-directory source and destination")
    libc = ctypes.CDLL(None, use_errno=True)
    renameat2 = getattr(libc, "renameat2", None)
    if renameat2 is None:
        raise OSError(errno.ENOSYS, os.strerror(errno.ENOSYS), str(destination_path))
    renameat2.argtypes = (
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    )
    renameat2.restype = ctypes.c_int
    while True:
        result = renameat2(
            -100,
            os.fsencode(source_path),
            -100,
            os.fsencode(destination_path),
            2,
        )
        if result == 0:
            return
        error_number = ctypes.get_errno()
        if error_number == errno.EINTR:
            continue
        raise OSError(
            error_number,
            os.strerror(error_number),
            str(destination_path),
        )


def capture_destination_identity(path: str | os.PathLike[str]) -> tuple[int, int, int, int] | None:
    """Return a regular destination metadata fingerprint, or None if absent.

    lstat is intentional: a symlink is never treated as the file it points to.
    The fingerprint detects inode swaps and ordinary in-place writes, but is a
    best-effort race detector, not a kernel compare-and-swap.
    """
    try:
        metadata = os.lstat(path)
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(metadata.st_mode):
        raise ValueError("Existing publication destination must be a regular file")
    return (
        metadata.st_dev,
        metadata.st_ino,
        getattr(metadata, "st_ctime_ns", int(metadata.st_ctime * 1_000_000_000)),
        metadata.st_size,
    )


def durable_replace(
    source: str | os.PathLike[str],
    destination: str | os.PathLike[str],
    *,
    expected_destination_identity: tuple[int, int, int, int] | None = None,
) -> bool:
    """Atomically publish synced bytes; False means directory durability is unconfirmed.

    When an expected destination identity is supplied, refuse to replace a
    missing, symlinked, non-regular, or different inode. This catches changes
    during a long download. It cannot eliminate the final lstat/os.replace
    race: Python exposes no portable inode-conditional rename operation.

    Once os.replace succeeds, the destination is already published and the
    source no longer exists. A subsequent directory-fsync I/O error cannot
    roll that publication back. Report degraded crash durability instead of
    raising a false publication failure that would trigger an unsafe retry.
    """
    source_path, destination_path = Path(source), Path(destination)
    if source_path.parent.resolve() != destination_path.parent.resolve():
        raise ValueError("Durable replacement requires a same-directory temporary file")
    fsync_file(source_path)
    if expected_destination_identity is not None:
        try:
            current_metadata = os.lstat(destination_path)
        except FileNotFoundError as exc:
            raise FileExistsError(
                errno.ENOENT, "Publication destination disappeared during download",
                str(destination_path),
            ) from exc
        current_identity = (
            current_metadata.st_dev,
            current_metadata.st_ino,
            getattr(
                current_metadata,
                "st_ctime_ns",
                int(current_metadata.st_ctime * 1_000_000_000),
            ),
            current_metadata.st_size,
        )
        if (
            not stat.S_ISREG(current_metadata.st_mode)
            or current_identity != expected_destination_identity
        ):
            raise FileExistsError(
                errno.EEXIST, "Publication destination changed during download",
                str(destination_path),
            )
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
