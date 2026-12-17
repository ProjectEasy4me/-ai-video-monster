"""Crash-durable publication helpers for same-directory temporary files."""
from __future__ import annotations

import contextlib
import ctypes
import errno
import fcntl
import re
import logging
import math
import os
import stat
import sys
import time
from pathlib import Path

from engines.errors import PermanentJobError

logger = logging.getLogger(__name__)

# Capture capability support at import time so test doubles replacing os
# functions do not accidentally change the platform capability decision.
_SUPPORTS_DIR_FD_OPEN = os.open in getattr(os, "supports_dir_fd", set())
_SUPPORTS_DIR_FD_STAT = os.stat in getattr(os, "supports_dir_fd", set())
_SUPPORTS_DIR_FD_UNLINK = os.unlink in getattr(os, "supports_dir_fd", set())
_SUPPORTS_FD_LISTDIR = os.listdir in getattr(os, "supports_fd", set())


def _require_writer_lease_capabilities(*, recovery: bool = False) -> None:
    required = (
        _SUPPORTS_DIR_FD_OPEN
        and _SUPPORTS_DIR_FD_STAT
        and hasattr(os, "O_DIRECTORY")
        and hasattr(os, "O_NOFOLLOW")
    )
    if recovery:
        required = required and _SUPPORTS_DIR_FD_UNLINK and _SUPPORTS_FD_LISTDIR
    if not required:
        raise OSError(
            errno.ENOTSUP,
            "Required descriptor-relative filesystem operations are unavailable",
        )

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


def _close_fd_preserving_exception(descriptor: int) -> None:
    """Close once; do not replace an active operation exception with close(2)."""
    active_error = sys.exc_info()[0] is not None
    try:
        os.close(descriptor)
    except OSError:
        if active_error:
            logger.warning("Descriptor close failed while another error was active", exc_info=True)
            return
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
        _close_fd_preserving_exception(descriptor)


def _fsync_directory_fd(descriptor: int, path: str | os.PathLike[str]) -> bool:
    """Fsync an already-open directory, preserving its inode across path swaps."""
    try:
        _fsync_fd(descriptor)
    except OSError as exc:
        if exc.errno in _UNSUPPORTED_DIRECTORY_FSYNC_ERRNOS:
            logger.warning(
                "Directory fsync unsupported for %s; directory-entry durability is degraded",
                path,
            )
            return False
        raise
    return True


def fsync_directory(path: str | os.PathLike[str]) -> bool:
    """Persist directory-entry changes; False means the filesystem rejects directory fsync."""
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    descriptor = os.open(path, flags)
    try:
        return _fsync_directory_fd(descriptor, path)
    finally:
        _close_fd_preserving_exception(descriptor)


def _renameat2_exchange(parent_fd: int, source_name: bytes, destination_name: bytes) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    renameat2 = getattr(libc, "renameat2", None)
    if renameat2 is None:
        raise OSError(errno.ENOSYS, os.strerror(errno.ENOSYS), os.fsdecode(destination_name))
    renameat2.argtypes = (
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    )
    renameat2.restype = ctypes.c_int
    while True:
        result = renameat2(parent_fd, source_name, parent_fd, destination_name, 2)
        if result == 0:
            return
        error_number = ctypes.get_errno()
        if error_number == errno.EINTR:
            continue
        raise OSError(error_number, os.strerror(error_number), os.fsdecode(destination_name))


def rename_exchange(
    source: str | os.PathLike[str],
    destination: str | os.PathLike[str],
) -> None:
    """Atomically exchange two names through a pinned, no-follow directory fd.

    RENAME_EXCHANGE (2) moves the displaced destination to the source name.
    It is not compare-and-swap and callers must retain/inspect the displaced
    entry. The parent directory is opened once with O_NOFOLLOW|O_DIRECTORY;
    both basenames are then resolved relative to that pinned directory fd.
    Bionic exports renameat2 from API level 30; older libc versions and
    filesystems without the operation fail closed.
    """
    source_path, destination_path = Path(source), Path(destination)
    if source_path.parent != destination_path.parent:
        raise ValueError("Atomic exchange requires a same-directory source and destination")
    source_name, destination_name = source_path.name, destination_path.name
    if source_name in ("", ".", "..") or destination_name in ("", ".", ".."):
        raise ValueError("Atomic exchange requires plain file names")
    if "/" in source_name or "/" in destination_name:
        raise ValueError("Atomic exchange requires plain file names")
    required_flags = ("O_DIRECTORY", "O_NOFOLLOW")
    if any(not hasattr(os, flag) for flag in required_flags):
        raise OSError(errno.ENOTSUP, "No-follow directory descriptors are unavailable")
    directory_fd = os.open(
        source_path.parent,
        os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
    )
    try:
        if not stat.S_ISDIR(os.fstat(directory_fd).st_mode):
            raise NotADirectoryError(str(source_path.parent))
        _renameat2_exchange(
            directory_fd,
            os.fsencode(source_name),
            os.fsencode(destination_name),
        )
    finally:
        os.close(directory_fd)


def capture_entry_identity(path: str | os.PathLike[str]) -> tuple[int, int, int, int, int] | None:
    """Fingerprint a directory entry without following symlinks.

    mtime (not ctime) is used because a rename/exchange may update inode ctime;
    mtime, size, mode, device and inode remain useful recovery discriminators.
    """
    try:
        metadata = os.lstat(path)
    except FileNotFoundError:
        return None
    return (
        metadata.st_dev,
        metadata.st_ino,
        metadata.st_mode,
        getattr(metadata, "st_mtime_ns", int(metadata.st_mtime * 1_000_000_000)),
        metadata.st_size,
    )


def inspect_exchange_state(
    source: str | os.PathLike[str],
    destination: str | os.PathLike[str],
    *,
    expected_source_identity: tuple[int, int, int, int, int],
    expected_destination_identity: tuple[int, int, int, int, int],
) -> str:
    """Classify a possibly interrupted exchange without mutating either entry.

    'not_exchanged' means both original fingerprints remain at their names;
    'exchanged' means both fingerprints moved to the opposite names.
    Any missing, changed, or concurrently replaced entry is 'ambiguous' and
    must be handled manually; this helper never performs an unsafe rollback.
    """
    source_identity = capture_entry_identity(source)
    destination_identity = capture_entry_identity(destination)
    if (
        source_identity == expected_source_identity
        and destination_identity == expected_destination_identity
    ):
        return "not_exchanged"
    if (
        source_identity == expected_destination_identity
        and destination_identity == expected_source_identity
    ):
        return "exchanged"
    return "ambiguous"




def _assert_pinned_directory_path(path: str | os.PathLike[str], directory_fd: int) -> None:
    """Fail if a directory pathname no longer names the directory held by fd."""
    pinned = os.fstat(directory_fd)
    current = os.stat(path, follow_symlinks=True)
    if not stat.S_ISDIR(current.st_mode) or (
        current.st_dev, current.st_ino
    ) != (pinned.st_dev, pinned.st_ino):
        raise OSError(
            getattr(errno, "ESTALE", errno.EIO),
            "Parent directory pathname no longer names the pinned directory",
            os.fspath(path),
        )


def linkat_without_overwrite(
    directory_fd: int, source_name: str | bytes, destination_name: str | bytes
) -> None:
    """Create a no-overwrite hardlink relative to one pinned directory FD.

    If hard links are rejected by the filesystem, use renameat2 with
    RENAME_NOREPLACE on the same descriptor. Missing native support fails closed.
    """
    source = os.fsencode(source_name)
    destination = os.fsencode(destination_name)
    for name in (source, destination):
        if not name or name in (b".", b"..") or b"/" in name or b"\x00" in name:
            raise ValueError("Descriptor-relative publication requires plain file names")
    fallback_errors = {errno.EPERM, errno.EACCES, errno.ENOSYS}
    fallback_errors.update(
        value for value in (getattr(errno, "EOPNOTSUPP", None), getattr(errno, "ENOTSUP", None))
        if value is not None
    )
    libc = ctypes.CDLL(None, use_errno=True)
    linkat = getattr(libc, "linkat", None)
    if linkat is not None:
        linkat.argtypes = (
            ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_int
        )
        linkat.restype = ctypes.c_int
        while True:
            result = linkat(directory_fd, source, directory_fd, destination, 0)
            if result == 0:
                return
            error_number = ctypes.get_errno()
            if error_number == errno.EINTR:
                continue
            if error_number not in fallback_errors:
                raise OSError(error_number, os.strerror(error_number), os.fsdecode(destination))
            break
    else:
        error_number = errno.ENOSYS

    renameat2 = getattr(libc, "renameat2", None)
    if renameat2 is None:
        raise OSError(error_number, os.strerror(error_number), os.fsdecode(destination))
    renameat2.argtypes = (
        ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint
    )
    renameat2.restype = ctypes.c_int
    while True:
        result = renameat2(directory_fd, source, directory_fd, destination, 1)
        if result == 0:
            return
        rename_error = ctypes.get_errno()
        if rename_error == errno.EINTR:
            continue
        raise OSError(rename_error, os.strerror(rename_error), os.fsdecode(destination))


def _writer_lease_path(destination: str | os.PathLike[str]) -> Path:
    destination_path = Path(destination)
    parent = destination_path.parent.resolve()
    return parent / f".{destination_path.name}.avm-writer.lock"


@contextlib.contextmanager
def destination_writer_lease(
    destination: str | os.PathLike[str],
    *,
    blocking: bool = True,
):
    """Acquire a cooperative process-wide exclusive lease for a destination.

    The lock inode is intentionally persistent and must never be unlinked or
    replaced: an external pathname exchange can split flock ownership across
    two inodes. The post-flock identity check rejects a waiter that wakes on a
    stale inode, but it cannot atomically fence a new opener of a replacement
    inode while an older process still holds the original. The parent directory
    must therefore be writable only by trusted cooperating processes. Kernel
    flock ownership is released automatically if a process crashes. The pinned
    parent directory descriptor is yielded for safe relative I/O.
    """
    destination_path = Path(destination)
    _require_writer_lease_capabilities()
    parent = Path(destination_path.parent.resolve())
    lock_path = parent / f".{destination_path.name}.avm-writer.lock"
    directory_fd = os.open(
        parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        | getattr(os, "O_CLOEXEC", 0)
    )
    descriptor = None
    acquired = False
    body_completed = False
    try:
        flags = os.O_RDWR | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
        try:
            descriptor = os.open(
                lock_path.name, flags | os.O_CREAT | os.O_EXCL,
                0o600, dir_fd=directory_fd,
            )
            # Restrict the inode before it can be used as a process lock.
            os.fchmod(descriptor, 0o600)
        except FileExistsError:
            descriptor = os.open(lock_path.name, flags, dir_fd=directory_fd)
        # Re-sync even an existing lock: an earlier creator may have died
        # before its directory entry became durable, or a previous fsync may
        # have failed. Never enter the critical section on that assumption.
        _fsync_fd(descriptor)
        if not _fsync_directory_fd(directory_fd, parent):
            raise OSError(
                getattr(errno, "ENOTSUP", errno.EIO),
                "Directory fsync is required to persist the writer lease",
                str(parent),
            )
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode):
            raise OSError(errno.EINVAL, "Writer lease must be a regular file")
        if metadata.st_nlink != 1:
            raise OSError(errno.EMLINK, "Writer lease must not be hard-linked")
        if hasattr(os, "getuid") and metadata.st_uid != os.getuid():
            raise OSError(errno.EPERM, "Writer lease is not owned by this process user")
        permission_bits = stat.S_IMODE(metadata.st_mode)
        if permission_bits & 0o077 or permission_bits & 0o600 != 0o600:
            raise OSError(errno.EPERM, "Writer lease must have private owner read/write permissions")
        operation = fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB)
        fcntl.flock(descriptor, operation)
        acquired = True
        # A pathname exchange between open() and flock() must not split the
        # lease: verify that the directory entry still names the locked inode.
        current = os.stat(
            lock_path.name, dir_fd=directory_fd, follow_symlinks=False
        )
        opened = os.fstat(descriptor)
        if (
            not stat.S_ISREG(current.st_mode)
            or (current.st_dev, current.st_ino) != (opened.st_dev, opened.st_ino)
        ):
            raise OSError(
                getattr(errno, "ESTALE", errno.EIO),
                "Writer lease path changed while acquiring the lock",
                str(lock_path),
            )
        _assert_pinned_directory_path(parent, directory_fd)
        yield directory_fd
        body_completed = True
    finally:
        # Cleanup must not mask the operation's primary exception. In
        # particular, a close(2) error after fchmod/fsync/flock failure is
        # diagnostic, not a replacement for the original failure.
        import sys

        primary_error = sys.exc_info()[0] is not None
        cleanup_error = None
        if acquired and descriptor is not None:
            try:
                fcntl.flock(descriptor, fcntl.LOCK_UN)
            except OSError as exc:
                cleanup_error = exc
                logger.warning("Could not explicitly unlock writer lease %s", lock_path, exc_info=True)
        for fd in (descriptor, directory_fd):
            if fd is None:
                continue
            try:
                os.close(fd)
            except OSError as exc:
                if cleanup_error is None:
                    cleanup_error = exc
                logger.warning("Could not close writer lease descriptor for %s", lock_path, exc_info=True)
        if cleanup_error is not None and not primary_error and not body_completed:
            raise cleanup_error
        if cleanup_error is not None and body_completed:
            logger.warning(
                "Writer lease operation completed, but descriptor cleanup reported an error for %s",
                lock_path,
                exc_info=True,
            )


@contextlib.contextmanager
def destination_writer_leases(
    *destinations: str | os.PathLike[str],
    blocking: bool = True,
):
    """Acquire multiple cooperative destination leases in canonical sorted order.

    Multi-file transactions use this to avoid deadlocks and to keep both source
    and destination names stable against other cooperating writers. The
    directory descriptors are yielded in the same canonical order.
    """
    if not destinations:
        raise ValueError("At least one writer-lease destination is required")
    canonical = {
        str(Path(destination).parent.resolve() / Path(destination).name)
        for destination in destinations
    }
    ordered = sorted(canonical)
    with contextlib.ExitStack() as stack:
        directory_fds = {
            path: stack.enter_context(destination_writer_lease(path, blocking=blocking))
            for path in ordered
        }
        yield directory_fds


def recover_publish_temporary_files(
    destination: str | os.PathLike[str],
    *,
    min_age_seconds: float = 24 * 60 * 60,
    now: float | None = None,
) -> tuple[Path, ...]:
    """Remove old UUID .part files while holding the same exclusive writer lease.

    Recovery is non-blocking: if a cooperating download/recovery process owns
    the lease, nothing is removed. Candidates must be regular files, older
    than the grace period, and retain the same device/inode/mtime/size across
    a no-follow open and immediate pre-unlink recheck. The parent directory is
    fsynced once after any deletion. Non-cooperating writers can still race a
    pathname unlink; callers must keep this directory private to the bot.
    """
    if isinstance(min_age_seconds, bool) or not isinstance(min_age_seconds, (int, float)):
        raise ValueError("min_age_seconds must be a finite non-negative number")
    try:
        grace_period = float(min_age_seconds)
    except (OverflowError, ValueError) as exc:
        raise ValueError("min_age_seconds must be a finite non-negative number") from exc
    if not math.isfinite(grace_period) or grace_period < 0:
        raise ValueError("min_age_seconds must be a finite non-negative number")
    current_time = time.time() if now is None else float(now)
    if not math.isfinite(current_time):
        raise ValueError("now must be a finite timestamp")
    destination_path = Path(destination)
    destination_path = destination_path.parent.resolve() / destination_path.name
    removed: list[Path] = []
    failure: OSError | None = None
    lease_acquired = False
    try:
        lease = destination_writer_lease(destination_path, blocking=False)
        with lease as directory_fd:
            lease_acquired = True
            parent = destination_path.parent.resolve()
            _require_writer_lease_capabilities(recovery=True)
            # If publication completed via linkat/link(2) but the process died
            # before unlinking the .part name, both entries reference the same
            # inode. Such a published alias is safe to remove immediately,
            # without waiting for the ordinary orphan grace period.
            try:
                published = os.stat(
                    destination_path.name,
                    dir_fd=directory_fd,
                    follow_symlinks=False,
                )
            except FileNotFoundError:
                published = None
            if published is not None and not stat.S_ISREG(published.st_mode):
                published = None
            prefix = f".{destination_path.name}."
            for name in os.listdir(directory_fd):
                if not name.startswith(prefix) or not name.endswith(".part"):
                    continue
                token = name[len(prefix):-len(".part")]
                if re.fullmatch(r"[0-9a-f]{32}", token) is None:
                    continue
                candidate = parent / name
                descriptor = None
                try:
                    descriptor = os.open(
                        name,
                        os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0),
                        dir_fd=directory_fd,
                    )
                    opened = os.fstat(descriptor)
                    if stat.S_ISREG(opened.st_mode):
                        identity = (
                            opened.st_dev,
                            opened.st_ino,
                            getattr(opened, "st_mtime_ns", int(opened.st_mtime * 1_000_000_000)),
                            opened.st_size,
                        )
                        age = current_time - opened.st_mtime
                        published_alias = (
                            published is not None
                            and (opened.st_dev, opened.st_ino)
                            == (published.st_dev, published.st_ino)
                        )
                        if age >= grace_period or published_alias:
                            current = os.stat(
                                name, dir_fd=directory_fd, follow_symlinks=False
                            )
                            current_identity = (
                                current.st_dev,
                                current.st_ino,
                                getattr(current, "st_mtime_ns", int(current.st_mtime * 1_000_000_000)),
                                current.st_size,
                            )
                            if stat.S_ISREG(current.st_mode) and current_identity == identity:
                                if published_alias and age < grace_period:
                                    # Recheck the destination inode immediately
                                    # before unlinking the young alias. A changed
                                    # target must not cause the last valid copy
                                    # to be discarded.
                                    current_published = os.stat(
                                        destination_path.name,
                                        dir_fd=directory_fd,
                                        follow_symlinks=False,
                                    )
                                    still_published = (
                                        stat.S_ISREG(current_published.st_mode)
                                        and (current_published.st_dev, current_published.st_ino)
                                        == (opened.st_dev, opened.st_ino)
                                    )
                                else:
                                    still_published = True
                                if still_published:
                                    os.unlink(name, dir_fd=directory_fd)
                                    removed.append(candidate)
                except FileNotFoundError:
                    pass
                except OSError as exc:
                    if failure is None:
                        failure = exc
                finally:
                    if descriptor is not None:
                        try:
                            os.close(descriptor)
                        except OSError as close_error:
                            if failure is None:
                                failure = close_error
                            logger.warning(
                                "Could not close recovery candidate descriptor %s",
                                candidate,
                                exc_info=True,
                            )
                if failure is not None:
                    break
            # Also sync an already-published destination even when no
            # .part alias remains. This repairs the durability window where
            # a process died after linkat/renameat2/os.replace but before the
            # publication directory fsync could complete.
            if removed or published is not None:
                try:
                    if not _fsync_directory_fd(directory_fd, parent):
                        raise OSError(
                            getattr(errno, "ENOTSUP", errno.EIO),
                            "Directory fsync is unsupported after publication recovery",
                            str(parent),
                        )
                except OSError as sync_error:
                    if failure is not None:
                        raise sync_error from failure
                    raise
            if failure is not None:
                raise failure
    except BlockingIOError:
        if lease_acquired:
            raise
        logger.info("Skipping temporary-file recovery; destination is currently leased: %s", destination_path)
    return tuple(removed)

def find_publish_temporary_files(
    destination: str | os.PathLike[str],
) -> tuple[Path, ...]:
    """List matching publish temporaries for recovery; never deletes candidates."""
    destination_path = Path(destination)
    destination_path = destination_path.parent.resolve() / destination_path.name
    prefix = f".{destination_path.name}."
    candidates = []
    try:
        entries = os.scandir(destination_path.parent)
    except FileNotFoundError:
        return ()
    with entries:
        for entry in entries:
            name = entry.name
            if not name.startswith(prefix) or not name.endswith(".part"):
                continue
            token = name[len(prefix):-len(".part")]
            if re.fullmatch(r"[0-9a-f]{32}", token) is None:
                continue
            try:
                metadata = entry.stat(follow_symlinks=False)
            except FileNotFoundError:
                continue
            # Symlinks are deliberately excluded: a recovery consumer must
            # never mistake a link for an interrupted regular-file download.
            if stat.S_ISREG(metadata.st_mode):
                candidates.append(destination_path.parent / name)
    return tuple(sorted(candidates))


def durable_exchange(
    source: str | os.PathLike[str],
    destination: str | os.PathLike[str],
) -> bool:
    """Sync both regular files, exchange names, then sync the parent directory.

    False means directory fsync is unsupported or failed after the exchange;
    both names remain available for recovery. No automatic rollback is tried.
    """
    source_path, destination_path = Path(source), Path(destination)
    if source_path.parent != destination_path.parent:
        raise ValueError("Atomic exchange requires a same-directory source and destination")
    fsync_file(source_path)
    destination_metadata = os.lstat(destination_path)
    if stat.S_ISREG(destination_metadata.st_mode):
        fsync_file(destination_path)
    elif not stat.S_ISLNK(destination_metadata.st_mode):
        raise ValueError("Exchange destination must be a regular file or symlink")
    rename_exchange(source_path, destination_path)
    try:
        return fsync_directory(destination_path.parent)
    except OSError:
        logger.warning(
            "Atomic exchange completed but directory fsync failed; recovery is required",
            exc_info=True,
        )
        return False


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



def _renameat_replace(parent_fd: int, source_name: bytes, destination_name: bytes) -> None:
    """Atomically replace one directory entry relative to a pinned directory FD."""
    libc = ctypes.CDLL(None, use_errno=True)
    renameat = getattr(libc, "renameat", None)
    if renameat is None:
        raise OSError(errno.ENOSYS, "descriptor-relative renameat is unavailable")
    renameat.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p)
    renameat.restype = ctypes.c_int
    while True:
        result = renameat(parent_fd, source_name, parent_fd, destination_name)
        if result == 0:
            return
        error = ctypes.get_errno()
        if error == errno.EINTR:
            continue
        raise OSError(error, os.strerror(error), os.fsdecode(destination_name))


def _entry_identity_at(directory_fd: int, name: bytes):
    try:
        metadata = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(metadata.st_mode):
        raise ValueError("Publication destination must be a regular file")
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
    directory_fd: int | None = None,
) -> bool:
    """Publish using renameat relative to one pinned parent-directory FD.

    The directory descriptor anchors source lookup, destination checks, rename,
    and directory fsync to the same directory inode even if its pathname is
    concurrently exchanged. Requires libc renameat; unsupported platforms fail
    closed.

    expected_destination_identity is an optimistic preflight guard only: the
    identity is checked immediately before renameat, but renameat has no
    compare-and-swap operand. A non-cooperating writer can still replace the
    destination between that check and the rename. The writer lease serializes
    callers that honor the same lease protocol; it cannot fence arbitrary
    external processes or filesystem actors. Do not describe this as an
    inode-conditional atomic replacement.
    """
    source_path, destination_path = Path(source), Path(destination)
    if directory_fd is None:
        source_parent = source_path.parent.resolve()
        destination_parent = destination_path.parent.resolve()
        if source_parent != destination_parent:
            raise ValueError("Durable replacement requires a same-directory temporary file")
    elif source_path.parent != destination_path.parent:
        raise ValueError("Pinned publication requires source and destination in the same directory")
    _require_writer_lease_capabilities()
    owns_directory_fd = directory_fd is None
    if owns_directory_fd:
        parent_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        directory_fd = os.open(source_path.parent.resolve(), parent_flags)
    published = False
    try:
        if not stat.S_ISDIR(os.fstat(directory_fd).st_mode):
            raise OSError(errno.ENOTDIR, "Pinned publication descriptor is not a directory")
        source_name = os.fsencode(source_path.name)
        destination_name = os.fsencode(destination_path.name)
        source_flags = os.O_RDONLY | os.O_NOFOLLOW
        source_fd = os.open(source_name, source_flags, dir_fd=directory_fd)
        try:
            if not stat.S_ISREG(os.fstat(source_fd).st_mode):
                raise ValueError("Publication source must be a regular file")
            _fsync_fd(source_fd)
        finally:
            _close_fd_preserving_exception(source_fd)

        if expected_destination_identity is not None:
            current_identity = _entry_identity_at(directory_fd, destination_name)
            if current_identity is None:
                raise FileExistsError(
                    errno.ENOENT, "Publication destination disappeared during download",
                    str(destination_path),
                )
            if current_identity != expected_destination_identity:
                raise FileExistsError(
                    errno.EEXIST, "Publication destination changed during download",
                    str(destination_path),
                )

        _renameat_replace(directory_fd, source_name, destination_name)
        published = True
        durable = _fsync_directory_fd(directory_fd, destination_path)
        if not durable:
            logger.warning(
                "File was published by descriptor-relative renameat, but directory "
                "fsync is unsupported; crash durability is unconfirmed: %s",
                destination_path,
            )
        return durable
    except OSError:
        if published:
            logger.warning(
                "File was published by descriptor-relative renameat, but directory "
                "fsync failed; crash durability is unconfirmed: %s",
                destination_path,
                exc_info=True,
            )
            return False
        raise
    finally:
        if owns_directory_fd:
            try:
                _close_fd_preserving_exception(directory_fd)
            except OSError:
                if not published:
                    raise
                logger.warning(
                    "Published file is durable, but closing its pinned directory "
                    "descriptor reported an error: %s",
                    destination_path,
                    exc_info=True,
                )


def durable_replace_with_lease(
    source: str | os.PathLike[str],
    destination: str | os.PathLike[str],
    *,
    expected_destination_identity: tuple[int, int, int, int] | None = None,
    blocking: bool = True,
) -> bool:
    """Serialize a same-directory durable publication with all cooperative writers.

    This helper is for callers that do not already hold destination_writer_lease.
    Agnes downloads use their longer-lived lease and must call durable_replace
    directly to avoid recursively acquiring a separate flock descriptor.
    """
    source_path = Path(source)
    raw_destination = Path(destination)
    parent = raw_destination.parent.resolve()
    destination_path = parent / raw_destination.name
    if source_path.parent.resolve() != parent:
        raise ValueError("Leased durable replacement requires a same-directory temporary file")
    # Canonicalize both names before passing the pinned directory descriptor;
    # symlink aliases to the same parent must not fail the lexical FD check.
    source_path = parent / source_path.name
    with destination_writer_lease(destination_path, blocking=blocking) as directory_fd:
        _assert_pinned_directory_path(destination_path.parent, directory_fd)
        result = durable_replace(
            source_path,
            destination_path,
            expected_destination_identity=expected_destination_identity,
            directory_fd=directory_fd,
        )
        try:
            _assert_pinned_directory_path(destination_path.parent, directory_fd)
        except OSError as exc:
            # Publication is already committed to the pinned directory inode,
            # but the requested pathname now resolves elsewhere. Report a
            # permanent, explicitly committed outcome so workers cannot retry
            # the operation and overwrite/create a second artifact.
            logger.warning(
                "File was published, but its parent pathname no longer resolves "
                "to the pinned directory: %s",
                destination_path,
                exc_info=True,
            )
            raise PermanentJobError(
                "Datei wurde bereits veröffentlicht, aber das Ausgabeverzeichnis "
                "wurde unmittelbar danach ausgetauscht; automatischer Neuversuch gesperrt."
            ) from exc
        return result
