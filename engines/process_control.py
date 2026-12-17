"""POSIX process-group shutdown for native media tools."""
from __future__ import annotations

import asyncio
import errno
import os
import signal




def _kill_process_group(pgid: int, sig: int) -> None:
    """Retry group signals interrupted by a POSIX signal handler."""
    while True:
        try:
            os.killpg(pgid, sig)
            return
        except InterruptedError as exc:
            if exc.errno not in (None, errno.EINTR):
                raise

def _signal_process_tree(process, sig: int) -> None:
    """Signal a dedicated process group, falling back for test/platform adapters."""
    pid = getattr(process, "pid", None)
    if os.name == "posix" and type(pid) is int and pid > 0:
        _kill_process_group(pid, sig)
    elif sig == signal.SIGTERM:
        # Some compatible subprocess adapters expose kill() but not
        # terminate(); preserve that supported fallback for Whisper callers.
        terminate = getattr(process, "terminate", None)
        if callable(terminate):
            terminate()
        else:
            process.kill()
    else:
        process.kill()


async def _wait_for_process_group_exit(pgid: int, timeout: float) -> bool:
    """Wait for the whole group, not just its leader, to disappear."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while True:
        try:
            _kill_process_group(pgid, 0)
        except ProcessLookupError:
            return True
        except PermissionError:
            # The group exists but is not signalable by this process.
            pass
        remaining = deadline - loop.time()
        if remaining <= 0:
            return False
        await asyncio.sleep(min(0.05, remaining))


async def terminate_process_tree(process, grace_seconds: float = 5) -> None:
    """Terminate descendants, escalate the group, and always reap the leader."""
    async def stop_and_reap() -> None:
        wait_task = asyncio.create_task(process.wait())
        pid = getattr(process, "pid", None)
        has_process_group = os.name == "posix" and type(pid) is int and pid > 0
        try:
            _signal_process_tree(process, signal.SIGTERM)
        except ProcessLookupError:
            await wait_task
            return

        if has_process_group:
            # A subprocess leader can exit on SIGTERM while a child ignores it.
            # Waiting only for process.wait() would then leak that descendant.
            group_exited = await _wait_for_process_group_exit(pid, grace_seconds)
            if not group_exited:
                try:
                    _signal_process_tree(process, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            await asyncio.shield(wait_task)
            return

        try:
            await asyncio.wait_for(
                asyncio.shield(wait_task),
                timeout=grace_seconds,
            )
        except asyncio.TimeoutError:
            try:
                _signal_process_tree(process, signal.SIGKILL)
            except ProcessLookupError:
                pass
            await asyncio.shield(wait_task)

    cleanup_task = asyncio.create_task(stop_and_reap())
    interrupted = False
    while not cleanup_task.done():
        try:
            await asyncio.shield(cleanup_task)
        except asyncio.CancelledError:
            interrupted = True

    cleanup_task.result()
    if interrupted:
        raise asyncio.CancelledError
