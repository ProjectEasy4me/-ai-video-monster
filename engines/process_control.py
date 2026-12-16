"""POSIX process-group shutdown for native media tools."""
from __future__ import annotations

import asyncio
import os
import signal


def _signal_process_tree(process, sig: int) -> None:
    """Signal a dedicated process group, falling back for test/platform adapters."""
    pid = getattr(process, "pid", None)
    if os.name == "posix" and type(pid) is int and pid > 0:
        os.killpg(pid, sig)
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


async def terminate_process_tree(process, grace_seconds: float = 5) -> None:
    """Terminate descendants, escalate to SIGKILL, and always reap the leader."""
    async def stop_and_reap() -> None:
        wait_task = asyncio.create_task(process.wait())
        try:
            _signal_process_tree(process, signal.SIGTERM)
        except ProcessLookupError:
            await wait_task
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
