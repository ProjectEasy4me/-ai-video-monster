"""Per-event-loop admission control for memory-heavy FFmpeg processes.

Rendering and Telegram size-reduction may run in separate async workers. On
mobile devices, allowing both encoders to allocate decoder/filter/encoder
buffers concurrently can cause avoidable OOM kills. One native media process
per event loop keeps the peak bounded while leaving Telegram/network work free.
"""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager


def _semaphore_for_current_loop() -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    semaphore = getattr(loop, "_monster_ffmpeg_semaphore", None)
    if semaphore is None:
        semaphore = asyncio.Semaphore(1)
        setattr(loop, "_monster_ffmpeg_semaphore", semaphore)
    return semaphore


@asynccontextmanager
async def ffmpeg_process_slot():
    """Hold the single-process media budget until the native child is reaped."""
    semaphore = _semaphore_for_current_loop()
    async with semaphore:
        yield
