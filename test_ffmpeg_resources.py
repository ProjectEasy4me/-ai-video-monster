import asyncio
import unittest

from engines.ffmpeg_resources import ffmpeg_process_slot


class FfmpegProcessAdmissionTests(unittest.IsolatedAsyncioTestCase):
    async def test_concurrent_native_media_work_is_serialized(self):
        active = 0
        peak = 0
        entered = 0
        all_entered = asyncio.Event()

        async def task():
            nonlocal active, peak, entered
            async with ffmpeg_process_slot():
                active += 1
                peak = max(peak, active)
                entered += 1
                if entered == 4:
                    all_entered.set()
                await asyncio.sleep(0.01)
                active -= 1

        await asyncio.gather(*(task() for _ in range(4)))
        self.assertEqual(peak, 1)
        self.assertEqual(active, 0)
        self.assertTrue(all_entered.is_set())

    async def test_cancellation_releases_the_media_slot(self):
        entered = asyncio.Event()
        release = asyncio.Event()

        async def holder():
            async with ffmpeg_process_slot():
                entered.set()
                await release.wait()

        first = asyncio.create_task(holder())
        await asyncio.wait_for(entered.wait(), timeout=1)
        first.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await first

        async def next_job():
            async with ffmpeg_process_slot():
                return "acquired"

        self.assertEqual(await asyncio.wait_for(next_job(), timeout=1), "acquired")

    async def test_slot_is_released_after_exception(self):
        with self.assertRaisesRegex(RuntimeError, "simulated"):
            async with ffmpeg_process_slot():
                raise RuntimeError("simulated FFmpeg failure")

        async with asyncio.timeout(1):
            async with ffmpeg_process_slot():
                pass


if __name__ == "__main__":
    unittest.main()
