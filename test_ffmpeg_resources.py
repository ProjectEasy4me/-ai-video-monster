import asyncio
import unittest
from unittest.mock import patch

from engines.video_engine import _run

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

    async def test_video_engine_run_uses_the_shared_slot_until_child_exit(self):
        active = 0
        peak = 0

        class Reader:
            async def read(self, _size):
                return b""

        class Child:
            stdout = Reader()
            stderr = Reader()
            returncode = None

            async def wait(self):
                nonlocal active
                await asyncio.sleep(0.02)
                self.returncode = 0
                active -= 1
                return 0

        async def spawn(*_args, **_kwargs):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            return Child()

        with patch("engines.video_engine.asyncio.create_subprocess_exec", new=spawn):
            results = await asyncio.gather(
                _run(["ffmpeg", "-version"]),
                _run(["ffprobe", "-version"]),
                _run(["ffmpeg", "-version"]),
            )
        self.assertEqual(results, ["", "", ""])
        self.assertEqual(peak, 1)
        self.assertEqual(active, 0)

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


    async def test_whisper_native_process_uses_the_same_mobile_media_slot(self):
        from engines.whisper_cpp import _run_native_media_process
        active = 0
        peak = 0

        class Child:
            returncode = 0

        async def spawn(*_args, **_kwargs):
            return Child()

        async def communicate(_process, **_kwargs):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.01)
            active -= 1
            return b"", b""

        with patch("engines.whisper_cpp.asyncio.create_subprocess_exec", new=spawn), patch(
            "engines.whisper_cpp._communicate_with_limits", new=communicate
        ):
            results = await asyncio.gather(*[
                _run_native_media_process(
                    ["whisper-cli"], stage_timeout=1,
                    deadline=asyncio.get_running_loop().time() + 5,
                    stage="test",
                ) for _ in range(3)
            ])
        self.assertEqual(peak, 1)
        self.assertEqual([item[2] for item in results], [0, 0, 0])

    async def test_vision_frame_extraction_uses_the_same_mobile_media_slot(self):
        from pathlib import Path
        from engines import vision_analysis
        active = 0
        peak = 0

        async def fake_extract(*_args):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.01)
            active -= 1
            return b"bounded-frame-data"

        with patch("engines.vision_analysis._extract_frames_unlocked", new=fake_extract):
            results = await asyncio.gather(*[
                vision_analysis._extract_frames(Path("unused.mp4"), 4.0, 5.0)
                for _ in range(3)
            ])
        self.assertEqual(peak, 1)
        self.assertEqual(results, [b"bounded-frame-data"] * 3)


    async def test_scene_analysis_uses_the_shared_mobile_media_slot(self):
        from engines import scene_analysis
        active = 0
        peak = 0

        class Reader:
            async def read(self, _size):
                return b""

        class Child:
            stdout = Reader()
            stderr = Reader()
            returncode = None

            async def wait(self):
                nonlocal active
                await asyncio.sleep(0.02)
                self.returncode = 0
                active -= 1
                return 0

        async def spawn(*_args, **_kwargs):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            return Child()

        with patch("engines.scene_analysis.asyncio.create_subprocess_exec", new=spawn):
            results = await asyncio.gather(
                scene_analysis._run_scene_detection(["ffmpeg", "-version"], 1.0),
                _run(["ffmpeg", "-version"]),
                scene_analysis._run_scene_detection(["ffmpeg", "-version"], 1.0),
            )
        self.assertEqual(results, ["", "", ""])
        self.assertEqual(peak, 1)
        self.assertEqual(active, 0)


if __name__ == "__main__":
    unittest.main()
