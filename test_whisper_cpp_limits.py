import asyncio
import unittest
from unittest.mock import patch

from engines.whisper_cpp import _communicate_with_limits


class FakeChild:
    def __init__(self):
        self.returncode = None
        self.killed = False
        self.reaped = False
        self.block = asyncio.Event()

    async def communicate(self):
        await self.block.wait()
        return b"", b""

    def kill(self):
        self.killed = True
        self.returncode = -9

    async def wait(self):
        self.reaped = True
        return self.returncode


class WhisperCppResourceLimitTests(unittest.IsolatedAsyncioTestCase):
    async def test_cumulative_deadline_kills_and_reaps_unstarted_child(self):
        child = FakeChild()
        loop = asyncio.get_running_loop()
        with self.assertRaisesRegex(RuntimeError, "Gesamtzeitlimit"):
            await _communicate_with_limits(
                child, stage_timeout=30, deadline=loop.time() - 0.01,
                stage="test-stage",
            )
        self.assertTrue(child.killed)
        self.assertTrue(child.reaped)

    async def test_cumulative_timeout_kills_and_reaps_running_child(self):
        child = FakeChild()
        loop = asyncio.get_running_loop()
        with patch("engines.whisper_cpp.asyncio.get_running_loop", return_value=loop):
            with self.assertRaisesRegex(RuntimeError, "Gesamtzeitlimit"):
                await _communicate_with_limits(
                    child, stage_timeout=30, deadline=loop.time() + 0.03,
                    stage="slow-stage",
                )
        self.assertTrue(child.killed)
        self.assertTrue(child.reaped)

    async def test_task_cancellation_kills_and_reaps_child(self):
        child = FakeChild()
        task = asyncio.create_task(_communicate_with_limits(
            child, stage_timeout=30,
            deadline=asyncio.get_running_loop().time() + 60,
            stage="cancel-stage",
        ))
        await asyncio.sleep(0)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(child.killed)
        self.assertTrue(child.reaped)

    async def test_stage_timeout_is_distinguished_and_child_reaped(self):
        child = FakeChild()
        with self.assertRaisesRegex(RuntimeError, "Stufenzeitlimit"):
            await _communicate_with_limits(
                child, stage_timeout=0.02,
                deadline=asyncio.get_running_loop().time() + 60,
                stage="short-stage",
            )
        self.assertTrue(child.killed)
        self.assertTrue(child.reaped)


if __name__ == "__main__":
    unittest.main()
