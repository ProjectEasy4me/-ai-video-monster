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




class WhisperReaderFailurePrecedenceTests(unittest.IsolatedAsyncioTestCase):
    async def test_stdout_limit_is_not_misreported_as_sibling_pipe_timeout(self):
        class OverflowReader:
            def __init__(self): self.total = 0
            async def read(self, size):
                self.total += size
                return b"x" * size if self.total <= 16 * 1024**2 else b"x"
        class BlockedReader:
            async def read(self, _size): await asyncio.Event().wait()
        class Child(FakeChild):
            def __init__(self):
                super().__init__(); self.stdout=OverflowReader(); self.stderr=BlockedReader()
            def terminate(self): self.kill()
        child = Child()
        with self.assertRaisesRegex(RuntimeError, "stdout überschreitet"):
            await _communicate_with_limits(child, stage_timeout=2,
                deadline=asyncio.get_running_loop().time()+5, stage="output-cap")
        self.assertTrue(child.killed)
        self.assertTrue(child.reaped)


if __name__ == "__main__":
    unittest.main()
