import asyncio
import unittest
from unittest.mock import AsyncMock, patch

from engines import scene_analysis


class SceneAnalysisProcessBoundTests(unittest.IsolatedAsyncioTestCase):
    class Reader:
        def __init__(self, chunks, error=None):
            self.chunks = list(chunks)
            self.error = error

        async def read(self, _size):
            if self.error is not None:
                error, self.error = self.error, None
                raise error
            return self.chunks.pop(0) if self.chunks else b""

    class Child:
        def __init__(self, stderr, returncode=0):
            self.stderr = stderr
            self.returncode = returncode
            self.reaped = False
            self.terminated = False

        def terminate(self):
            self.terminated = True
            self.returncode = -15

        def kill(self):
            self.returncode = -9

        async def wait(self):
            self.reaped = True
            return self.returncode

    async def test_scene_log_is_returned_when_within_memory_limit(self):
        child = self.Child(self.Reader([b"pts_time:1.0", b" pts_time:2.0"]))
        with patch(
            "engines.scene_analysis.asyncio.create_subprocess_exec",
            new=AsyncMock(return_value=child),
        ):
            output = await scene_analysis._run_scene_detection(["ffmpeg"], 2)
        self.assertEqual(output, "pts_time:1.0 pts_time:2.0")
        self.assertTrue(child.reaped)
        self.assertFalse(child.terminated)

    async def test_scene_log_overflow_fails_closed_after_draining_pipe(self):
        limit = scene_analysis.MAX_SCENE_ANALYSIS_LOG_BYTES
        child = self.Child(self.Reader([b"x" * (limit + 1), b"more"]))
        with patch(
            "engines.scene_analysis.asyncio.create_subprocess_exec",
            new=AsyncMock(return_value=child),
        ):
            with self.assertRaisesRegex(RuntimeError, "Ausgabelimit"):
                await scene_analysis._run_scene_detection(["ffmpeg"], 2)
        self.assertTrue(child.reaped)
        self.assertFalse(child.terminated)

    async def test_unexpected_pipe_error_terminates_and_reaps_ffmpeg(self):
        child = self.Child(self.Reader([], error=OSError("pipe failed")))
        with patch(
            "engines.scene_analysis.asyncio.create_subprocess_exec",
            new=AsyncMock(return_value=child),
        ):
            with self.assertRaisesRegex(OSError, "pipe failed"):
                await scene_analysis._run_scene_detection(["ffmpeg"], 2)
        self.assertTrue(child.terminated)
        self.assertTrue(child.reaped)

    async def test_invalid_timeout_is_rejected_before_spawning(self):
        for timeout in (True, 0, -1, float("nan"), float("inf")):
            with self.subTest(timeout=timeout), patch(
                "engines.scene_analysis.asyncio.create_subprocess_exec",
                new=AsyncMock(),
            ) as spawn:
                with self.assertRaisesRegex(ValueError, "Zeitlimit"):
                    await scene_analysis._run_scene_detection(["ffmpeg"], timeout)
                spawn.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
