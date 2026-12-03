import asyncio
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from engines import database
from engines.worker import Worker


class WorkerCancellationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.old_db_path = database.DB_PATH
        self.addCleanup(setattr, database, "DB_PATH", self.old_db_path)
        database.DB_PATH = Path(self.temp_dir.name) / "worker-test.sqlite3"
        database.initialize()

    async def test_cancelled_processing_job_is_requeued(self):
        job_id = database.create_job(123, "Unterbrechbarer Auftrag")
        job = database.claim_next_job("worker-test")
        started = asyncio.Event()

        async def blocked_processor(_job):
            started.set()
            await asyncio.Event().wait()

        worker = Worker(blocked_processor, "worker-test")
        task = asyncio.create_task(worker._process_job(job))
        await started.wait()
        task.cancel()

        with self.assertRaises(asyncio.CancelledError):
            await task

        updated = database.get_job(job_id)
        self.assertEqual(updated["status"], "queued")
        self.assertIsNone(updated["worker_id"])
        self.assertIsNone(updated["heartbeat_at"])
        self.assertEqual(updated["attempts"], 1)

    async def test_database_failure_does_not_swallow_cancellation(self):
        job = database.create_job(123, "DB-Fehler beim Abbruch")
        claimed = database.claim_next_job("worker-test")
        started = asyncio.Event()

        async def blocked_processor(_job):
            started.set()
            await asyncio.Event().wait()

        worker = Worker(blocked_processor, "worker-test")
        task = asyncio.create_task(worker._process_job(claimed))
        await started.wait()
        with patch(
            "engines.worker.database.update_job",
            side_effect=RuntimeError("temporary database outage"),
        ):
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task

        self.assertEqual(database.get_job(job)["status"], "processing")

    async def test_cancelled_last_attempt_fails_job(self):
        job_id = database.create_job(
            123,
            "Letzter Versuch",
            max_attempts=1,
        )
        job = database.claim_next_job("worker-test")
        started = asyncio.Event()

        async def blocked_processor(_job):
            started.set()
            await asyncio.Event().wait()

        worker = Worker(blocked_processor, "worker-test")
        task = asyncio.create_task(worker._process_job(job))
        await started.wait()
        task.cancel()

        with self.assertRaises(asyncio.CancelledError):
            await task

        updated = database.get_job(job_id)
        self.assertEqual(updated["status"], "failed")
        self.assertIsNone(updated["worker_id"])
        self.assertIn("Worker-Stopp", updated["error"])


if __name__ == "__main__":
    unittest.main()
