import asyncio
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from engines import database
from engines.worker import Worker
from engines.errors import PermanentJobError


class WorkerCancellationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.old_db_path = database.DB_PATH
        self.addCleanup(setattr, database, "DB_PATH", self.old_db_path)
        database.DB_PATH = Path(self.temp_dir.name) / "worker-test.sqlite3"
        database.initialize()

    async def test_lost_lease_cancels_processor_and_fences_stale_worker(self):
        job_id = database.create_job(123, "Lease fencing")
        claimed = database.claim_next_job("worker-old")
        started = asyncio.Event()
        cancelled = asyncio.Event()

        async def processor(_job):
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise

        worker = Worker(processor, "worker-old")
        with patch("engines.worker.HEARTBEAT_INTERVAL", 0.01):
            task = asyncio.create_task(worker._process_job(claimed))
            await started.wait()
            # Simulate stale recovery/reclaim by a different owner.
            with database.transaction() as connection:
                connection.execute(
                    "UPDATE jobs SET worker_id=?, heartbeat_at=? WHERE id=?",
                    ("worker-new", __import__("time").time(), job_id),
                )
            await asyncio.wait_for(task, timeout=1.0)

        self.assertTrue(cancelled.is_set())
        result = database.get_job(job_id)
        self.assertEqual(result["status"], "processing")
        self.assertEqual(result["worker_id"], "worker-new")
        self.assertIsNone(result["error"])

    async def test_cancel_resistant_processor_does_not_wedge_lease_loss(self):
        job_id = database.create_job(123, "Cancellation resistant")
        claimed = database.claim_next_job("worker-old")
        started = asyncio.Event()
        cancellation_seen = asyncio.Event()
        release_orphan = asyncio.Event()

        async def resistant_processor(_job):
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancellation_seen.set()
                # Simulate a third-party async provider suppressing cancellation.
                await release_orphan.wait()
                return "late-unique-artifact.mp4"

        worker = Worker(resistant_processor, "worker-old")
        with patch("engines.worker.HEARTBEAT_INTERVAL", 0.01), patch(
            "engines.worker.PROCESSOR_CANCEL_GRACE_SECONDS", 0.02
        ):
            task = asyncio.create_task(worker._process_job(claimed))
            await started.wait()
            with database.transaction() as connection:
                connection.execute(
                    "UPDATE jobs SET worker_id=?, heartbeat_at=? WHERE id=?",
                    ("worker-new", __import__("time").time(), job_id),
                )
            await asyncio.wait_for(task, timeout=0.5)
            self.assertTrue(cancellation_seen.is_set())
            result = database.get_job(job_id)
            self.assertEqual(result["status"], "processing")
            self.assertEqual(result["worker_id"], "worker-new")
            release_orphan.set()
            await asyncio.sleep(0)

    async def test_permanent_published_artifact_error_is_not_retried(self):
        job_id = database.create_job(
            123,
            "Published output with detached parent",
            max_attempts=5,
        )
        claimed = database.claim_next_job("permanent-worker")

        async def processor(_job):
            raise PermanentJobError(
                "Datei wurde bereits veröffentlicht; automatischer Neuversuch gesperrt."
            )

        worker = Worker(processor, "permanent-worker")
        await worker._process_job(claimed)

        result = database.get_job(job_id)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["attempts"], 1)
        self.assertIn("bereits veröffentlicht", result["error"])
        self.assertIsNone(database.claim_next_job("permanent-worker"))

    async def test_transient_failures_stop_at_configured_attempt_limit(self):
        job_id = database.create_job(
            123,
            "Begrenzte Wiederholungen",
            max_attempts=3,
        )
        worker = Worker(
            lambda _job: asyncio.sleep(0, result="unused"),
            "retry-worker",
        )

        for expected_attempt in (1, 2, 3):
            job = database.claim_next_job("retry-worker")
            self.assertIsNotNone(job)
            self.assertEqual(job["id"], job_id)

            async def failing_processor(_job):
                raise RuntimeError("temporärer Providerfehler")

            worker.processor = failing_processor
            await worker._process_job(job)

            result = database.get_job(job_id)
            self.assertEqual(result["attempts"], expected_attempt)
            self.assertEqual(
                result["status"],
                "queued" if expected_attempt < 3 else "failed",
            )

        self.assertIsNone(database.claim_next_job("retry-worker"))
        final = database.get_job(job_id)
        self.assertEqual(final["attempts"], 3)
        self.assertIsNotNone(final["finished_at"])
        self.assertIsNone(final["worker_id"])


    async def test_cancel_resistant_processor_keeps_lease_until_orphan_finishes(self):
        job_id = database.create_job(123, "Resistant processor lease fence")
        claimed = database.claim_next_job("worker-stopping")
        started = asyncio.Event()
        cancellation_seen = asyncio.Event()
        release_orphan = asyncio.Event()
        finished = asyncio.Event()

        async def resistant_processor(_job):
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancellation_seen.set()
                await release_orphan.wait()
                finished.set()
                return "late-orphan-output.mp4"

        worker = Worker(resistant_processor, "worker-stopping")
        with patch("engines.worker.PROCESSOR_CANCEL_GRACE_SECONDS", 0.02):
            task = asyncio.create_task(worker._process_job(claimed))
            await asyncio.wait_for(started.wait(), timeout=1)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=1)

        self.assertTrue(cancellation_seen.is_set())
        current = database.get_job(job_id)
        self.assertEqual(current["status"], "processing")
        self.assertEqual(current["worker_id"], "worker-stopping")
        self.assertIsNone(
            database.claim_next_job("worker-replacement"),
            "a replacement worker must not claim while the old processor is still alive",
        )

        release_orphan.set()
        await asyncio.wait_for(finished.wait(), timeout=1)
        for _ in range(100):
            current = database.get_job(job_id)
            if current["status"] != "processing":
                break
            await asyncio.sleep(0.01)
        self.assertEqual(current["status"], "queued")
        self.assertIsNone(current["worker_id"])


    async def test_worker_shutdown_survives_repeated_cancellation_and_releases_resources(self):
        job_id = database.create_job(123, "Repeated worker shutdown cancellation")
        started = asyncio.Event()
        cancellation_seen = asyncio.Event()
        release_orphan = asyncio.Event()
        finished = asyncio.Event()

        async def resistant_processor(_job):
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancellation_seen.set()
                await release_orphan.wait()
                finished.set()
                return "late-worker-shutdown-output.mp4"

        worker = Worker(resistant_processor, "worker-repeated-stop")
        with patch("engines.worker.PROCESSOR_CANCEL_GRACE_SECONDS", 0.08), patch(
            "engines.worker.HEARTBEAT_INTERVAL", 0.01
        ):
            run = asyncio.create_task(worker.start())
            await asyncio.wait_for(started.wait(), timeout=1)
            run.cancel()
            await asyncio.wait_for(cancellation_seen.wait(), timeout=1)
            await asyncio.sleep(0.01)
            run.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(run, timeout=1)

        self.assertFalse(worker.running)
        current = database.get_job(job_id)
        self.assertEqual(current["status"], "processing")
        self.assertEqual(current["worker_id"], "worker-repeated-stop")
        self.assertIsNone(database.claim_next_job("replacement-after-double-stop"))

        release_orphan.set()
        await asyncio.wait_for(finished.wait(), timeout=1)
        for _ in range(100):
            current = database.get_job(job_id)
            if current["status"] != "processing":
                break
            await asyncio.sleep(0.01)
        self.assertEqual(current["status"], "queued")
        self.assertIsNone(current["worker_id"])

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




class WorkerHeartbeatDatabaseOutageTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.old_db_path = database.DB_PATH
        self.addCleanup(setattr, database, "DB_PATH", self.old_db_path)
        database.DB_PATH = Path(self.temp_dir.name) / "heartbeat-outage.sqlite3"
        database.initialize()

    async def test_three_consecutive_heartbeat_failures_cancel_active_processor(self):
        job_id = database.create_job(123, "Heartbeat database outage")
        claimed = database.claim_next_job("heartbeat-outage-worker")
        started = asyncio.Event()
        cancelled = asyncio.Event()

        async def processor(_job):
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise

        worker = Worker(processor, "heartbeat-outage-worker")
        with patch("engines.worker.HEARTBEAT_INTERVAL", 0.001), patch(
            "engines.worker.HEARTBEAT_MAX_CONSECUTIVE_FAILURES", 3
        ), patch(
            "engines.worker.database.heartbeat_job",
            side_effect=RuntimeError("SQLite temporarily unavailable"),
        ):
            task = asyncio.create_task(worker._process_job(claimed))
            await asyncio.wait_for(started.wait(), timeout=1)
            await asyncio.wait_for(task, timeout=1)

        self.assertTrue(cancelled.is_set())
        current = database.get_job(job_id)
        # Fail closed: leave the lease for normal stale recovery rather than
        # guessing that a transient DB outage means the owner may safely retry.
        self.assertEqual(current["status"], "processing")
        self.assertEqual(current["worker_id"], "heartbeat-outage-worker")
        with database.transaction() as connection:
            connection.execute(
                "UPDATE jobs SET heartbeat_at=0 WHERE id=?", (job_id,)
            )
        self.assertEqual(database.recover_stale_jobs(90), 1)
        self.assertEqual(database.get_job(job_id)["status"], "queued")


if __name__ == "__main__":
    unittest.main()
