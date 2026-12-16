from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from engines import database
from engines.worker import Worker


class WorkerParallelAdmissionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.old_db_path = database.DB_PATH
        database.DB_PATH = Path(self.temp.name) / "jobs.sqlite3"
        database.initialize()

    async def asyncTearDown(self):
        database.DB_PATH = self.old_db_path
        self.temp.cleanup()

    def create_jobs(self, count: int) -> list[str]:
        return [
            database.create_job(7654321, f"parallel test job {index}")
            for index in range(count)
        ]

    async def test_parallel_limit_two_claims_two_jobs_but_not_three(self):
        ids = self.create_jobs(3)
        started = []
        both_started = asyncio.Event()
        release = asyncio.Event()

        async def processor(job):
            started.append(job["id"])
            if len(started) == 2:
                both_started.set()
            await release.wait()
            output = Path(self.temp.name) / f"{job['id']}.mp4"
            output.write_bytes(b"test-output" * 200)
            return str(output)

        worker = Worker(processor, "PARALLEL_TEST", max_concurrent_jobs=2)
        task = asyncio.create_task(worker.start())
        try:
            await asyncio.wait_for(both_started.wait(), timeout=3)
            await asyncio.sleep(0.1)
            self.assertEqual(len(started), 2)
            self.assertEqual(len(set(started)), 2)
            self.assertTrue(all(database.get_job(job_id)["status"] == "processing"
                                for job_id in started))
            queued = {job_id for job_id in ids
                      if database.get_job(job_id)["status"] == "queued"}
            self.assertEqual(queued, set(ids) - set(started))
        finally:
            worker.stop()
            await asyncio.wait_for(task, timeout=5)

        self.assertTrue(all(database.get_job(job_id)["status"] == "queued"
                            for job_id in started))


    async def test_current_job_tracks_remaining_task_after_newer_job_finishes(self):
        ids = self.create_jobs(2)
        first_started = asyncio.Event()
        second_finished = asyncio.Event()
        release_first = asyncio.Event()

        async def processor(job):
            output = Path(self.temp.name) / f"{job['id']}.mp4"
            output.write_bytes(b"test-output" * 200)
            if job["id"] == ids[0]:
                first_started.set()
                await release_first.wait()
            else:
                second_finished.set()
            return str(output)

        worker = Worker(processor, "STATUS_TEST", max_concurrent_jobs=2)
        task = asyncio.create_task(worker.start())
        try:
            await asyncio.wait_for(first_started.wait(), timeout=3)
            await asyncio.wait_for(second_finished.wait(), timeout=3)
            for _ in range(100):
                if (database.get_job(ids[1])["status"] == "completed"
                        and worker.current_job == ids[0]):
                    break
                await asyncio.sleep(0.01)
            self.assertEqual(database.get_job(ids[1])["status"], "completed")
            self.assertEqual(worker.current_job, ids[0])
            self.assertIsNotNone(worker._active_task)
            self.assertFalse(worker._active_task.done())
        finally:
            release_first.set()
            worker.stop()
            await asyncio.wait_for(task, timeout=5)

        self.assertIsNone(worker.current_job)
        self.assertIsNone(worker._active_task)
        self.assertFalse(worker._active_tasks)
        self.assertFalse(worker._active_job_ids)

    async def test_default_worker_remains_single_job(self):
        with patch.dict("os.environ", {}, clear=True):
            worker = Worker(lambda _job: asyncio.sleep(0), "DEFAULT_TEST")
        self.assertEqual(worker.max_concurrent_jobs, 1)

    async def test_parallel_limit_rejects_unsafe_values(self):
        for value in (0, 3, True, 1.5, "2"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    Worker(
                        lambda _job: asyncio.sleep(0),
                        "INVALID_TEST",
                        max_concurrent_jobs=value,
                    )

    async def test_environment_limit_is_validated_and_bounded(self):
        with patch.dict("os.environ", {"MONSTER_MAX_PARALLEL_JOBS": "2"}):
            self.assertEqual(
                Worker(lambda _job: asyncio.sleep(0), "ENV_TEST").max_concurrent_jobs,
                2,
            )
        with patch.dict("os.environ", {"MONSTER_MAX_PARALLEL_JOBS": "4"}):
            with self.assertRaises(ValueError):
                Worker(lambda _job: asyncio.sleep(0), "ENV_TEST")


    async def test_parallel_shutdown_cancellation_keeps_each_orphan_lease_until_finished(self):
        job_ids = self.create_jobs(2)
        started = {job_id: asyncio.Event() for job_id in job_ids}
        releases = {job_id: asyncio.Event() for job_id in job_ids}
        cancelled = set()
        finished = set()
        all_cancelled = asyncio.Event()
        all_finished = asyncio.Event()

        async def resistant_processor(job):
            job_id = job["id"]
            started[job_id].set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.add(job_id)
                if len(cancelled) == len(job_ids):
                    all_cancelled.set()
                await releases[job_id].wait()
                finished.add(job_id)
                if len(finished) == len(job_ids):
                    all_finished.set()
                return str(Path(self.temp.name) / f"{job_id}.mp4")

        worker = Worker(resistant_processor, "parallel-double-cancel", max_concurrent_jobs=2)
        with patch("engines.worker.PROCESSOR_CANCEL_GRACE_SECONDS", 0.08), patch(
            "engines.worker.HEARTBEAT_INTERVAL", 0.01
        ):
            run = asyncio.create_task(worker.start())
            await asyncio.wait_for(
                asyncio.gather(*(event.wait() for event in started.values())),
                timeout=2,
            )
            run.cancel()
            await asyncio.wait_for(all_cancelled.wait(), timeout=2)
            await asyncio.sleep(0.01)
            run.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(run, timeout=3)

        self.assertFalse(worker.running)
        for job_id in job_ids:
            row = database.get_job(job_id)
            self.assertEqual(row["status"], "processing")
            self.assertEqual(row["worker_id"], "parallel-double-cancel")
        self.assertIsNone(
            database.claim_next_job("replacement-before-orphans-exit"),
            "no replacement may claim either job while its old processor is alive",
        )

        for release in releases.values():
            release.set()
        await asyncio.wait_for(all_finished.wait(), timeout=2)
        for _ in range(100):
            rows = [database.get_job(job_id) for job_id in job_ids]
            if all(row["status"] == "queued" and row["worker_id"] is None for row in rows):
                break
            await asyncio.sleep(0.01)
        self.assertTrue(all(row["status"] == "queued" for row in rows))
        claimed = {
            database.claim_next_job("replacement-after-orphans-exit")["id"]
            for _ in job_ids
        }
        self.assertEqual(claimed, set(job_ids))


if __name__ == "__main__":
    unittest.main()
