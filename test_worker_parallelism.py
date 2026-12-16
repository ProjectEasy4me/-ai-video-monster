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


if __name__ == "__main__":
    unittest.main()
