import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from engines import database
from engines.delivery_worker import DeliveryWorker


class DeliveryCancellationRecoveryTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self._old_db = database.DB_PATH
        self._temp = tempfile.TemporaryDirectory()
        self.folder = Path(self._temp.name)
        database.DB_PATH = self.folder / "delivery.sqlite3"
        database.initialize()

    async def asyncTearDown(self):
        database.DB_PATH = self._old_db
        self._temp.cleanup()

    async def test_cancellation_resistant_sender_is_quarantined_not_retried(self):
        job_id = database.create_job(54321, "telegram cancellation")
        render_claim = database.claim_next_job("render-worker")
        output = self.folder / "render.mp4"
        output.write_bytes(b"test-video-artifact")
        database.complete_job_and_queue_delivery(
            job_id, "render-worker", str(output),
            claim_id=render_claim["worker_claim_id"],
        )
        delivery_job = database.claim_next_delivery("delivery-worker")

        sender_started = asyncio.Event()
        release_sender = asyncio.Event()
        sender_task_ref = []

        async def stubborn_sender(_job):
            sender_task_ref.append(asyncio.current_task())
            sender_started.set()
            try:
                await release_sender.wait()
            except asyncio.CancelledError:
                # Model a transport adapter that suppresses cancellation while
                # its request is still in flight. It must never be auto-retried.
                await release_sender.wait()

        worker = DeliveryWorker(stubborn_sender)
        with patch("engines.delivery_worker.compress_for_delivery",
                   new=AsyncMock(return_value=None)):
            task = asyncio.create_task(worker._deliver(delivery_job))
            await asyncio.wait_for(sender_started.wait(), timeout=2)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=4)

        row = database.get_job(job_id)
        self.assertEqual(row["delivery_status"], "quarantined")
        self.assertIsNone(row["next_delivery_at"])
        self.assertEqual(database.recover_stale_deliveries(1), 0)

        release_sender.set()
        await asyncio.wait_for(sender_task_ref[0], timeout=2)


if __name__ == "__main__":
    unittest.main()
