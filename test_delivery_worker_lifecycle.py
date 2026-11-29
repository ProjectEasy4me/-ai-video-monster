import asyncio
import unittest
from unittest.mock import patch

from engines.delivery_worker import DeliveryWorker


class DeliveryWorkerLifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def test_stopped_worker_can_be_started_again(self):
        worker = DeliveryWorker(sender=unittest.mock.AsyncMock())

        with (
            patch("engines.delivery_worker.database.initialize"),
            patch("engines.delivery_worker.database.recover_stale_deliveries") as recover,
            patch("engines.delivery_worker.database.claim_next_delivery", return_value=None),
        ):
            for _ in range(2):
                task = asyncio.create_task(worker.start())
                await asyncio.sleep(0)
                self.assertTrue(worker.running)
                worker.stop()
                await asyncio.wait_for(task, timeout=1)
                self.assertFalse(worker.running)

            self.assertEqual(recover.call_count, 2)

    async def test_startup_recovery_failure_resets_running_state(self):
        worker = DeliveryWorker(sender=unittest.mock.AsyncMock())

        with patch(
            "engines.delivery_worker.database.recover_stale_deliveries",
            side_effect=RuntimeError("database unavailable"),
        ):
            with self.assertRaisesRegex(RuntimeError, "database unavailable"):
                await worker.start()

        self.assertFalse(worker.running)


if __name__ == "__main__":
    unittest.main()
