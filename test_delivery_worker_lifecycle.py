import asyncio
import unittest
from unittest.mock import AsyncMock, patch

from engines.delivery_worker import DeliveryWorker


class DeliveryWorkerLifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def test_stopped_worker_can_be_started_again(self):
        worker = DeliveryWorker(sender=AsyncMock())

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

    async def test_transient_recovery_failure_is_retried(self):
        worker = DeliveryWorker(sender=AsyncMock())
        recovery_calls = 0

        def recover(_timeout):
            nonlocal recovery_calls
            recovery_calls += 1
            if recovery_calls == 1:
                raise RuntimeError("database temporarily unavailable")
            return 0

        def stop_after_recovery(_worker_id):
            worker.stop()
            return None

        with (
            patch(
                "engines.delivery_worker.database.recover_stale_deliveries",
                side_effect=recover,
            ),
            patch(
                "engines.delivery_worker.database.claim_next_delivery",
                side_effect=stop_after_recovery,
            ),
            patch("engines.delivery_worker.IDLE_INTERVAL", 0.01),
        ):
            await asyncio.wait_for(worker.start(), timeout=1)

        self.assertEqual(recovery_calls, 2)
        self.assertFalse(worker.running)


if __name__ == "__main__":
    unittest.main()
