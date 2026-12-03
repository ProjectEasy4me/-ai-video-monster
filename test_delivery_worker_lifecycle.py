import asyncio
import unittest
from unittest.mock import AsyncMock, patch

from engines.delivery_worker import DeliveryWorker, _delivery_retry_delay


class DeliveryWorkerLifecycleTests(unittest.IsolatedAsyncioTestCase):
    def test_delivery_retry_backoff_is_bounded_and_validated(self):
        self.assertEqual(
            [_delivery_retry_delay(n) for n in range(1, 8)],
            [10, 20, 30, 40, 50, 60, 60],
        )
        for invalid in (0, -1, True, 1.5, "2", None):
            with self.subTest(attempts=invalid):
                with self.assertRaises(ValueError):
                    _delivery_retry_delay(invalid)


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

    async def test_transient_heartbeat_database_error_does_not_stop_heartbeat(self):
        worker = DeliveryWorker(sender=AsyncMock())
        with (
            patch(
                "engines.delivery_worker.database.heartbeat_delivery",
                side_effect=[
                    RuntimeError("temporary sqlite busy"),
                    __import__("engines.database", fromlist=["WorkerOwnershipError"]).WorkerOwnershipError("lease lost"),
                ],
            ) as heartbeat,
            patch(
                "engines.delivery_worker.asyncio.sleep",
                new=AsyncMock(side_effect=[None, None]),
            ),
        ):
            await asyncio.wait_for(worker._heartbeat_loop("job-123"), timeout=1)

        self.assertEqual(heartbeat.call_count, 2)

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
