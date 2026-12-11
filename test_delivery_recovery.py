import tempfile
import time
import unittest
from pathlib import Path

from engines import database


class DeliveryRetryDelayTests(unittest.TestCase):
    def test_delivery_retry_delay_is_bounded_and_increases_gradually(self):
        from engines.delivery_worker import _delivery_retry_delay

        expected = {
            1: 10,
            2: 20,
            3: 30,
            4: 40,
            5: 50,
            6: 60,
            7: 60,
            100: 60,
        }
        for attempts, delay in expected.items():
            with self.subTest(attempts=attempts):
                self.assertEqual(_delivery_retry_delay(attempts), delay)

    def test_delivery_retry_delay_rejects_invalid_attempt_counts(self):
        from engines.delivery_worker import _delivery_retry_delay

        for attempts in (0, -1, True, 1.5, "2", None):
            with self.subTest(attempts=attempts):
                with self.assertRaises(ValueError):
                    _delivery_retry_delay(attempts)


class StaleDeliveryRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.original_db_path = database.DB_PATH
        self.temp_dir = tempfile.TemporaryDirectory()
        database.DB_PATH = Path(self.temp_dir.name) / "test.sqlite3"
        database.initialize()

    def tearDown(self):
        database.DB_PATH = self.original_db_path
        self.temp_dir.cleanup()

    def _claim_delivery(self):
        job_id = database.create_job(77, "Recovery test")
        database.claim_next_job("video-worker")
        output = Path(self.temp_dir.name) / "output.mp4"
        output.write_bytes(b"test-video")
        database.update_job(
            job_id=job_id,
            worker_id="video-worker",
            output_path=str(output),
        )
        claimed = database.claim_next_delivery("old-delivery-worker")
        self.assertEqual(claimed["delivery_status"], "sending")
        self.lease_owner = claimed["delivery_worker_id"]
        return job_id

    def test_queue_delivery_cannot_reset_pending_retry_attempts(self):
        job_id = database.create_job(77, "Do not reset delivery retries")
        database.claim_next_job("video-worker")
        output = Path(self.temp_dir.name) / "retry-output.mp4"
        output.write_bytes(b"test-video")
        database.update_job(
            job_id=job_id,
            worker_id="video-worker",
            output_path=str(output),
        )
        with database.transaction() as db:
            db.execute(
                "UPDATE jobs SET delivery_attempts=2 WHERE id=?", (job_id,)
            )

        with self.assertRaises(database.DatabaseError):
            database.queue_delivery(job_id)

        job = database.get_job(job_id)
        self.assertEqual(job["delivery_status"], "pending")
        self.assertEqual(job["delivery_attempts"], 2)

    def test_stale_delivery_requires_manual_review_before_retry(self):
        job_id = self._claim_delivery()
        with database.transaction() as db:
            db.execute(
                "UPDATE jobs SET delivery_heartbeat_at=? WHERE id=?",
                (0, job_id),
            )

        recovered = database.recover_stale_deliveries(120)

        self.assertEqual(recovered, 1)
        job = database.get_job(job_id)
        self.assertEqual(job["delivery_status"], "failed")
        self.assertIsNone(job["next_delivery_at"])
        self.assertIsNone(job["delivery_worker_id"])
        self.assertIsNone(job["delivery_heartbeat_at"])
        self.assertIn("manuelle Prüfung", job["delivery_error"])
        self.assertIsNone(database.claim_next_delivery("new-worker"))
        # Explicit owner retry is the deliberate opt-in to a possible duplicate.
        self.assertTrue(database.retry_failed_delivery_by_prefix(job_id[:12], 77))
        self.assertIsNotNone(database.claim_next_delivery("owner-approved-worker"))

    def test_delivery_without_heartbeat_is_recovered(self):
        job_id = self._claim_delivery()
        with database.transaction() as db:
            db.execute(
                "UPDATE jobs SET delivery_heartbeat_at=NULL WHERE id=?",
                (job_id,),
            )

        self.assertEqual(database.recover_stale_deliveries(120), 1)
        job = database.get_job(job_id)
        self.assertEqual(job["delivery_status"], "failed")
        self.assertIsNone(job["next_delivery_at"])
        self.assertIsNone(job["delivery_worker_id"])
        self.assertIsNone(job["delivery_heartbeat_at"])
        self.assertIn("manuelle Prüfung", job["delivery_error"])


    def test_lock_delayed_heartbeat_uses_timestamp_after_lock_acquisition(self):
        import contextlib
        import threading
        from concurrent.futures import ThreadPoolExecutor
        from unittest.mock import patch

        job_id = self._claim_delivery()
        entered = threading.Event()
        release = threading.Event()
        base_time = time.time()
        clock = {"now": base_time}
        original_transaction = database.transaction

        @contextlib.contextmanager
        def delayed_transaction():
            entered.set()
            self.assertTrue(release.wait(timeout=10))
            with original_transaction() as connection:
                yield connection

        with patch("engines.database.transaction", delayed_transaction), patch(
            "engines.database.time.time", side_effect=lambda: clock["now"]
        ):
            with ThreadPoolExecutor(max_workers=1) as pool:
                heartbeat = pool.submit(
                    database.heartbeat_delivery, job_id, self.lease_owner
                )
                self.assertTrue(entered.wait(timeout=10))
                # Model a writer lock queue lasting longer than the stale
                # cutoff, then allow the heartbeat to acquire its transaction.
                clock["now"] = base_time + 200.0
                release.set()
                heartbeat.result(timeout=10)

        with patch("engines.database.time.time", side_effect=lambda: clock["now"]):
            self.assertEqual(database.recover_stale_deliveries(120), 0)
        current = database.get_job(job_id)
        self.assertEqual(current["delivery_status"], "sending")
        self.assertEqual(current["delivery_worker_id"], self.lease_owner)
        self.assertEqual(current["delivery_heartbeat_at"], base_time + 200.0)

    def test_lock_delayed_ack_does_not_backdate_delivery_transition(self):
        import contextlib
        import threading
        from concurrent.futures import ThreadPoolExecutor
        from unittest.mock import patch

        job_id = self._claim_delivery()
        entered = threading.Event()
        release = threading.Event()
        base_time = time.time()
        clock = {"now": base_time}
        original_transaction = database.transaction

        @contextlib.contextmanager
        def delayed_transaction():
            entered.set()
            self.assertTrue(release.wait(timeout=10))
            with original_transaction() as connection:
                yield connection

        with patch("engines.database.transaction", delayed_transaction), patch(
            "engines.database.time.time", side_effect=lambda: clock["now"]
        ):
            with ThreadPoolExecutor(max_workers=1) as pool:
                ack = pool.submit(database.finish_delivery, job_id, self.lease_owner)
                self.assertTrue(entered.wait(timeout=10))
                clock["now"] = base_time + 200.0
                release.set()
                ack.result(timeout=10)

        job = database.get_job(job_id)
        self.assertEqual(job["delivery_status"], "sent")
        self.assertEqual(job["updated_at"], base_time + 200.0)

    def test_lock_delayed_failure_starts_retry_backoff_after_lock_acquisition(self):
        import contextlib
        import threading
        from concurrent.futures import ThreadPoolExecutor
        from unittest.mock import patch

        job_id = self._claim_delivery()
        entered = threading.Event()
        release = threading.Event()
        base_time = time.time()
        clock = {"now": base_time}
        original_transaction = database.transaction

        @contextlib.contextmanager
        def delayed_transaction():
            entered.set()
            self.assertTrue(release.wait(timeout=10))
            with original_transaction() as connection:
                yield connection

        with patch("engines.database.transaction", delayed_transaction), patch(
            "engines.database.time.time", side_effect=lambda: clock["now"]
        ):
            with ThreadPoolExecutor(max_workers=1) as pool:
                failure = pool.submit(
                    database.fail_delivery, job_id, self.lease_owner,
                    "temporary", retry_delay_seconds=30,
                )
                self.assertTrue(entered.wait(timeout=10))
                clock["now"] = base_time + 200.0
                release.set()
                failure.result(timeout=10)

        job = database.get_job(job_id)
        self.assertEqual(job["delivery_status"], "pending")
        self.assertEqual(job["next_delivery_at"], base_time + 230.0)

    def test_fresh_delivery_is_not_recovered(self):
        job_id = self._claim_delivery()

        recovered = database.recover_stale_deliveries(120)

        self.assertEqual(recovered, 0)
        self.assertEqual(database.get_job(job_id)["delivery_status"], "sending")

    def test_delivery_recovery_rejects_invalid_timeouts(self):
        for timeout in (0, -1, True, 1.5, "120", None):
            with self.subTest(timeout=timeout):
                with self.assertRaises(ValueError):
                    database.recover_stale_deliveries(timeout)

    def test_claim_delivery_rejects_blank_worker_id(self):
        for worker_id in ("", "   ", None, 123):
            with self.subTest(worker_id=worker_id):
                with self.assertRaises(ValueError):
                    database.claim_next_delivery(worker_id)

    def test_delivery_worker_methods_reject_invalid_worker_ids(self):
        job_id = self._claim_delivery()
        for worker_id in ("", "   ", None, 123):
            with self.subTest(worker_id=worker_id):
                with self.assertRaises(ValueError):
                    database.finish_delivery(job_id, worker_id)
                with self.assertRaises(ValueError):
                    database.fail_delivery(job_id, worker_id, "temporary")
                with self.assertRaises(ValueError):
                    database.heartbeat_delivery(job_id, worker_id)
        self.assertEqual(
            database.get_job(job_id)["delivery_status"], "sending"
        )

    def test_delivery_database_methods_reject_invalid_job_ids(self):
        for job_id in ("", "   ", None, 123):
            with self.subTest(job_id=job_id):
                with self.assertRaises(ValueError):
                    database.queue_delivery(job_id)
                with self.assertRaises(ValueError):
                    database.fail_delivery(
                        job_id, "valid-owner-token", "temporary"
                    )

    def test_fail_delivery_rejects_non_string_errors(self):
        job_id = self._claim_delivery()
        for error in (None, 123, b"bytes"):
            with self.subTest(error=error):
                with self.assertRaises(ValueError):
                    database.fail_delivery(
                        job_id, self.lease_owner, error
                    )
        self.assertEqual(
            database.get_job(job_id)["delivery_status"], "sending"
        )

    def test_delivery_completion_methods_validate_job_ids(self):
        job_id = self._claim_delivery()
        for invalid_id in ("", " ", None, 123):
            with self.subTest(job_id=invalid_id):
                with self.assertRaises(ValueError):
                    database.finish_delivery(invalid_id, self.lease_owner)
                with self.assertRaises(ValueError):
                    database.heartbeat_delivery(invalid_id, self.lease_owner)
        self.assertEqual(
            database.get_job(job_id)["delivery_status"], "sending"
        )

    def test_fail_delivery_rejects_invalid_retry_delays(self):
        job_id = self._claim_delivery()
        for delay in (-1, True, 1.5, "60", None):
            with self.subTest(delay=delay):
                with self.assertRaises(ValueError):
                    database.fail_delivery(
                        job_id, self.lease_owner, "temporary", delay
                    )
        self.assertEqual(
            database.get_job(job_id)["delivery_status"], "sending"
        )

    def test_fail_delivery_rejects_extreme_retry_delays(self):
        job_id = self._claim_delivery()
        for delay in (61, 3_601, 2_147_483_648, 10 ** 10000):
            with self.subTest(is_extreme=delay > 60):
                with self.assertRaises(ValueError):
                    database.fail_delivery(
                        job_id, self.lease_owner, "temporary", delay
                    )
        self.assertEqual(
            database.get_job(job_id)["delivery_status"], "sending"
        )

    def test_permanent_delivery_error_is_not_retried(self):
        job_id = self._claim_delivery()
        database.fail_delivery(
            job_id,
            self.lease_owner,
            "Telegram rejected the request",
            10,
            retry_on_error=False,
        )
        job = database.get_job(job_id)
        self.assertEqual(job["delivery_status"], "failed")
        self.assertIsNone(job["next_delivery_at"])
        self.assertIn("Telegram rejected", job["delivery_error"])

    def test_fail_delivery_validates_retry_flag(self):
        job_id = self._claim_delivery()
        for value in (1, 0, "false", None):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    database.fail_delivery(
                        job_id,
                        self.lease_owner,
                        "temporary",
                        10,
                        retry_on_error=value,
                    )
        self.assertEqual(database.get_job(job_id)["delivery_status"], "sending")

    def test_pending_delivery_at_retry_limit_is_repaired(self):
        job_id = database.create_job(77, "Exhausted pending delivery")
        database.claim_next_job("video-worker")
        output = Path(self.temp_dir.name) / "exhausted-pending.mp4"
        output.write_bytes(b"test-video")
        database.update_job(
            job_id=job_id,
            worker_id="video-worker",
            output_path=str(output),
        )
        with database.transaction() as db:
            db.execute(
                "UPDATE jobs SET delivery_attempts=max_delivery_attempts "
                "WHERE id=?",
                (job_id,),
            )

        self.assertIsNone(database.claim_next_delivery("delivery-worker"))
        job = database.get_job(job_id)
        self.assertEqual(job["delivery_status"], "failed")
        self.assertIsNone(job["next_delivery_at"])
        self.assertEqual(
            job["delivery_error"],
            "Maximale Versandversuche bereits ausgeschöpft",
        )


    def test_exhausted_delivery_attempts_are_failed(self):
        job_id = self._claim_delivery()
        with database.transaction() as db:
            db.execute(
                "UPDATE jobs SET delivery_heartbeat_at=?, "
                "delivery_attempts=max_delivery_attempts WHERE id=?",
                (0, job_id),
            )

        self.assertEqual(database.recover_stale_deliveries(120), 1)
        self.assertEqual(database.get_job(job_id)["delivery_status"], "failed")



    def test_old_claim_cannot_mutate_retried_lease_from_same_worker(self):
        job_id = self._claim_delivery()
        stale_owner = self.lease_owner
        with database.transaction() as db:
            db.execute("UPDATE jobs SET delivery_heartbeat_at=0 WHERE id=?", (job_id,))
        self.assertEqual(database.recover_stale_deliveries(120), 1)
        self.assertTrue(database.retry_failed_delivery_by_prefix(job_id[:12], 77))
        new_claim = database.claim_next_delivery("old-delivery-worker")
        self.assertNotEqual(stale_owner, new_claim["delivery_worker_id"])
        self.assertEqual(new_claim["delivery_worker_id"].split(":")[0], "old-delivery-worker")

        for operation in (
            lambda: database.heartbeat_delivery(job_id, stale_owner),
            lambda: database.finish_delivery(job_id, stale_owner),
            lambda: database.fail_delivery(job_id, stale_owner, "late failure"),
        ):
            with self.assertRaises(database.WorkerOwnershipError):
                operation()
        current = database.get_job(job_id)
        self.assertEqual(current["delivery_status"], "sending")
        self.assertEqual(current["delivery_worker_id"], new_claim["delivery_worker_id"])

    def test_barrier_race_heartbeat_vs_stale_recovery_is_fenced(self):
        import threading
        from concurrent.futures import ThreadPoolExecutor
        for _ in range(8):
            job_id = self._claim_delivery()
            with database.transaction() as db:
                db.execute("UPDATE jobs SET delivery_heartbeat_at=0 WHERE id=?", (job_id,))
            barrier = threading.Barrier(2)
            def heartbeat():
                barrier.wait(timeout=10)
                try: return database.heartbeat_delivery(job_id, self.lease_owner)
                except Exception as exc: return exc
            def recover():
                barrier.wait(timeout=10)
                return database.recover_stale_deliveries(120)
            with ThreadPoolExecutor(max_workers=2) as pool:
                hb, rc = pool.submit(heartbeat), pool.submit(recover)
                heartbeat_result, recovered = hb.result(timeout=20), rc.result(timeout=20)
            current = database.get_job(job_id)
            if recovered == 1:
                self.assertIsInstance(heartbeat_result, Exception)
                self.assertEqual(current["delivery_status"], "failed")
                self.assertIsNone(current["delivery_worker_id"])
            else:
                self.assertEqual(recovered, 0)
                self.assertFalse(isinstance(heartbeat_result, Exception))
                self.assertEqual(current["delivery_status"], "sending")
                self.assertEqual(current["delivery_worker_id"], self.lease_owner)

if __name__ == "__main__":
    unittest.main()
