import os
import select
import signal
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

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
        self.assertEqual(job["delivery_status"], "quarantined")
        self.assertIsNone(job["next_delivery_at"])
        self.assertIsNone(job["delivery_worker_id"])
        self.assertIsNone(job["delivery_heartbeat_at"])
        self.assertIn("manuelle Prüfung", job["delivery_error"])
        self.assertIsNone(database.claim_next_delivery("new-worker"))
        # Explicit owner retry is the deliberate opt-in to a possible duplicate.
        self.assertFalse(database.retry_failed_delivery_by_prefix(job_id[:12], 77))
        self.assertTrue(database.retry_quarantined_delivery_by_prefix(
            job_id[:12], 77, "DUPLICATE_RISK"
        ))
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
        self.assertEqual(job["delivery_status"], "quarantined")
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

    def test_ack_and_stale_recovery_race_has_one_serialized_winner(self):
        import threading
        from concurrent.futures import ThreadPoolExecutor

        for _ in range(8):
            job_id = self._claim_delivery()
            owner = self.lease_owner
            with database.transaction() as db:
                db.execute(
                    "UPDATE jobs SET delivery_heartbeat_at=0 WHERE id=?", (job_id,)
                )
            barrier = threading.Barrier(2)

            def acknowledge():
                barrier.wait(timeout=10)
                try:
                    database.finish_delivery(job_id, owner)
                    return "sent"
                except database.WorkerOwnershipError:
                    return "fenced"

            def recover():
                barrier.wait(timeout=10)
                return database.recover_stale_deliveries(120)

            with ThreadPoolExecutor(max_workers=2) as pool:
                ack = pool.submit(acknowledge)
                recovery = pool.submit(recover)
                ack_result = ack.result(timeout=20)
                recovered = recovery.result(timeout=20)

            current = database.get_job(job_id)
            if recovered == 1:
                self.assertEqual(ack_result, "fenced")
                self.assertEqual(current["delivery_status"], "quarantined")
                self.assertIsNone(current["delivery_worker_id"])
            else:
                self.assertEqual(recovered, 0)
                self.assertEqual(ack_result, "sent")
                self.assertEqual(current["delivery_status"], "sent")
                self.assertIsNone(current["delivery_worker_id"])

    def test_multiprocess_writer_lock_does_not_stale_recovery_cutoff(self):
        lock_script = (
            "import sqlite3,sys; "
            "c=sqlite3.connect(sys.argv[1],timeout=30,isolation_level=None); "
            "c.execute('BEGIN IMMEDIATE'); print('READY',flush=True); "
            "sys.stdin.readline(); c.commit(); c.close()"
        )
        job_id = database.create_job(77, "Multiprocess stale recovery lock")
        database.claim_next_job("render-worker")
        base_time = time.time()
        with database.transaction() as db:
            db.execute(
                "UPDATE jobs SET heartbeat_at=? WHERE id=?", (base_time, job_id)
            )

        holder = subprocess.Popen(
            [sys.executable, "-c", lock_script, str(database.DB_PATH)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True,
        )
        try:
            self.assertTrue(select.select([holder.stdout], [], [], 10)[0],
                            "writer process did not acquire BEGIN IMMEDIATE")
            self.assertEqual(holder.stdout.readline().strip(), "READY")
            lock_waiting = __import__("threading").Event()
            clock = {"now": base_time}
            original_transaction = database.transaction

            @contextmanager
            def observed_transaction():
                lock_waiting.set()
                with original_transaction() as connection:
                    yield connection

            with patch("engines.database.transaction", observed_transaction), patch(
                "engines.database.time.time", side_effect=lambda: clock["now"]
            ):
                with ThreadPoolExecutor(max_workers=1) as pool:
                    recovery = pool.submit(database.recover_stale_jobs, 120)
                    self.assertTrue(lock_waiting.wait(10))
                    # The other process still owns SQLite's writer lock. Simulate
                    # the recovery timeout elapsing before BEGIN IMMEDIATE returns.
                    clock["now"] = base_time + 200.0
                    holder.stdin.write("release\n")
                    holder.stdin.flush()
                    self.assertEqual(recovery.result(timeout=15), 1)
            self.assertEqual(holder.wait(timeout=10), 0)
        finally:
            if holder.poll() is None:
                holder.kill()
                holder.wait(timeout=5)
            if holder.stdin:
                holder.stdin.close()
            if holder.stdout:
                holder.stdout.close()
            if holder.stderr:
                holder.stderr.close()
        current = database.get_job(job_id)
        self.assertEqual(current["status"], "queued")
        self.assertIsNone(current["worker_id"])
        self.assertIsNone(current["heartbeat_at"])

    def test_sigkill_reopen_recovers_committed_wal_and_discards_partial_transaction(self):
        wal_script = (
            "import sqlite3,sys; "
            "c=sqlite3.connect(sys.argv[1],timeout=30,isolation_level=None); "
            "c.execute('PRAGMA journal_mode=WAL'); "
            "c.execute('BEGIN IMMEDIATE'); "
            "c.execute('UPDATE jobs SET error=? WHERE id=?',"
            "('committed-before-sigkill',sys.argv[2])); c.commit(); "
            "c.execute('BEGIN IMMEDIATE'); "
            "c.execute('UPDATE jobs SET status=?,error=? WHERE id=?',"
            "('failed','uncommitted-after-sigkill',sys.argv[2])); "
            "print('READY',flush=True); sys.stdin.readline(); c.commit(); c.close()"
        )
        job_id = database.create_job(77, "WAL crash recovery")
        database.claim_next_job("render-worker")
        connection = database._connect()
        try:
            self.assertEqual(
                connection.execute("PRAGMA journal_mode=WAL").fetchone()[0].lower(),
                "wal",
            )
        finally:
            connection.close()

        writer = subprocess.Popen(
            [sys.executable, "-c", wal_script, str(database.DB_PATH), job_id],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True,
        )
        try:
            self.assertTrue(select.select([writer.stdout], [], [], 10)[0],
                            "WAL writer did not reach uncommitted update")
            self.assertEqual(writer.stdout.readline().strip(), "READY")
            os.kill(writer.pid, signal.SIGKILL)
            self.assertEqual(writer.wait(timeout=10), -signal.SIGKILL)
        finally:
            if writer.poll() is None:
                writer.kill()
                writer.wait(timeout=5)
            if writer.stdin:
                writer.stdin.close()
            if writer.stdout:
                writer.stdout.close()
            if writer.stderr:
                writer.stderr.close()

        recovered = database._connect()
        try:
            self.assertEqual(
                recovered.execute("PRAGMA integrity_check").fetchone()[0], "ok"
            )
            row = recovered.execute(
                "SELECT status, error FROM jobs WHERE id=?", (job_id,)
            ).fetchone()
            self.assertEqual(row["status"], "processing")
            self.assertEqual(row["error"], "committed-before-sigkill")
            self.assertEqual(
                recovered.execute("PRAGMA journal_mode").fetchone()[0].lower(),
                "wal",
            )
        finally:
            recovered.close()


    def test_cross_process_wal_checkpoint_reports_busy_then_truncates_after_reader_exit(self):
        reader_script = chr(10).join((
            "import sqlite3,sys",
            "connection=sqlite3.connect(sys.argv[1],timeout=10)",
            "connection.execute('BEGIN')",
            "connection.execute('SELECT prompt FROM jobs LIMIT 1').fetchone()",
            "print('SNAPSHOT',flush=True)",
            "sys.stdin.readline()",
            "connection.rollback()",
            "connection.close()",
        ))
        job_id = database.create_job(77, "cross-process checkpoint")
        reader = subprocess.Popen(
            [sys.executable, "-c", reader_script, str(database.DB_PATH)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True,
        )
        try:
            self.assertTrue(select.select([reader.stdout], [], [], 10)[0])
            self.assertEqual(reader.stdout.readline().strip(), "SNAPSHOT")
            for index in range(24):
                with database.transaction() as connection:
                    connection.execute(
                        "UPDATE jobs SET prompt=? WHERE id=?",
                        (f"checkpoint-frame-{index}-" + "x" * 2048, job_id),
                    )
            checkpoint = database._connect()
            try:
                blocked = checkpoint.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
                self.assertEqual(blocked[0], 1, "active cross-process snapshot must block TRUNCATE")
                self.assertGreaterEqual(blocked[1], blocked[2])
            finally:
                checkpoint.close()
            reader.stdin.write("release\n")
            reader.stdin.flush()
            self.assertEqual(reader.wait(timeout=10), 0)
            checkpoint = database._connect()
            try:
                completed = checkpoint.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
                self.assertEqual(completed[0], 0)
                self.assertEqual(completed[1:], (0, 0))
                self.assertEqual(
                    checkpoint.execute("PRAGMA integrity_check").fetchone()[0], "ok"
                )
            finally:
                checkpoint.close()
        finally:
            if reader.poll() is None:
                reader.kill()
                reader.wait(timeout=5)
            if reader.stdin:
                reader.stdin.close()
            if reader.stdout:
                reader.stdout.close()
            if reader.stderr:
                reader.stderr.close()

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
        for delay in (86_401, 2_147_483_648, 10 ** 10000):
            with self.subTest(is_extreme=delay > 86400):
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
        self.assertEqual(database.get_job(job_id)["delivery_status"], "quarantined")



    def test_old_claim_cannot_mutate_retried_lease_from_same_worker(self):
        job_id = self._claim_delivery()
        stale_owner = self.lease_owner
        with database.transaction() as db:
            db.execute("UPDATE jobs SET delivery_heartbeat_at=0 WHERE id=?", (job_id,))
        self.assertEqual(database.recover_stale_deliveries(120), 1)
        self.assertTrue(database.retry_quarantined_delivery_by_prefix(
            job_id[:12], 77, "DUPLICATE_RISK"
        ))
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
                self.assertEqual(current["delivery_status"], "quarantined")
                self.assertIsNone(current["delivery_worker_id"])
            else:
                self.assertEqual(recovered, 0)
                self.assertFalse(isinstance(heartbeat_result, Exception))
                self.assertEqual(current["delivery_status"], "sending")
                self.assertEqual(current["delivery_worker_id"], self.lease_owner)




class TelegramRetryAfterPersistenceTests(unittest.TestCase):
    def setUp(self):
        self.original_db_path = database.DB_PATH
        self.temp_dir = tempfile.TemporaryDirectory()
        database.DB_PATH = Path(self.temp_dir.name) / "retry-after.sqlite3"
        database.initialize()

    def tearDown(self):
        database.DB_PATH = self.original_db_path
        self.temp_dir.cleanup()

    def test_server_retry_after_longer_than_sixty_seconds_is_preserved(self):
        job_id = database.create_job(88, "Telegram RetryAfter")
        database.claim_next_job("render-worker")
        output = Path(self.temp_dir.name) / "output.mp4"
        output.write_bytes(b"video")
        database.update_job(job_id, "render-worker", output_path=str(output))
        claimed = database.claim_next_delivery("delivery-worker")
        database.fail_delivery(
            job_id, claimed["delivery_worker_id"], "retry after 75 seconds",
            retry_delay_seconds=75, retry_on_error=True,
        )
        job = database.get_job(job_id)
        self.assertEqual(job["delivery_status"], "pending")
        self.assertGreaterEqual(job["next_delivery_at"], time.time() + 74)


class DeliveryClaimTimestampLockContentionTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.old_db_path = database.DB_PATH
        database.DB_PATH = Path(self.temp_dir.name) / "delivery-claim-time.sqlite3"
        database.initialize()

    def tearDown(self):
        database.DB_PATH = self.old_db_path
        self.temp_dir.cleanup()

    def test_delivery_lease_starts_after_writer_lock_is_acquired(self):
        import contextlib
        import threading

        job_id = database.create_job(77, "Delayed delivery claim")
        database.claim_next_job("render-worker")
        output = Path(self.temp_dir.name) / "delivery.mp4"
        output.write_bytes(b"video")
        database.complete_job_and_queue_delivery(job_id, "render-worker", str(output))

        entered = threading.Event()
        release = threading.Event()
        original_transaction = database.transaction

        @contextmanager
        def delayed_transaction():
            entered.set()
            if not release.wait(timeout=5):
                raise TimeoutError("test lock release timed out")
            with original_transaction() as connection:
                yield connection

        # The delivery was queued with the real clock above; start the
        # simulated clock at that same epoch so it is due after the lock wait.
        base_time = time.time()
        clock = {"now": base_time}
        with patch("engines.database.transaction", delayed_transaction), patch(
            "engines.database.time.time", side_effect=lambda: clock["now"]
        ):
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(database.claim_next_delivery, "delayed-delivery")
                self.assertTrue(entered.wait(timeout=5))
                clock["now"] = base_time + 200.0
                release.set()
                claimed = future.result(timeout=5)

        self.assertEqual(claimed["id"], job_id)
        self.assertEqual(claimed["delivery_heartbeat_at"], base_time + 200.0)
        self.assertEqual(claimed["updated_at"], base_time + 200.0)


if __name__ == "__main__":
    unittest.main()
