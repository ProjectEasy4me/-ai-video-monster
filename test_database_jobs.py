import multiprocessing
import sqlite3
import tempfile
import time
import unittest
from unittest.mock import patch
from pathlib import Path

from engines import database



class DatabaseConnectionLifecycleAndWalTests(unittest.TestCase):
    def setUp(self):
        self.original_db_path = database.DB_PATH
        self.temp_dir = tempfile.TemporaryDirectory()
        database.DB_PATH = Path(self.temp_dir.name) / "wal-lifecycle.sqlite3"
        database.initialize()

    def tearDown(self):
        database.DB_PATH = self.original_db_path
        self.temp_dir.cleanup()

    def test_context_managed_read_connection_is_closed(self):
        connection = database._connect()
        with connection as db:
            db.execute("SELECT 1").fetchone()
        with self.assertRaisesRegex(Exception, "closed"):
            connection.execute("SELECT 1")

    def test_wal_reader_does_not_block_writer_commit(self):
        job_id = database.create_job(1001, "WAL snapshot")
        reader = database._connect()
        writer = database._connect()
        try:
            reader.execute("BEGIN")
            self.assertEqual(
                reader.execute("SELECT status FROM jobs WHERE id=?", (job_id,)).fetchone()["status"],
                "queued",
            )
            writer.execute("BEGIN IMMEDIATE")
            writer.execute("UPDATE jobs SET prompt=? WHERE id=?", ("committed in WAL", job_id))
            writer.commit()
            self.assertEqual(
                reader.execute("SELECT prompt FROM jobs WHERE id=?", (job_id,)).fetchone()["prompt"],
                "WAL snapshot",
            )
            reader.commit()
            self.assertEqual(database.get_job(job_id)["prompt"], "committed in WAL")
        finally:
            if reader.in_transaction:
                reader.rollback()
            if writer.in_transaction:
                writer.rollback()
            reader.close()
            writer.close()


    def test_passive_wal_checkpoint_respects_reader_then_truncates_after_reader_closes(self):
        job_id = database.create_job(1002, "WAL checkpoint")
        reader = database._connect()
        writer = database._connect()
        try:
            reader.execute("BEGIN")
            reader.execute("SELECT prompt FROM jobs WHERE id=?", (job_id,)).fetchone()
            with database.transaction() as connection:
                for index in range(150):
                    connection.execute(
                        "UPDATE jobs SET prompt=? WHERE id=?",
                        (f"checkpoint-{index}-" + ("x" * 256), job_id),
                    )
            checkpoint = writer.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchone()
            self.assertEqual(len(checkpoint), 3)
            self.assertGreaterEqual(checkpoint[1], checkpoint[2])
            reader.commit()
            truncated = writer.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
            self.assertEqual(truncated[0], 0)
            self.assertEqual(truncated[1:], (0, 0))
        finally:
            if reader.in_transaction:
                reader.rollback()
            reader.close()
            writer.close()

    def test_initialize_persists_wal_journal_mode(self):
        with database._connect() as connection:
            mode = connection.execute("PRAGMA journal_mode").fetchone()[0]
        self.assertEqual(str(mode).lower(), "wal")


    def test_public_wal_checkpoint_reports_reader_contention_and_truncates_after_release(self):
        job_id = database.create_job(1003, "Public WAL checkpoint")
        reader = database._connect()
        try:
            reader.execute("BEGIN")
            reader.execute(
                "SELECT prompt FROM jobs WHERE id=?", (job_id,)
            ).fetchone()
            with database.transaction() as connection:
                for index in range(80):
                    connection.execute(
                        "UPDATE jobs SET prompt=? WHERE id=?",
                        (f"public-checkpoint-{index}-" + "z" * 256, job_id),
                    )
            passive = database.wal_checkpoint("passive")
            self.assertEqual(set(passive), {
                "busy", "log_frames", "checkpointed_frames"
            })
            self.assertGreaterEqual(passive["log_frames"], passive["checkpointed_frames"])
            self.assertEqual(database.get_job(job_id)["status"], "queued")
            reader.commit()
        finally:
            if reader.in_transaction:
                reader.rollback()
            reader.close()
        truncated = database.wal_checkpoint("TRUNCATE")
        self.assertEqual(truncated, {
            "busy": 0, "log_frames": 0, "checkpointed_frames": 0
        })

    def test_wal_checkpoint_accepts_sqlite_busy_checkpoint_sentinel(self):
        with patch("engines.database._connect") as connect:
            connection = connect.return_value.__enter__.return_value
            connection.execute.return_value.fetchone.return_value = (1, -1, -1)
            result = database.wal_checkpoint("PASSIVE")
        self.assertEqual(result, {
            "busy": 1, "log_frames": -1, "checkpointed_frames": -1
        })

    def test_wal_checkpoint_rejects_negative_counts_without_busy_sentinel(self):
        for row in ((0, -1, -1), (1, -1, 0), (1, 0, -1)):
            with self.subTest(row=row), patch("engines.database._connect") as connect:
                connection = connect.return_value.__enter__.return_value
                connection.execute.return_value.fetchone.return_value = row
                with self.assertRaises(database.DatabaseError):
                    database.wal_checkpoint("PASSIVE")

    def test_wal_checkpoint_rejects_invalid_busy_flag(self):
        with patch("engines.database._connect") as connect:
            connection = connect.return_value.__enter__.return_value
            connection.execute.return_value.fetchone.return_value = (2, 0, 0)
            with self.assertRaises(database.DatabaseError):
                database.wal_checkpoint("PASSIVE")

    def test_wal_checkpoint_rejects_non_integer_busy_sentinel(self):
        invalid_rows = (
            (1, -1.0, -1),
            (1, -1, -1.0),
            (1.0, -1, -1),
            (True, -1, -1),
            (1, False, -1),
            (1, -1, False),
            (0, 0.0, 0),
            (0, 0, 0.0),
        )
        for row in invalid_rows:
            with self.subTest(row=row), patch("engines.database._connect") as connect:
                connection = connect.return_value.__enter__.return_value
                connection.execute.return_value.fetchone.return_value = row
                with self.assertRaises(database.DatabaseError):
                    database.wal_checkpoint("PASSIVE")

    def test_wal_checkpoint_rejects_untrusted_modes(self):
        for mode in ("", "DELETE", "PASSIVE); DROP TABLE jobs;--", None, 1):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                database.wal_checkpoint(mode)




class CancelJobTests(unittest.TestCase):
    def setUp(self):
        self.original_db_path = database.DB_PATH
        self.temp_dir = tempfile.TemporaryDirectory()
        database.DB_PATH = Path(self.temp_dir.name) / "test.sqlite3"
        database.initialize()

    def tearDown(self):
        database.DB_PATH = self.original_db_path
        self.temp_dir.cleanup()

    def test_create_job_rejects_invalid_argument_types(self):
        invalid_user_ids = (0, -1, True, 1.5, "1001", None)
        for user_id in invalid_user_ids:
            with self.subTest(user_id=user_id):
                with self.assertRaises(ValueError):
                    database.create_job(user_id, "Valid prompt")

        for prompt in (None, 123, b"bytes"):
            with self.subTest(prompt=prompt):
                with self.assertRaises(ValueError):
                    database.create_job(1001, prompt)

        for priority in (True, 1.5, "high", None):
            with self.subTest(priority=priority):
                with self.assertRaises(ValueError):
                    database.create_job(1001, "Valid prompt", priority=priority)

        for attempts in (0, -1, True, 1.5, "3", None):
            with self.subTest(max_attempts=attempts):
                with self.assertRaises(ValueError):
                    database.create_job(
                        1001, "Valid prompt", max_attempts=attempts
                    )

        with self.assertRaises(ValueError):
            database.create_job(1001, "Valid prompt", input_path=123)

    def test_create_job_rejects_symlinked_and_non_regular_inputs(self):
        real_file = Path(self.temp_dir.name) / "real.mp4"
        real_file.write_bytes(b"video")
        link = Path(self.temp_dir.name) / "linked.mp4"
        try:
            link.symlink_to(real_file)
        except (OSError, NotImplementedError):
            self.skipTest("Symlinks are not supported")

        with self.assertRaisesRegex(ValueError, "reguläre Datei"):
            database.create_job(1001, "Symlink input", str(link))
        with self.assertRaisesRegex(ValueError, "reguläre Datei"):
            database.create_job(1001, "Directory input", self.temp_dir.name)

        job_id = database.create_job(1001, "Regular input", str(real_file))
        self.assertEqual(
            database.get_job(job_id)["input_path"],
            str(real_file.resolve()),
        )

    def test_user_scoped_database_methods_reject_invalid_user_ids(self):
        for user_id in (0, -1, True, 1.5, "1001", None):
            with self.subTest(user_id=user_id):
                with self.assertRaises(ValueError):
                    database.create_job(user_id, "Invalid owner")
                with self.assertRaises(ValueError):
                    database.cancel_job("a" * 32, user_id)
                with self.assertRaises(ValueError):
                    database.cancel_job_by_prefix("a" * 12, user_id)
                if user_id is not None:
                    with self.assertRaises(ValueError):
                        database.list_jobs(user_id=user_id)

    def test_cancel_job_rejects_invalid_job_ids(self):
        for job_id in ("", "   ", None, 123):
            with self.subTest(job_id=job_id):
                with self.assertRaises(ValueError):
                    database.cancel_job(job_id, 1001)

    def test_cancel_job_prefix_rejects_non_string_prefixes(self):
        for prefix in (None, 123, b"bytes"):
            with self.subTest(prefix=prefix):
                self.assertFalse(
                    database.cancel_job_by_prefix(prefix, 1001)
                )

    def test_job_lookup_and_render_updates_reject_invalid_inputs(self):
        for job_id in ("", "   ", None, 123):
            with self.subTest(job_id=job_id):
                with self.assertRaises(ValueError):
                    database.get_job(job_id)
                with self.assertRaises(ValueError):
                    database.heartbeat_job(job_id, "worker")

        job_id = database.create_job(1001, "Validate render updates")
        database.claim_next_job("worker")
        for retry in (None, 1, "yes"):
            with self.subTest(retry_on_error=retry):
                with self.assertRaises(ValueError):
                    database.update_job(
                        job_id, "worker", error="temporary",
                        retry_on_error=retry,
                    )
        for error in (123, b"bytes"):
            with self.subTest(error=error):
                with self.assertRaises(ValueError):
                    database.update_job(job_id, "worker", error=error)
        with self.assertRaises(ValueError):
            database.update_job(job_id, "worker", output_path=123)
        self.assertEqual(database.get_job(job_id)["status"], "processing")

    def test_complete_job_rejects_invalid_identifiers_and_paths(self):
        output = Path(self.temp_dir.name) / "complete.mp4"
        output.write_bytes(b"video")
        for job_id in ("", " ", None, 123):
            with self.subTest(job_id=job_id):
                with self.assertRaises(ValueError):
                    database.complete_job_and_queue_delivery(
                        job_id, "worker", str(output)
                    )
        with self.assertRaises(ValueError):
            database.complete_job_and_queue_delivery(
                "a" * 32, "worker", 123
            )

    def test_render_completion_rejects_symlinked_and_non_regular_outputs(self):
        job_id = database.create_job(1001, "Reject unsafe output")
        database.claim_next_job("render-worker")
        real_output = Path(self.temp_dir.name) / "real-output.mp4"
        real_output.write_bytes(b"video")
        link = Path(self.temp_dir.name) / "linked-output.mp4"
        try:
            link.symlink_to(real_output)
        except (OSError, NotImplementedError):
            self.skipTest("Symlinks are not supported")

        for output_path in (link, Path(self.temp_dir.name)):
            with self.subTest(output_path=output_path):
                with self.assertRaisesRegex(ValueError, "reguläre Datei"):
                    database.update_job(
                        job_id, "render-worker", output_path=str(output_path)
                    )
                with self.assertRaisesRegex(ValueError, "reguläre Datei"):
                    database.complete_job_and_queue_delivery(
                        job_id, "render-worker", str(output_path)
                    )

        self.assertEqual(database.get_job(job_id)["status"], "processing")
        database.update_job(
            job_id, "render-worker", output_path=str(real_output)
        )
        self.assertEqual(database.get_job(job_id)["status"], "completed")

    def test_user_can_manually_retry_own_failed_delivery(self):
        job_id = database.create_job(1001, "Manual delivery retry")
        database.claim_next_job("render-worker")
        output = Path(self.temp_dir.name) / "manual-retry.mp4"
        output.write_bytes(b"video")
        database.complete_job_and_queue_delivery(
            job_id, "render-worker", str(output)
        )
        delivery = database.claim_next_delivery("delivery-worker")
        self.assertEqual(delivery["id"], job_id)
        database.fail_delivery(
            job_id, delivery["delivery_worker_id"], "permanent Telegram rejection",
            retry_on_error=False,
        )

        self.assertTrue(
            database.retry_failed_delivery_by_prefix(job_id[:12], 1001)
        )
        result = database.get_job(job_id)
        self.assertEqual(result["delivery_status"], "pending")
        self.assertEqual(result["delivery_attempts"], 0)
        self.assertIsNotNone(result["next_delivery_at"])
        self.assertIsNone(result["delivery_error"])
        self.assertIsNone(result["delivery_worker_id"])
        self.assertIsNone(result["delivery_heartbeat_at"])

        claimed = database.claim_next_delivery("second-delivery-worker")
        self.assertEqual(claimed["id"], job_id)
        self.assertEqual(claimed["delivery_attempts"], 1)

    def test_manual_delivery_retry_is_scoped_to_owner_and_failed_state(self):
        job_id = database.create_job(1001, "Owner scope")
        database.claim_next_job("render-worker")
        output = Path(self.temp_dir.name) / "owner-scope.mp4"
        output.write_bytes(b"video")
        database.complete_job_and_queue_delivery(
            job_id, "render-worker", str(output)
        )

        self.assertFalse(
            database.retry_failed_delivery_by_prefix(job_id[:12], 1002)
        )
        self.assertFalse(
            database.retry_failed_delivery_by_prefix(job_id[:12], 1001)
        )
        self.assertEqual(
            database.get_job(job_id)["delivery_status"], "pending"
        )

    def test_manual_delivery_retry_rejects_invalid_prefix_and_user(self):
        for prefix in ("", "short", "g" * 12, None, 123):
            with self.subTest(prefix=prefix):
                self.assertFalse(
                    database.retry_failed_delivery_by_prefix(prefix, 1001)
                )
        for user_id in (0, -1, True, 1.5, "1001", None):
            with self.subTest(user_id=user_id):
                with self.assertRaises(ValueError):
                    database.retry_failed_delivery_by_prefix("a" * 12, user_id)


    def test_manual_delivery_retry_rejects_missing_output(self):
        job_id = database.create_job(1001, "Missing output retry")
        database.claim_next_job("render-worker")
        output = Path(self.temp_dir.name) / "missing-output.mp4"
        output.write_bytes(b"video")
        database.complete_job_and_queue_delivery(
            job_id, "render-worker", str(output)
        )
        delivery = database.claim_next_delivery("delivery-worker")
        database.fail_delivery(
            job_id, delivery["delivery_worker_id"], "permanent send error",
            retry_on_error=False,
        )
        output.unlink()

        self.assertFalse(
            database.retry_failed_delivery_by_prefix(job_id[:12], 1001)
        )
        self.assertEqual(
            database.get_job(job_id)["delivery_status"], "failed"
        )

    def test_manual_delivery_retry_rejects_symlink_output(self):
        job_id = database.create_job(1001, "Symlink output retry")
        database.claim_next_job("render-worker")
        output = Path(self.temp_dir.name) / "retry-symlink.mp4"
        target = Path(self.temp_dir.name) / "retry-target.mp4"
        output.write_bytes(b"video")
        target.write_bytes(b"target")
        database.complete_job_and_queue_delivery(
            job_id, "render-worker", str(output)
        )
        delivery = database.claim_next_delivery("delivery-worker")
        database.fail_delivery(
            job_id, delivery["delivery_worker_id"], "permanent send error",
            retry_on_error=False,
        )
        output.unlink()
        try:
            output.symlink_to(target)
        except (OSError, NotImplementedError):
            self.skipTest("Symlinks are not supported")

        self.assertFalse(
            database.retry_failed_delivery_by_prefix(job_id[:12], 1001)
        )
        self.assertEqual(
            database.get_job(job_id)["delivery_status"], "failed"
        )

    def test_completion_clears_stale_delivery_lease(self):
        job_id = database.create_job(1001, "Clear stale delivery lease")
        database.claim_next_job("render-worker")
        output = Path(self.temp_dir.name) / "lease-complete.mp4"
        output.write_bytes(b"video")
        with database.transaction() as connection:
            connection.execute(
                "UPDATE jobs SET delivery_worker_id=?, delivery_heartbeat_at=? WHERE id=?",
                ("old-delivery-worker", 123.0, job_id),
            )

        database.complete_job_and_queue_delivery(
            job_id, "render-worker", str(output)
        )

        result = database.get_job(job_id)
        self.assertEqual(result["delivery_status"], "pending")
        self.assertIsNone(result["delivery_worker_id"])
        self.assertIsNone(result["delivery_heartbeat_at"])
        self.assertEqual(result["delivery_attempts"], 0)
        self.assertEqual(result["max_delivery_attempts"], 5)

    def test_update_job_completion_also_queues_delivery_atomically(self):
        job_id = database.create_job(1001, "Legacy completion path")
        database.claim_next_job("render-worker")
        output = Path(self.temp_dir.name) / "legacy-complete.mp4"
        output.write_bytes(b"video")

        database.update_job(
            job_id, "render-worker", output_path=str(output)
        )

        result = database.get_job(job_id)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["delivery_status"], "pending")
        self.assertEqual(result["delivery_attempts"], 0)
        self.assertEqual(result["delivery_worker_id"], None)
        delivery = database.claim_next_delivery("delivery-worker")
        self.assertEqual(delivery["id"], job_id)

    def test_update_job_rejects_output_and_error_together(self):
        job_id = database.create_job(1001, "Conflicting completion args")
        database.claim_next_job("render-worker")
        output = Path(self.temp_dir.name) / "conflict.mp4"
        output.write_bytes(b"video")

        with self.assertRaisesRegex(ValueError, "nicht gleichzeitig"):
            database.update_job(
                job_id,
                "render-worker",
                output_path=str(output),
                error="failure",
            )

        self.assertEqual(database.get_job(job_id)["status"], "processing")

    def test_list_jobs_rejects_non_string_status_values(self):
        for status in ([], {}, 1, True):
            with self.subTest(status=status):
                with self.assertRaisesRegex(ValueError, "Jobstatus"):
                    database.list_jobs(status=status)

    def test_list_jobs_rejects_invalid_limits(self):
        for limit in (0, -1, 501, True, 1.5, "10", None):
            with self.subTest(limit=limit):
                with self.assertRaises(ValueError):
                    database.list_jobs(limit=limit)

    def test_render_worker_methods_reject_invalid_worker_ids(self):
        for worker_id in ("", "   ", None, 123):
            with self.subTest(worker_id=worker_id):
                with self.assertRaises(ValueError):
                    database.claim_next_job(worker_id)

        job_id = database.create_job(1001, "Worker identity validation")
        database.claim_next_job("valid-worker")
        for worker_id in ("", "   ", None, 123):
            with self.subTest(worker_id=worker_id):
                with self.assertRaises(ValueError):
                    database.heartbeat_job(job_id, worker_id)
                with self.assertRaises(ValueError):
                    database.update_job(job_id, worker_id, error="temporary")
        self.assertEqual(database.get_job(job_id)["status"], "processing")

    def test_processing_jobs_count_toward_user_limit(self):
        with patch.object(database, "MAX_OPEN_JOBS_PER_USER", 1):
            job_id = database.create_job(1001, "First active job")
            database.claim_next_job("test-worker")

            with self.assertRaises(database.DatabaseError):
                database.create_job(1001, "Second active job")

            self.assertEqual(database.get_job(job_id)["status"], "processing")

    def test_active_input_paths_protect_queued_and_processing_jobs(self):
        processing_file = Path(self.temp_dir.name) / "processing.mp4"
        queued_file = Path(self.temp_dir.name) / "queued.mp4"
        for path in (processing_file, queued_file):
            path.write_bytes(b"input")

        processing_id = database.create_job(1001, "Processing", str(processing_file))
        database.create_job(1001, "Queued", str(queued_file))
        database.claim_next_job("test-worker")
        rendered = Path(self.temp_dir.name) / "rendered.mp4"
        rendered.write_bytes(b"rendered")
        database.complete_job_and_queue_delivery(
            processing_id,
            "test-worker",
            str(rendered),
        )

        self.assertEqual(
            database.active_input_paths(),
            {str(queued_file.resolve())},
        )
        self.assertEqual(database.get_job(processing_id)["status"], "completed")

    def test_old_successfully_delivered_output_is_eligible_for_cleanup(self):
        job_id = database.create_job(1001, "Delivered output")
        database.claim_next_job("render-worker")
        output = Path(self.temp_dir.name) / "delivered.mp4"
        output.write_bytes(b"video")
        database.complete_job_and_queue_delivery(
            job_id, "render-worker", str(output)
        )
        delivery = database.claim_next_delivery("delivery-worker")
        database.finish_delivery(job_id, delivery["delivery_worker_id"])
        with database.transaction() as connection:
            connection.execute(
                "UPDATE jobs SET updated_at = 0 WHERE id = ?", (job_id,)
            )

        self.assertEqual(
            database.delivered_output_paths_older_than(1),
            {str(output.resolve())},
        )

    def test_pending_and_recently_delivered_outputs_are_not_eligible(self):
        pending_id = database.create_job(1001, "Pending output")
        database.claim_next_job("render-worker")
        pending_output = Path(self.temp_dir.name) / "pending.mp4"
        pending_output.write_bytes(b"pending")
        database.complete_job_and_queue_delivery(
            pending_id, "render-worker", str(pending_output)
        )

        recent_id = database.create_job(1002, "Recent delivered output")
        database.claim_next_job("render-worker")
        recent_output = Path(self.temp_dir.name) / "recent.mp4"
        recent_output.write_bytes(b"recent")
        database.complete_job_and_queue_delivery(
            recent_id, "render-worker", str(recent_output)
        )
        first_delivery = database.claim_next_delivery("delivery-worker")
        second_delivery = database.claim_next_delivery("delivery-worker")
        self.assertEqual(first_delivery["id"], pending_id)
        self.assertEqual(second_delivery["id"], recent_id)
        database.finish_delivery(recent_id, second_delivery["delivery_worker_id"])

        self.assertEqual(database.delivered_output_paths_older_than(7 * 86400), set())

    def test_output_cleanup_retention_rejects_non_integer_values(self):
        for retention in (True, 1.5, "86400", None):
            with self.subTest(retention=retention):
                with self.assertRaises(ValueError):
                    database.delivered_output_paths_older_than(retention)

    def test_output_cleanup_retention_must_be_positive(self):
        with self.assertRaises(ValueError):
            database.delivered_output_paths_older_than(0)

    def test_output_cleanup_retention_rejects_extreme_integer_without_overflow(self):
        with self.assertRaisesRegex(ValueError, "endliche Zeitspanne"):
            database.delivered_output_paths_older_than(10 ** 1000)

    def test_stale_processing_job_without_heartbeat_is_recovered(self):
        job_id = database.create_job(1001, "Legacy processing job")
        database.claim_next_job("old-worker")
        with database.transaction() as connection:
            connection.execute(
                "UPDATE jobs SET heartbeat_at=NULL, updated_at=0 WHERE id=?",
                (job_id,),
            )

        self.assertEqual(database.recover_stale_jobs(1), 1)
        job = database.get_job(job_id)
        self.assertEqual(job["status"], "queued")
        self.assertIsNone(job["worker_id"])
        self.assertIsNone(job["heartbeat_at"])

    def test_fresh_processing_job_without_heartbeat_is_not_recovered(self):
        job_id = database.create_job(1001, "Fresh processing job")
        database.claim_next_job("active-worker")
        with database.transaction() as connection:
            connection.execute(
                "UPDATE jobs SET heartbeat_at=NULL WHERE id=?",
                (job_id,),
            )

        self.assertEqual(database.recover_stale_jobs(3600), 0)
        self.assertEqual(database.get_job(job_id)["status"], "processing")

    def test_job_at_exact_heartbeat_cutoff_is_recovered(self):
        job_id = database.create_job(1001, "Exact heartbeat cutoff")
        database.claim_next_job("boundary-worker")
        cutoff = 880.0
        with database.transaction() as connection:
            connection.execute(
                "UPDATE jobs SET heartbeat_at=?, updated_at=? WHERE id=?",
                (cutoff, cutoff, job_id),
            )

        with patch("engines.database.time.time", return_value=1000.0):
            self.assertEqual(database.recover_stale_jobs(120), 1)

        job = database.get_job(job_id)
        self.assertEqual(job["status"], "queued")
        self.assertIsNone(job["worker_id"])
        self.assertIsNone(job["heartbeat_at"])

    def test_stale_processing_job_at_max_attempts_is_failed(self):
        job_id = database.create_job(
            1001,
            "Exhausted processing job",
            max_attempts=1,
        )
        database.claim_next_job("last-worker")
        with database.transaction() as connection:
            connection.execute(
                "UPDATE jobs SET heartbeat_at=NULL, updated_at=0 WHERE id=?",
                (job_id,),
            )

        self.assertEqual(database.recover_stale_jobs(1), 1)
        job = database.get_job(job_id)
        self.assertEqual(job["status"], "failed")
        self.assertIsNone(job["worker_id"])
        self.assertIsNone(job["heartbeat_at"])
        self.assertIsNotNone(job["finished_at"])
        self.assertEqual(job["error"], "Worker-Heartbeat abgelaufen")

    def test_stale_job_recovery_rejects_invalid_timeouts(self):
        for timeout in (0, -1, True, 1.5, "120", None):
            with self.subTest(timeout=timeout):
                with self.assertRaises(ValueError):
                    database.recover_stale_jobs(timeout)

    def test_owner_can_cancel_queued_job_and_clear_stale_claim_token(self):
        job_id = database.create_job(1001, "Testauftrag")
        with database.transaction() as connection:
            connection.execute(
                "UPDATE jobs SET worker_claim_id='stale-queued-claim' WHERE id=?",
                (job_id,),
            )
        self.assertTrue(database.cancel_job(job_id, 1001))
        job = database.get_job(job_id)
        self.assertEqual(job["status"], "cancelled")
        self.assertIsNone(job["worker_claim_id"])

    def test_displayed_short_id_cancellation_clears_stale_claim_token(self):
        job_id = database.create_job(1001, "Short ID cancellation")
        with database.transaction() as connection:
            connection.execute(
                "UPDATE jobs SET worker_claim_id='stale-queued-claim' WHERE id=?",
                (job_id,),
            )
        self.assertTrue(database.cancel_job_by_prefix(job_id[:12], 1001))
        job = database.get_job(job_id)
        self.assertEqual(job["status"], "cancelled")
        self.assertIsNone(job["worker_claim_id"])

    def test_ambiguous_short_id_does_not_cancel_either_job(self):
        first_id = "abcdef12345600000000000000000001"
        second_id = "abcdef12345600000000000000000002"
        with database.transaction() as connection:
            now = __import__("time").time()
            for job_id in (first_id, second_id):
                connection.execute(
                    """
                    INSERT INTO jobs (
                        id, user_id, prompt, input_path, status,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, 'queued', ?, ?)
                    """,
                    (job_id, 1001, "Ambiguous prefix", "", now, now),
                )

        self.assertFalse(database.cancel_job_by_prefix("abcdef123456", 1001))
        self.assertEqual(database.get_job(first_id)["status"], "queued")
        self.assertEqual(database.get_job(second_id)["status"], "queued")

    def test_invalid_short_id_prefix_is_rejected(self):
        job_id = database.create_job(1001, "Invalid prefix")
        self.assertFalse(database.cancel_job_by_prefix("not-a-valid-id", 1001))
        self.assertFalse(database.cancel_job_by_prefix(job_id[:11], 1001))
        self.assertEqual(database.get_job(job_id)["status"], "queued")

    def test_short_id_cannot_cancel_another_users_job(self):
        job_id = database.create_job(1001, "Private short ID")
        self.assertFalse(database.cancel_job_by_prefix(job_id[:12], 2002))
        self.assertEqual(database.get_job(job_id)["status"], "queued")

    def test_other_user_cannot_cancel_job(self):
        job_id = database.create_job(1001, "Privater Testauftrag")
        self.assertFalse(database.cancel_job(job_id, 2002))
        self.assertEqual(database.get_job(job_id)["status"], "queued")

    def test_processing_job_is_not_claimed_as_cancelled(self):
        job_id = database.create_job(1001, "Aktiver Auftrag")
        database.claim_next_job("test-worker")
        self.assertFalse(database.cancel_job(job_id, 1001))
        self.assertEqual(database.get_job(job_id)["status"], "processing")

    def test_completion_and_delivery_queue_are_atomic(self):
        job_id = database.create_job(1001, "Atomic completion")
        database.claim_next_job("test-worker")
        output = Path(self.temp_dir.name) / "atomic-output.mp4"
        output.write_bytes(b"test-video")

        database.complete_job_and_queue_delivery(
            job_id,
            "test-worker",
            str(output),
        )

        job = database.get_job(job_id)
        self.assertEqual(job["status"], "completed")
        self.assertEqual(job["delivery_status"], "pending")
        self.assertEqual(job["output_path"], str(output.resolve()))
        self.assertIsNone(job["worker_id"])
        self.assertIsNotNone(job["next_delivery_at"])

    def test_wrong_worker_cannot_complete_or_queue_delivery(self):
        job_id = database.create_job(1001, "Ownership check")
        database.claim_next_job("real-worker")
        output = Path(self.temp_dir.name) / "owned-output.mp4"
        output.write_bytes(b"test-video")

        with self.assertRaises(database.WorkerOwnershipError):
            database.complete_job_and_queue_delivery(
                job_id,
                "other-worker",
                str(output),
            )

        job = database.get_job(job_id)
        self.assertEqual(job["status"], "processing")
        self.assertEqual(job["delivery_status"], "not_ready")
        self.assertEqual(job["worker_id"], "real-worker")

    def test_completed_job_cannot_be_cancelled(self):
        job_id = database.create_job(1001, "Fertiger Auftrag")
        database.claim_next_job("test-worker")
        output = Path(self.temp_dir.name) / "output.mp4"
        output.write_bytes(b"test")
        database.update_job(
            job_id=job_id,
            worker_id="test-worker",
            output_path=str(output),
        )
        self.assertFalse(database.cancel_job(job_id, 1001))
        self.assertEqual(database.get_job(job_id)["status"], "completed")


    def test_claim_order_is_stable_for_equal_priority_and_timestamp(self):
        with patch.object(database.time, "time", return_value=1234.0):
            ids = [
                database.create_job(1001, "Tie A", priority=5),
                database.create_job(1002, "Tie B", priority=5),
                database.create_job(1003, "Lower priority", priority=1),
            ]

        expected = sorted(ids[:2])
        first = database.claim_next_job("worker-one")
        second = database.claim_next_job("worker-two")
        third = database.claim_next_job("worker-three")

        self.assertEqual([first["id"], second["id"]], expected)
        self.assertEqual(third["id"], ids[2])


    def test_queued_job_at_retry_limit_is_failed_not_claimed(self):
        job_id = database.create_job(
            1001, "Legacy exhausted job", max_attempts=1
        )
        with database.transaction() as connection:
            connection.execute(
                "UPDATE jobs SET attempts=1 WHERE id=?",
                (job_id,),
            )

        self.assertIsNone(database.claim_next_job("worker"))
        job = database.get_job(job_id)
        self.assertEqual(job["status"], "failed")
        self.assertEqual(job["attempts"], 1)
        self.assertIsNone(job["worker_id"])
        self.assertIsNotNone(job["finished_at"])
        self.assertEqual(
            job["error"], "Maximale Versuche bereits ausgeschöpft"
        )


    def test_history_order_is_stable_for_equal_creation_timestamps(self):
        with patch.object(database.time, "time", return_value=3456.0):
            ids = [
                database.create_job(1001, "History A"),
                database.create_job(1002, "History B"),
                database.create_job(1003, "History C"),
            ]

        jobs = database.list_jobs(limit=10)
        self.assertEqual(
            [job["id"] for job in jobs[:3]],
            sorted(ids, reverse=True),
        )


    def test_delivery_claim_order_is_stable_for_tied_timestamps(self):
        outputs = []
        job_ids = []
        with patch.object(database.time, "time", return_value=2345.0):
            for user_id in (1001, 1002, 1003):
                job_id = database.create_job(user_id, "Tie delivery")
                database.claim_next_job(f"render-{user_id}")
                output = Path(self.temp_dir.name) / f"{user_id}.mp4"
                output.write_bytes(b"video")
                database.complete_job_and_queue_delivery(
                    job_id, f"render-{user_id}", str(output)
                )
                job_ids.append(job_id)
                outputs.append(output)

        expected = sorted(job_ids)
        claimed = [
            database.claim_next_delivery("delivery-worker")
            for _ in range(3)
        ]
        self.assertEqual([item["id"] for item in claimed], expected)




class StagedUploadLeaseTests(unittest.TestCase):
    def setUp(self):
        self.original_db_path = database.DB_PATH
        self.temp_dir = tempfile.TemporaryDirectory()
        database.DB_PATH = Path(self.temp_dir.name) / "staged.sqlite3"
        database.initialize()
        self.video = Path(self.temp_dir.name) / "staged.mp4"
        self.video.write_bytes(b"video")

    def tearDown(self):
        database.DB_PATH = self.original_db_path
        self.temp_dir.cleanup()

    def test_staged_upload_is_visible_to_other_instances_cleanup_snapshot(self):
        database.register_staged_upload(1234, self.video)
        # This is the same shared-DB query used by a second bot instance's
        # maintenance loop; process-local Telegram user_data is not involved.
        self.assertIn(str(self.video.resolve()), database.active_input_paths())

    def test_second_instance_cleanup_preserves_old_staged_upload(self):
        import os
        from engines.file_cleanup import cleanup_stale_uploads

        database.register_staged_upload(1234, self.video)
        os.utime(self.video, (100, 100))
        # Simulate another bot instance running retention against the shared DB.
        removed = cleanup_stale_uploads(
            self.video.parent,
            max_age_seconds=100,
            now=1000,
            protected_paths=database.active_input_paths(),
        )
        self.assertEqual(removed, 0)
        self.assertTrue(self.video.exists())

    def test_job_creation_consumes_stage_lease_atomically(self):
        database.register_staged_upload(1234, self.video)
        job_id = database.create_job(
            1234, "edit staged video", str(self.video),
            require_staged_upload=True,
        )
        self.assertEqual(database.get_job(job_id)["input_path"], str(self.video.resolve()))
        with database._connect() as connection:
            remaining = connection.execute(
                "SELECT COUNT(*) FROM staged_uploads WHERE path=?",
                (str(self.video.resolve()),),
            ).fetchone()[0]
        self.assertEqual(remaining, 0)
        self.assertIn(str(self.video.resolve()), database.active_input_paths())
        self.assertEqual(database.get_job(job_id)["status"], "queued")

    def test_staged_upload_cannot_be_consumed_by_another_user_or_after_expiry(self):
        database.register_staged_upload(1234, self.video, ttl_seconds=1)
        with self.assertRaises(FileNotFoundError):
            database.create_job(
                5678, "wrong owner", str(self.video), require_staged_upload=True
            )
        with patch("engines.database.time.time", return_value=time.time() + 2):
            with self.assertRaisesRegex(FileNotFoundError, "abgelaufen"):
                database.create_job(
                    1234, "expired stage", str(self.video), require_staged_upload=True
                )

    def test_release_staged_upload_is_user_scoped(self):
        database.register_staged_upload(1234, self.video)
        database.release_staged_upload(self.video, 5678)
        self.assertIn(str(self.video.resolve()), database.active_input_paths())
        database.release_staged_upload(self.video, 1234)
        self.assertNotIn(str(self.video.resolve()), database.active_input_paths())

    def test_active_input_snapshot_prunes_expired_stage_rows(self):
        database.register_staged_upload(1234, self.video, ttl_seconds=1)
        with patch("engines.database.time.time", return_value=time.time() + 2):
            self.assertNotIn(str(self.video.resolve()), database.active_input_paths())

        with database._connect() as connection:
            count = connection.execute(
                "SELECT COUNT(*) FROM staged_uploads WHERE path=?",
                (str(self.video.resolve()),),
            ).fetchone()[0]
        self.assertEqual(count, 0)



def _claim_job_from_process(db_path: str, worker_id: str, result_queue) -> None:
    database.DB_PATH = Path(db_path)
    try:
        job = database.claim_next_job(worker_id)
        result_queue.put(("ok", job["id"] if job else None))
    except BaseException as exc:
        result_queue.put(("error", f"{type(exc).__name__}: {exc}"))


class SQLiteMultiProcessClaimRaceTests(unittest.TestCase):
    def test_separate_processes_never_claim_the_same_job(self):
        original_db_path = database.DB_PATH
        with tempfile.TemporaryDirectory() as directory:
            database.DB_PATH = Path(directory) / "multiprocess.sqlite3"
            database.initialize()
            expected = {
                database.create_job(887766, f"process race {index}")
                for index in range(6)
            }

            context = multiprocessing.get_context("spawn")
            results = context.Queue()
            processes = [
                context.Process(
                    target=_claim_job_from_process,
                    args=(str(database.DB_PATH), f"process-worker-{index}", results),
                )
                for index in range(6)
            ]
            try:
                for process in processes:
                    process.start()
                for process in processes:
                    process.join(timeout=20)
                self.assertTrue(
                    all(not process.is_alive() for process in processes),
                    "SQLite claim workers must finish within the bounded test window",
                )
                self.assertEqual([process.exitcode for process in processes], [0] * 6)
                received = [results.get(timeout=5) for _ in processes]
            finally:
                for process in processes:
                    if process.is_alive():
                        process.terminate()
                        process.join(timeout=5)
                results.close()
                results.join_thread()

            errors = [value for status, value in received if status != "ok"]
            self.assertEqual(errors, [])
            claimed = [value for status, value in received if status == "ok"]
            self.assertEqual(len(claimed), len(expected))
            self.assertEqual(len(set(claimed)), len(claimed))
            self.assertEqual(set(claimed), expected)
            database.DB_PATH = original_db_path


class SQLiteFilesystemFailureLifecycleTests(unittest.TestCase):
    def test_commit_and_rollback_io_failures_preserve_primary_error_and_close(self):
        class FaultingConnection:
            def __init__(self):
                self.closed = False
                self.executed = []

            def execute(self, sql, *_args):
                self.executed.append(sql)

            def commit(self):
                raise sqlite3.OperationalError("simulated disk I/O error during commit")

            def rollback(self):
                raise sqlite3.OperationalError("simulated second disk I/O error during rollback")

            def close(self):
                self.closed = True

        connection = FaultingConnection()
        with patch("engines.database._connect", return_value=connection):
            with self.assertRaisesRegex(sqlite3.OperationalError, "disk I/O error during commit"):
                with database.transaction() as db:
                    db.execute("UPDATE jobs SET prompt='fault-injected'")
        self.assertTrue(connection.closed)
        self.assertIn("BEGIN IMMEDIATE", connection.executed)


def _claim_after_barrier(db_path, worker_id, barrier, result_queue):
    database.DB_PATH = Path(db_path)
    barrier.wait(timeout=20)
    claimed = database.claim_next_job(worker_id)
    result_queue.put(None if claimed is None else claimed["id"])


class MultiprocessClaimStressTests(unittest.TestCase):
    def test_simultaneous_processes_claim_distinct_delivery_leases_without_duplicates(self):
        import multiprocessing
        if "fork" not in multiprocessing.get_all_start_methods():
            self.skipTest("Linux fork context unavailable")
        ctx = multiprocessing.get_context("fork")
        with tempfile.TemporaryDirectory() as temp:
            original = database.DB_PATH
            database.DB_PATH = Path(temp) / "delivery-claims.sqlite3"
            try:
                database.initialize()
                count = 8
                expected = set()
                for i in range(count):
                    job_id = database.create_job(9100 + i, f"delivery-race-{i}")
                    database.claim_next_job(f"render-{i}")
                    output = Path(temp) / f"race-{i}.mp4"
                    output.write_bytes(b"fixture")
                    database.complete_job_and_queue_delivery(
                        job_id, f"render-{i}", str(output)
                    )
                    expected.add(job_id)
                barrier, queue = ctx.Barrier(count), ctx.Queue()
                processes = [
                    ctx.Process(target=_claim_delivery_after_barrier,
                        args=(str(database.DB_PATH), f"delivery-claim-{i}", barrier, queue))
                    for i in range(count)
                ]
                for process in processes:
                    process.start()
                claimed = [queue.get(timeout=40) for _ in processes]
                for process in processes:
                    process.join(timeout=40)
                    self.assertEqual(process.exitcode, 0)
                self.assertEqual(len(claimed), count)
                self.assertEqual(len(set(claimed)), count)
                self.assertEqual(set(claimed), expected)
                leases = [database.get_job(job_id)["delivery_worker_id"] for job_id in claimed]
                self.assertEqual(len(set(leases)), count)
            finally:
                database.DB_PATH = original

    def test_simultaneous_processes_claim_distinct_jobs_without_duplicates(self):
        import multiprocessing
        if "fork" not in multiprocessing.get_all_start_methods():
            self.skipTest("Linux fork context unavailable")
        ctx = multiprocessing.get_context("fork")
        with tempfile.TemporaryDirectory() as temp:
            original = database.DB_PATH
            database.DB_PATH = Path(temp) / "claims.sqlite3"
            try:
                database.initialize()
                count = 10
                expected = {database.create_job(9001, f"race-{i}") for i in range(count)}
                barrier, queue = ctx.Barrier(count), ctx.Queue()
                processes = [ctx.Process(target=_claim_after_barrier,
                    args=(str(database.DB_PATH), f"claim-{i}", barrier, queue)) for i in range(count)]
                for process in processes: process.start()
                claimed = [queue.get(timeout=40) for _ in processes]
                for process in processes:
                    process.join(timeout=40)
                    self.assertEqual(process.exitcode, 0)
                self.assertEqual(len(claimed), count)
                self.assertEqual(len(set(claimed)), count)
                self.assertEqual(set(claimed), expected)
            finally:
                database.DB_PATH = original


def _claim_delivery_after_barrier(db_path, worker_id, barrier, result_queue):
    database.DB_PATH = Path(db_path)
    barrier.wait(timeout=20)
    claimed = database.claim_next_delivery(worker_id)
    result_queue.put(None if claimed is None else claimed["id"])


class SQLiteCrashRollbackAndCancelClaimRaceTests(unittest.TestCase):
    def setUp(self):
        self.original_db_path = database.DB_PATH
        self.temp_dir = tempfile.TemporaryDirectory()
        database.DB_PATH = Path(self.temp_dir.name) / "rollback-race.sqlite3"
        database.initialize()

    def tearDown(self):
        database.DB_PATH = self.original_db_path
        self.temp_dir.cleanup()

    def test_baseexception_inside_transaction_rolls_back_before_connection_close(self):
        job_id = database.create_job(12001, "transaction rollback sentinel")
        class SimulatedProcessCrash(BaseException):
            pass
        with self.assertRaises(SimulatedProcessCrash):
            with database.transaction() as connection:
                connection.execute("UPDATE jobs SET status='cancelled' WHERE id=?", (job_id,))
                raise SimulatedProcessCrash()
        self.assertEqual(database.get_job(job_id)["status"], "queued")

    def test_cancel_and_claim_race_has_one_serializable_winner(self):
        import threading
        from concurrent.futures import ThreadPoolExecutor
        for iteration in range(20):
            job_id = database.create_job(12002 + iteration, f"cancel-claim race {iteration}")
            barrier = threading.Barrier(2)
            def cancel():
                barrier.wait(timeout=10)
                return database.cancel_job(job_id, 12002 + iteration)
            def claim():
                barrier.wait(timeout=10)
                return database.claim_next_job(f"race-worker-{iteration}")
            with ThreadPoolExecutor(max_workers=2) as pool:
                cancelled_future = pool.submit(cancel)
                claimed_future = pool.submit(claim)
                cancelled = cancelled_future.result(timeout=20)
                claimed = claimed_future.result(timeout=20)
            state = database.get_job(job_id)
            if cancelled:
                self.assertIsNone(claimed)
                self.assertEqual(state["status"], "cancelled")
                self.assertIsNone(state["worker_id"])
            else:
                self.assertFalse(cancelled)
                self.assertIsNotNone(claimed)
                self.assertEqual(claimed["id"], job_id)
                self.assertEqual(state["status"], "processing")
                self.assertEqual(state["worker_id"], claimed["worker_id"])


class RenderMaintenanceClaimFenceTests(unittest.TestCase):
    def setUp(self):
        self.original_db_path = database.DB_PATH
        self.temp_dir = tempfile.TemporaryDirectory()
        database.DB_PATH = Path(self.temp_dir.name) / "render-maintenance.sqlite3"
        database.initialize()

    def tearDown(self):
        database.DB_PATH = self.original_db_path
        self.temp_dir.cleanup()

    def test_idle_cleanup_guard_blocks_cross_process_render_claim_until_cleanup_finishes(self):
        import select
        import subprocess
        import sys
        from concurrent.futures import ThreadPoolExecutor

        job_id = database.create_job(13002, "claim must wait for retention")
        script = chr(10).join((
            "import sys",
            "from pathlib import Path",
            "from engines import database",
            "database.DB_PATH = Path(sys.argv[1])",
            "with database.render_maintenance_guard() as idle:",
            "    print('IDLE' if idle else 'ACTIVE', flush=True)",
            "    sys.stdin.readline()",
        ))
        holder = subprocess.Popen(
            [sys.executable, "-c", script, str(database.DB_PATH)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True,
        )
        try:
            self.assertTrue(select.select([holder.stdout], [], [], 10)[0])
            self.assertEqual(holder.stdout.readline().strip(), "IDLE")
            with ThreadPoolExecutor(max_workers=1) as pool:
                claim = pool.submit(database.claim_next_job, "render-after-cleanup")
                time.sleep(0.15)
                self.assertFalse(claim.done(), "render claim crossed the active cleanup guard")
                holder.stdin.write("finish\n")
                holder.stdin.flush()
                claimed = claim.result(timeout=10)
            self.assertEqual(claimed["id"], job_id)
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

    def test_cleanup_guard_reports_existing_render_lease_as_active(self):
        job_id = database.create_job(13003, "already rendering")
        database.claim_next_job("active-render-worker")
        with database.render_maintenance_guard() as idle:
            self.assertFalse(idle)
            self.assertEqual(database.get_job(job_id)["status"], "processing")



class SQLiteCrashAndBusyTimeoutRegressionTests(unittest.TestCase):
    def setUp(self):
        self.original_db_path = database.DB_PATH
        self.temp_dir = tempfile.TemporaryDirectory()
        database.DB_PATH = Path(self.temp_dir.name) / "crash-busy.sqlite3"
        database.initialize()

    def tearDown(self):
        database.DB_PATH = self.original_db_path
        self.temp_dir.cleanup()

    def test_killed_writer_transaction_is_rolled_back_on_reopen(self):
        import subprocess
        import sys
        import time
        job_id = database.create_job(13001, "Crash recovery sentinel")
        marker = Path(self.temp_dir.name) / "writer-ready"
        script = chr(10).join((
            "import pathlib,sqlite3,sys,time",
            "conn=sqlite3.connect(sys.argv[1],timeout=5)",
            "conn.execute('BEGIN IMMEDIATE')",
            "conn.execute('UPDATE jobs SET status=? WHERE id=?',('cancelled',sys.argv[2]))",
            "pathlib.Path(sys.argv[3]).write_text('uncommitted')",
            "time.sleep(60)",
        ))
        child = subprocess.Popen([sys.executable, "-c", script, str(database.DB_PATH), job_id, str(marker)])
        try:
            deadline = time.monotonic() + 8
            while not marker.exists() and child.poll() is None and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertTrue(marker.exists(), "child never reached uncommitted write")
            child.kill()
            child.wait(timeout=5)
            # Opening a fresh connection triggers SQLite journal recovery.
            self.assertEqual(database.get_job(job_id)["status"], "queued")
        finally:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=5)

    def test_busy_timeout_waits_for_existing_immediate_writer(self):
        import threading
        import time
        from concurrent.futures import ThreadPoolExecutor
        blocker = database._connect()
        blocker.execute("BEGIN IMMEDIATE")
        self.assertEqual(blocker.execute("PRAGMA busy_timeout").fetchone()[0], 5000)
        attempted = threading.Event()
        def competing_writer():
            attempted.set()
            with database.transaction() as connection:
                connection.execute("UPDATE schema_version SET version=version")
            return True
        try:
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(competing_writer)
                self.assertTrue(attempted.wait(timeout=2))
                time.sleep(0.15)
                self.assertFalse(future.done(), "writer bypassed SQLite's active reserved lock")
                blocker.commit()
                self.assertTrue(future.result(timeout=3))
        finally:
            if blocker.in_transaction:
                blocker.rollback()
            blocker.close()


class SQLiteDurabilityContractTests(unittest.TestCase):
    def setUp(self):
        self.original_db_path = database.DB_PATH
        self.temp_dir = tempfile.TemporaryDirectory()
        database.DB_PATH = Path(self.temp_dir.name) / "durability.sqlite3"
        database.initialize()

    def tearDown(self):
        database.DB_PATH = self.original_db_path
        self.temp_dir.cleanup()

    def test_every_connection_explicitly_uses_full_synchronous_mode(self):
        connection = database._connect()
        try:
            self.assertEqual(connection.execute("PRAGMA synchronous").fetchone()[0], 2)
        finally:
            connection.close()

    def test_baseexception_rolls_back_before_connection_close(self):
        class SimulatedShutdown(BaseException):
            pass

        events = []
        class RecordingConnection:
            def execute(self, statement):
                events.append("begin")
            def rollback(self):
                events.append("rollback")
            def commit(self):
                events.append("commit")
            def close(self):
                events.append("close")

        with patch("engines.database._connect", return_value=RecordingConnection()):
            with self.assertRaises(SimulatedShutdown):
                with database.transaction():
                    raise SimulatedShutdown()
        self.assertEqual(events, ["begin", "rollback", "close"])


class SchemaVersionIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.original_db_path = database.DB_PATH
        self.temp_dir = tempfile.TemporaryDirectory()
        database.DB_PATH = Path(self.temp_dir.name) / "schema.sqlite3"
        database.initialize()

    def tearDown(self):
        database.DB_PATH = self.original_db_path
        self.temp_dir.cleanup()

    def test_duplicate_schema_versions_fail_closed_and_rollback_migration(self):
        with database.transaction() as db:
            db.execute("INSERT INTO schema_version(version) VALUES (1)")
            db.execute("INSERT INTO schema_version(version) VALUES (3)")
        with self.assertRaisesRegex(database.DatabaseError, "genau ein Eintrag"):
            database.initialize()
        with database._connect() as db:
            self.assertEqual(
                [row["version"] for row in db.execute(
                    "SELECT version FROM schema_version ORDER BY rowid"
                )],
                [4, 1, 3],
            )

    def test_v1_migration_rolls_back_all_added_columns_on_version_write_failure(self):
        import sqlite3

        legacy = Path(self.temp_dir.name) / "v1-atomic.sqlite3"
        database.DB_PATH = legacy
        connection = sqlite3.connect(legacy)
        try:
            connection.executescript("""
                CREATE TABLE jobs (
                    id TEXT PRIMARY KEY, user_id INTEGER NOT NULL,
                    status TEXT NOT NULL DEFAULT 'queued', prompt TEXT NOT NULL,
                    input_path TEXT NOT NULL, output_path TEXT, worker_id TEXT,
                    heartbeat_at REAL, priority INTEGER NOT NULL DEFAULT 0,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    max_attempts INTEGER NOT NULL DEFAULT 3, error TEXT,
                    created_at REAL NOT NULL, updated_at REAL,
                    started_at REAL, finished_at REAL
                );
                CREATE TABLE schema_version(version INTEGER NOT NULL);
                INSERT INTO schema_version VALUES (1);
                CREATE TRIGGER reject_schema_upgrade
                BEFORE UPDATE ON schema_version
                BEGIN SELECT RAISE(ABORT, 'injected version-write failure'); END;
            """)
        finally:
            connection.close()

        with self.assertRaisesRegex(sqlite3.IntegrityError, "injected version-write"):
            database.initialize()

        with database._connect() as db:
            columns={row["name"] for row in db.execute(
                "PRAGMA table_info(jobs)").fetchall()}
            version=db.execute("SELECT version FROM schema_version").fetchone()[0]
            indexes={row["name"] for row in db.execute(
                "PRAGMA index_list(jobs)").fetchall()}
        self.assertEqual(version,1)
        self.assertFalse({
            "delivery_status", "delivery_attempts", "max_delivery_attempts",
            "delivery_worker_id", "delivery_heartbeat_at", "next_delivery_at",
            "delivery_error", "delivery_quarantined_at",
            "delivery_quarantine_reason",
        } & columns)
        self.assertNotIn("idx_jobs_delivery",indexes)

    def test_v1_migration_is_idempotent_and_preserves_existing_delivery_state(self):
        # Start from the authentic v1 table layout, migrate once, populate a
        # row with non-default delivery state, then repeat initialize().
        legacy = Path(self.temp_dir.name) / "v1-repeat.sqlite3"
        database.DB_PATH = legacy
        import sqlite3
        connection = sqlite3.connect(legacy)
        try:
            connection.executescript("""
                CREATE TABLE jobs (
                    id TEXT PRIMARY KEY, user_id INTEGER NOT NULL,
                    status TEXT NOT NULL DEFAULT 'queued', prompt TEXT NOT NULL,
                    input_path TEXT NOT NULL, output_path TEXT, worker_id TEXT,
                    heartbeat_at REAL, priority INTEGER NOT NULL DEFAULT 0,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    max_attempts INTEGER NOT NULL DEFAULT 3, error TEXT,
                    created_at REAL NOT NULL, updated_at REAL,
                    started_at REAL, finished_at REAL
                );
                CREATE TABLE schema_version(version INTEGER NOT NULL);
                INSERT INTO schema_version VALUES (1);
                INSERT INTO jobs(id,user_id,prompt,input_path,created_at,updated_at)
                VALUES ('repeat-migrate',55,'preserve me','/tmp/in.mp4',10,10);
            """)
        finally:
            connection.close()
        database.initialize()
        with database.transaction() as db:
            db.execute("""
                UPDATE jobs SET delivery_status='failed',
                    delivery_attempts=3, max_delivery_attempts=7,
                    delivery_error='operator reviewed'
                WHERE id='repeat-migrate'
            """)
        database.initialize()
        with database._connect() as db:
            row=db.execute("SELECT * FROM jobs WHERE id='repeat-migrate'").fetchone()
            version=db.execute("SELECT version FROM schema_version").fetchall()
            index_names={item["name"] for item in db.execute(
                "PRAGMA index_list(jobs)").fetchall()}
        self.assertEqual(len(version),1)
        self.assertEqual(version[0]["version"],4)
        self.assertEqual(row["delivery_status"],"failed")
        self.assertEqual(row["delivery_attempts"],3)
        self.assertEqual(row["max_delivery_attempts"],7)
        self.assertEqual(row["delivery_error"],"operator reviewed")
        self.assertIn("idx_jobs_delivery",index_names)

    def test_historical_v1_database_migrates_in_place_and_preserves_jobs(self):
        import sqlite3

        legacy_path = Path(self.temp_dir.name) / "historical-v1.sqlite3"
        database.DB_PATH = legacy_path
        connection = sqlite3.connect(legacy_path)
        try:
            connection.executescript("""
                CREATE TABLE jobs (
                    id TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL,
                    status TEXT NOT NULL DEFAULT 'queued',
                    prompt TEXT NOT NULL,
                    input_path TEXT NOT NULL,
                    output_path TEXT,
                    worker_id TEXT,
                    heartbeat_at REAL,
                    priority INTEGER NOT NULL DEFAULT 0,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    max_attempts INTEGER NOT NULL DEFAULT 3,
                    error TEXT,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    started_at REAL,
                    finished_at REAL
                );
                CREATE TABLE schema_version (version INTEGER NOT NULL);
                INSERT INTO schema_version(version) VALUES (1);
                INSERT INTO jobs(
                    id,user_id,status,prompt,input_path,created_at,updated_at
                ) VALUES (
                    'legacy-v1-preserve', 44001, 'queued',
                    'historical queued job', '/tmp/legacy-input.mp4', 100, 100
                );
            """)
            connection.commit()
        finally:
            connection.close()

        database.initialize()

        with database._connect() as migrated:
            version = migrated.execute(
                "SELECT version FROM schema_version"
            ).fetchone()[0]
            columns = {
                row["name"] for row in migrated.execute(
                    "PRAGMA table_info(jobs)"
                ).fetchall()
            }
            row = migrated.execute(
                "SELECT * FROM jobs WHERE id='legacy-v1-preserve'"
            ).fetchone()

        self.assertEqual(version, 4)
        self.assertTrue({
            "delivery_status", "delivery_attempts", "max_delivery_attempts",
            "delivery_worker_id", "delivery_heartbeat_at", "next_delivery_at",
            "delivery_error", "delivery_quarantined_at",
            "delivery_quarantine_reason",
        }.issubset(columns))
        self.assertEqual(row["user_id"], 44001)
        self.assertEqual(row["status"], "queued")
        self.assertEqual(row["prompt"], "historical queued job")
        self.assertEqual(row["delivery_status"], "not_ready")
        self.assertEqual(row["delivery_attempts"], 0)
        self.assertEqual(row["max_delivery_attempts"], 5)



    def test_v2_migration_adds_quarantine_columns_and_preserves_delivery_state(self):
        import sqlite3

        legacy = Path(self.temp_dir.name) / "v2-quarantine.sqlite3"
        database.DB_PATH = legacy
        connection = sqlite3.connect(legacy)
        try:
            connection.executescript("""
                CREATE TABLE jobs (
                    id TEXT PRIMARY KEY, user_id INTEGER NOT NULL,
                    status TEXT NOT NULL DEFAULT 'queued', prompt TEXT NOT NULL,
                    input_path TEXT NOT NULL, output_path TEXT, worker_id TEXT,
                    heartbeat_at REAL, priority INTEGER NOT NULL DEFAULT 0,
                    attempts INTEGER NOT NULL DEFAULT 0, max_attempts INTEGER NOT NULL DEFAULT 3,
                    error TEXT, created_at REAL NOT NULL, updated_at REAL,
                    started_at REAL, finished_at REAL,
                    delivery_status TEXT NOT NULL DEFAULT 'not_ready',
                    delivery_attempts INTEGER NOT NULL DEFAULT 0,
                    max_delivery_attempts INTEGER NOT NULL DEFAULT 5,
                    delivery_worker_id TEXT, delivery_heartbeat_at REAL,
                    next_delivery_at REAL, delivery_error TEXT
                );
                CREATE TABLE schema_version(version INTEGER NOT NULL);
                INSERT INTO schema_version VALUES (2);
                INSERT INTO jobs(id,user_id,prompt,input_path,created_at,updated_at,
                    delivery_status,delivery_attempts,delivery_error)
                VALUES ('v2-preserved',77,'preserve','',10,10,'failed',2,'review');
                INSERT INTO jobs(id,user_id,status,prompt,input_path,created_at,updated_at,
                    output_path,delivery_status,delivery_attempts,delivery_error)
                VALUES ('v2-ambiguous',78,'completed','old ambiguous send','',20,30,
                    '/tmp/ambiguous.mp4','failed',1,
                    'ConnectionError: manuelle Prüfung vor erneutem Senden erforderlich');
            """)
        finally:
            connection.close()
        database.initialize()
        database.initialize()
        with database._connect() as db:
            row = db.execute("SELECT * FROM jobs WHERE id='v2-preserved'").fetchone()
            version = db.execute("SELECT version FROM schema_version").fetchone()[0]
            columns = {item["name"] for item in db.execute("PRAGMA table_info(jobs)")}
            ambiguous = db.execute("SELECT * FROM jobs WHERE id='v2-ambiguous'").fetchone()
        self.assertEqual(version, 4)
        self.assertEqual(row["delivery_status"], "failed")
        self.assertEqual(row["delivery_attempts"], 2)
        self.assertEqual(row["delivery_error"], "review")
        self.assertEqual(ambiguous["delivery_status"], "quarantined")
        self.assertIsNotNone(ambiguous["delivery_quarantined_at"])
        self.assertIn("manuelle Prüfung", ambiguous["delivery_quarantine_reason"])
        self.assertTrue({"delivery_quarantined_at", "delivery_quarantine_reason"} <= columns)

    def test_unsupported_and_noninteger_schema_versions_are_not_downgraded(self):
        for value in (0, 5, "future", 2.5):
            with self.subTest(version=value):
                with database.transaction() as db:
                    db.execute("DELETE FROM schema_version")
                    db.execute("INSERT INTO schema_version(version) VALUES (?)", (value,))
                with self.assertRaisesRegex(database.DatabaseError, "Unbekannte oder ungültige"):
                    database.initialize()
                with database._connect() as db:
                    stored = db.execute("SELECT version FROM schema_version").fetchone()[0]
                    self.assertEqual(stored, value)

    def test_concurrent_initialization_serializes_to_one_schema_version(self):
        import concurrent.futures
        import threading
        barrier = threading.Barrier(8)

        def initialize_at_once():
            barrier.wait(timeout=10)
            database.initialize()

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            futures = [pool.submit(initialize_at_once) for _ in range(8)]
            for future in futures:
                future.result(timeout=30)

        with database._connect() as db:
            rows = db.execute("SELECT version FROM schema_version").fetchall()
        self.assertEqual([row["version"] for row in rows], [4])


class DeliveryLeaseAttemptFencingTests(unittest.TestCase):
    def setUp(self):
        self.original_db_path = database.DB_PATH
        self.temp_dir = tempfile.TemporaryDirectory()
        database.DB_PATH = Path(self.temp_dir.name) / "delivery-fencing.sqlite3"
        database.initialize()

    def tearDown(self):
        database.DB_PATH = self.original_db_path
        self.temp_dir.cleanup()

    def test_late_same_process_attempt_cannot_mutate_reclaimed_delivery_lease(self):
        job_id = database.create_job(909, "Delivery fencing race")
        database.claim_next_job("render-worker")
        output = Path(self.temp_dir.name) / "output.mp4"
        output.write_bytes(b"video")
        database.complete_job_and_queue_delivery(job_id, "render-worker", str(output))

        first = database.claim_next_delivery("same-delivery-worker")
        old_owner = first["delivery_worker_id"]
        with database.transaction() as connection:
            connection.execute(
                "UPDATE jobs SET delivery_heartbeat_at=0 WHERE id=?", (job_id,)
            )
        self.assertEqual(database.recover_stale_deliveries(timeout_seconds=1), 1)
        self.assertTrue(database.retry_quarantined_delivery_by_prefix(
            job_id[:12], 909, "DUPLICATE_RISK"
        ))
        second = database.claim_next_delivery("same-delivery-worker")
        self.assertNotEqual(second["delivery_worker_id"], old_owner)

        stale_operations = (
            lambda: database.heartbeat_delivery(job_id, old_owner),
            lambda: database.finish_delivery(job_id, old_owner),
            lambda: database.fail_delivery(job_id, old_owner, "late failure"),
            lambda: database.quarantine_delivery(job_id, old_owner, "late ambiguous send"),
        )
        for operation in stale_operations:
            with self.subTest(operation=operation), self.assertRaises(database.WorkerOwnershipError):
                operation()

        current = database.get_job(job_id)
        self.assertEqual(current["delivery_status"], "sending")
        self.assertEqual(current["delivery_worker_id"], second["delivery_worker_id"])


class DeliveryQuarantineDatabaseTests(unittest.TestCase):
    def setUp(self):
        self.original_db_path = database.DB_PATH
        self.temp_dir = tempfile.TemporaryDirectory()
        database.DB_PATH = Path(self.temp_dir.name) / "quarantine.sqlite3"
        database.initialize()

    def tearDown(self):
        database.DB_PATH = self.original_db_path
        self.temp_dir.cleanup()

    def _create_quarantined(self):
        job_id = database.create_job(909, "Ambiguous delivery")
        database.claim_next_job("render-worker")
        output = Path(self.temp_dir.name) / "output.mp4"
        output.write_bytes(b"video")
        database.complete_job_and_queue_delivery(job_id, "render-worker", str(output))
        delivery = database.claim_next_delivery("delivery-worker")
        database.quarantine_delivery(
            job_id, delivery["delivery_worker_id"],
            "Telegram outcome unknown; manual review required",
        )
        return job_id

    def test_quarantine_requires_explicit_duplicate_risk_confirmation(self):
        job_id = self._create_quarantined()
        row = database.get_job(job_id)
        self.assertEqual(row["delivery_status"], "quarantined")
        self.assertIsNotNone(row["delivery_quarantined_at"])
        self.assertIn("manual review", row["delivery_quarantine_reason"])
        self.assertIsNone(database.claim_next_delivery("replacement"))
        self.assertFalse(database.retry_failed_delivery_by_prefix(job_id[:12], 909))
        self.assertFalse(database.retry_quarantined_delivery_by_prefix(job_id[:12], 909, "yes"))
        self.assertTrue(database.has_quarantined_delivery_by_prefix(job_id[:12], 909))
        self.assertTrue(database.retry_quarantined_delivery_by_prefix(
            job_id[:12], 909, "DUPLICATE_RISK"
        ))
        row = database.get_job(job_id)
        self.assertEqual(row["delivery_status"], "pending")
        self.assertIsNone(row["delivery_quarantined_at"])
        self.assertIsNone(row["delivery_quarantine_reason"])
        self.assertIsNotNone(database.claim_next_delivery("confirmed-retry"))

    def test_quarantine_retry_is_owner_scoped_and_rejects_symlink_outputs(self):
        job_id = self._create_quarantined()
        self.assertFalse(database.retry_quarantined_delivery_by_prefix(
            job_id[:12], 910, "DUPLICATE_RISK"
        ))
        output = Path(self.temp_dir.name) / "output.mp4"
        target = Path(self.temp_dir.name) / "target.mp4"
        target.write_bytes(b"target")
        output.unlink()
        try:
            output.symlink_to(target)
        except (OSError, NotImplementedError):
            self.skipTest("Symlinks are not supported")
        self.assertFalse(database.retry_quarantined_delivery_by_prefix(
            job_id[:12], 909, "DUPLICATE_RISK"
        ))
        self.assertEqual(database.get_job(job_id)["delivery_status"], "quarantined")


class MigrationInterruptedTransactionTests(unittest.TestCase):
    def test_interrupted_v2_to_v3_migration_rolls_back_all_schema_changes(self):
        import sqlite3

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "interrupted-v2.sqlite3"
            connection = sqlite3.connect(path)
            try:
                connection.executescript("""
                    CREATE TABLE jobs (
                        id TEXT PRIMARY KEY, user_id INTEGER NOT NULL,
                        status TEXT NOT NULL DEFAULT 'queued', prompt TEXT NOT NULL,
                        input_path TEXT NOT NULL, output_path TEXT, worker_id TEXT,
                        heartbeat_at REAL, priority INTEGER NOT NULL DEFAULT 0,
                        attempts INTEGER NOT NULL DEFAULT 0, max_attempts INTEGER NOT NULL DEFAULT 3,
                        error TEXT, created_at REAL NOT NULL, updated_at REAL,
                        started_at REAL, finished_at REAL,
                        delivery_status TEXT NOT NULL DEFAULT 'not_ready',
                        delivery_attempts INTEGER NOT NULL DEFAULT 0,
                        max_delivery_attempts INTEGER NOT NULL DEFAULT 5,
                        delivery_worker_id TEXT, delivery_heartbeat_at REAL,
                        next_delivery_at REAL, delivery_error TEXT
                    );
                    CREATE TABLE schema_version(version INTEGER NOT NULL);
                    INSERT INTO schema_version VALUES (2);
                    INSERT INTO jobs(id,user_id,prompt,input_path,created_at,updated_at)
                    VALUES ('preserved', 77, 'keep', '', 1, 1);
                """)
                connection.commit()
            finally:
                connection.close()

            original_connect = database._connect
            def deny_quarantine_column_ddl():
                db = original_connect()
                def authorizer(action, arg1, arg2, database_name, trigger_name):
                    if action == sqlite3.SQLITE_ALTER_TABLE and arg2 == "jobs":
                        return sqlite3.SQLITE_DENY
                    return sqlite3.SQLITE_OK
                db.set_authorizer(authorizer)
                return db

            original_path = database.DB_PATH
            database.DB_PATH = path
            try:
                with patch.object(database, "_connect", side_effect=deny_quarantine_column_ddl):
                    with self.assertRaises(sqlite3.DatabaseError):
                        database.initialize()
                with database._connect() as db:
                    version = db.execute("SELECT version FROM schema_version").fetchone()[0]
                    columns = {row["name"] for row in db.execute("PRAGMA table_info(jobs)")}
                    row = db.execute("SELECT prompt FROM jobs WHERE id='preserved'").fetchone()
                self.assertEqual(version, 2)
                self.assertNotIn("delivery_quarantined_at", columns)
                self.assertNotIn("delivery_quarantine_reason", columns)
                self.assertEqual(row["prompt"], "keep")
            finally:
                database.DB_PATH = original_path


class LeaseTimestampLockContentionTests(unittest.TestCase):
    def setUp(self):
        import tempfile
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.old_db_path = database.DB_PATH
        self.addCleanup(setattr, database, "DB_PATH", self.old_db_path)
        database.DB_PATH = Path(self.temp_dir.name) / "lease-time.sqlite3"
        database.initialize()

    def _run_after_delayed_writer_lock(self, operation):
        import contextlib
        import threading
        from concurrent.futures import ThreadPoolExecutor

        entered = threading.Event()
        release = threading.Event()
        original_transaction = database.transaction

        @contextlib.contextmanager
        def delayed_transaction():
            entered.set()
            if not release.wait(timeout=5):
                raise TimeoutError("test lock release timed out")
            with original_transaction() as connection:
                yield connection

        base_time = 1000.0
        clock = {"now": base_time}
        with patch("engines.database.transaction", delayed_transaction), patch(
            "engines.database.time.time", side_effect=lambda: clock["now"]
        ):
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(operation)
                self.assertTrue(entered.wait(timeout=5))
                clock["now"] = base_time + 200.0
                release.set()
                result = future.result(timeout=5)
        return result, base_time + 200.0

    def test_job_claim_lease_starts_after_writer_lock_is_acquired(self):
        job_id = database.create_job(901, "Delayed job claim")
        claimed, expected_time = self._run_after_delayed_writer_lock(
            lambda: database.claim_next_job("delayed-worker")
        )
        self.assertEqual(claimed["id"], job_id)
        self.assertEqual(claimed["heartbeat_at"], expected_time)
        self.assertEqual(claimed["started_at"], expected_time)
        self.assertEqual(claimed["updated_at"], expected_time)

    def test_job_heartbeat_timestamp_is_fresh_after_writer_lock_wait(self):
        job_id = database.create_job(901, "Delayed heartbeat")
        database.claim_next_job("heartbeat-worker")
        _, expected_time = self._run_after_delayed_writer_lock(
            lambda: database.heartbeat_job(job_id, "heartbeat-worker")
        )
        self.assertEqual(database.get_job(job_id)["heartbeat_at"], expected_time)


class SQLiteConnectionSetupFailureTests(unittest.TestCase):
    def test_failed_connection_pragma_closes_newly_opened_database_handle(self):
        import sqlite3

        class BrokenConnection:
            row_factory = None
            def __init__(self):
                self.closed = False
            def execute(self, _statement):
                raise sqlite3.OperationalError("disk I/O error")
            def close(self):
                self.closed = True

        connection = BrokenConnection()
        with patch("engines.database.sqlite3.connect", return_value=connection):
            with self.assertRaisesRegex(sqlite3.OperationalError, "disk I/O error"):
                database._connect()
        self.assertTrue(connection.closed, "failed PRAGMA setup leaked its SQLite connection")


class SQLiteRollbackFailurePreservationTests(unittest.TestCase):
    def test_rollback_io_error_does_not_mask_original_commit_failure(self):
        import sqlite3

        class BrokenTransactionConnection:
            def __init__(self):
                self.closed = False
            def execute(self, _statement):
                return None
            def commit(self):
                raise sqlite3.OperationalError("original commit I/O failure")
            def rollback(self):
                raise sqlite3.OperationalError("secondary rollback I/O failure")
            def close(self):
                self.closed = True

        connection = BrokenTransactionConnection()
        with patch("engines.database._connect", return_value=connection):
            with self.assertRaisesRegex(
                sqlite3.OperationalError, "original commit I/O failure"
            ):
                with database.transaction():
                    pass
        self.assertTrue(connection.closed)


class ActiveRenderRetentionLeaseTests(unittest.TestCase):
    def setUp(self):
        import tempfile
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.old_db_path = database.DB_PATH
        self.addCleanup(setattr, database, "DB_PATH", self.old_db_path)
        database.DB_PATH = Path(self.temp_dir.name) / "render-retention.sqlite3"
        database.initialize()

    def test_active_render_query_tracks_processing_state_across_instances(self):
        job_id = database.create_job(991, "Cross-instance render retention")
        self.assertFalse(database.has_active_render_jobs())
        claimed = database.claim_next_job("render-retention-worker")
        self.assertEqual(claimed["id"], job_id)
        self.assertTrue(database.has_active_render_jobs())
        with database.transaction() as connection:
            connection.execute(
                "UPDATE jobs SET status='failed', worker_id=NULL, "
                "worker_claim_id=NULL, heartbeat_at=NULL WHERE id=?",
                (job_id,),
            )
        self.assertFalse(database.has_active_render_jobs())


def _concurrent_wal_writer(db_path, job_id, worker_index, barrier, result_queue):
    try:
        database.DB_PATH = Path(db_path)
        barrier.wait(timeout=10)
        for iteration in range(12):
            with database.transaction() as connection:
                connection.execute(
                    "UPDATE jobs SET priority=priority+1 WHERE id=?",
                    (job_id,),
                )
            if iteration % 3 == 0:
                checkpoint = database.wal_checkpoint("PASSIVE")
                if checkpoint["checkpointed_frames"] > checkpoint["log_frames"]:
                    raise AssertionError("WAL checkpoint counters are inconsistent")
        result_queue.put(("ok", worker_index))
    except BaseException as exc:
        result_queue.put(("error", f"worker {worker_index}: {type(exc).__name__}: {exc}"))


class MultiprocessWalWriterStressTests(unittest.TestCase):
    def test_parallel_process_writers_commit_every_update_without_lost_writes(self):
        original_db_path = database.DB_PATH
        with tempfile.TemporaryDirectory() as directory:
            database.DB_PATH = Path(directory) / "parallel-wal.sqlite3"
            database.initialize()
            job_id = database.create_job(887767, "parallel WAL writers")
            context = multiprocessing.get_context("spawn")
            barrier = context.Barrier(4)
            results = context.Queue()
            processes = [
                context.Process(
                    target=_concurrent_wal_writer,
                    args=(str(database.DB_PATH), job_id, index, barrier, results),
                )
                for index in range(4)
            ]
            try:
                for process in processes:
                    process.start()
                for process in processes:
                    process.join(timeout=30)
                self.assertTrue(
                    all(not process.is_alive() for process in processes),
                    "parallel SQLite writers exceeded the bounded completion window",
                )
                self.assertEqual([process.exitcode for process in processes], [0] * 4)
                received = [results.get(timeout=5) for _ in processes]
                errors = [value for status, value in received if status != "ok"]
                self.assertEqual(errors, [])
                self.assertEqual(database.get_job(job_id)["priority"], 48)
            finally:
                for process in processes:
                    if process.is_alive():
                        process.terminate()
                        process.join(timeout=5)
                results.close()
                results.join_thread()
                database.DB_PATH = original_db_path


if __name__ == "__main__":
    unittest.main()
