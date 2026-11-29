import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from engines import database


class CancelJobTests(unittest.TestCase):
    def setUp(self):
        self.original_db_path = database.DB_PATH
        self.temp_dir = tempfile.TemporaryDirectory()
        database.DB_PATH = Path(self.temp_dir.name) / "test.sqlite3"
        database.initialize()

    def tearDown(self):
        database.DB_PATH = self.original_db_path
        self.temp_dir.cleanup()

    def test_processing_jobs_count_toward_user_limit(self):
        with patch.object(database, "MAX_OPEN_JOBS_PER_USER", 1):
            job_id = database.create_job(1001, "First active job")
            database.claim_next_job("test-worker")

            with self.assertRaises(database.DatabaseError):
                database.create_job(1001, "Second active job")

            self.assertEqual(database.get_job(job_id)["status"], "processing")

    def test_active_input_paths_protect_queued_and_processing_jobs(self):
        queued_file = Path(self.temp_dir.name) / "queued.mp4"
        processing_file = Path(self.temp_dir.name) / "processing.mp4"
        completed_file = Path(self.temp_dir.name) / "completed.mp4"
        for path in (queued_file, processing_file, completed_file):
            path.write_bytes(b"input")

        queued_id = database.create_job(1001, "Queued", str(queued_file))
        processing_id = database.create_job(1001, "Processing", str(processing_file))
        completed_id = database.create_job(1001, "Completed", str(completed_file))
        database.claim_next_job("test-worker")
        database.complete_job_and_queue_delivery(
            processing_id,
            "test-worker",
            str(Path(self.temp_dir.name) / "rendered.mp4"),
        )

        self.assertEqual(
            database.active_input_paths(),
            {str(queued_file.resolve())},
        )
        self.assertEqual(database.get_job(queued_id)["status"], "queued")
        self.assertEqual(database.get_job(completed_id)["status"], "queued")

    def test_owner_can_cancel_queued_job(self):
        job_id = database.create_job(1001, "Testauftrag")
        self.assertTrue(database.cancel_job(job_id, 1001))
        job = database.get_job(job_id)
        self.assertEqual(job["status"], "cancelled")

    def test_displayed_short_id_can_cancel_owned_job(self):
        job_id = database.create_job(1001, "Short ID cancellation")
        self.assertTrue(database.cancel_job_by_prefix(job_id[:12], 1001))
        self.assertEqual(database.get_job(job_id)["status"], "cancelled")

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


if __name__ == "__main__":
    unittest.main()
