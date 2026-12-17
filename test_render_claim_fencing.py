import tempfile
import unittest
from pathlib import Path

from engines import database


class RenderClaimFencingTests(unittest.TestCase):
    def setUp(self):
        self._old_db = database.DB_PATH
        self._temp = tempfile.TemporaryDirectory()
        database.DB_PATH = Path(self._temp.name) / "claims.sqlite3"
        database.initialize()

    def tearDown(self):
        database.DB_PATH = self._old_db
        self._temp.cleanup()

    def test_same_worker_reclaim_fences_late_heartbeat_failure_and_completion(self):
        job_id = database.create_job(12345, "claim fencing", max_attempts=3)
        first = database.claim_next_job("same-worker")
        self.assertEqual(first["id"], job_id)
        first_claim = first["worker_claim_id"]
        self.assertTrue(first_claim)

        with database.transaction() as db:
            db.execute(
                "UPDATE jobs SET heartbeat_at = 0 WHERE id = ?",
                (job_id,),
            )
        self.assertEqual(database.recover_stale_jobs(1), 1)

        second = database.claim_next_job("same-worker")
        self.assertEqual(second["id"], job_id)
        second_claim = second["worker_claim_id"]
        self.assertNotEqual(first_claim, second_claim)

        with self.assertRaises(database.WorkerOwnershipError):
            database.heartbeat_job(job_id, "same-worker", first_claim)
        with self.assertRaises(database.WorkerOwnershipError):
            database.update_job(
                job_id, "same-worker", error="late failure",
                retry_on_error=True, claim_id=first_claim,
            )

        output = Path(self._temp.name) / "render.mp4"
        output.write_bytes(b"valid-test-artifact")
        with self.assertRaises(database.WorkerOwnershipError):
            database.complete_job_and_queue_delivery(
                job_id, "same-worker", str(output), claim_id=first_claim,
            )

        current = database.get_job(job_id)
        self.assertEqual(current["status"], "processing")
        self.assertEqual(current["worker_claim_id"], second_claim)
        database.heartbeat_job(job_id, "same-worker", second_claim)

    def test_v3_database_migrates_render_claim_column_atomically(self):
        with database.transaction() as db:
            db.execute("UPDATE schema_version SET version = 3")
            db.execute("ALTER TABLE jobs DROP COLUMN worker_claim_id")

        database.initialize()
        with database._connect() as db:
            version = db.execute(
                "SELECT version FROM schema_version"
            ).fetchone()["version"]
            columns = {
                row["name"] for row in db.execute(
                    "PRAGMA table_info(jobs)"
                ).fetchall()
            }
        self.assertEqual(version, 4)
        self.assertIn("worker_claim_id", columns)


if __name__ == "__main__":
    unittest.main()
