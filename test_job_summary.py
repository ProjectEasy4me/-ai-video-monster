import tempfile
import unittest
from pathlib import Path

from engines import database


class JobSummaryTests(unittest.TestCase):
    def setUp(self):
        self.original_db_path = database.DB_PATH
        self.temp_dir = tempfile.TemporaryDirectory()
        database.DB_PATH = Path(self.temp_dir.name) / "summary.sqlite3"
        database.initialize()

    def tearDown(self):
        database.DB_PATH = self.original_db_path
        self.temp_dir.cleanup()

    def test_summary_counts_only_the_requested_users_jobs(self):
        database.create_job(1001, "first")
        database.create_job(1001, "second")
        database.create_job(2002, "other user")
        summary = database.get_job_summary(1001)
        self.assertEqual(summary["jobs"].get("queued"), 2)
        self.assertEqual(sum(summary["jobs"].values()), 2)
        self.assertEqual(summary["deliveries"].get("not_ready"), 2)

    def test_empty_summary_is_empty(self):
        self.assertEqual(
            database.get_job_summary(1001),
            {"jobs": {}, "deliveries": {}},
        )

    def test_invalid_user_id_is_rejected(self):
        for value in (0, -1, True, 1.5, "1001", None):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    database.get_job_summary(value)


if __name__ == "__main__":
    unittest.main()
