import os
import tempfile
import unittest
from pathlib import Path

from engines.file_cleanup import cleanup_stale_uploads


class StaleUploadCleanupTests(unittest.TestCase):
    def test_removes_only_expired_top_level_mp4_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            expired = root / "expired.mp4"
            fresh = root / "fresh.mp4"
            other = root / "notes.txt"
            output_dir = root / "output"
            output_dir.mkdir()
            rendered = output_dir / "rendered.mp4"

            for path in (expired, fresh, other, rendered):
                path.write_bytes(b"data")

            os.utime(expired, (100, 100))
            os.utime(fresh, (950, 950))
            queued = root / "queued.mp4"\n            queued.write_bytes(b"needed")\n            os.utime(queued, (100, 100))\n            removed = cleanup_stale_uploads(\n                root, max_age_seconds=100, now=1000,\n                protected_paths={str(queued.resolve())},\n            )

            self.assertEqual(removed, 1)
            self.assertFalse(expired.exists())
            self.assertTrue(fresh.exists())\n            self.assertTrue(queued.exists())
            self.assertTrue(other.exists())
            self.assertTrue(rendered.exists())

    def test_missing_directory_is_safe(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing"
            self.assertEqual(cleanup_stale_uploads(missing), 0)

    def test_rejects_nonpositive_age(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                cleanup_stale_uploads(directory, max_age_seconds=0)


if __name__ == "__main__":
    unittest.main()
