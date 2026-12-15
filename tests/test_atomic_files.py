import errno
import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from engines import atomic_files


class DirectoryFsyncCompatibilityTests(unittest.TestCase):
    def test_unsupported_directory_fsync_errno_is_reported_as_degraded_durability(self):
        unsupported = {
            getattr(errno, "EOPNOTSUPP", None),
            getattr(errno, "ENOTSUP", None),
        } - {None}
        if not unsupported:
            self.skipTest("Platform exposes no unsupported-fsync errno")

        with tempfile.TemporaryDirectory() as directory:
            for error_number in unsupported:
                with self.subTest(errno=error_number):
                    with patch(
                        "engines.atomic_files.os.fsync",
                        side_effect=OSError(error_number, "directory fsync unsupported"),
                    ):
                        self.assertFalse(atomic_files.fsync_directory(directory))

    def test_durable_replace_succeeds_when_directory_fsync_is_unsupported(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / ".render.tmp"
            destination = root / "render.mp4"
            source.write_bytes(b"complete render")
            real_fsync = os.fsync

            def fsync_file_but_reject_directory(fd):
                if stat.S_ISDIR(os.fstat(fd).st_mode):
                    raise OSError(errno.EOPNOTSUPP, "directory fsync unsupported")
                return real_fsync(fd)

            with patch(
                "engines.atomic_files.os.fsync",
                side_effect=fsync_file_but_reject_directory,
            ):
                self.assertFalse(atomic_files.durable_replace(source, destination))

            self.assertEqual(destination.read_bytes(), b"complete render")
            self.assertFalse(source.exists())


if __name__ == "__main__":
    unittest.main()
