import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from engines import atomic_files


class DurablePublicationTests(unittest.TestCase):
    def test_file_sync_precedes_replace_and_directory_sync_follows(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, destination = root / ".out.tmp", root / "out.mp4"
            source.write_bytes(b"complete")
            destination.write_bytes(b"old")
            events = []
            real_fsync, real_replace = os.fsync, os.replace

            def recording_fsync(fd):
                events.append("fsync")
                return real_fsync(fd)

            def recording_replace(src, dst):
                events.append("replace")
                return real_replace(src, dst)

            with patch("engines.atomic_files.os.fsync", side_effect=recording_fsync), patch(
                "engines.atomic_files.os.replace", side_effect=recording_replace
            ):
                atomic_files.durable_replace(source, destination)

            self.assertEqual(destination.read_bytes(), b"complete")
            self.assertFalse(source.exists())
            self.assertEqual(events, ["fsync", "replace", "fsync"])

    def test_symlink_source_is_rejected_without_touching_destination(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            victim, source, destination = root / "victim", root / "temp", root / "out"
            victim.write_bytes(b"victim")
            destination.write_bytes(b"old")
            try:
                source.symlink_to(victim)
            except (OSError, NotImplementedError):
                self.skipTest("Symlinks are not supported")
            with self.assertRaises(OSError):
                atomic_files.durable_replace(source, destination)
            self.assertEqual(victim.read_bytes(), b"victim")
            self.assertEqual(destination.read_bytes(), b"old")

    def test_cross_directory_replace_is_rejected_before_publication(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            other = root / "other"
            other.mkdir()
            source, destination = root / "temp", other / "out"
            source.write_bytes(b"data")
            with self.assertRaisesRegex(ValueError, "same-directory"):
                atomic_files.durable_replace(source, destination)
            self.assertTrue(source.exists())
            self.assertFalse(destination.exists())


class PostReplaceDurabilityFailureTests(unittest.TestCase):
    def test_directory_fsync_io_error_reports_published_file_without_false_failure(self):
        import errno

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, destination = root / ".download.tmp", root / "download.mp4"
            source.write_bytes(b"complete-new-content")
            destination.write_bytes(b"previous-content")

            with patch(
                "engines.atomic_files.fsync_directory",
                side_effect=OSError(errno.EIO, "simulated directory fsync I/O error"),
            ):
                durable = atomic_files.durable_replace(source, destination)

            self.assertFalse(durable, "publication succeeded but crash durability is unconfirmed")
            self.assertFalse(source.exists())
            self.assertEqual(destination.read_bytes(), b"complete-new-content")


    def test_replace_failure_preserves_source_and_previous_destination(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, destination = root / ".out.tmp", root / "out.mp4"
            source.write_bytes(b"new")
            destination.write_bytes(b"previous")
            with patch(
                "engines.atomic_files.os.replace",
                side_effect=OSError("simulated rename failure"),
            ):
                with self.assertRaisesRegex(OSError, "rename failure"):
                    atomic_files.durable_replace(source, destination)
            self.assertTrue(source.exists())
            self.assertEqual(destination.read_bytes(), b"previous")

    def test_source_fsync_failure_prevents_publication(self):
        import errno

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, destination = root / ".out.tmp", root / "out.mp4"
            source.write_bytes(b"new")
            destination.write_bytes(b"previous")
            with patch(
                "engines.atomic_files.os.fsync",
                side_effect=OSError(errno.EIO, "simulated file fsync failure"),
            ):
                with self.assertRaises(OSError):
                    atomic_files.durable_replace(source, destination)
            self.assertTrue(source.exists())
            self.assertEqual(destination.read_bytes(), b"previous")
