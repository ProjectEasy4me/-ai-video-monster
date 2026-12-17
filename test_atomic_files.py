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


class RenameExchangePrimitiveTests(unittest.TestCase):
    def _exchange_or_skip(self, source, destination):
        try:
            atomic_files.rename_exchange(source, destination)
        except OSError as exc:
            unsupported = {
                getattr(__import__("errno"), "ENOSYS"),
                getattr(__import__("errno"), "EINVAL"),
                getattr(__import__("errno"), "EOPNOTSUPP", -1),
                getattr(__import__("errno"), "ENOTSUP", -1),
                getattr(__import__("errno"), "EPERM", -1),
            }
            if exc.errno in unsupported:
                self.skipTest(f"renameat2(RENAME_EXCHANGE) unavailable: {exc}")
            raise

    def test_exchange_keeps_displaced_regular_destination_recoverable(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, destination = root / ".publish.part", root / "video.mp4"
            source.write_bytes(b"new")
            destination.write_bytes(b"old")
            self._exchange_or_skip(source, destination)
            self.assertEqual(destination.read_bytes(), b"new")
            self.assertEqual(source.read_bytes(), b"old")
            # A crash immediately after exchange leaves both names present;
            # the displaced old file is still recoverable at the source name.

    def test_exchange_can_restore_displaced_file_when_no_other_writer_races(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, destination = root / ".publish.part", root / "video.mp4"
            source.write_bytes(b"new")
            destination.write_bytes(b"old")
            self._exchange_or_skip(source, destination)
            self._exchange_or_skip(source, destination)
            self.assertEqual(source.read_bytes(), b"new")
            self.assertEqual(destination.read_bytes(), b"old")

    def test_exchange_moves_symlink_entry_without_following_target(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, destination = root / ".publish.part", root / "video.mp4"
            target = root / "protected.mp4"
            source.write_bytes(b"new")
            target.write_bytes(b"protected")
            try:
                destination.symlink_to(target)
            except (OSError, NotImplementedError):
                self.skipTest("Symlinks are unavailable on this filesystem")
            self._exchange_or_skip(source, destination)
            self.assertEqual(destination.read_bytes(), b"new")
            self.assertTrue(source.is_symlink())
            self.assertEqual(source.resolve(), target)
            self.assertEqual(target.read_bytes(), b"protected")

    def test_exchange_exposes_replaced_regular_destination_for_identity_check(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, destination = root / ".publish.part", root / "video.mp4"
            source.write_bytes(b"new")
            destination.write_bytes(b"original")
            expected = atomic_files.capture_entry_identity(destination)
            destination.unlink()
            destination.write_bytes(b"concurrent-writer")
            concurrent_identity = atomic_files.capture_entry_identity(destination)
            self._exchange_or_skip(source, destination)
            displaced_identity = atomic_files.capture_entry_identity(source)
            self.assertNotEqual(displaced_identity, expected)
            self.assertEqual(displaced_identity, concurrent_identity)
            # Do not discard the displaced target. In a quiescent directory,
            # exchange back restores the concurrent writer's file.
            self._exchange_or_skip(source, destination)
            self.assertEqual(destination.read_bytes(), b"concurrent-writer")
            self.assertEqual(source.read_bytes(), b"new")

    def test_exchange_exposes_concurrently_inserted_symlink_for_identity_check(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, destination = root / ".publish.part", root / "video.mp4"
            target = root / "protected.mp4"
            source.write_bytes(b"new")
            target.write_bytes(b"protected")
            destination.write_bytes(b"original")
            expected = atomic_files.capture_entry_identity(destination)
            destination.unlink()
            destination.symlink_to(target)
            symlink_identity = atomic_files.capture_entry_identity(destination)
            self.assertNotEqual(symlink_identity, expected)
            self._exchange_or_skip(source, destination)
            self.assertEqual(destination.read_bytes(), b"new")
            self.assertTrue(source.is_symlink())
            self.assertEqual(atomic_files.capture_entry_identity(source), symlink_identity)
            # Rollback in this controlled test restores the symlink entry,
            # not its target. This does not claim rollback is race-free.
            self._exchange_or_skip(source, destination)
            self.assertTrue(destination.is_symlink())
            self.assertEqual(target.read_bytes(), b"protected")

    def test_exchange_directory_fsync_failure_keeps_both_entries_recoverable(self):
        import errno

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, destination = root / ".publish.part", root / "video.mp4"
            source.write_bytes(b"new")
            destination.write_bytes(b"old")
            self._exchange_or_skip(source, destination)
            with patch.object(
                atomic_files, "_fsync_fd",
                side_effect=OSError(errno.EIO, "simulated crash-window fsync error"),
            ):
                with self.assertRaises(OSError):
                    atomic_files.fsync_directory(root)
            self.assertEqual(destination.read_bytes(), b"new")
            self.assertEqual(source.read_bytes(), b"old")

    def test_exchange_rejects_cross_directory_paths_before_syscall(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            other = root / "other"
            other.mkdir()
            source, destination = root / ".publish.part", other / "video.mp4"
            source.write_bytes(b"new")
            destination.write_bytes(b"old")
            with self.assertRaisesRegex(ValueError, "same-directory"):
                atomic_files.rename_exchange(source, destination)
            self.assertEqual(source.read_bytes(), b"new")
            self.assertEqual(destination.read_bytes(), b"old")

    def test_exchange_retries_interrupted_renameat2(self):
        calls = {"count": 0}

        def fake_renameat2(*args):
            calls["count"] += 1
            if calls["count"] == 1:
                import ctypes
                ctypes.set_errno(__import__("errno").EINTR)
                return -1
            return 0

        fake_libc = type("FakeLibC", (), {"renameat2": staticmethod(fake_renameat2)})()
        with patch.object(atomic_files.ctypes, "CDLL", return_value=fake_libc):
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                source, destination = root / "source", root / "destination"
                source.write_bytes(b"new")
                destination.write_bytes(b"old")
                atomic_files.rename_exchange(source, destination)
        self.assertEqual(calls["count"], 2)

    def test_exchange_fails_closed_when_bionic_symbol_is_unavailable(self):
        fake_libc = type("FakeLibC", (), {})()
        with patch.object(atomic_files.ctypes, "CDLL", return_value=fake_libc):
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                source, destination = root / "source", root / "destination"
                source.write_bytes(b"new")
                destination.write_bytes(b"old")
                with self.assertRaises(__import__("errno").ENOSYS):
                    atomic_files.rename_exchange(source, destination)
                self.assertEqual(source.read_bytes(), b"new")
                self.assertEqual(destination.read_bytes(), b"old")


class ExchangeRecoveryAndAndroidCompatibilityTests(unittest.TestCase):
    def _exchange_or_skip(self, source, destination):
        try:
            atomic_files.rename_exchange(source, destination)
        except OSError as exc:
            unsupported = {
                __import__("errno").ENOSYS,
                __import__("errno").EINVAL,
                getattr(__import__("errno"), "EOPNOTSUPP", -1),
                getattr(__import__("errno"), "ENOTSUP", -1),
                __import__("errno").EPERM,
            }
            if exc.errno in unsupported:
                self.skipTest(f"renameat2 exchange unavailable: {exc}")
            raise

    def test_exchange_uses_dirfd_and_basenames_not_ambient_absolute_paths(self):
        calls = []
        def fake_renameat2(dirfd, old_name, new_dirfd, new_name, flags):
            calls.append((dirfd, old_name, new_dirfd, new_name, flags))
            return 0
        fake_libc = type("FakeLibC", (), {
            "renameat2": staticmethod(fake_renameat2)
        })()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, destination = root / ".publish.part", root / "video.mp4"
            source.write_bytes(b"new")
            destination.write_bytes(b"old")
            with patch.object(atomic_files.ctypes, "CDLL", return_value=fake_libc):
                atomic_files.rename_exchange(source, destination)
        self.assertEqual(len(calls), 1)
        dirfd, old_name, new_dirfd, new_name, flags = calls[0]
        self.assertGreaterEqual(dirfd, 0)
        self.assertEqual(dirfd, new_dirfd)
        self.assertEqual((old_name, new_name, flags), (b".publish.part", b"video.mp4", 2))

    def test_exchange_rejects_symlink_parent_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            real_parent = root / "real"
            real_parent.mkdir()
            linked_parent = root / "linked"
            try:
                linked_parent.symlink_to(real_parent, target_is_directory=True)
            except (OSError, NotImplementedError):
                self.skipTest("Directory symlinks unavailable")
            source, destination = linked_parent / ".publish.part", linked_parent / "video.mp4"
            with self.assertRaises(OSError):
                atomic_files.rename_exchange(source, destination)

    def test_recovery_inspector_classifies_exchange_before_and_after_crash(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, destination = root / ".publish.part", root / "video.mp4"
            source.write_bytes(b"new")
            destination.write_bytes(b"old")
            source_id = atomic_files.capture_entry_identity(source)
            destination_id = atomic_files.capture_entry_identity(destination)
            self.assertEqual(
                atomic_files.inspect_exchange_state(
                    source, destination,
                    expected_source_identity=source_id,
                    expected_destination_identity=destination_id,
                ),
                "not_exchanged",
            )
            self._exchange_or_skip(source, destination)
            self.assertEqual(
                atomic_files.inspect_exchange_state(
                    source, destination,
                    expected_source_identity=source_id,
                    expected_destination_identity=destination_id,
                ),
                "exchanged",
            )

    def test_recovery_inspector_marks_concurrent_mutation_ambiguous_without_rollback(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, destination = root / ".publish.part", root / "video.mp4"
            source.write_bytes(b"new")
            destination.write_bytes(b"old")
            source_id = atomic_files.capture_entry_identity(source)
            destination_id = atomic_files.capture_entry_identity(destination)
            destination.unlink()
            destination.write_bytes(b"concurrent")
            before = destination.read_bytes()
            state = atomic_files.inspect_exchange_state(
                source, destination,
                expected_source_identity=source_id,
                expected_destination_identity=destination_id,
            )
            self.assertEqual(state, "ambiguous")
            self.assertEqual(destination.read_bytes(), before)
            self.assertEqual(source.read_bytes(), b"new")

    def test_recovery_inspector_detects_competing_writer_after_exchange(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, destination = root / ".publish.part", root / "video.mp4"
            source.write_bytes(b"new")
            destination.write_bytes(b"old")
            source_id = atomic_files.capture_entry_identity(source)
            destination_id = atomic_files.capture_entry_identity(destination)
            self._exchange_or_skip(source, destination)
            displaced = source.read_bytes()
            source.unlink()
            source.write_bytes(b"third-party-rollback-racer")
            state = atomic_files.inspect_exchange_state(
                source, destination,
                expected_source_identity=source_id,
                expected_destination_identity=destination_id,
            )
            self.assertEqual(state, "ambiguous")
            self.assertEqual(source.read_bytes(), b"third-party-rollback-racer")
            self.assertEqual(destination.read_bytes(), b"new")
            self.assertNotEqual(displaced, source.read_bytes())

    def test_durable_exchange_file_fsync_failure_prevents_exchange(self):
        import errno
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, destination = root / ".publish.part", root / "video.mp4"
            source.write_bytes(b"new")
            destination.write_bytes(b"old")
            with patch.object(
                atomic_files, "fsync_file",
                side_effect=OSError(errno.EIO, "simulated pre-exchange file fsync failure"),
            ):
                with self.assertRaises(OSError):
                    atomic_files.durable_exchange(source, destination)
            self.assertEqual(source.read_bytes(), b"new")
            self.assertEqual(destination.read_bytes(), b"old")

    def test_durable_exchange_unsupported_directory_fsync_reports_degraded_durability(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, destination = root / ".publish.part", root / "video.mp4"
            source.write_bytes(b"new")
            destination.write_bytes(b"old")
            with patch.object(atomic_files, "fsync_directory", return_value=False):
                durable = atomic_files.durable_exchange(source, destination)
            self.assertFalse(durable)
            self.assertEqual(destination.read_bytes(), b"new")
            self.assertEqual(source.read_bytes(), b"old")

    def test_recovery_inspector_tracks_symlink_entry_without_following_target(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, destination, target = (
                root / ".publish.part", root / "video.mp4", root / "protected.mp4"
            )
            source.write_bytes(b"new")
            target.write_bytes(b"protected")
            try:
                destination.symlink_to(target)
            except (OSError, NotImplementedError):
                self.skipTest("Symlinks unavailable")
            source_id = atomic_files.capture_entry_identity(source)
            link_id = atomic_files.capture_entry_identity(destination)
            self.assertEqual(
                atomic_files.inspect_exchange_state(
                    source, destination,
                    expected_source_identity=source_id,
                    expected_destination_identity=link_id,
                ),
                "not_exchanged",
            )
            self._exchange_or_skip(source, destination)
            self.assertEqual(
                atomic_files.inspect_exchange_state(
                    source, destination,
                    expected_source_identity=source_id,
                    expected_destination_identity=link_id,
                ),
                "exchanged",
            )
            self.assertEqual(target.read_bytes(), b"protected")

    def test_orphan_scanner_finds_uuid_publish_temps_but_never_deletes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / "video.mp4"
            candidate = root / f".{destination.name}.0123456789abcdef0123456789abcdef.part"
            unrelated = root / ".video.mp4.not-a-uuid.part"
            candidate.write_bytes(b"orphan")
            unrelated.write_bytes(b"keep")
            found = atomic_files.find_publish_temporary_files(destination)
            self.assertEqual(found, (candidate,))
            self.assertTrue(candidate.exists())
            self.assertTrue(unrelated.exists())

    def test_orphan_scanner_preserves_symlink_candidate_and_target(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / "video.mp4"
            target = root / "protected.mp4"
            target.write_bytes(b"protected")
            candidate = root / f".{destination.name}.abcdefabcdefabcdefabcdefabcdefab.part"
            try:
                candidate.symlink_to(target)
            except (OSError, NotImplementedError):
                self.skipTest("Symlinks unavailable")
            found = atomic_files.find_publish_temporary_files(destination)
            self.assertEqual(found, (candidate,))
            self.assertTrue(candidate.is_symlink())
            self.assertEqual(target.read_bytes(), b"protected")

    def test_durable_exchange_keeps_displaced_entry_after_directory_fsync_error(self):
        import errno
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, destination = root / ".publish.part", root / "video.mp4"
            source.write_bytes(b"new")
            destination.write_bytes(b"old")
            with patch.object(
                atomic_files, "fsync_directory",
                side_effect=OSError(errno.EIO, "simulated post-exchange fsync failure"),
            ):
                try:
                    durable = atomic_files.durable_exchange(source, destination)
                except OSError as exc:
                    if exc.errno in {
                        errno.ENOSYS, errno.EINVAL, getattr(errno, "EOPNOTSUPP", -1),
                        getattr(errno, "ENOTSUP", -1), errno.EPERM,
                    }:
                        self.skipTest(f"renameat2 exchange unavailable: {exc}")
                    raise
            self.assertFalse(durable)
            self.assertEqual(destination.read_bytes(), b"new")
            self.assertEqual(source.read_bytes(), b"old")


class InterruptedFsyncTests(unittest.TestCase):
    def test_fsync_retries_eintr_before_returning_success(self):
        calls = {"count": 0}

        def interrupted_then_success(_descriptor):
            calls["count"] += 1
            if calls["count"] == 1:
                raise InterruptedError(__import__("errno").EINTR, "interrupted")

        with patch.object(
            atomic_files.os, "fsync", side_effect=interrupted_then_success
        ):
            atomic_files._fsync_fd(123)
        self.assertEqual(calls["count"], 2)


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
