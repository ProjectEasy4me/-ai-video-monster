import os
import stat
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
            real_fsync, real_rename = os.fsync, atomic_files._renameat_replace

            def recording_fsync(fd):
                events.append("fsync")
                return real_fsync(fd)

            def recording_rename(directory_fd, source_name, destination_name):
                events.append("renameat")
                return real_rename(directory_fd, source_name, destination_name)

            with patch("engines.atomic_files.os.fsync", side_effect=recording_fsync), patch(
                "engines.atomic_files._renameat_replace", side_effect=recording_rename
            ):
                atomic_files.durable_replace(source, destination)

            self.assertEqual(destination.read_bytes(), b"complete")
            self.assertFalse(source.exists())
            self.assertEqual(events, ["fsync", "renameat", "fsync"])

    def test_durable_replace_stays_on_pinned_directory_after_parent_swap(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            parent = root / "publish"
            displaced = root / "displaced"
            parent.mkdir()
            source, destination = parent / ".output.tmp", parent / "output.mp4"
            source.write_bytes(b"published-on-pinned-inode")
            events = []
            real_rename = atomic_files._renameat_replace

            def swap_parent_then_rename(directory_fd, source_name, destination_name):
                os.replace(parent, displaced)
                parent.mkdir()
                (parent / "output.mp4").write_bytes(b"new-path-target")
                events.append(os.fstat(directory_fd).st_ino)
                return real_rename(directory_fd, source_name, destination_name)

            with patch(
                "engines.atomic_files._renameat_replace",
                side_effect=swap_parent_then_rename,
            ):
                with self.assertRaisesRegex(
                    atomic_files.PermanentJobError, "bereits veröffentlicht"
                ):
                    atomic_files.durable_replace_with_lease(source, destination)

            self.assertFalse((displaced / ".output.tmp").exists())
            self.assertEqual((displaced / "output.mp4").read_bytes(), b"published-on-pinned-inode")
            self.assertEqual(destination.read_bytes(), b"new-path-target")
            self.assertEqual(len(events), 1)

    def test_linkat_rejects_embedded_nul_in_descriptor_relative_names(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / ".video.part"
            source.write_bytes(b"payload")
            directory_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
            try:
                with self.assertRaises(ValueError):
                    atomic_files.linkat_without_overwrite(
                        directory_fd, "video\x00.mp4", "destination.mp4"
                    )
                with self.assertRaises(ValueError):
                    atomic_files.linkat_without_overwrite(
                        directory_fd, source.name, "video\x00.mp4"
                    )
            finally:
                os.close(directory_fd)
            self.assertTrue(source.exists())
            self.assertFalse((root / "destination.mp4").exists())

    def test_linkat_without_overwrite_is_directory_relative_and_never_replaces(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / ".video.part"
            destination = root / "video.mp4"
            source.write_bytes(b"complete-video")
            directory_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
            try:
                atomic_files.linkat_without_overwrite(
                    directory_fd, source.name, destination.name
                )
                with self.assertRaises(FileExistsError):
                    atomic_files.linkat_without_overwrite(
                        directory_fd, source.name, destination.name
                    )
            finally:
                os.close(directory_fd)
            self.assertEqual(source.read_bytes(), b"complete-video")
            self.assertEqual(destination.read_bytes(), b"complete-video")
            self.assertEqual(source.stat().st_ino, destination.stat().st_ino)

    def test_native_renameat_replaces_relative_to_directory_fd(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, destination = root / ".source", root / "destination"
            source.write_bytes(b"new")
            destination.write_bytes(b"old")
            directory_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
            try:
                atomic_files._renameat_replace(
                    directory_fd, os.fsencode(source.name), os.fsencode(destination.name)
                )
            finally:
                os.close(directory_fd)
            self.assertFalse(source.exists())
            self.assertEqual(destination.read_bytes(), b"new")

    def test_durable_replace_fails_closed_when_libc_renameat_is_missing(self):
        from types import SimpleNamespace
        import errno

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, destination = root / ".output.tmp", root / "output.mp4"
            source.write_bytes(b"source")
            destination.write_bytes(b"old")
            with patch("engines.atomic_files.ctypes.CDLL", return_value=SimpleNamespace()):
                with self.assertRaises(OSError) as caught:
                    atomic_files.durable_replace(source, destination)
            self.assertEqual(caught.exception.errno, errno.ENOSYS)
            self.assertEqual(source.read_bytes(), b"source")
            self.assertEqual(destination.read_bytes(), b"old")

    def test_durable_replace_with_lease_uses_shared_destination_lock(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, destination = root / ".out.tmp", root / "out.mp4"
            source.write_bytes(b"leased")
            with atomic_files.destination_writer_lease(destination):
                with self.assertRaises(BlockingIOError):
                    atomic_files.durable_replace_with_lease(source, destination, blocking=False)
            self.assertTrue(source.exists())
            self.assertFalse(destination.exists())
            self.assertTrue(atomic_files.durable_replace_with_lease(source, destination))
            self.assertEqual(destination.read_bytes(), b"leased")

    def test_multiple_writer_leases_are_shared_and_deduplicated(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, destination = root / "captions.vtt", root / "captions.srt"
            with atomic_files.destination_writer_leases(source, destination, source):
                with self.assertRaises(BlockingIOError):
                    with atomic_files.destination_writer_lease(source, blocking=False):
                        self.fail("source lease was not shared")
                with self.assertRaises(BlockingIOError):
                    with atomic_files.destination_writer_lease(destination, blocking=False):
                        self.fail("destination lease was not shared")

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
            self.assertEqual(found, ())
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


class ProcessCrashAndConcurrentExchangeTests(unittest.TestCase):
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

    def test_real_process_crash_at_each_publication_boundary_is_recoverable(self):
        import subprocess
        import sys
        import textwrap

        child = textwrap.dedent("""
            import os, sys
            from pathlib import Path
            from engines import atomic_files
            root = Path(sys.argv[1])
            source, destination = root / ".video.part", root / "video.mp4"
            atomic_files.fsync_file(source)
            atomic_files.fsync_file(destination)
            if sys.argv[2] == "after_file_fsync":
                os._exit(71)
            atomic_files.rename_exchange(source, destination)
            if sys.argv[2] == "after_exchange":
                os._exit(72)
            atomic_files.fsync_directory(root)
            os._exit(73)
        """)
        for stage, expected_state, expected_exit in (
            ("after_file_fsync", "not_exchanged", 71),
            ("after_exchange", "exchanged", 72),
            ("after_directory_fsync", "exchanged", 73),
        ):
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                source, destination = root / ".video.part", root / "video.mp4"
                source.write_bytes(b"new-video")
                destination.write_bytes(b"old-video")
                source_id = atomic_files.capture_entry_identity(source)
                destination_id = atomic_files.capture_entry_identity(destination)
                process = subprocess.run(
                    [sys.executable, "-c", child, str(root), stage],
                    cwd=os.getcwd(),
                    check=False,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(process.returncode, expected_exit, process.stderr)
                state = atomic_files.inspect_exchange_state(
                    source, destination,
                    expected_source_identity=source_id,
                    expected_destination_identity=destination_id,
                )
                self.assertEqual(state, expected_state)
                self.assertTrue(source.is_file())
                self.assertTrue(destination.is_file())
                if expected_state == "exchanged":
                    self.assertEqual(destination.read_bytes(), b"new-video")
                    self.assertEqual(source.read_bytes(), b"old-video")
                else:
                    self.assertEqual(source.read_bytes(), b"new-video")
                    self.assertEqual(destination.read_bytes(), b"old-video")

    def test_two_parallel_exchanges_preserve_both_original_inodes(self):
        import threading
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, destination = root / ".video.part", root / "video.mp4"
            source.write_bytes(b"new")
            destination.write_bytes(b"old")
            source_id = atomic_files.capture_entry_identity(source)
            destination_id = atomic_files.capture_entry_identity(destination)
            barrier = threading.Barrier(3)
            errors = []

            def exchange():
                try:
                    barrier.wait()
                    atomic_files.rename_exchange(source, destination)
                except OSError as exc:
                    errors.append(exc)
                except BaseException as exc:
                    errors.append(exc)

            threads = [threading.Thread(target=exchange) for _ in range(2)]
            for thread in threads:
                thread.start()
            barrier.wait()
            for thread in threads:
                thread.join(timeout=10)
            self.assertTrue(all(not thread.is_alive() for thread in threads))
            if errors and isinstance(errors[0], OSError) and errors[0].errno in {
                __import__("errno").ENOSYS,
                __import__("errno").EINVAL,
                getattr(__import__("errno"), "EOPNOTSUPP", -1),
                getattr(__import__("errno"), "ENOTSUP", -1),
                __import__("errno").EPERM,
            }:
                self.skipTest(f"renameat2 exchange unavailable: {errors[0]}")
            self.assertEqual(errors, [])
            self.assertEqual(
                atomic_files.inspect_exchange_state(
                    source, destination,
                    expected_source_identity=source_id,
                    expected_destination_identity=destination_id,
                ),
                "not_exchanged",
            )
            self.assertEqual(source.read_bytes(), b"new")
            self.assertEqual(destination.read_bytes(), b"old")

    def test_recovery_fingerprint_detects_reused_inode_with_changed_metadata(self):
        from types import SimpleNamespace
        mode = __import__("stat").S_IFREG | 0o600
        original = SimpleNamespace(
            st_dev=1, st_ino=42, st_mode=mode, st_mtime_ns=100, st_size=3
        )
        reused = SimpleNamespace(
            st_dev=1, st_ino=42, st_mode=mode, st_mtime_ns=200, st_size=9
        )
        destination = SimpleNamespace(
            st_dev=2, st_ino=99, st_mode=mode, st_mtime_ns=300, st_size=3
        )
        expected_source = (1, 42, mode, 100, 3)
        expected_destination = (2, 99, mode, 300, 3)
        with patch.object(
            atomic_files.os, "lstat",
            side_effect=[reused, destination],
        ):
            state = atomic_files.inspect_exchange_state(
                Path("source"), Path("destination"),
                expected_source_identity=expected_source,
                expected_destination_identity=expected_destination,
            )
        self.assertEqual(state, "ambiguous")


class DestinationWriterLeaseAndRecoveryTests(unittest.TestCase):
    def _candidate(self, root, destination, token="0123456789abcdef0123456789abcdef"):
        return root / f".{destination.name}.{token}.part"

    def test_writer_lease_lock_inode_is_persistent_after_release(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "video.mp4"
            lock_path = atomic_files._writer_lease_path(destination)
            with atomic_files.destination_writer_lease(destination):
                self.assertTrue(lock_path.is_file())
            self.assertTrue(lock_path.is_file())

    def test_recovery_rejects_non_finite_age_or_clock_values(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "video.mp4"
            for value in (float("nan"), float("inf"), float("-inf"), True, -1):
                with self.subTest(value=value):
                    with self.assertRaisesRegex(ValueError, "finite"):
                        atomic_files.recover_publish_temporary_files(
                            destination, min_age_seconds=value
                        )
                    with self.assertRaisesRegex(ValueError, "finite"):
                        atomic_files.recover_publish_temporary_files(
                            destination, min_age_seconds=0, now=value
                        )

    def test_writer_lease_rejects_hardlinked_lock_file(self):
        import errno
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / "video.mp4"
            lock_path = atomic_files._writer_lease_path(destination)
            other_link = root / "other-lock-name"
            lock_path.write_bytes(b"lease")
            try:
                os.link(lock_path, other_link)
            except OSError as exc:
                self.skipTest(f"Hard links unavailable: {exc}")
            with self.assertRaises(OSError) as caught:
                with atomic_files.destination_writer_lease(destination):
                    self.fail("hardlinked lock was accepted")
            self.assertEqual(caught.exception.errno, errno.EMLINK)

    def test_writer_lease_path_is_stable_across_parent_symlink_aliases(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            alias = root / "alias"
            try:
                alias.symlink_to(root, target_is_directory=True)
            except (OSError, NotImplementedError):
                self.skipTest("Directory symlinks unavailable")
            direct = root / "video.mp4"
            through_alias = alias / "video.mp4"
            self.assertEqual(
                atomic_files._writer_lease_path(direct),
                atomic_files._writer_lease_path(through_alias),
            )

    def test_writer_lease_excludes_parent_symlink_alias_to_same_destination(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            alias = root / "alias"
            try:
                alias.symlink_to(root, target_is_directory=True)
            except (OSError, NotImplementedError):
                self.skipTest("Directory symlinks unavailable")
            direct = root / "video.mp4"
            through_alias = alias / "video.mp4"
            with atomic_files.destination_writer_lease(direct):
                with self.assertRaises(BlockingIOError):
                    with atomic_files.destination_writer_lease(
                        through_alias, blocking=False
                    ):
                        self.fail("parent alias acquired a second lock inode")

    def test_new_writer_lease_is_exactly_private_under_restrictive_umask(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "video.mp4"
            lock_path = atomic_files._writer_lease_path(destination)
            previous_umask = os.umask(0o777)
            try:
                with atomic_files.destination_writer_lease(destination):
                    self.assertEqual(stat.S_IMODE(lock_path.stat().st_mode), 0o600)
            finally:
                os.umask(previous_umask)

    def test_writer_lease_fails_closed_without_descriptor_relative_open(self):
        import errno
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "video.mp4"
            with patch.object(atomic_files, "_SUPPORTS_DIR_FD_OPEN", False):
                with self.assertRaises(OSError) as caught:
                    with atomic_files.destination_writer_lease(destination):
                        self.fail("lease unexpectedly used path-based fallback")
            self.assertEqual(caught.exception.errno, errno.ENOTSUP)

    def test_recovery_fails_closed_without_descriptor_relative_unlink(self):
        import errno
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "video.mp4"
            candidate = self._candidate(Path(directory), destination)
            candidate.write_bytes(b"orphan")
            with patch.object(atomic_files, "_SUPPORTS_DIR_FD_UNLINK", False):
                with self.assertRaises(OSError) as caught:
                    atomic_files.recover_publish_temporary_files(
                        destination, min_age_seconds=0
                    )
            self.assertEqual(caught.exception.errno, errno.ENOTSUP)
            self.assertTrue(candidate.exists())

    def test_android_bionic_descriptor_lease_and_recovery_capabilities(self):
        import sys
        android_api = getattr(sys, "getandroidapilevel", None)
        if not callable(android_api):
            self.skipTest("Not running on Android/Bionic")
        self.assertTrue(atomic_files._SUPPORTS_DIR_FD_OPEN)
        self.assertTrue(atomic_files._SUPPORTS_DIR_FD_STAT)
        self.assertTrue(atomic_files._SUPPORTS_DIR_FD_UNLINK)
        self.assertTrue(atomic_files._SUPPORTS_FD_LISTDIR)
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "video.mp4"
            candidate = self._candidate(Path(directory), destination)
            candidate.write_bytes(b"orphan")
            now = candidate.stat().st_mtime + 3600
            with atomic_files.destination_writer_lease(destination):
                self.assertTrue(atomic_files._writer_lease_path(destination).is_file())
            removed = atomic_files.recover_publish_temporary_files(
                destination, min_age_seconds=0, now=now
            )
            self.assertEqual(removed, (candidate,))

    def test_writer_lease_detects_lock_path_exchange_after_open(self):
        import errno
        destination = Path(tempfile.mkdtemp()) / "video.mp4"
        lock_path = atomic_files._writer_lease_path(destination)
        displaced = lock_path.with_name(lock_path.name + ".displaced")
        real_flock = atomic_files.fcntl.flock
        exchanged = {"done": False}

        def exchange_before_lock(descriptor, operation):
            if operation & atomic_files.fcntl.LOCK_EX and not exchanged["done"]:
                os.replace(lock_path, displaced)
                lock_path.write_bytes(b"replacement-lock")
                os.chmod(lock_path, 0o600)
                exchanged["done"] = True
            return real_flock(descriptor, operation)

        try:
            with patch.object(atomic_files.fcntl, "flock", side_effect=exchange_before_lock):
                with self.assertRaises(OSError) as caught:
                    with atomic_files.destination_writer_lease(destination):
                        self.fail("exchanged lock path must not be accepted")
            self.assertEqual(caught.exception.errno, getattr(errno, "ESTALE", errno.EIO))
            self.assertTrue(displaced.exists())
            self.assertTrue(lock_path.exists())
        finally:
            import shutil
            shutil.rmtree(destination.parent)

    def test_writer_lease_rejects_lock_path_symlink_exchange(self):
        import errno
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / "video.mp4"
            target = root / "target"
            target.write_bytes(b"protected")
            lock_path = atomic_files._writer_lease_path(destination)
            real_flock = atomic_files.fcntl.flock

            def exchange_for_symlink(descriptor, operation):
                if operation & atomic_files.fcntl.LOCK_EX and not lock_path.is_symlink():
                    lock_path.unlink()
                    lock_path.symlink_to(target)
                return real_flock(descriptor, operation)

            with patch.object(atomic_files.fcntl, "flock", side_effect=exchange_for_symlink):
                with self.assertRaises(OSError) as caught:
                    with atomic_files.destination_writer_lease(destination):
                        self.fail("symlink replacement must not be accepted")
            self.assertEqual(caught.exception.errno, getattr(errno, "ESTALE", errno.EIO))
            self.assertEqual(target.read_bytes(), b"protected")

    def test_writer_lease_enforces_private_permissions(self):
        import errno
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "video.mp4"
            lock_path = atomic_files._writer_lease_path(destination)
            lock_path.write_bytes(b"")
            os.chmod(lock_path, 0o640)
            with self.assertRaises(OSError) as caught:
                with atomic_files.destination_writer_lease(destination):
                    self.fail("group-readable lease must be rejected")
            self.assertEqual(caught.exception.errno, errno.EPERM)

    def test_recovery_attempts_directory_fsync_after_partial_unlink_failure(self):
        import errno
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / "video.mp4"
            first = self._candidate(root, destination)
            second = self._candidate(root, destination, "abcdefabcdefabcdefabcdefabcdefab")
            first.write_bytes(b"first")
            second.write_bytes(b"second")
            now = max(first.stat().st_mtime, second.stat().st_mtime) + 3600
            real_unlink = os.unlink
            calls = {"count": 0}

            def unlink_then_fail(path, *args, **kwargs):
                calls["count"] += 1
                if calls["count"] == 1:
                    return real_unlink(path, *args, **kwargs)
                raise PermissionError(errno.EACCES, "simulated unlink denial", path)

            with patch.object(atomic_files.os, "unlink", side_effect=unlink_then_fail), patch.object(
                atomic_files, "_fsync_directory_fd", return_value=True
            ) as sync:
                with self.assertRaises(PermissionError):
                    atomic_files.recover_publish_temporary_files(
                        destination, min_age_seconds=0, now=now
                    )
            self.assertEqual(calls["count"], 2)
            sync.assert_called_once()
            self.assertEqual(sync.call_args.args[1], root)
            self.assertEqual(sum(path.exists() for path in (first, second)), 1)

    def test_recovery_does_not_misclassify_unlink_would_block_as_busy_lease(self):
        import errno
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / "video.mp4"
            candidate = self._candidate(root, destination)
            candidate.write_bytes(b"orphan")
            now = candidate.stat().st_mtime + 3600
            with patch.object(
                atomic_files.os, "unlink",
                side_effect=BlockingIOError(errno.EAGAIN, "filesystem unlink would block"),
            ):
                with self.assertRaises(BlockingIOError):
                    atomic_files.recover_publish_temporary_files(
                        destination, min_age_seconds=0, now=now
                    )
            self.assertTrue(candidate.exists())

    def test_recovery_propagates_unlink_error_without_claiming_cleanup(self):
        import errno
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / "video.mp4"
            candidate = self._candidate(root, destination)
            candidate.write_bytes(b"orphan")
            now = candidate.stat().st_mtime + 3600
            with patch.object(
                atomic_files.os, "unlink",
                side_effect=PermissionError(errno.EACCES, "unlink denied"),
            ), patch.object(atomic_files, "_fsync_directory_fd") as sync:
                with self.assertRaises(PermissionError):
                    atomic_files.recover_publish_temporary_files(
                        destination, min_age_seconds=0, now=now
                    )
            sync.assert_not_called()
            self.assertTrue(candidate.exists())

    def test_recovery_fsync_io_error_is_propagated_after_unlink(self):
        import errno
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / "video.mp4"
            candidate = self._candidate(root, destination)
            candidate.write_bytes(b"orphan")
            now = candidate.stat().st_mtime + 3600
            with patch.object(
                atomic_files, "_fsync_directory_fd",
                side_effect=OSError(errno.EIO, "simulated directory fsync I/O error"),
            ):
                with self.assertRaises(OSError) as caught:
                    atomic_files.recover_publish_temporary_files(
                        destination, min_age_seconds=0, now=now
                    )
            self.assertEqual(caught.exception.errno, errno.EIO)
            self.assertFalse(candidate.exists())

    def test_recovery_fails_closed_when_directory_fsync_is_unsupported(self):
        import errno
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / "video.mp4"
            candidate = self._candidate(root, destination)
            candidate.write_bytes(b"orphan")
            now = candidate.stat().st_mtime + 3600
            with patch.object(atomic_files, "_fsync_directory_fd", return_value=False):
                with self.assertRaises(OSError) as caught:
                    atomic_files.recover_publish_temporary_files(
                        destination, min_age_seconds=0, now=now
                    )
            self.assertIn(caught.exception.errno, {
                getattr(errno, "ENOTSUP", errno.EIO),
                getattr(errno, "EOPNOTSUPP", errno.EIO),
                errno.EIO,
            })
            self.assertFalse(candidate.exists())

    def test_recovery_uses_same_pinned_directory_as_writer_lease(self):
        import shutil
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "downloads"
            root.mkdir()
            displaced = Path(directory) / "downloads-displaced"
            destination = root / "video.mp4"
            candidate = self._candidate(root, destination)
            candidate.write_bytes(b"orphan")
            now = candidate.stat().st_mtime + 3600
            real_listdir = os.listdir
            swapped = {"done": False}

            def swap_parent_then_list(directory_fd):
                if isinstance(directory_fd, int) and not swapped["done"]:
                    root.rename(displaced)
                    root.mkdir()
                    swapped["done"] = True
                return real_listdir(directory_fd)

            try:
                with patch.object(
                    atomic_files.os, "listdir", side_effect=swap_parent_then_list
                ):
                    removed = atomic_files.recover_publish_temporary_files(
                        destination, min_age_seconds=0, now=now
                    )
                self.assertEqual(removed, (candidate,))
                self.assertFalse((displaced / candidate.name).exists())
                self.assertTrue(root.exists())
            finally:
                shutil.rmtree(Path(directory), ignore_errors=True)

    def test_recovery_fsyncs_pinned_directory_after_parent_path_is_replaced(self):
        import shutil
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "downloads"
            root.mkdir()
            displaced = Path(directory) / "downloads-displaced"
            destination = root / "video.mp4"
            candidate = self._candidate(root, destination)
            candidate.write_bytes(b"orphan")
            now = candidate.stat().st_mtime + 3600
            real_unlink = os.unlink
            real_fstat = os.fstat
            observed = {}

            def unlink_then_swap_parent(path, *args, **kwargs):
                result = real_unlink(path, *args, **kwargs)
                if kwargs.get("dir_fd") is not None and not displaced.exists():
                    root.rename(displaced)
                    root.mkdir()
                return result

            def record_directory_fsync(descriptor):
                metadata = real_fstat(descriptor)
                observed["identity"] = (metadata.st_dev, metadata.st_ino)

            try:
                original_stat = root.stat()
                expected_identity = (original_stat.st_dev, original_stat.st_ino)
                with patch.object(
                    atomic_files.os, "unlink", side_effect=unlink_then_swap_parent
                ), patch.object(
                    atomic_files, "_fsync_fd", side_effect=record_directory_fsync
                ):
                    removed = atomic_files.recover_publish_temporary_files(
                        destination, min_age_seconds=0, now=now
                    )
                self.assertEqual(removed, (candidate,))
                self.assertEqual(observed.get("identity"), expected_identity)
                self.assertFalse((displaced / candidate.name).exists())
                self.assertTrue(root.exists())
            finally:
                shutil.rmtree(Path(directory), ignore_errors=True)

    def test_recovery_process_crash_after_unlink_releases_lease_and_is_idempotent(self):
        import subprocess
        import sys
        import textwrap
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / "video.mp4"
            candidate = self._candidate(root, destination)
            candidate.write_bytes(b"orphan")
            child = textwrap.dedent("""
                import os, sys
                from pathlib import Path
                from engines import atomic_files
                destination = Path(sys.argv[1])
                real_unlink = os.unlink
                def unlink_then_crash(path, *args, **kwargs):
                    real_unlink(path, *args, **kwargs)
                    os._exit(83)
                atomic_files.os.unlink = unlink_then_crash
                atomic_files.recover_publish_temporary_files(
                    destination, min_age_seconds=0
                )
            """)
            process = subprocess.run(
                [sys.executable, "-c", child, str(destination)],
                cwd=os.getcwd(), capture_output=True, text=True, check=False,
            )
            self.assertEqual(process.returncode, 83, process.stderr)
            self.assertFalse(candidate.exists())
            with atomic_files.destination_writer_lease(destination, blocking=False):
                pass
            self.assertEqual(
                atomic_files.recover_publish_temporary_files(
                    destination, min_age_seconds=0
                ),
                (),
            )

    def test_writer_lease_excludes_a_separate_process(self):
        import subprocess
        import sys
        import textwrap
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "video.mp4"
            child = textwrap.dedent("""
                import sys
                from pathlib import Path
                from engines.atomic_files import destination_writer_lease
                try:
                    with destination_writer_lease(Path(sys.argv[1]), blocking=False):
                        print("acquired")
                except BlockingIOError:
                    print("busy")
            """)
            with atomic_files.destination_writer_lease(destination):
                result = subprocess.run(
                    [sys.executable, "-c", child, str(destination)],
                    cwd=os.getcwd(), capture_output=True, text=True, check=False,
                )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.strip(), "busy")

    def test_writer_lease_excludes_second_process_descriptor(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "video.mp4"
            with atomic_files.destination_writer_lease(destination):
                with self.assertRaises(BlockingIOError):
                    with atomic_files.destination_writer_lease(destination, blocking=False):
                        self.fail("second writer unexpectedly acquired the lease")

    def test_recovery_skips_candidates_while_download_lease_is_held(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / "video.mp4"
            candidate = self._candidate(root, destination)
            candidate.write_bytes(b"partial")
            old = candidate.stat().st_mtime - 7200
            os.utime(candidate, (old, old))
            with atomic_files.destination_writer_lease(destination):
                removed = atomic_files.recover_publish_temporary_files(
                    destination, min_age_seconds=60, now=old + 7200
                )
            self.assertEqual(removed, ())
            self.assertTrue(candidate.exists())

    def test_recovery_removes_only_old_regular_uuid_candidates_and_fsyncs_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / "video.mp4"
            old_candidate = self._candidate(root, destination)
            young_candidate = self._candidate(
                root, destination, "abcdefabcdefabcdefabcdefabcdefab"
            )
            unrelated = root / ".video.mp4.not-a-uuid.part"
            old_candidate.write_bytes(b"orphan")
            young_candidate.write_bytes(b"active-looking")
            unrelated.write_bytes(b"unrelated")
            now = max(old_candidate.stat().st_mtime, young_candidate.stat().st_mtime) + 3600
            old = now - 7200
            os.utime(old_candidate, (old, old))
            with patch.object(atomic_files, "_fsync_directory_fd", wraps=atomic_files._fsync_directory_fd) as sync:
                removed = atomic_files.recover_publish_temporary_files(
                    destination, min_age_seconds=1800, now=now
                )
            self.assertEqual(removed, (old_candidate,))
            self.assertFalse(old_candidate.exists())
            self.assertTrue(young_candidate.exists())
            self.assertTrue(unrelated.exists())
            sync.assert_called_once()
            self.assertEqual(sync.call_args.args[1], root)

    def test_recovery_keeps_young_published_alias_if_destination_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / "video.mp4"
            candidate = self._candidate(root, destination)
            candidate.write_bytes(b"published-old-inode")
            os.link(candidate, destination)
            real_stat, real_unlink = os.stat, os.unlink
            real_open, real_write, real_close = os.open, os.write, os.close
            destination_checks = {"count": 0}

            def replace_destination_after_snapshot(path, *args, **kwargs):
                if path == destination.name and kwargs.get("dir_fd") is not None:
                    metadata = real_stat(path, *args, **kwargs)
                    destination_checks["count"] += 1
                    if destination_checks["count"] == 1:
                        directory_fd = kwargs["dir_fd"]
                        real_unlink(path, dir_fd=directory_fd)
                        fd = real_open(
                            path,
                            os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                            0o600,
                            dir_fd=directory_fd,
                        )
                        try:
                            real_write(fd, b"replacement-inode")
                        finally:
                            real_close(fd)
                    return metadata
                return real_stat(path, *args, **kwargs)

            with patch.object(
                atomic_files.os, "stat", side_effect=replace_destination_after_snapshot
            ):
                removed = atomic_files.recover_publish_temporary_files(
                    destination, min_age_seconds=24 * 60 * 60
                )

            self.assertEqual(removed, ())
            self.assertTrue(candidate.exists())
            self.assertEqual(candidate.read_bytes(), b"published-old-inode")
            self.assertEqual(destination.read_bytes(), b"replacement-inode")

    def test_recovery_does_not_follow_or_delete_symlink_candidates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / "video.mp4"
            target = root / "protected.mp4"
            target.write_bytes(b"protected")
            candidate = self._candidate(root, destination)
            try:
                candidate.symlink_to(target)
            except (OSError, NotImplementedError):
                self.skipTest("Symlinks unavailable")
            removed = atomic_files.recover_publish_temporary_files(
                destination, min_age_seconds=0
            )
            self.assertEqual(removed, ())
            self.assertTrue(candidate.is_symlink())
            self.assertEqual(target.read_bytes(), b"protected")

    def test_process_crash_releases_kernel_lease_and_recovery_cleans_orphan(self):
        import subprocess
        import sys
        import textwrap
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / "video.mp4"
            candidate = self._candidate(root, destination)
            child = textwrap.dedent("""
                import os, sys
                from pathlib import Path
                from engines.atomic_files import destination_writer_lease
                destination = Path(sys.argv[1])
                candidate = Path(sys.argv[2])
                with destination_writer_lease(destination):
                    candidate.write_bytes(b"interrupted")
                    os._exit(79)
            """)
            process = subprocess.run(
                [sys.executable, "-c", child, str(destination), str(candidate)],
                cwd=os.getcwd(), capture_output=True, text=True, check=False,
            )
            self.assertEqual(process.returncode, 79, process.stderr)
            self.assertTrue(candidate.exists())
            now = candidate.stat().st_mtime + 3600
            removed = atomic_files.recover_publish_temporary_files(
                destination, min_age_seconds=60, now=now
            )
            self.assertEqual(removed, (candidate,))
            self.assertFalse(candidate.exists())

    def test_two_parallel_recovery_threads_delete_candidate_once(self):
        import threading
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / "video.mp4"
            candidate = self._candidate(root, destination)
            candidate.write_bytes(b"orphan")
            now = candidate.stat().st_mtime + 3600
            barrier = threading.Barrier(3)
            results = []

            def recover():
                barrier.wait()
                results.append(
                    atomic_files.recover_publish_temporary_files(
                        destination, min_age_seconds=60, now=now
                    )
                )

            threads = [threading.Thread(target=recover) for _ in range(2)]
            for thread in threads:
                thread.start()
            barrier.wait()
            for thread in threads:
                thread.join(timeout=10)
            self.assertTrue(all(not thread.is_alive() for thread in threads))
            self.assertEqual(sum(len(result) for result in results), 1)
            self.assertFalse(candidate.exists())

    def test_two_concurrent_recovery_processes_delete_candidate_once(self):
        import subprocess
        import sys
        import textwrap
        import time
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / "video.mp4"
            candidate = self._candidate(root, destination)
            start = root / "start-recovery"
            candidate.write_bytes(b"orphan")
            child = textwrap.dedent("""
                import sys, time
                from pathlib import Path
                from engines.atomic_files import recover_publish_temporary_files
                destination = Path(sys.argv[1])
                start = Path(sys.argv[2])
                while not start.exists():
                    time.sleep(0.005)
                removed = recover_publish_temporary_files(
                    destination, min_age_seconds=0
                )
                print(len(removed))
            """)
            processes = [
                subprocess.Popen(
                    [sys.executable, "-c", child, str(destination), str(start)],
                    cwd=os.getcwd(), stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE, text=True,
                )
                for _ in range(2)
            ]
            time.sleep(0.05)
            start.touch()
            results = [process.communicate(timeout=10) for process in processes]
            self.assertEqual([process.returncode for process in processes], [0, 0])
            self.assertEqual(
                sum(int(stdout.strip()) for stdout, _stderr in results), 1
            )
            self.assertFalse(candidate.exists())

    def test_directory_fsync_error_is_reported_after_recovery_deletion(self):
        import errno
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / "video.mp4"
            candidate = self._candidate(root, destination)
            candidate.write_bytes(b"orphan")
            now = candidate.stat().st_mtime + 3600
            with patch.object(
                atomic_files, "_fsync_directory_fd",
                side_effect=OSError(errno.EIO, "simulated cleanup fsync failure"),
            ):
                with self.assertRaises(OSError):
                    atomic_files.recover_publish_temporary_files(
                        destination, min_age_seconds=60, now=now
                    )
            self.assertFalse(candidate.exists())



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


    def test_recovery_resyncs_destination_after_process_crash_post_replace(self):
        import subprocess
        import sys
        import textwrap

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / ".video.mp4.crash.part"
            destination = root / "video.mp4"
            source.write_bytes(b"new-after-replace")
            destination.write_bytes(b"old-before-replace")
            child = textwrap.dedent("""
                import os, sys
                from pathlib import Path
                from engines import atomic_files
                source = Path(sys.argv[1])
                destination = Path(sys.argv[2])
                def crash_before_directory_sync(_path):
                    os._exit(91)
                atomic_files.fsync_directory = crash_before_directory_sync
                atomic_files.durable_replace(source, destination)
            """)
            process = subprocess.run(
                [sys.executable, "-c", child, str(source), str(destination)],
                cwd=os.getcwd(), capture_output=True, text=True, check=False,
            )
            self.assertEqual(process.returncode, 91, process.stderr)
            self.assertFalse(source.exists())
            self.assertEqual(destination.read_bytes(), b"new-after-replace")

            syncs = []
            real_sync = atomic_files._fsync_directory_fd

            def recording_sync(fd, path):
                syncs.append(path)
                return real_sync(fd, path)

            with patch.object(
                atomic_files, "_fsync_directory_fd", side_effect=recording_sync
            ):
                self.assertEqual(
                    atomic_files.recover_publish_temporary_files(
                        destination, min_age_seconds=24 * 60 * 60
                    ),
                    (),
                )

            # One sync makes the persistent lease durable; the second repairs
            # the publication directory entry left by the interrupted replace.
            self.assertEqual(syncs, [root, root])
            self.assertEqual(destination.read_bytes(), b"new-after-replace")

    def test_durable_replace_rejects_destination_inode_swap_before_replace(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / ".out.tmp"
            destination = root / "out.mp4"
            replacement = root / ".replacement"
            source.write_bytes(b"new")
            destination.write_bytes(b"original")
            original = os.lstat(destination)
            expected_identity = (
                original.st_dev,
                original.st_ino,
                getattr(
                    original,
                    "st_ctime_ns",
                    int(original.st_ctime * 1_000_000_000),
                ),
                original.st_size,
            )
            replacement.write_bytes(b"racer")
            os.replace(replacement, destination)

            with patch("engines.atomic_files._renameat_replace") as publish:
                with self.assertRaises(FileExistsError):
                    atomic_files.durable_replace(
                        source,
                        destination,
                        expected_destination_identity=expected_identity,
                    )
                publish.assert_not_called()

            self.assertTrue(source.exists())
            self.assertEqual(source.read_bytes(), b"new")
            self.assertEqual(destination.read_bytes(), b"racer")

    def test_noncooperating_swap_after_identity_check_is_not_atomic_cas(self):
        """Document the unavoidable gap: identity check and renameat are separate syscalls."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / ".out.tmp"
            destination = root / "out.mp4"
            replacement = root / ".racer"
            source.write_bytes(b"our-payload")
            destination.write_bytes(b"expected-original")
            original = os.lstat(destination)
            expected_identity = (
                original.st_dev,
                original.st_ino,
                getattr(original, "st_ctime_ns", int(original.st_ctime * 1_000_000_000)),
                original.st_size,
            )
            real_identity_at = atomic_files._entry_identity_at
            swapped = {"done": False}

            def swap_after_identity_snapshot(directory_fd, name):
                identity = real_identity_at(directory_fd, name)
                if name == b"out.mp4" and not swapped["done"]:
                    swapped["done"] = True
                    replacement.write_bytes(b"noncooperating-racer")
                    os.replace(replacement, destination)
                return identity

            with patch(
                "engines.atomic_files._entry_identity_at",
                side_effect=swap_after_identity_snapshot,
            ):
                atomic_files.durable_replace(
                    source,
                    destination,
                    expected_destination_identity=expected_identity,
                )

            # The check observed the expected inode, but a non-cooperating
            # writer replaced the directory entry before renameat. The syscall
            # is atomic as a rename, not conditional on the checked inode.
            self.assertTrue(swapped["done"])
            self.assertEqual(destination.read_bytes(), b"our-payload")
            self.assertFalse(source.exists())

    def test_replace_failure_preserves_source_and_previous_destination(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, destination = root / ".out.tmp", root / "out.mp4"
            source.write_bytes(b"new")
            destination.write_bytes(b"previous")
            with patch(
                "engines.atomic_files._renameat_replace",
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


    def test_recovery_crash_before_unlink_and_around_directory_fsync_is_idempotent(self):
        import subprocess
        import sys
        import textwrap

        child = textwrap.dedent("""
            import os, sys
            from pathlib import Path
            from engines import atomic_files
            destination = Path(sys.argv[1])
            stage = sys.argv[2]
            real_sync = atomic_files._fsync_directory_fd
            if stage == "before_unlink":
                def crash_before_unlink(path, *args, **kwargs):
                    os._exit(81)
                atomic_files.os.unlink = crash_before_unlink
            elif stage == "before_fsync":
                calls = {"count": 0}
                def crash_before_fsync(fd, path):
                    calls["count"] += 1
                    if calls["count"] == 2:
                        os._exit(82)
                    return real_sync(fd, path)
                atomic_files._fsync_directory_fd = crash_before_fsync
            elif stage == "after_fsync":
                calls = {"count": 0}
                def crash_after_fsync(fd, path):
                    calls["count"] += 1
                    result = real_sync(fd, path)
                    if calls["count"] == 2:
                        os._exit(83)
                    return result
                atomic_files._fsync_directory_fd = crash_after_fsync
            atomic_files.recover_publish_temporary_files(
                destination, min_age_seconds=0
            )
        """)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / "video.mp4"
            for stage, exit_code in (
                ("before_unlink", 81),
                ("before_fsync", 82),
                ("after_fsync", 83),
            ):
                with self.subTest(stage=stage):
                    candidate = self._candidate(root, destination)
                    candidate.write_bytes(b"orphan-" + stage.encode("ascii"))
                    process = subprocess.run(
                        [sys.executable, "-c", child, str(destination), stage],
                        cwd=os.getcwd(), capture_output=True, text=True, check=False,
                    )
                    self.assertEqual(process.returncode, exit_code, process.stderr)
                    if stage == "before_unlink":
                        self.assertTrue(candidate.exists())
                        removed = atomic_files.recover_publish_temporary_files(
                            destination, min_age_seconds=0
                        )
                        self.assertEqual(removed, (candidate,))
                    else:
                        self.assertFalse(candidate.exists())
                        self.assertEqual(
                            atomic_files.recover_publish_temporary_files(
                                destination, min_age_seconds=0
                            ),
                            (),
                        )
                    with atomic_files.destination_writer_lease(
                        destination, blocking=False
                    ):
                        pass


    def test_recovery_candidate_close_error_still_fsyncs_unlink_and_propagates(self):
        import errno
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / "video.mp4"
            candidate = self._candidate(root, destination)
            candidate.write_bytes(b"orphan")
            now = candidate.stat().st_mtime + 3600
            real_open, real_close = os.open, os.close
            candidate_fd = {"value": None}
            sync_calls = []
            real_sync = atomic_files._fsync_directory_fd

            def recording_open(path, flags, *args, **kwargs):
                fd = real_open(path, flags, *args, **kwargs)
                if path == candidate.name and kwargs.get("dir_fd") is not None:
                    candidate_fd["value"] = fd
                return fd

            def close_candidate_then_fail(fd):
                real_close(fd)
                if fd == candidate_fd["value"]:
                    raise OSError(errno.EIO, "candidate close failed")

            def recording_sync(fd, path):
                sync_calls.append(path)
                return real_sync(fd, path)

            with patch.object(atomic_files.os, "open", side_effect=recording_open), patch.object(
                atomic_files.os, "close", side_effect=close_candidate_then_fail
            ), patch.object(
                atomic_files, "_fsync_directory_fd", side_effect=recording_sync
            ):
                with self.assertRaisesRegex(OSError, "candidate close failed"):
                    atomic_files.recover_publish_temporary_files(
                        destination, min_age_seconds=0, now=now
                    )
            self.assertFalse(candidate.exists())
            self.assertEqual(len(sync_calls), 1)

    def test_recovery_unlink_error_remains_primary_when_candidate_close_fails(self):
        import errno
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / "video.mp4"
            candidate = self._candidate(root, destination)
            candidate.write_bytes(b"orphan")
            real_open, real_close = os.open, os.close
            candidate_fd = {"value": None}

            def recording_open(path, flags, *args, **kwargs):
                fd = real_open(path, flags, *args, **kwargs)
                if path == candidate.name and kwargs.get("dir_fd") is not None:
                    candidate_fd["value"] = fd
                return fd

            def close_candidate_then_fail(fd):
                real_close(fd)
                if fd == candidate_fd["value"]:
                    raise OSError(errno.EIO, "secondary close failure")

            with patch.object(atomic_files.os, "open", side_effect=recording_open), patch.object(
                atomic_files.os, "close", side_effect=close_candidate_then_fail
            ), patch.object(
                atomic_files.os, "unlink",
                side_effect=PermissionError(errno.EACCES, "primary unlink failure"),
            ):
                with self.assertRaises(PermissionError) as caught:
                    atomic_files.recover_publish_temporary_files(
                        destination, min_age_seconds=0
                    )
            self.assertEqual(caught.exception.errno, errno.EACCES)
            self.assertTrue(candidate.exists())

    def test_file_fsync_error_is_not_masked_by_close_error(self):
        import errno
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.bin"
            source.write_bytes(b"payload")
            real_close = os.close

            def close_then_fail(fd):
                real_close(fd)
                raise OSError(errno.EBADF, "secondary close failure")

            with patch.object(atomic_files.os, "fsync", side_effect=OSError(errno.EIO, "primary fsync failure")), patch.object(
                atomic_files.os, "close", side_effect=close_then_fail
            ):
                with self.assertRaisesRegex(OSError, "primary fsync failure") as caught:
                    atomic_files.fsync_file(source)
            self.assertEqual(caught.exception.errno, errno.EIO)

    def test_directory_fsync_error_is_not_masked_by_close_error(self):
        import errno
        with tempfile.TemporaryDirectory() as directory:
            real_close = os.close

            def close_then_fail(fd):
                real_close(fd)
                raise OSError(errno.EBADF, "secondary close failure")

            with patch.object(atomic_files.os, "fsync", side_effect=OSError(errno.EIO, "primary directory fsync failure")), patch.object(
                atomic_files.os, "close", side_effect=close_then_fail
            ):
                with self.assertRaisesRegex(OSError, "primary directory fsync failure") as caught:
                    atomic_files.fsync_directory(directory)
            self.assertEqual(caught.exception.errno, errno.EIO)

    def test_android_bionic_missing_dir_fd_unlink_fails_recovery_closed(self):
        import errno
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "video.mp4"
            with patch.object(atomic_files, "_SUPPORTS_DIR_FD_UNLINK", False):
                with self.assertRaises(OSError) as caught:
                    atomic_files.recover_publish_temporary_files(
                        destination, min_age_seconds=0
                    )
            self.assertEqual(caught.exception.errno, errno.ENOTSUP)

    def test_android_bionic_missing_fd_listdir_fails_recovery_closed(self):
        import errno
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "video.mp4"
            with patch.object(atomic_files, "_SUPPORTS_FD_LISTDIR", False):
                with self.assertRaises(OSError) as caught:
                    atomic_files.recover_publish_temporary_files(
                        destination, min_age_seconds=0
                    )
            self.assertEqual(caught.exception.errno, errno.ENOTSUP)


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


    def test_recovery_directory_sync_failure_is_retryable_and_idempotent(self):
        import errno
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / "video.mp4"
            candidate = self._candidate(root, destination)
            candidate.write_bytes(b"orphan")
            now = candidate.stat().st_mtime + 3600
            events = []
            real_unlink = os.unlink
            real_sync = atomic_files._fsync_directory_fd
            sync_count = {"value": 0}

            def record_unlink(path, *args, **kwargs):
                events.append("unlink")
                return real_unlink(path, *args, **kwargs)

            def fail_recovery_sync(fd, path):
                sync_count["value"] += 1
                events.append("directory-fsync")
                if sync_count["value"] == 2:
                    raise OSError(errno.EIO, "simulated power-loss durability failure")
                return real_sync(fd, path)

            with patch.object(atomic_files.os, "unlink", side_effect=record_unlink), patch.object(
                atomic_files, "_fsync_directory_fd", side_effect=fail_recovery_sync
            ):
                with self.assertRaisesRegex(OSError, "simulated power-loss durability failure"):
                    atomic_files.recover_publish_temporary_files(
                        destination, min_age_seconds=0, now=now
                    )
            self.assertEqual(events, ["directory-fsync", "unlink", "directory-fsync"])
            self.assertFalse(candidate.exists())
            self.assertEqual(
                atomic_files.recover_publish_temporary_files(
                    destination, min_age_seconds=0, now=now
                ),
                (),
            )


    def test_recovery_sync_failure_keeps_unlink_error_as_cause(self):
        import errno

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / "video.mp4"
            first = root / f".{destination.name}.{'1' * 32}.part"
            second = root / f".{destination.name}.{'2' * 32}.part"
            first.write_bytes(b"first-orphan")
            second.write_bytes(b"second-orphan")
            now = max(first.stat().st_mtime, second.stat().st_mtime) + 3600
            unlink_error = OSError(errno.EACCES, "simulated second unlink failure")
            real_unlink = os.unlink
            real_sync = atomic_files._fsync_directory_fd
            sync_count = {"value": 0}

            def controlled_unlink(name, *args, **kwargs):
                if name == second.name:
                    raise unlink_error
                return real_unlink(name, *args, **kwargs)

            def fail_post_cleanup_sync(fd, path):
                sync_count["value"] += 1
                if sync_count["value"] == 2:
                    raise OSError(errno.EIO, "simulated recovery directory fsync failure")
                return real_sync(fd, path)

            with patch.object(atomic_files.os, "listdir", return_value=[first.name, second.name]), patch.object(
                atomic_files.os, "unlink", side_effect=controlled_unlink
            ), patch.object(
                atomic_files, "_fsync_directory_fd", side_effect=fail_post_cleanup_sync
            ):
                with self.assertRaises(OSError) as caught:
                    atomic_files.recover_publish_temporary_files(
                        destination, min_age_seconds=0, now=now
                    )

            self.assertEqual(caught.exception.errno, errno.EIO)
            self.assertIs(caught.exception.__cause__, unlink_error)
            self.assertFalse(first.exists())
            self.assertTrue(second.exists())


    def test_writer_lease_close_errors_after_successful_body_do_not_mask_commit(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "video.mp4"
            real_close = os.close
            closed = []

            def close_then_report_error(fd):
                real_close(fd)
                closed.append(fd)
                raise OSError(errno.EBADF, "simulated close diagnostic")

            with patch.object(atomic_files.os, "close", side_effect=close_then_report_error):
                with atomic_files.destination_writer_lease(destination):
                    destination.write_bytes(b"committed")

            self.assertEqual(destination.read_bytes(), b"committed")
            self.assertEqual(len(closed), 2)

    def test_writer_lease_close_errors_do_not_mask_primary_body_exception(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "video.mp4"
            real_close = os.close
            closed = []

            def close_then_report_error(fd):
                real_close(fd)
                closed.append(fd)
                raise OSError(errno.EBADF, "secondary close diagnostic")

            with patch.object(atomic_files.os, "close", side_effect=close_then_report_error):
                with self.assertRaisesRegex(RuntimeError, "primary operation failure"):
                    with atomic_files.destination_writer_lease(destination):
                        raise RuntimeError("primary operation failure")

            self.assertEqual(len(closed), 2)

    def test_linkat_missing_native_symbols_fails_closed_without_creating_destination(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, destination = root / ".video.part", root / "video.mp4"
            source.write_bytes(b"payload")
            directory_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
            try:
                with patch("engines.atomic_files.ctypes.CDLL", return_value=SimpleNamespace()):
                    with self.assertRaises(OSError) as caught:
                        atomic_files.linkat_without_overwrite(
                            directory_fd, source.name, destination.name
                        )
                self.assertEqual(caught.exception.errno, errno.ENOSYS)
            finally:
                os.close(directory_fd)
            self.assertTrue(source.exists())
            self.assertFalse(destination.exists())

if __name__ == "__main__":
    unittest.main()
