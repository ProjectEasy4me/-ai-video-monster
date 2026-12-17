"""Independent durability and failure-injection tests for writer leases."""
import errno
import os
import signal
import select
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from engines import atomic_files


class WriterLeaseDurabilityTests(unittest.TestCase):
    def test_new_lock_inode_and_directory_are_synced_before_flock(self):
        if not hasattr(os, "O_DIRECTORY") or not hasattr(os, "O_NOFOLLOW"):
            self.skipTest("descriptor-relative no-follow directories unavailable")
        events = []
        real_flock = atomic_files.fcntl.flock

        def record_file_sync(fd):
            events.append("lock-file-fsync")

        def record_directory_sync(fd, path):
            events.append("directory-fsync")
            return True

        def record_flock(fd, operation):
            events.append("flock")
            return real_flock(fd, operation)

        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "render.mp4"
            with patch.object(atomic_files, "_fsync_fd", side_effect=record_file_sync), patch.object(
                atomic_files, "_fsync_directory_fd", side_effect=record_directory_sync
            ), patch.object(atomic_files.fcntl, "flock", side_effect=record_flock):
                with atomic_files.destination_writer_lease(destination):
                    events.append("yield")
        self.assertEqual(
            events,
            ["lock-file-fsync", "directory-fsync", "flock", "yield", "flock"],
        )

    def test_unsupported_directory_fsync_fails_closed_before_flock(self):
        if not hasattr(os, "O_DIRECTORY") or not hasattr(os, "O_NOFOLLOW"):
            self.skipTest("descriptor-relative no-follow directories unavailable")
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "render.mp4"
            with patch.object(atomic_files, "_fsync_directory_fd", return_value=False), patch.object(
                atomic_files.fcntl, "flock"
            ) as flock:
                with self.assertRaises(OSError) as caught:
                    with atomic_files.destination_writer_lease(destination):
                        self.fail("lease must not be yielded")
            self.assertEqual(caught.exception.errno, getattr(errno, "ENOTSUP", errno.EIO))
            flock.assert_not_called()
            lock = Path(directory) / ".render.mp4.avm-writer.lock"
            self.assertTrue(lock.exists())
            self.assertEqual(os.stat(lock).st_mode & 0o077, 0)

    def test_directory_fsync_exception_prevents_writer_lease_acquisition(self):
        if not hasattr(os, "O_DIRECTORY") or not hasattr(os, "O_NOFOLLOW"):
            self.skipTest("descriptor-relative no-follow directories unavailable")
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "render.mp4"
            failure = OSError(errno.EIO, "simulated writer-lock directory fsync failure")
            with patch.object(
                atomic_files, "_fsync_directory_fd", side_effect=failure
            ), patch.object(atomic_files.fcntl, "flock") as flock:
                with self.assertRaises(OSError) as caught:
                    with atomic_files.destination_writer_lease(destination):
                        self.fail("lease must not be yielded without directory durability")
            self.assertIs(caught.exception, failure)
            flock.assert_not_called()
            lock_path = Path(directory) / ".render.mp4.avm-writer.lock"
            self.assertTrue(lock_path.is_file())
            self.assertEqual(lock_path.stat().st_mode & 0o777, 0o600)


    def test_existing_lock_is_resynced_before_acquisition(self):
        if not hasattr(os, "O_DIRECTORY") or not hasattr(os, "O_NOFOLLOW"):
            self.skipTest("descriptor-relative no-follow directories unavailable")
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "render.mp4"
            with atomic_files.destination_writer_lease(destination):
                pass
            events = []
            real_fsync = atomic_files._fsync_fd
            real_directory_fsync = atomic_files._fsync_directory_fd

            def record_file_sync(fd):
                events.append("file")
                return real_fsync(fd)

            def record_directory_sync(fd, path):
                events.append("directory")
                return real_directory_fsync(fd, path)

            with patch.object(atomic_files, "_fsync_fd", side_effect=record_file_sync), patch.object(
                atomic_files, "_fsync_directory_fd", side_effect=record_directory_sync
            ):
                with atomic_files.destination_writer_lease(destination):
                    self.assertEqual(events, ["file", "directory"])

    def test_fchmod_failure_propagates_without_acquiring_flock(self):
        if not hasattr(os, "O_DIRECTORY") or not hasattr(os, "O_NOFOLLOW"):
            self.skipTest("descriptor-relative no-follow directories unavailable")
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "render.mp4"
            failure = OSError(errno.EIO, "simulated fchmod failure")
            with patch.object(atomic_files.os, "fchmod", side_effect=failure), patch.object(
                atomic_files.fcntl, "flock"
            ) as flock:
                with self.assertRaises(OSError) as caught:
                    with atomic_files.destination_writer_lease(destination):
                        self.fail("lease must not be yielded")
            self.assertIs(caught.exception, failure)
            flock.assert_not_called()

    def test_lock_file_fsync_failure_propagates_without_acquiring_flock(self):
        if not hasattr(os, "O_DIRECTORY") or not hasattr(os, "O_NOFOLLOW"):
            self.skipTest("descriptor-relative no-follow directories unavailable")
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "render.mp4"
            failure = OSError(errno.EIO, "simulated lock fsync failure")
            with patch.object(atomic_files, "_fsync_fd", side_effect=failure), patch.object(
                atomic_files.fcntl, "flock"
            ) as flock:
                with self.assertRaises(OSError) as caught:
                    with atomic_files.destination_writer_lease(destination):
                        self.fail("lease must not be yielded")
            self.assertIs(caught.exception, failure)
            flock.assert_not_called()

    def test_flock_failure_propagates_and_descriptors_are_closed(self):
        if not hasattr(os, "O_DIRECTORY") or not hasattr(os, "O_NOFOLLOW"):
            self.skipTest("descriptor-relative no-follow directories unavailable")
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "render.mp4"
            failure = OSError(errno.EIO, "simulated flock failure")
            real_close = os.close
            closed = []

            def recording_close(fd):
                closed.append(fd)
                return real_close(fd)

            with patch.object(atomic_files.fcntl, "flock", side_effect=failure), patch.object(
                atomic_files.os, "close", side_effect=recording_close
            ):
                with self.assertRaises(OSError) as caught:
                    with atomic_files.destination_writer_lease(destination):
                        self.fail("lease must not be yielded")
            self.assertIs(caught.exception, failure)
            self.assertEqual(len(closed), 2)

    def test_close_failure_does_not_mask_body_exception_and_closes_other_fd(self):
        if not hasattr(os, "O_DIRECTORY") or not hasattr(os, "O_NOFOLLOW"):
            self.skipTest("descriptor-relative no-follow directories unavailable")
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "render.mp4"
            real_close = os.close
            calls = []

            def close_then_fail(fd):
                calls.append(fd)
                real_close(fd)
                if len(calls) == 1:
                    raise OSError(errno.EIO, "simulated close failure")

            primary = RuntimeError("primary operation failure")
            with patch.object(atomic_files.os, "close", side_effect=close_then_fail):
                with self.assertRaises(RuntimeError) as caught:
                    with atomic_files.destination_writer_lease(destination):
                        raise primary
            self.assertIs(caught.exception, primary)
            self.assertEqual(len(calls), 2)

    def test_close_failure_after_successful_body_is_logged_without_false_failure(self):
        if not hasattr(os, "O_DIRECTORY") or not hasattr(os, "O_NOFOLLOW"):
            self.skipTest("descriptor-relative no-follow directories unavailable")
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "render.mp4"
            real_close = os.close
            calls = []

            def close_then_fail(fd):
                calls.append(fd)
                real_close(fd)
                if len(calls) == 1:
                    raise OSError(errno.EIO, "simulated close failure")

            with self.assertLogs("engines.atomic_files", level="WARNING") as captured:
                with patch.object(atomic_files.os, "close", side_effect=close_then_fail):
                    with atomic_files.destination_writer_lease(destination):
                        pass
            self.assertEqual(len(calls), 2)
            self.assertTrue(any("operation completed" in line for line in captured.output))


    def test_unlock_failure_after_successful_body_is_logged_and_kernel_releases_lease(self):
        if not hasattr(os, "O_DIRECTORY") or not hasattr(os, "O_NOFOLLOW"):
            self.skipTest("descriptor-relative no-follow directories unavailable")
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "render.mp4"
            real_flock = atomic_files.fcntl.flock

            def acquire_then_fail_unlock(fd, operation):
                if operation & atomic_files.fcntl.LOCK_UN:
                    raise OSError(errno.EIO, "simulated unlock failure")
                return real_flock(fd, operation)

            with self.assertLogs("engines.atomic_files", level="WARNING") as captured:
                with patch.object(atomic_files.fcntl, "flock", side_effect=acquire_then_fail_unlock):
                    with atomic_files.destination_writer_lease(destination):
                        pass
            self.assertTrue(any("operation completed" in line for line in captured.output))
            with atomic_files.destination_writer_lease(destination, blocking=False):
                pass

    def test_unlock_failure_does_not_mask_body_exception(self):
        if not hasattr(os, "O_DIRECTORY") or not hasattr(os, "O_NOFOLLOW"):
            self.skipTest("descriptor-relative no-follow directories unavailable")
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "render.mp4"
            real_flock = atomic_files.fcntl.flock
            primary = RuntimeError("primary body failure")

            def acquire_then_fail_unlock(fd, operation):
                if operation & atomic_files.fcntl.LOCK_UN:
                    raise OSError(errno.EIO, "secondary unlock failure")
                return real_flock(fd, operation)

            with patch.object(atomic_files.fcntl, "flock", side_effect=acquire_then_fail_unlock):
                with self.assertRaises(RuntimeError) as caught:
                    with atomic_files.destination_writer_lease(destination):
                        raise primary
            self.assertIs(caught.exception, primary)
            with atomic_files.destination_writer_lease(destination, blocking=False):
                pass


    def test_process_exit_releases_kernel_writer_lease_without_context_cleanup(self):
        if not hasattr(os, "O_DIRECTORY") or not hasattr(os, "O_NOFOLLOW"):
            self.skipTest("descriptor-relative no-follow directories unavailable")
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "render.mp4"
            repository_root = Path(__file__).resolve().parents[1]
            child_script = (
                "import os, sys\n"
                "from pathlib import Path\n"
                "from engines.atomic_files import destination_writer_lease\n"
                "with destination_writer_lease(Path(sys.argv[1])):\n"
                "    print('LEASE_HELD', flush=True)\n"
                "    os._exit(23)\n"
            )
            process = subprocess.Popen(
                [sys.executable, "-c", child_script, str(destination)],
                cwd=repository_root,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                stdout, stderr = process.communicate(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                stdout, stderr = process.communicate()
                self.fail(f"child process did not exit after releasing its lease: {stderr}")
            self.assertEqual(stdout, "LEASE_HELD\n", stderr)
            self.assertEqual(process.returncode, 23, stderr)

            lock_path = Path(directory) / ".render.mp4.avm-writer.lock"
            self.assertTrue(lock_path.is_file())
            with atomic_files.destination_writer_lease(destination, blocking=False):
                pass


    def test_lock_path_swap_during_flock_fails_closed(self):
        if not hasattr(os, "O_DIRECTORY") or not hasattr(os, "O_NOFOLLOW"):
            self.skipTest("descriptor-relative no-follow directories unavailable")
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "render.mp4"
            lock_path = Path(directory) / ".render.mp4.avm-writer.lock"
            replacement = Path(directory) / "replacement.lock"
            replacement.write_bytes(b"replacement-lock")
            replacement.chmod(0o600)
            real_flock = atomic_files.fcntl.flock
            swapped = {"done": False}

            def swap_lock_path_after_acquire(fd, operation):
                result = real_flock(fd, operation)
                if operation & atomic_files.fcntl.LOCK_EX and not swapped["done"]:
                    os.replace(replacement, lock_path)
                    swapped["done"] = True
                return result

            with patch.object(
                atomic_files.fcntl, "flock", side_effect=swap_lock_path_after_acquire
            ):
                with self.assertRaises(OSError) as caught:
                    with atomic_files.destination_writer_lease(destination):
                        self.fail("a replaced lock pathname must never yield a lease")

            self.assertEqual(caught.exception.errno, getattr(errno, "ESTALE", errno.EIO))
            self.assertTrue(swapped["done"])
            self.assertEqual(lock_path.read_bytes(), b"replacement-lock")


    def test_writer_lease_released_after_abrupt_process_exit(self):
        if not hasattr(os, "O_DIRECTORY") or not hasattr(os, "O_NOFOLLOW"):
            self.skipTest("descriptor-relative no-follow directories unavailable")
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "render.mp4"
            child = (
                "import os, sys; "
                "from pathlib import Path; "
                "from engines.atomic_files import destination_writer_lease; "
                "path = Path(sys.argv[1]); "
                "lease = destination_writer_lease(path); "
                "directory_fd = lease.__enter__(); "
                "lock = path.parent / f'.{path.name}.avm-writer.lock'; "
                "metadata = lock.stat(); "
                "print(f'{metadata.st_dev} {metadata.st_ino}', flush=True); "
                "os._exit(73)"
            )
            result = subprocess.run(
                [sys.executable, "-c", child, str(destination)],
                cwd=Path(__file__).resolve().parents[1],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
                timeout=15,
            )
            self.assertEqual(result.returncode, 73)
            device, inode = result.stdout.decode().strip().split()
            lock_path = Path(directory) / ".render.mp4.avm-writer.lock"
            self.assertTrue(lock_path.is_file())
            original_identity = (int(device), int(inode))
            self.assertEqual(
                (lock_path.stat().st_dev, lock_path.stat().st_ino), original_identity
            )
            # The same persistent lock inode remains after the kernel releases
            # the child's flock automatically on process exit.
            with atomic_files.destination_writer_lease(destination, blocking=False):
                self.assertEqual(
                    (lock_path.stat().st_dev, lock_path.stat().st_ino), original_identity
                )


    def test_sigkill_releases_lease_for_multiple_waiters_and_preserves_lock_inode(self):
        if os.name != "posix" or not hasattr(os, "O_DIRECTORY") or not hasattr(os, "O_NOFOLLOW"):
            self.skipTest("POSIX descriptor-relative no-follow directories unavailable")
        if not hasattr(signal, "SIGKILL") or not hasattr(signal, "pause"):
            self.skipTest("SIGKILL or signal.pause is unavailable on this platform")
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "render.mp4"
            repository_root = Path(__file__).resolve().parents[1]
            holder_script = (
                "import os, signal, sys\n"
                "from pathlib import Path\n"
                "from engines.atomic_files import destination_writer_lease\n"
                "with destination_writer_lease(Path(sys.argv[1])):\n"
                "    print('HELD', flush=True)\n"
                "    while True: signal.pause()\n"
            )
            waiter_script = (
                "import sys\n"
                "from pathlib import Path\n"
                "import engines.atomic_files as atomic_files\n"
                "real_flock = atomic_files.fcntl.flock\n"
                "def announce_wait(fd, operation):\n"
                "    if operation & atomic_files.fcntl.LOCK_EX and not operation & atomic_files.fcntl.LOCK_NB:\n"
                "        print('QUEUED', flush=True)\n"
                "    return real_flock(fd, operation)\n"
                "atomic_files.fcntl.flock = announce_wait\n"
                "path = Path(sys.argv[1])\n"
                "print('WAITING', flush=True)\n"
                "try:\n"
                "    with atomic_files.destination_writer_lease(path, blocking=False):\n"
                "        raise SystemExit('unexpectedly acquired held lease')\n"
                "except BlockingIOError:\n"
                "    print('BLOCKED', flush=True)\n"
                "with atomic_files.destination_writer_lease(path, blocking=True):\n"
                "    print('ACQUIRED', flush=True)\n"
            )
            holder = subprocess.Popen(
                [sys.executable, "-c", holder_script, str(destination)],
                cwd=repository_root, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True,
            )
            waiters = []

            def read_line_with_timeout(process, timeout=10):
                deadline = time.monotonic() + timeout
                line = bytearray()
                fd = process.stdout.fileno()
                while True:
                    remaining = deadline - time.monotonic()
                    ready, _, _ = select.select([fd], [], [], max(0.0, remaining))
                    self.assertTrue(
                        ready,
                        f"child did not produce its next handshake line within {timeout}s "
                        f"(returncode={process.poll()})",
                    )
                    chunk = os.read(fd, 1)
                    if not chunk:
                        return line.decode(errors="replace").strip()
                    if chunk == b"\n":
                        return line.decode(errors="replace").strip()
                    line.extend(chunk)

            try:
                self.assertEqual(read_line_with_timeout(holder), "HELD")
                lock_path = Path(directory) / ".render.mp4.avm-writer.lock"
                self.assertTrue(lock_path.is_file())
                original_identity = (lock_path.stat().st_dev, lock_path.stat().st_ino)
                for _ in range(3):
                    waiter = subprocess.Popen(
                        [sys.executable, "-c", waiter_script, str(destination)],
                        cwd=repository_root, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                        text=True,
                    )
                    waiters.append(waiter)
                    self.assertEqual(read_line_with_timeout(waiter), "WAITING")
                    self.assertEqual(read_line_with_timeout(waiter), "BLOCKED")
                    self.assertEqual(read_line_with_timeout(waiter), "QUEUED")
                holder.send_signal(signal.SIGKILL)
                self.assertEqual(holder.wait(timeout=10), -signal.SIGKILL)
                for waiter in waiters:
                    waiter_stdout, waiter_stderr = waiter.communicate(timeout=20)
                    self.assertEqual(waiter.returncode, 0, waiter_stderr)
                    self.assertEqual(waiter_stdout.strip(), "ACQUIRED")
                    self.assertEqual(
                        (lock_path.stat().st_dev, lock_path.stat().st_ino),
                        original_identity,
                    )
                with atomic_files.destination_writer_lease(destination, blocking=False):
                    self.assertEqual(
                        (lock_path.stat().st_dev, lock_path.stat().st_ino),
                        original_identity,
                    )
            finally:
                for process in (holder, *waiters):
                    if process.poll() is None:
                        try:
                            process.kill()
                        except ProcessLookupError:
                            pass
                        process.wait(timeout=5)
                    for stream in (process.stdout, process.stderr):
                        if stream is not None and not stream.closed:
                            stream.close()


    def test_waiter_on_replaced_lock_inode_fails_closed_after_competing_reacquisition(self):
        if os.name != "posix" or not hasattr(signal, "SIGKILL") or not hasattr(signal, "pause"):
            self.skipTest("POSIX SIGKILL/flock process semantics unavailable")
        if not hasattr(os, "O_DIRECTORY") or not hasattr(os, "O_NOFOLLOW"):
            self.skipTest("descriptor-relative no-follow directories unavailable")
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "render.mp4"
            lock_path = Path(directory) / ".render.mp4.avm-writer.lock"
            replacement = Path(directory) / "replacement.lock"
            replacement.write_bytes(b"replacement")
            replacement.chmod(0o600)
            repository_root = Path(__file__).resolve().parents[1]
            holder_script = (
                "import signal, sys\n"
                "from pathlib import Path\n"
                "from engines.atomic_files import destination_writer_lease\n"
                "with destination_writer_lease(Path(sys.argv[1])):\n"
                "    print('HELD', flush=True)\n"
                "    while True: signal.pause()\n"
            )
            waiter_script = (
                "import errno, sys\n"
                "from pathlib import Path\n"
                "import engines.atomic_files as atomic_files\n"
                "real_flock = atomic_files.fcntl.flock\n"
                "def announce_wait(fd, operation):\n"
                "    if operation & atomic_files.fcntl.LOCK_EX and not operation & atomic_files.fcntl.LOCK_NB:\n"
                "        print('WAITING', flush=True)\n"
                "    return real_flock(fd, operation)\n"
                "atomic_files.fcntl.flock = announce_wait\n"
                "try:\n"
                "    with atomic_files.destination_writer_lease(Path(sys.argv[1])):\n"
                "        print('UNEXPECTED_LEASE', flush=True)\n"
                "except OSError as error:\n"
                "    if error.errno != getattr(errno, 'ESTALE', errno.EIO): raise\n"
                "    print('STALE_REJECTED', flush=True)\n"
            )
            holder = subprocess.Popen(
                [sys.executable, "-c", holder_script, str(destination)],
                cwd=repository_root, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True,
            )
            waiter = None

            def read_line_with_timeout(process, timeout=10):
                deadline = time.monotonic() + timeout
                line = bytearray()
                fd = process.stdout.fileno()
                while True:
                    remaining = deadline - time.monotonic()
                    ready, _, _ = select.select([fd], [], [], max(0.0, remaining))
                    self.assertTrue(
                        ready,
                        f"child handshake timed out (returncode={process.poll()})",
                    )
                    chunk = os.read(fd, 1)
                    if not chunk:
                        return line.decode(errors="replace").strip()
                    if chunk == b"\n":
                        return line.decode(errors="replace").strip()
                    line.extend(chunk)

            try:
                self.assertEqual(read_line_with_timeout(holder), "HELD")
                waiter = subprocess.Popen(
                    [sys.executable, "-c", waiter_script, str(destination)],
                    cwd=repository_root, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                    text=True,
                )
                self.assertEqual(read_line_with_timeout(waiter), "WAITING")
                # Exchange the persistent pathname while the waiter is queued
                # on the old inode. Once the holder exits, that waiter must
                # reject the stale inode rather than enter the critical section.
                os.replace(replacement, lock_path)
                replacement_identity = (lock_path.stat().st_dev, lock_path.stat().st_ino)
                holder.send_signal(signal.SIGKILL)
                self.assertEqual(holder.wait(timeout=10), -signal.SIGKILL)
                waiter_stdout, waiter_stderr = waiter.communicate(timeout=15)
                self.assertEqual(waiter.returncode, 0, waiter_stderr)
                self.assertEqual(waiter_stdout.strip().splitlines(), ["WAITING", "STALE_REJECTED"])
                with atomic_files.destination_writer_lease(destination, blocking=False):
                    self.assertEqual(
                        (lock_path.stat().st_dev, lock_path.stat().st_ino),
                        replacement_identity,
                    )
            finally:
                for process in (holder, waiter):
                    if process is not None:
                        if process.poll() is None:
                            try:
                                process.kill()
                            except ProcessLookupError:
                                pass
                            process.wait(timeout=5)
                        for stream in (process.stdout, process.stderr):
                            if stream is not None and not stream.closed:
                                stream.close()


if __name__ == "__main__":
    unittest.main()
