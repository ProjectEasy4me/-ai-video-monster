import asyncio
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from engines import database, atomic_files
from engines.delivery_worker import DeliveryWorker, compress_for_delivery, _delivery_retry_delay


class DeliveryRetryDelayTests(unittest.TestCase):
    def test_retry_delay_increases_gently_and_caps_at_one_minute(self):
        self.assertEqual(
            [_delivery_retry_delay(attempt) for attempt in (1, 2, 3, 4, 5, 6, 10)],
            [10, 20, 30, 40, 50, 60, 60],
        )

    def test_retry_delay_rejects_invalid_attempt_counts(self):
        for attempts in (0, -1, True, 1.5, "2", None):
            with self.subTest(attempts=attempts):
                with self.assertRaises(ValueError):
                    _delivery_retry_delay(attempts)


class DeliveryWorkerCancellationLeaseTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.old_db_path = database.DB_PATH
        self.addCleanup(setattr, database, "DB_PATH", self.old_db_path)
        database.DB_PATH = Path(self.temp_dir.name) / "delivery-cancel.sqlite3"
        database.initialize()
        # Lease/cancellation tests use synthetic byte fixtures rather than MP4
        # files; isolate them from the new real decoder preflight.
        self.decode_patch = patch(
            "engines.delivery_worker._verify_render_decode",
            new=AsyncMock(),
        )
        self.decode_patch.start()
        self.addCleanup(self.decode_patch.stop)

    async def test_cancelled_send_requires_manual_check_to_avoid_duplicates(self):
        output = Path(self.temp_dir.name) / "ready.mp4"
        output.write_bytes(b"video")
        job_id = database.create_job(123, "Abgebrochener Versand")
        database.claim_next_job("render-worker")
        database.complete_job_and_queue_delivery(
            job_id, "render-worker", str(output)
        )

        started = asyncio.Event()
        sender_cancelled = asyncio.Event()

        async def blocked_sender(_job):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                sender_cancelled.set()

        worker = DeliveryWorker(blocked_sender)
        job = database.claim_next_delivery(worker.worker_id)
        task = asyncio.create_task(worker._deliver(job))
        await started.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(sender_cancelled.is_set(), "parent cancellation must cancel/reap the active sender")

        updated = database.get_job(job_id)
        self.assertEqual(updated["delivery_status"], "quarantined")
        self.assertIsNone(updated["delivery_worker_id"])
        self.assertIsNone(updated["delivery_heartbeat_at"])
        self.assertIsNone(updated["next_delivery_at"])
        self.assertIn("manuelle Prüfung", updated["delivery_error"])
        self.assertIsNone(database.claim_next_delivery("replacement-worker"))

    async def test_sender_connection_error_is_manual_review_not_auto_retry(self):
        output = Path(self.temp_dir.name) / "ambiguous-network-send.mp4"
        output.write_bytes(b"video")
        job_id = database.create_job(123, "Netzwerkabbruch beim Versand")
        database.claim_next_job("render-worker")
        database.complete_job_and_queue_delivery(
            job_id, "render-worker", str(output)
        )

        async def sender_that_times_out(_job):
            raise ConnectionError("connection reset after upload")

        worker = DeliveryWorker(sender_that_times_out)
        job = database.claim_next_delivery(worker.worker_id)
        await worker._deliver(job)

        updated = database.get_job(job_id)
        self.assertEqual(updated["delivery_status"], "quarantined")
        self.assertIsNone(updated["next_delivery_at"])
        self.assertIsNone(updated["delivery_worker_id"])
        self.assertIn("manuelle Prüfung", updated["delivery_error"])
        self.assertIsNone(database.claim_next_delivery("replacement-worker"))
        # Explicit owner retry remains possible after checking Telegram.
        self.assertTrue(database.retry_quarantined_delivery_by_prefix(job_id[:12], 123, "DUPLICATE_RISK"))
        self.assertIsNotNone(database.claim_next_delivery("owner-approved-worker"))

    async def test_successful_send_with_db_completion_error_is_not_retried(self):
        output = Path(self.temp_dir.name) / "sent-but-unrecorded.mp4"
        output.write_bytes(b"video")
        job_id = database.create_job(123, "Versandabschluss fehlgeschlagen")
        database.claim_next_job("render-worker")
        database.complete_job_and_queue_delivery(
            job_id, "render-worker", str(output)
        )

        sent = asyncio.Event()

        async def successful_sender(_job):
            sent.set()

        worker = DeliveryWorker(successful_sender)
        job = database.claim_next_delivery(worker.worker_id)
        with patch(
            "engines.delivery_worker.database.finish_delivery",
            side_effect=RuntimeError("database write failed"),
        ):
            await worker._deliver(job)

        self.assertTrue(sent.is_set())
        updated = database.get_job(job_id)
        self.assertEqual(updated["delivery_status"], "quarantined")
        self.assertIsNone(updated["next_delivery_at"])
        self.assertIn("manuelle Prüfung", updated["delivery_error"])
        self.assertIsNone(database.claim_next_delivery("replacement-worker"))

    async def test_sqlite_commit_failure_after_sender_ack_requires_manual_review(self):
        import contextlib
        import sqlite3

        output = Path(self.temp_dir.name) / "ack-commit-failure.mp4"
        output.write_bytes(b"video")
        job_id = database.create_job(123, "ACK vor SQLite commit failure")
        database.claim_next_job("render-worker")
        database.complete_job_and_queue_delivery(job_id, "render-worker", str(output))

        sender_ack = asyncio.Event()
        async def acknowledged_sender(_job):
            sender_ack.set()

        worker = DeliveryWorker(acknowledged_sender)
        job = database.claim_next_delivery(worker.worker_id)
        fail_next_commit = {"armed": True}

        @contextlib.contextmanager
        def fail_one_commit_after_update():
            connection = database._connect()
            try:
                connection.execute("BEGIN IMMEDIATE")
                yield connection
                if fail_next_commit["armed"]:
                    fail_next_commit["armed"] = False
                    connection.rollback()
                    raise sqlite3.OperationalError(
                        "injected commit failure after finish_delivery UPDATE"
                    )
                connection.commit()
            except Exception:
                connection.rollback()
                raise
            finally:
                connection.close()

        with patch(
            "engines.delivery_worker.database.transaction",
            side_effect=fail_one_commit_after_update,
        ):
            await worker._deliver(job)

        self.assertTrue(sender_ack.is_set())
        current = database.get_job(job_id)
        self.assertEqual(current["delivery_status"], "quarantined")
        self.assertIsNone(current["next_delivery_at"])
        self.assertIsNone(current["delivery_worker_id"])
        self.assertIn("manuelle Prüfung", current["delivery_error"])
        self.assertIsNone(database.claim_next_delivery("replacement-worker"))
        self.assertFalse(fail_next_commit["armed"])

    async def test_cancel_before_sender_starts_is_immediately_retryable(self):
        import time

        output = Path(self.temp_dir.name) / "ready-before-send.mp4"
        output.write_bytes(b"video")
        job_id = database.create_job(123, "Abbruch vor Versand")
        database.claim_next_job("render-worker")
        database.complete_job_and_queue_delivery(
            job_id, "render-worker", str(output)
        )

        started = asyncio.Event()

        async def blocked_compression(_output):
            started.set()
            await asyncio.Event().wait()

        async def unused_sender(_job):
            self.fail("Sender darf vor dem Abbruch nicht gestartet werden")

        worker = DeliveryWorker(unused_sender)
        job = database.claim_next_delivery(worker.worker_id)
        task = asyncio.create_task(worker._deliver(job))
        with patch(
            "engines.delivery_worker.compress_for_delivery",
            side_effect=blocked_compression,
        ):
            await started.wait()
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task

        updated = database.get_job(job_id)
        self.assertEqual(updated["delivery_status"], "pending")
        self.assertIsNone(updated["delivery_worker_id"])
        self.assertIsNone(updated["delivery_heartbeat_at"])
        self.assertLessEqual(updated["next_delivery_at"], time.time())
        retried = database.claim_next_delivery("replacement-worker")
        self.assertIsNotNone(retried)
        self.assertEqual(retried["id"], job_id)


class DeliveryCompressionCancellationTests(unittest.IsolatedAsyncioTestCase):
    async def test_compressed_copy_cleanup_ignores_filesystem_errors(self):
        from engines.delivery_worker import _cleanup_compressed_copy

        with patch.object(
            Path, "unlink", side_effect=PermissionError("blocked")
        ):
            _cleanup_compressed_copy(Path("temporary.delivery.mp4"), "job-1")

    async def test_compression_rejects_symlinked_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            real = root / "real.mp4"
            link = root / "linked.mp4"
            real.write_bytes(b"video")
            try:
                link.symlink_to(real)
            except (OSError, NotImplementedError):
                self.skipTest("Symlinks are not supported")
            with patch(
                "engines.delivery_worker.asyncio.create_subprocess_exec"
            ) as spawn:
                with self.assertRaisesRegex(ValueError, "Symlink"):
                    await compress_for_delivery(link)
                spawn.assert_not_awaited()

    async def test_compression_uses_unique_output_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "large.mp4"
            source.write_bytes(b"large video")
            paths = []

            class FakeProcess:
                returncode = 0

                async def communicate(self):
                    output = Path(paths[-1])
                    output.write_bytes(b"x")
                    return b"", b""

            class FakeProbe:
                returncode = 0

                async def communicate(self):
                    return b'{"streams":[{"codec_type":"video"}]}', b""

                async def wait(self):
                    return 0

                def kill(self):
                    pass

            async def fake_spawn(*args, **kwargs):
                if args[0] == "ffprobe":
                    return FakeProbe()
                paths.append(args[-1])
                return FakeProcess()

            with patch("engines.delivery_worker.MAX_UPLOAD_BYTES", 1), patch(
                "engines.delivery_worker.asyncio.create_subprocess_exec",
                side_effect=fake_spawn,
            ), patch("engines.delivery_worker._verify_render_decode", new=AsyncMock()):
                result = await compress_for_delivery(source)

            self.assertIsNotNone(result)
            self.assertNotEqual(result.name, "large.delivery.mp4")
            self.assertTrue(result.is_file())
            result.unlink()

    async def test_oversized_video_uses_all_profiles_then_fails_permanently(self):
        from engines.delivery_worker import PermanentDeliveryError

        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "large.mp4"
            source.write_bytes(b"original video")
            commands = []

            class FakeProcess:
                returncode = 0

                async def communicate(self):
                    Path(commands[-1][-1]).write_bytes(b"still too large")
                    return b"", b""

            async def fake_spawn(*args, **kwargs):
                commands.append(args)
                return FakeProcess()

            with patch("engines.delivery_worker.MAX_UPLOAD_BYTES", 1), patch(
                "engines.delivery_worker.asyncio.create_subprocess_exec",
                side_effect=fake_spawn,
            ):
                with self.assertRaises(PermanentDeliveryError):
                    await compress_for_delivery(source)

            self.assertEqual(len(commands), 6)
            self.assertEqual(
                [commands[i][commands[i].index("-crf") + 1] for i in range(6)],
                ["23", "25", "27", "30", "33", "36"],
            )
            self.assertEqual(
                [commands[i][commands[i].index("-b:a") + 1] for i in range(6)],
                ["128k", "128k", "96k", "64k", "64k", "48k"],
            )
            self.assertEqual(list(Path(tmp).glob("*.delivery.mp4")), [])

    async def test_failed_ffmpeg_profile_falls_back_to_next_profile(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source.mp4"
            source.write_bytes(b"s" * 101)
            ffmpeg_count = 0

            class FakeProcess:
                def __init__(self, is_probe, failed=False):
                    self.returncode = 1 if failed else 0
                    self.is_probe = is_probe
                    self.failed = failed

                async def communicate(self):
                    nonlocal ffmpeg_count
                    if self.is_probe:
                        return b'{"streams":[{"codec_type":"video"}]}', b""
                    ffmpeg_count += 1
                    if not self.failed:
                        Path(current_command[-1]).write_bytes(b"valid small output")
                    return b"", b"simulated encoder hiccup" if self.failed else b""

            current_command = []

            async def fake_spawn(*args, **kwargs):
                current_command[:] = args
                if args[0] == "ffprobe":
                    return FakeProcess(True)
                return FakeProcess(False, failed=(ffmpeg_count == 0))

            with patch("engines.delivery_worker.MAX_UPLOAD_BYTES", 100), patch(
                "engines.delivery_worker.asyncio.create_subprocess_exec",
                side_effect=fake_spawn,
            ), patch("engines.delivery_worker._verify_render_decode", new=AsyncMock()):
                result = await compress_for_delivery(source)

            self.assertEqual(ffmpeg_count, 2)
            self.assertTrue(result.is_file())
            result.unlink()

    async def test_missing_ffprobe_fails_permanently_and_cleans_artifact(self):
        from engines.delivery_worker import PermanentDeliveryError

        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source.mp4"
            source.write_bytes(b"s" * 101)
            current_command = []

            class FakeFFmpeg:
                returncode = 0

                async def communicate(self):
                    Path(current_command[-1]).write_bytes(b"small output")
                    return b"", b""

            async def fake_spawn(*args, **kwargs):
                current_command[:] = args
                if args[0] == "ffprobe":
                    raise FileNotFoundError("ffprobe missing")
                return FakeFFmpeg()

            with patch("engines.delivery_worker.MAX_UPLOAD_BYTES", 100), patch(
                "engines.delivery_worker.asyncio.create_subprocess_exec",
                side_effect=fake_spawn,
            ):
                with self.assertRaisesRegex(
                    PermanentDeliveryError, "ffprobe ist nicht verfügbar"
                ):
                    await compress_for_delivery(source)

            self.assertEqual(list(Path(tmp).glob("*.delivery.mp4")), [])

    async def test_invalid_small_mp4_artifacts_fail_with_accurate_error(self):
        from engines.delivery_worker import PermanentDeliveryError

        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source.mp4"
            source.write_bytes(b"s" * 101)
            ffmpeg_calls = 0
            ffprobe_calls = 0

            class FakeProcess:
                def __init__(self, is_probe):
                    self.returncode = 0
                    self.is_probe = is_probe

                async def communicate(self):
                    nonlocal ffmpeg_calls, ffprobe_calls
                    if self.is_probe:
                        ffprobe_calls += 1
                        return b'{"streams":[]}', b""
                    ffmpeg_calls += 1
                    # Reuse the unique path from this invocation.
                    Path(current_command[-1]).write_bytes(b"small artifact")
                    return b"", b""

            current_command = []

            async def fake_spawn(*args, **kwargs):
                current_command[:] = args
                return FakeProcess(args[0] == "ffprobe")

            with patch("engines.delivery_worker.MAX_UPLOAD_BYTES", 100), patch(
                "engines.delivery_worker.asyncio.create_subprocess_exec",
                side_effect=fake_spawn,
            ):
                with self.assertRaisesRegex(
                    PermanentDeliveryError, "valide MP4 mit Videostream"
                ):
                    await compress_for_delivery(source)

            self.assertEqual(ffmpeg_calls, 6)
            self.assertEqual(ffprobe_calls, 6)
            self.assertEqual(list(Path(tmp).glob("*.delivery.mp4")), [])

    async def test_cleanup_failure_does_not_mask_ffmpeg_error(self):
        class FailedProcess:
            returncode = 1

            async def communicate(self):
                return b"", b"original ffmpeg failure"

        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "large.mp4"
            source.write_bytes(b"input video")
            with patch("engines.delivery_worker.MAX_UPLOAD_BYTES", 1), patch(
                "engines.delivery_worker.asyncio.create_subprocess_exec",
                return_value=FailedProcess(),
            ), patch.object(
                Path, "unlink", side_effect=PermissionError("cleanup blocked")
            ):
                with self.assertRaisesRegex(
                    RuntimeError, "original ffmpeg failure"
                ):
                    await compress_for_delivery(source)

    async def test_compressed_copy_is_removed_if_delivery_commit_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            original = Path(tmp) / "original.mp4"
            compressed = Path(tmp) / "temporary.delivery.mp4"
            original.write_bytes(b"original")
            compressed.write_bytes(b"compressed")

            async def sender(job):
                self.assertEqual(job["output_path"], str(compressed))

            worker = DeliveryWorker(sender)
            with patch(
                "engines.delivery_worker.compress_for_delivery",
                return_value=compressed,
            ), patch(
                "engines.delivery_worker.database.finish_delivery",
                side_effect=RuntimeError("database unavailable"),
            ):
                await worker._deliver({
                    "id": "job-1",
                    "output_path": str(original),
                    "delivery_worker_id": "test-lease-token",
                })

            self.assertFalse(compressed.exists())
            self.assertTrue(original.exists())

    async def test_timed_out_compression_kills_ffmpeg(self):
        class FakeProcess:
            def __init__(self):
                self.terminated = False
                self.killed = False
                self.waited = False

            async def communicate(self):
                raise asyncio.TimeoutError

            def terminate(self):
                self.terminated = True

            def kill(self):
                self.killed = True

            async def wait(self):
                self.waited = True
                return -9

        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "large.mp4"
            source.write_bytes(b"input video")
            process = FakeProcess()

            with patch(
                "engines.delivery_worker.MAX_UPLOAD_BYTES",
                1,
            ), patch(
                "engines.delivery_worker.asyncio.create_subprocess_exec",
                return_value=process,
            ):
                with self.assertRaisesRegex(RuntimeError, "10 Minuten"):
                    await compress_for_delivery(source)

            self.assertTrue(process.terminated)
            self.assertFalse(process.killed)
            self.assertTrue(process.waited)
            self.assertEqual(list(Path(tmp).glob("*.delivery.mp4")), [])

    async def test_cancelled_compression_terminates_ffmpeg(self):
        class FakeProcess:
            def __init__(self):
                self.terminated = False
                self.waited = False

            async def communicate(self):
                await asyncio.Event().wait()

            def terminate(self):
                self.terminated = True

            async def wait(self):
                self.waited = True
                return 0

        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "large.mp4"
            source.write_bytes(b"input video")
            process = FakeProcess()

            with patch(
                "engines.delivery_worker.MAX_UPLOAD_BYTES",
                1,
            ), patch(
                "engines.delivery_worker.asyncio.create_subprocess_exec",
                return_value=process,
            ):
                task = asyncio.create_task(compress_for_delivery(source))
                await asyncio.sleep(0)
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task

            self.assertTrue(process.terminated)
            self.assertTrue(process.waited)
            self.assertFalse(source.with_name("large.delivery.mp4").exists())



class DeliveryFFprobeProcessGroupTests(unittest.IsolatedAsyncioTestCase):
    async def test_compression_ffprobe_starts_in_isolated_process_group(self):
        import json
        import engines.delivery_worker as delivery_worker

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "large.mp4"
            with output.open("wb") as stream:
                stream.truncate(delivery_worker.MAX_UPLOAD_BYTES + 1)

            spawned = []

            class Child:
                returncode = 0

            async def fake_spawn(*args, **kwargs):
                spawned.append((args, kwargs))
                if args[0] == "ffmpeg":
                    Path(args[-1]).write_bytes(b"compressed-video")
                return Child()

            async def fake_communicate(process, **_kwargs):
                if any(args[0] == "ffprobe" for args, _ in spawned[-1:]):
                    return (
                        json.dumps({"streams": [{
                            "codec_type": "video",
                            "disposition": {"attached_pic": 0},
                        }]}).encode(),
                        b"",
                        False,
                        False,
                    )
                return b"", b"", False, False

            with patch(
                "engines.delivery_worker.asyncio.create_subprocess_exec",
                side_effect=fake_spawn,
            ), patch(
                "engines.delivery_worker._communicate_bounded",
                new=AsyncMock(side_effect=fake_communicate),
            ), patch(
                "engines.delivery_worker._verify_render_decode",
                new=AsyncMock(return_value=None),
            ):
                compressed = await compress_for_delivery(output)

            self.assertIsNotNone(compressed)
            ffmpeg_spawn = next(item for item in spawned if item[0][0] == "ffmpeg")
            ffprobe_spawn = next(item for item in spawned if item[0][0] == "ffprobe")
            if os.name == "posix":
                self.assertTrue(ffmpeg_spawn[1]["start_new_session"])
                self.assertTrue(ffprobe_spawn[1]["start_new_session"])
            self.assertEqual(compressed.read_bytes(), b"compressed-video")
            compressed.unlink()




class CancellationResistantSenderLeaseTests(DeliveryWorkerCancellationLeaseTests):
    async def asyncSetUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.old_db_path = database.DB_PATH
        self.addCleanup(setattr, database, "DB_PATH", self.old_db_path)
        database.DB_PATH = Path(self.temp_dir.name) / "resistant.sqlite3"
        database.initialize()

    async def test_parent_cancel_bounds_join_and_marks_delivery_manual(self):
        output = Path(self.temp_dir.name) / "ready.mp4"
        output.write_bytes(b"video")
        job_id = database.create_job(123, "Cancellation-resistant sender")
        database.claim_next_job("render-worker")
        database.complete_job_and_queue_delivery(job_id, "render-worker", str(output))

        started = asyncio.Event()
        release = asyncio.Event()
        cancellation_seen = asyncio.Event()

        async def resistant_sender(_job):
            started.set()
            try:
                await release.wait()
            except asyncio.CancelledError:
                cancellation_seen.set()
                # Adversarial fixture: third-party sender suppresses cancellation
                # and remains active until explicitly released.
                await release.wait()

        worker = DeliveryWorker(resistant_sender)
        job = database.claim_next_delivery(worker.worker_id)
        task = asyncio.create_task(worker._deliver(job))
        await started.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=3.0)

        self.assertTrue(cancellation_seen.is_set())
        row = database.get_job(job_id)
        self.assertEqual(row["delivery_status"], "quarantined")
        self.assertIsNone(row["delivery_worker_id"])
        self.assertIsNone(row["next_delivery_at"])
        self.assertIn("manuelle Prüfung", row["delivery_error"])
        self.assertIsNone(database.claim_next_delivery("replacement-worker"))
        self.assertFalse(database.retry_failed_delivery_by_prefix(job_id[:12], 123))
        self.assertFalse(database.retry_quarantined_delivery_by_prefix(job_id[:12], 123, ""))
        self.assertTrue(database.has_quarantined_delivery_by_prefix(job_id[:12], 123))

        # Release the deliberately cancellation-resistant test coroutine so
        # the test loop has no pending task on teardown.
        release.set()
        await asyncio.sleep(0)
        self.assertTrue(database.retry_quarantined_delivery_by_prefix(
            job_id[:12], 123, "DUPLICATE_RISK"
        ))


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

    def test_file_and_directory_fsync_retry_interrupted_system_calls(self):
        import errno
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, destination = root / ".out.tmp", root / "out.mp4"
            source.write_bytes(b"durable")
            real_fsync = os.fsync
            calls = []

            def interrupted_once(fd):
                calls.append(fd)
                if len(calls) in (1, 3):
                    raise InterruptedError(errno.EINTR, "signal interrupted fsync")
                return real_fsync(fd)

            with patch("engines.atomic_files.os.fsync", side_effect=interrupted_once):
                atomic_files.durable_replace(source, destination)
            self.assertEqual(destination.read_bytes(), b"durable")
            self.assertEqual(len(calls), 4)


class DeliveryCompressedDecodeValidationTests(unittest.IsolatedAsyncioTestCase):
    async def test_stream_metadata_is_not_enough_when_packets_fail_to_decode(self):
        from engines.delivery_worker import PermanentDeliveryError

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "oversized.mp4"
            source.write_bytes(b"source" * 2048)
            current_command = []
            decode_calls = 0

            class FakeProcess:
                returncode = 0

                async def communicate(self):
                    if current_command[0] == "ffmpeg":
                        Path(current_command[-1]).write_bytes(b"small-but-corrupt")
                        return b"", b""
                    return b'{"streams":[{"codec_type":"video"}]}', b""

            async def fake_spawn(*args, **kwargs):
                current_command[:] = args
                return FakeProcess()

            async def reject_decode(_path):
                nonlocal decode_calls
                decode_calls += 1
                raise RuntimeError("corrupt encoded packet")

            with patch("engines.delivery_worker.MAX_UPLOAD_BYTES", 1024), patch(
                "engines.delivery_worker.asyncio.create_subprocess_exec",
                side_effect=fake_spawn,
            ), patch(
                "engines.delivery_worker._verify_render_decode",
                side_effect=reject_decode,
            ):
                with self.assertRaisesRegex(
                    PermanentDeliveryError, "valide MP4 mit Videostream"
                ):
                    await compress_for_delivery(source)

            self.assertEqual(decode_calls, 6)
            self.assertEqual(list(Path(directory).glob("*.delivery.mp4")), [])


class DeliverySmallFileIntegrityTests(unittest.IsolatedAsyncioTestCase):
    async def test_small_upload_is_decode_verified_before_telegram_delivery(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "small.mp4"
            source.write_bytes(b"small-but-corrupt")
            verifier = AsyncMock()
            with patch("engines.delivery_worker.MAX_UPLOAD_BYTES", 1024), patch(
                "engines.delivery_worker._verify_render_decode", new=verifier
            ):
                self.assertIsNone(await compress_for_delivery(source))
            verifier.assert_awaited_once_with(source)

    async def test_corrupt_small_upload_is_rejected_without_compression(self):
        from engines.delivery_worker import PermanentDeliveryError

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "small.mp4"
            source.write_bytes(b"small-but-corrupt")
            with patch("engines.delivery_worker.MAX_UPLOAD_BYTES", 1024), patch(
                "engines.delivery_worker._verify_render_decode",
                new=AsyncMock(side_effect=RuntimeError("decode failure")),
            ), patch(
                "engines.delivery_worker.asyncio.create_subprocess_exec",
                new=AsyncMock(),
            ) as spawn:
                with self.assertRaisesRegex(PermanentDeliveryError, "beschädigt"):
                    await compress_for_delivery(source)
            spawn.assert_not_awaited()


class DeliveryUnexpectedProcessFailureTests(unittest.IsolatedAsyncioTestCase):
    async def test_ffmpeg_pipe_error_terminates_and_reaps_encoder(self):
        class BrokenProcess:
            returncode = None
            def __init__(self):
                self.terminated = False
                self.waited = False
            async def communicate(self):
                raise RuntimeError("injected FFmpeg pipe transport failure")
            def terminate(self):
                self.terminated = True
            def kill(self):
                self.terminated = True
            async def wait(self):
                self.waited = True
                self.returncode = -15
                return self.returncode

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "oversized.mp4"
            source.write_bytes(b"source")
            process = BrokenProcess()
            with patch("engines.delivery_worker.MAX_UPLOAD_BYTES", 1), patch(
                "engines.delivery_worker.asyncio.create_subprocess_exec",
                new=AsyncMock(return_value=process),
            ):
                with self.assertRaisesRegex(RuntimeError, "transport failure"):
                    await compress_for_delivery(source)
            self.assertTrue(process.terminated)
            self.assertTrue(process.waited)
            self.assertEqual(list(Path(directory).glob("*.delivery.mp4")), [])

    async def test_ffprobe_pipe_error_terminates_and_reaps_probe(self):
        class Encoder:
            returncode = 0
            async def communicate(self):
                Path(encoder_command[-1]).write_bytes(b"valid-sized-mp4")
                return b"", b""

        class BrokenProbe:
            returncode = None
            def __init__(self):
                self.terminated = False
                self.waited = False
            async def communicate(self):
                raise RuntimeError("injected ffprobe pipe transport failure")
            def terminate(self):
                self.terminated = True
            def kill(self):
                self.terminated = True
            async def wait(self):
                self.waited = True
                self.returncode = -15
                return self.returncode

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "oversized.mp4"
            # Must exceed MAX_UPLOAD_BYTES so the compression and ffprobe
            # validation path is actually reached.
            source.write_bytes(b"source" * 2048)
            probe = BrokenProbe()
            encoder_command = []
            async def spawn(*args, **kwargs):
                if args[0] == "ffmpeg":
                    encoder_command[:] = args
                    return Encoder()
                return probe

            with patch("engines.delivery_worker.MAX_UPLOAD_BYTES", 1024), patch(
                "engines.delivery_worker.asyncio.create_subprocess_exec",
                side_effect=spawn,
            ):
                with self.assertRaisesRegex(RuntimeError, "transport failure"):
                    await compress_for_delivery(source)
            self.assertTrue(probe.terminated)
            self.assertTrue(probe.waited)
            self.assertEqual(list(Path(directory).glob("*.delivery.mp4")), [])


class AndroidDirectoryFsyncCompatibilityTests(unittest.TestCase):
    def test_einval_and_erofs_report_degraded_durability_after_atomic_replace(self):
        import errno

        for unsupported_errno in (errno.EINVAL, errno.EROFS):
            with self.subTest(errno=unsupported_errno), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                source, destination = root / ".publish.tmp", root / "published.mp4"
                source.write_bytes(b"published-bytes")
                real_fsync = os.fsync
                calls = {"count": 0}

                def fsync_with_unsupported_directory(fd):
                    calls["count"] += 1
                    if calls["count"] == 1:
                        return real_fsync(fd)
                    raise OSError(unsupported_errno, "directory fsync unsupported")

                with patch("engines.atomic_files.os.fsync",
                           side_effect=fsync_with_unsupported_directory):
                    durable = atomic_files.durable_replace(source, destination)

                self.assertFalse(durable)
                self.assertEqual(destination.read_bytes(), b"published-bytes")
                self.assertFalse(source.exists())
                self.assertEqual(calls["count"], 2)

    def test_directory_fsync_still_raises_for_real_storage_errors(self):
        import errno

        with tempfile.TemporaryDirectory() as directory:
            with patch("engines.atomic_files.os.fsync",
                       side_effect=OSError(errno.EIO, "storage failure")):
                with self.assertRaises(OSError) as caught:
                    atomic_files.fsync_directory(directory)
            self.assertEqual(caught.exception.errno, errno.EIO)


class DeliveryCompressionMetadataAndResourceTests(unittest.TestCase):
    def test_ffprobe_video_stream_requires_well_formed_disposition(self):
        from engines.delivery_worker import _probe_has_real_video_stream

        self.assertTrue(_probe_has_real_video_stream({
            "streams": [{"codec_type": "video"}]
        }))
        self.assertFalse(_probe_has_real_video_stream({
            "streams": [{"codec_type": "video", "disposition": None}]
        }))
        self.assertFalse(_probe_has_real_video_stream({
            "streams": [{"codec_type": "video", "disposition": {"attached_pic": True}}]
        }))
        self.assertFalse(_probe_has_real_video_stream({
            "streams": [{"codec_type": "video", "disposition": {"attached_pic": 2}}]
        }))
        self.assertFalse(_probe_has_real_video_stream({
            "streams": [{"codec_type": "video", "disposition": {"attached_pic": 1}}]
        }))
        self.assertFalse(_probe_has_real_video_stream({"streams": None}))
        self.assertFalse(_probe_has_real_video_stream({
            "streams": [
                {"codec_type": "video", "disposition": {"attached_pic": 0}},
                {"codec_type": "video", "disposition": {"attached_pic": True}},
            ]
        }))
        self.assertTrue(_probe_has_real_video_stream({
            "streams": [
                {"codec_type": "video", "disposition": {"attached_pic": 1}},
                {"codec_type": "video", "disposition": {"attached_pic": 0}},
            ]
        }))

    def test_delivery_compression_bounds_cpu_and_disables_interactive_stdin(self):
        import inspect
        from engines.delivery_worker import compress_for_delivery

        source = inspect.getsource(compress_for_delivery)
        self.assertIn('"-filter_threads", "2"', source)
        self.assertIn('"-threads", "2"', source)
        self.assertIn('"-nostdin"', source)
        self.assertIn('"-loglevel", "error"', source)
        self.assertIn('start_new_session=(os.name == "posix")', source)


class TelegramUploadTimeoutTests(unittest.IsolatedAsyncioTestCase):
    async def test_video_upload_uses_long_write_timeout_and_closes_file(self):
        os.environ.setdefault("TELEGRAM_BOT_TOKEN", "123456:TEST_TOKEN")
        import bot

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "ready.mp4"
            output.write_bytes(b"valid-test-video")
            captured = {}

            async def send_video(**kwargs):
                captured.update(kwargs)
                self.assertEqual(kwargs["video"].read(), b"valid-test-video")

            app = SimpleNamespace(bot=SimpleNamespace(send_video=send_video))
            await bot.send_delivery(app, {
                "output_path": str(output),
                "user_id": 123456,
            })

            self.assertEqual(captured["connect_timeout"], 30)
            self.assertEqual(captured["write_timeout"], 600)
            self.assertEqual(captured["read_timeout"], 120)
            self.assertEqual(captured["pool_timeout"], 30)
            self.assertTrue(captured["supports_streaming"])
            self.assertTrue(captured["video"].closed)

    async def test_oversized_video_is_rejected_before_telegram_call(self):
        os.environ.setdefault("TELEGRAM_BOT_TOKEN", "123456:TEST_TOKEN")
        import bot

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "oversized.mp4"
            output.write_bytes(b"x")
            sender = AsyncMock()
            app = SimpleNamespace(bot=SimpleNamespace(send_video=sender))
            with unittest.mock.patch("bot.MAX_UPLOAD_BYTES", 0):
                with self.assertRaises(bot.PermanentDeliveryError):
                    await bot.send_delivery(app, {
                        "output_path": str(output),
                        "user_id": 123456,
                    })
            sender.assert_not_awaited()


class CancellationResistantSenderLeaseTests(DeliveryWorkerCancellationLeaseTests):
    async def test_cancellation_resistant_sender_is_quarantined_before_recovery(self):
        output = Path(self.temp_dir.name) / "resistant-sender.mp4"
        output.write_bytes(b"video")
        job_id = database.create_job(124, "Cancellation-resistenter Telegram-Sender")
        database.claim_next_job("render-worker")
        database.complete_job_and_queue_delivery(job_id, "render-worker", str(output))

        started = asyncio.Event()
        cancellation_seen = asyncio.Event()
        release = asyncio.Event()

        async def resistant_sender(_job):
            started.set()
            while not release.is_set():
                try:
                    await release.wait()
                except asyncio.CancelledError:
                    cancellation_seen.set()
                    # Simulate a network client that suppresses cancellation
                    # while the remote request may still be in flight.
                    continue

        worker = DeliveryWorker(resistant_sender)
        job = database.claim_next_delivery(worker.worker_id)

        async def force_lease_loss(_job_id, _owner, lease_lost):
            await started.wait()
            lease_lost.set()

        with patch.object(worker, "_heartbeat_loop", side_effect=force_lease_loss):
            task = asyncio.create_task(worker._deliver(job))
            await started.wait()
            await cancellation_seen.wait()
            await asyncio.wait_for(
                self._wait_until_quarantined(job_id), timeout=3
            )
            current = database.get_job(job_id)
            self.assertEqual(current["delivery_status"], "quarantined")
            self.assertIsNone(current["next_delivery_at"])
            self.assertIn("ignoriert Cancellation", current["delivery_error"])
            self.assertIsNone(database.claim_next_delivery("replacement-worker"))
            release.set()
            await asyncio.wait_for(task, timeout=3)


    async def test_compressed_upload_file_lives_until_orphaned_sender_exits(self):
        original = Path(self.temp_dir.name) / "original.mp4"
        compressed = Path(self.temp_dir.name) / "orphaned-upload.delivery.mp4"
        original.write_bytes(b"original")
        compressed.write_bytes(b"compressed")
        job_id = database.create_job(125, "Orphaned sender retains upload file")
        database.claim_next_job("render-worker")
        database.complete_job_and_queue_delivery(job_id, "render-worker", str(original))

        started = asyncio.Event()
        cancellation_seen = asyncio.Event()
        release = asyncio.Event()

        async def resistant_sender(_job):
            self.assertTrue(compressed.is_file())
            started.set()
            while not release.is_set():
                try:
                    await release.wait()
                except asyncio.CancelledError:
                    cancellation_seen.set()
                    continue

        worker = DeliveryWorker(resistant_sender)
        job = database.claim_next_delivery(worker.worker_id)

        async def force_lease_loss(_job_id, _owner, lease_lost):
            await started.wait()
            lease_lost.set()

        with patch("engines.delivery_worker.compress_for_delivery", new=AsyncMock(return_value=compressed)), patch.object(
            worker, "_heartbeat_loop", side_effect=force_lease_loss
        ):
            await worker._deliver(job)

        self.assertTrue(cancellation_seen.is_set())
        self.assertTrue(compressed.exists(), "active sender must retain its upload file")
        self.assertEqual(database.get_job(job_id)["delivery_status"], "quarantined")
        release.set()
        for _ in range(100):
            if not compressed.exists():
                break
            await asyncio.sleep(0.01)
        self.assertFalse(compressed.exists(), "orphan callback must clean the file after sender exit")

    async def _wait_until_quarantined(self, job_id):
        while database.get_job(job_id)["delivery_status"] != "quarantined":
            await asyncio.sleep(0.01)


class IncomingTelegramDownloadTimeoutTests(unittest.IsolatedAsyncioTestCase):
    async def test_get_file_and_download_use_explicit_mobile_network_timeouts(self):
        import os
        from unittest.mock import AsyncMock
        os.environ.setdefault("TELEGRAM_BOT_TOKEN", "123456:TEST_TOKEN")
        import bot

        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "incoming.mp4"
            telegram_file = type("TelegramFileStub", (), {})()
            async def write_complete_file(**kwargs):
                Path(kwargs["custom_path"]).write_bytes(b"complete telegram payload")
            telegram_file.download_to_drive = AsyncMock(side_effect=write_complete_file)
            telegram_bot = type("TelegramBotStub", (), {})()
            telegram_bot.get_file = AsyncMock(return_value=telegram_file)

            await bot.download_telegram_file(telegram_bot, "file-id", target)

            telegram_bot.get_file.assert_awaited_once_with(
                "file-id",
                connect_timeout=30,
                read_timeout=120,
                pool_timeout=30,
            )
            kwargs = telegram_file.download_to_drive.await_args.kwargs
            self.assertEqual(kwargs["connect_timeout"], 30)
            self.assertEqual(kwargs["read_timeout"], 600)
            self.assertEqual(kwargs["write_timeout"], 60)
            self.assertEqual(kwargs["pool_timeout"], 30)
            self.assertNotEqual(kwargs["custom_path"], str(target))
            self.assertTrue(kwargs["custom_path"].endswith(".download"))
            self.assertEqual(target.read_bytes(), b"complete telegram payload")
            self.assertEqual(list(Path(directory).glob("*.download")), [])

    async def test_partial_download_is_removed_after_connection_failure(self):
        import os
        from unittest.mock import AsyncMock
        os.environ.setdefault("TELEGRAM_BOT_TOKEN", "123456:TEST_TOKEN")
        import bot

        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "partial.mp4"

            async def write_partial_then_fail(**kwargs):
                Path(kwargs["custom_path"]).write_bytes(b"truncated")
                raise ConnectionError("simulated connection reset")

            telegram_file = type("TelegramFileStub", (), {})()
            telegram_file.download_to_drive = AsyncMock(
                side_effect=write_partial_then_fail
            )
            telegram_bot = type("TelegramBotStub", (), {})()
            telegram_bot.get_file = AsyncMock(return_value=telegram_file)

            with self.assertRaisesRegex(ConnectionError, "connection reset"):
                await bot.download_telegram_file(telegram_bot, "file-id", target)

            self.assertFalse(target.exists(), "a failed download must not publish a partial upload")
            self.assertEqual(list(Path(directory).glob("*.download")), [])

    async def test_transient_connection_reset_restarts_download_before_atomic_publish(self):
        import os
        from unittest.mock import AsyncMock
        os.environ.setdefault("TELEGRAM_BOT_TOKEN", "123456:TEST_TOKEN")
        import bot

        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "resumed.mp4"
            attempts = 0

            async def write_then_retry(**kwargs):
                nonlocal attempts
                attempts += 1
                temporary = Path(kwargs["custom_path"])
                if attempts == 1:
                    temporary.write_bytes(b"partial")
                    self.assertFalse(target.exists())
                    raise ConnectionError("simulated transient reset")
                temporary.write_bytes(b"complete payload")

            telegram_file = type("TelegramFileStub", (), {})()
            telegram_file.download_to_drive = AsyncMock(side_effect=write_then_retry)
            telegram_bot = type("TelegramBotStub", (), {})()
            telegram_bot.get_file = AsyncMock(return_value=telegram_file)

            await bot.download_telegram_file(telegram_bot, "file-id", target)

            self.assertEqual(attempts, 2)
            self.assertEqual(telegram_bot.get_file.await_count, 2)
            self.assertEqual(target.read_bytes(), b"complete payload")
            self.assertEqual(list(Path(directory).glob("*.download")), [])
            self.assertEqual(list(Path(directory).glob(".*.download")), [])

    async def test_partial_download_is_removed_when_task_is_cancelled(self):
        import os
        from unittest.mock import AsyncMock
        os.environ.setdefault("TELEGRAM_BOT_TOKEN", "123456:TEST_TOKEN")
        import bot

        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "cancelled.mp4"
            started = asyncio.Event()

            async def write_partial_then_wait(**kwargs):
                Path(kwargs["custom_path"]).write_bytes(b"partial-before-cancel")
                started.set()
                await asyncio.Event().wait()

            telegram_file = type("TelegramFileStub", (), {})()
            telegram_file.download_to_drive = AsyncMock(
                side_effect=write_partial_then_wait
            )
            telegram_bot = type("TelegramBotStub", (), {})()
            telegram_bot.get_file = AsyncMock(return_value=telegram_file)

            task = asyncio.create_task(
                bot.download_telegram_file(telegram_bot, "file-id", target)
            )
            await started.wait()
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task

            self.assertFalse(target.exists(), "cancellation must not publish a partial download")
            self.assertEqual(list(Path(directory).glob("*.download")), [])



class TelegramDownloadPostReplaceFsyncFailureTests(unittest.IsolatedAsyncioTestCase):
    async def test_directory_fsync_error_after_replace_does_not_report_download_failure(self):
        import errno
        import os
        import tempfile
        from pathlib import Path
        from unittest.mock import AsyncMock, patch

        os.environ.setdefault("TELEGRAM_BOT_TOKEN", "123456:TEST_TOKEN")
        import bot

        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "published.mp4"
            target.write_bytes(b"previous")

            async def write_download(**kwargs):
                Path(kwargs["custom_path"]).write_bytes(b"new-complete-payload")

            telegram_file = type("TelegramFileStub", (), {})()
            telegram_file.download_to_drive = AsyncMock(side_effect=write_download)
            telegram_bot = type("TelegramBotStub", (), {})()
            telegram_bot.get_file = AsyncMock(return_value=telegram_file)

            with patch(
                "engines.atomic_files.fsync_directory",
                side_effect=OSError(errno.EIO, "simulated directory fsync I/O error"),
            ):
                await bot.download_telegram_file(telegram_bot, "file-id", target)

            self.assertEqual(target.read_bytes(), b"new-complete-payload")
            self.assertEqual(list(Path(directory).glob("*.download")), [])
            self.assertEqual(list(Path(directory).glob(".*.download")), [])


    async def test_replace_failure_preserves_previous_telegram_file_and_cleans_temp(self):
        import errno
        import os
        import tempfile
        from pathlib import Path
        from unittest.mock import AsyncMock, patch

        os.environ.setdefault("TELEGRAM_BOT_TOKEN", "123456:TEST_TOKEN")
        import bot

        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "existing.mp4"
            target.write_bytes(b"previous-valid-file")

            async def write_download(**kwargs):
                Path(kwargs["custom_path"]).write_bytes(b"new-complete-payload")

            telegram_file = type("TelegramFileStub", (), {})()
            telegram_file.download_to_drive = AsyncMock(side_effect=write_download)
            telegram_bot = type("TelegramBotStub", (), {})()
            telegram_bot.get_file = AsyncMock(return_value=telegram_file)

            with patch(
                "engines.atomic_files.os.replace",
                side_effect=OSError(errno.EIO, "simulated atomic replace failure"),
            ):
                with self.assertRaisesRegex(OSError, "atomic replace failure"):
                    await bot.download_telegram_file(telegram_bot, "file-id", target)

            self.assertEqual(target.read_bytes(), b"previous-valid-file")
            self.assertEqual(list(Path(directory).glob("*.download")), [])
            self.assertEqual(list(Path(directory).glob(".*.download")), [])


if __name__ == "__main__":
    unittest.main()
