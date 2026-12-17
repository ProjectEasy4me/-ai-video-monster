import asyncio
import unittest
from unittest.mock import AsyncMock, patch

from engines.delivery_worker import DeliveryWorker, _delivery_retry_delay, _terminate_subprocess
from engines.database import WorkerOwnershipError


class DeliveryWorkerLifecycleTests(unittest.IsolatedAsyncioTestCase):
    def test_delivery_retry_backoff_is_bounded_and_validated(self):
        self.assertEqual(
            [_delivery_retry_delay(n) for n in range(1, 8)],
            [10, 20, 30, 40, 50, 60, 60],
        )
        for invalid in (0, -1, True, 1.5, "2", None):
            with self.subTest(attempts=invalid):
                with self.assertRaises(ValueError):
                    _delivery_retry_delay(invalid)


    async def test_subprocess_shutdown_escalates_to_kill_after_grace_period(self):
        state = {"terminated": False, "killed": False, "waits": 0}
        exited = asyncio.Event()

        class StubbornProcess:
            def terminate(self):
                state["terminated"] = True

            def kill(self):
                state["killed"] = True
                exited.set()

            async def wait(self):
                state["waits"] += 1
                await exited.wait()
                return 0

        async def force_grace_timeout(awaitable, timeout):
            awaitable.cancel()
            raise asyncio.TimeoutError

        with patch(
            "engines.delivery_worker.asyncio.wait_for",
            side_effect=force_grace_timeout,
        ):
            await _terminate_subprocess(StubbornProcess(), grace_seconds=0.01)

        self.assertTrue(state["terminated"])
        self.assertTrue(state["killed"])
        self.assertEqual(state["waits"], 1)

    async def test_repeated_cancellation_does_not_orphan_subprocess_cleanup(self):
        started = asyncio.Event()
        release = asyncio.Event()
        state = {"terminated": False, "waited": False}

        class SlowExitProcess:
            def terminate(self):
                state["terminated"] = True

            def kill(self):
                release.set()

            async def wait(self):
                started.set()
                await release.wait()
                state["waited"] = True
                return 0

        task = asyncio.create_task(
            _terminate_subprocess(SlowExitProcess(), grace_seconds=30)
        )
        await asyncio.wait_for(started.wait(), timeout=1)
        task.cancel()
        await asyncio.sleep(0)
        task.cancel()
        await asyncio.sleep(0)

        self.assertFalse(task.done())
        self.assertTrue(state["terminated"])
        release.set()
        with self.assertRaises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=1)
        self.assertTrue(state["waited"])

    async def test_subprocess_shutdown_reaps_already_exited_process(self):
        state = {"waited": False}

        class ExitedProcess:
            def terminate(self):
                raise ProcessLookupError

            async def wait(self):
                state["waited"] = True
                return 0

        await _terminate_subprocess(ExitedProcess())
        self.assertTrue(state["waited"])

    async def test_compression_skips_truncated_successful_artifact(self):
        import tempfile
        from pathlib import Path
        from engines.delivery_worker import compress_for_delivery, MAX_UPLOAD_BYTES

        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "large.mp4"
            source.write_bytes(b"x" * (MAX_UPLOAD_BYTES + 1))
            outputs = []
            calls = 0
            cleaned_before_retry = []

            class FakeProcess:
                returncode = 0

                async def communicate(self):
                    return b"", b""

                async def wait(self):
                    return 0

                def kill(self):
                    pass

            class FakeProbe:
                returncode = 0

                async def communicate(self):
                    return b'{"streams":[{"codec_type":"video"}]}', b""

                async def wait(self):
                    return 0

                def kill(self):
                    pass

            async def spawn(*command, **kwargs):
                nonlocal calls
                if command[0] == "ffprobe":
                    return FakeProbe()
                calls += 1
                output = Path(command[-1])
                outputs.append(output)
                if calls == 2:
                    cleaned_before_retry.append(not output.exists())
                output.write_bytes(b"" if calls == 1 else b"v" * 2048)
                return FakeProcess()

            with patch(
                "engines.delivery_worker.asyncio.create_subprocess_exec",
                side_effect=spawn,
            ), patch(
                "engines.delivery_worker._verify_render_decode",
                new_callable=AsyncMock,
            ):
                compressed = await compress_for_delivery(source)

            self.assertEqual(calls, 2)
            self.assertEqual(compressed.stat().st_size, 2048)
            self.assertTrue(cleaned_before_retry[0])
            compressed.unlink()

    async def test_ffmpeg_timeout_uses_shared_process_reaper(self):
        import tempfile
        from pathlib import Path
        from engines.delivery_worker import compress_for_delivery, MAX_UPLOAD_BYTES

        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "large.mp4"
            source.write_bytes(b"x" * (MAX_UPLOAD_BYTES + 1))
            state = {"terminated": False, "killed": False, "waited": False}

            class TimedOutFfmpeg:
                returncode = -15

                async def communicate(self):
                    raise asyncio.TimeoutError

                def terminate(self):
                    state["terminated"] = True

                def kill(self):
                    state["killed"] = True

                async def wait(self):
                    state["waited"] = True
                    return -15

            async def spawn(*command, **kwargs):
                return TimedOutFfmpeg()

            with patch(
                "engines.delivery_worker.asyncio.create_subprocess_exec",
                side_effect=spawn,
            ):
                with self.assertRaisesRegex(RuntimeError, "10 Minuten"):
                    await compress_for_delivery(source)

            self.assertTrue(state["terminated"])
            self.assertTrue(state["waited"])
            self.assertFalse(state["killed"])
            self.assertEqual(list(Path(tmp).glob("*.delivery.mp4")), [])

    async def test_ffprobe_timeout_uses_shared_process_reaper(self):
        import tempfile
        from pathlib import Path
        from engines.delivery_worker import compress_for_delivery, MAX_UPLOAD_BYTES

        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "large.mp4"
            source.write_bytes(b"x" * (MAX_UPLOAD_BYTES + 1))
            state = {"terminated": False, "waited": False}
            ffmpeg_calls = 0
            probe_calls = 0

            class FakeFfmpeg:
                returncode = 0

                async def communicate(self):
                    return b"", b""

                async def wait(self):
                    return 0

            class TimedOutProbe:
                returncode = -15

                async def communicate(self):
                    raise asyncio.TimeoutError

                def terminate(self):
                    state["terminated"] = True

                def kill(self):
                    pass

                async def wait(self):
                    state["waited"] = True
                    return -15

            class ValidProbe:
                returncode = 0

                async def communicate(self):
                    return b'{"streams":[{"codec_type":"video"}]}', b""

            async def spawn(*command, **kwargs):
                nonlocal ffmpeg_calls, probe_calls
                if command[0] == "ffprobe":
                    probe_calls += 1
                    return TimedOutProbe() if probe_calls == 1 else ValidProbe()
                ffmpeg_calls += 1
                Path(command[-1]).write_bytes(b"v" * 2048)
                return FakeFfmpeg()

            with patch(
                "engines.delivery_worker.asyncio.create_subprocess_exec",
                side_effect=spawn,
            ), patch(
                "engines.delivery_worker._verify_render_decode",
                new_callable=AsyncMock,
            ):
                compressed = await compress_for_delivery(source)

            self.assertEqual(ffmpeg_calls, 2)
            self.assertEqual(probe_calls, 2)
            self.assertTrue(state["terminated"])
            self.assertTrue(state["waited"])
            self.assertTrue(compressed.is_file())
            compressed.unlink()

    async def test_compression_cancellation_stops_ffprobe_and_cleans_artifact(self):
        import tempfile
        from pathlib import Path
        from engines.delivery_worker import compress_for_delivery, MAX_UPLOAD_BYTES

        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "large.mp4"
            source.write_bytes(b"x" * (MAX_UPLOAD_BYTES + 1))
            probe_started = asyncio.Event()
            state = {"terminated": False, "killed": False, "waited": False}

            class FakeFfmpeg:
                returncode = 0

                async def communicate(self):
                    return b"", b""

                async def wait(self):
                    return 0

                def kill(self):
                    pass

            class BlockingProbe:
                returncode = 0

                async def communicate(self):
                    probe_started.set()
                    await asyncio.Event().wait()

                def terminate(self):
                    state["terminated"] = True

                def kill(self):
                    state["killed"] = True

                async def wait(self):
                    state["waited"] = True
                    return 0

            probe = BlockingProbe()

            async def spawn(*command, **kwargs):
                if command[0] == "ffprobe":
                    return probe
                Path(command[-1]).write_bytes(b"v" * 2048)
                return FakeFfmpeg()

            with patch(
                "engines.delivery_worker.asyncio.create_subprocess_exec",
                side_effect=spawn,
            ):
                task = asyncio.create_task(compress_for_delivery(source))
                await asyncio.wait_for(probe_started.wait(), timeout=1)
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await asyncio.wait_for(task, timeout=1)

            self.assertTrue(state["terminated"])
            self.assertTrue(state["waited"])
            self.assertFalse(state["killed"])
            self.assertEqual(list(Path(tmp).glob("*.delivery.mp4")), [])

    async def test_stopped_worker_can_be_started_again(self):
        worker = DeliveryWorker(sender=AsyncMock())

        with (
            patch("engines.delivery_worker.database.initialize"),
            patch("engines.delivery_worker.database.recover_stale_deliveries") as recover,
            patch("engines.delivery_worker.database.claim_next_delivery", return_value=None),
        ):
            for _ in range(2):
                task = asyncio.create_task(worker.start())
                await asyncio.sleep(0)
                self.assertTrue(worker.running)
                worker.stop()
                await asyncio.wait_for(task, timeout=1)
                self.assertFalse(worker.running)

            self.assertEqual(recover.call_count, 2)

    async def test_transient_heartbeat_database_error_does_not_stop_heartbeat(self):
        worker = DeliveryWorker(sender=AsyncMock())
        with (
            patch(
                "engines.delivery_worker.database.heartbeat_delivery",
                side_effect=[
                    RuntimeError("temporary sqlite busy"),
                    WorkerOwnershipError("lease lost"),
                ],
            ) as heartbeat,
            patch(
                "engines.delivery_worker.asyncio.sleep",
                new=AsyncMock(side_effect=[None, None]),
            ),
        ):
            await asyncio.wait_for(worker._heartbeat_loop("job-123", "lease-token"), timeout=1)

        self.assertEqual(heartbeat.call_count, 2)

    async def test_three_consecutive_heartbeat_failures_signal_lease_loss(self):
        worker = DeliveryWorker(sender=AsyncMock())
        lease_lost = asyncio.Event()
        with (
            patch(
                "engines.delivery_worker.database.heartbeat_delivery",
                side_effect=[
                    RuntimeError("sqlite busy 1"),
                    RuntimeError("sqlite busy 2"),
                    RuntimeError("sqlite unavailable 3"),
                ],
            ) as heartbeat,
            patch(
                "engines.delivery_worker.asyncio.sleep",
                new=AsyncMock(side_effect=[None, None, None]),
            ),
        ):
            await asyncio.wait_for(
                worker._heartbeat_loop("job-123", "lease-token", lease_lost),
                timeout=1,
            )

        self.assertEqual(heartbeat.call_count, 3)
        self.assertTrue(lease_lost.is_set())

    async def test_successful_heartbeat_resets_consecutive_failure_count(self):
        worker = DeliveryWorker(sender=AsyncMock())
        lease_lost = asyncio.Event()
        with (
            patch(
                "engines.delivery_worker.database.heartbeat_delivery",
                side_effect=[
                    RuntimeError("temporary sqlite busy"),
                    None,
                    RuntimeError("sqlite busy 1"),
                    RuntimeError("sqlite busy 2"),
                    RuntimeError("sqlite unavailable 3"),
                ],
            ) as heartbeat,
            patch(
                "engines.delivery_worker.asyncio.sleep",
                new=AsyncMock(side_effect=[None, None, None, None, None]),
            ),
        ):
            await asyncio.wait_for(
                worker._heartbeat_loop("job-123", "lease-token", lease_lost),
                timeout=1,
            )

        self.assertEqual(heartbeat.call_count, 5)
        self.assertTrue(lease_lost.is_set())

    async def test_transient_recovery_failure_is_retried(self):
        worker = DeliveryWorker(sender=AsyncMock())
        recovery_calls = 0

        def recover(_timeout):
            nonlocal recovery_calls
            recovery_calls += 1
            if recovery_calls == 1:
                raise RuntimeError("database temporarily unavailable")
            return 0

        def stop_after_recovery(_worker_id):
            worker.stop()
            return None

        with (
            patch(
                "engines.delivery_worker.database.recover_stale_deliveries",
                side_effect=recover,
            ),
            patch(
                "engines.delivery_worker.database.claim_next_delivery",
                side_effect=stop_after_recovery,
            ),
            patch("engines.delivery_worker.IDLE_INTERVAL", 0.01),
        ):
            await asyncio.wait_for(worker.start(), timeout=1)

        self.assertEqual(recovery_calls, 2)
        self.assertFalse(worker.running)




class DeliveryHeartbeatLongUploadLeaseTests(unittest.IsolatedAsyncioTestCase):
    async def test_heartbeat_prevents_recovery_during_upload_longer_than_lease_timeout(self):
        import tempfile
        from pathlib import Path
        from engines import database
        from engines.delivery_worker import DeliveryWorker
        original_db_path = database.DB_PATH
        with tempfile.TemporaryDirectory() as tmp:
            database.DB_PATH = Path(tmp) / "heartbeat-long-upload.sqlite3"
            database.initialize()
            try:
                job_id = database.create_job(14001, "long upload lease heartbeat")
                database.claim_next_job("render-worker")
                output = Path(tmp) / "ready.mp4"
                output.write_bytes(b"video")
                database.update_job(job_id, "render-worker", output_path=str(output))
                claimed = database.claim_next_delivery("delivery-worker")
                worker = DeliveryWorker(sender=None)
                started = asyncio.Event()
                async def slow_sender(_job):
                    started.set()
                    await asyncio.sleep(1.35)  # exceeds the stale lease cutoff below
                worker.sender = slow_sender
                recovered_counts = []
                async def monitor_recovery():
                    while not started.is_set():
                        await asyncio.sleep(0.02)
                    deadline = asyncio.get_running_loop().time() + 1.15
                    while asyncio.get_running_loop().time() < deadline:
                        recovered_counts.append(database.recover_stale_deliveries(1))
                        await asyncio.sleep(0.08)
                with (
                    patch("engines.delivery_worker.HEARTBEAT_INTERVAL", 0.12),
                    # This lease test uses a synthetic byte file and is about
                    # heartbeat ownership, not the real FFmpeg decode path.
                    patch(
                        "engines.delivery_worker._verify_render_decode",
                        new=AsyncMock(),
                    ),
                ):
                    monitor = asyncio.create_task(monitor_recovery())
                    await asyncio.wait_for(worker._deliver(claimed), timeout=4)
                    await monitor
                self.assertTrue(recovered_counts)
                self.assertTrue(all(count == 0 for count in recovered_counts))
                self.assertEqual(database.get_job(job_id)["delivery_status"], "sent")
            finally:
                database.DB_PATH = original_db_path


class DeliveryLeaseLostDuringUploadTests(unittest.IsolatedAsyncioTestCase):
    async def test_lost_lease_cancels_active_sender_without_mutating_new_owner(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "lease-lost.mp4"
            output.write_bytes(b"video")
            await self._exercise_lost_lease_sender(str(output))

    async def _exercise_lost_lease_sender(self, output_path):
        worker = DeliveryWorker(sender=None)
        sender_started = asyncio.Event()
        sender_cancelled = asyncio.Event()
        async def sender(_job):
            sender_started.set()
            try:
                await asyncio.Event().wait()
            finally:
                sender_cancelled.set()
        worker.sender = sender
        with (
            patch("engines.delivery_worker.compress_for_delivery", new=AsyncMock(return_value=None)),
            patch("engines.delivery_worker.HEARTBEAT_INTERVAL", 0.001),
            patch("engines.delivery_worker.database.heartbeat_delivery", side_effect=WorkerOwnershipError("lease reclaimed")),
            patch("engines.delivery_worker.database.finish_delivery") as finish,
            patch("engines.delivery_worker.database.fail_delivery") as fail,
        ):
            await asyncio.wait_for(worker._deliver({
                "id":"lease-race-job", "output_path":output_path,
                "delivery_worker_id":"old-owner-token", "delivery_attempts":1,
            }), timeout=1)
        self.assertTrue(sender_started.is_set())
        self.assertTrue(sender_cancelled.is_set())
        finish.assert_not_called()
        fail.assert_not_called()


class DeliveryLeaseLostDuringCompressionTests(unittest.IsolatedAsyncioTestCase):
    async def test_lost_lease_during_compression_prevents_telegram_upload_start(self):
        import tempfile
        from pathlib import Path
        from engines.delivery_worker import DeliveryWorker

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "ready.mp4"
            output.write_bytes(b"video")
            sender = AsyncMock()

            async def slow_compression(_path):
                await asyncio.sleep(0.02)
                return None

            with (
                patch(
                    "engines.delivery_worker.compress_for_delivery",
                    new=AsyncMock(side_effect=slow_compression),
                ),
                patch("engines.delivery_worker.HEARTBEAT_INTERVAL", 0.001),
                patch(
                    "engines.delivery_worker.database.heartbeat_delivery",
                    side_effect=WorkerOwnershipError("lease reclaimed during compression"),
                ),
                patch("engines.delivery_worker.database.finish_delivery") as finish,
                patch("engines.delivery_worker.database.fail_delivery") as fail,
            ):
                worker = DeliveryWorker(sender=sender)
                await asyncio.wait_for(
                    worker._deliver({
                        "id": "lease-lost-compression",
                        "output_path": str(output),
                        "delivery_worker_id": "old-owner-token",
                        "delivery_attempts": 1,
                    }),
                    timeout=1,
                )

            sender.assert_not_awaited()
            finish.assert_not_called()
            fail.assert_not_called()


class DeliveryMotionVideoStreamMappingTests(unittest.IsolatedAsyncioTestCase):
    async def test_compression_maps_motion_video_not_attached_cover_art(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import AsyncMock, patch
        from engines.delivery_worker import compress_for_delivery, MAX_UPLOAD_BYTES

        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "oversized.mp4"
            source.write_bytes(b"x" * (MAX_UPLOAD_BYTES + 1))
            commands = []

            class FakeProcess:
                returncode = 0
                async def communicate(self):
                    return b"", b""

            class FakeProbe:
                returncode = 0
                async def communicate(self):
                    # ffprobe can report attached cover art as a video stream;
                    # renderer must choose the non-attached motion stream.
                    return b'{"streams":[{"codec_type":"video","disposition":{"attached_pic":0}}]}', b""

            async def spawn(*args, **kwargs):
                commands.append(args)
                if args[0] == "ffprobe":
                    return FakeProbe()
                Path(args[-1]).write_bytes(b"v" * 2048)
                return FakeProcess()

            with (
                patch("engines.delivery_worker.asyncio.create_subprocess_exec", side_effect=spawn),
                patch("engines.delivery_worker._verify_render_decode", new=AsyncMock()),
            ):
                compressed = await compress_for_delivery(source)
            try:
                ffmpeg = commands[0]
                self.assertIn("0:V:0", ffmpeg)
                self.assertNotIn("0:v:0", ffmpeg)
                self.assertIn("0:a?", ffmpeg)
            finally:
                compressed.unlink(missing_ok=True)



class DeliveryTelegramRejectionClassificationTests(unittest.IsolatedAsyncioTestCase):
    async def _run_sender_error(self, error):
        import tempfile
        from pathlib import Path
        from unittest.mock import AsyncMock, patch
        from engines.delivery_worker import DeliveryWorker

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "ready.mp4"
            output.write_bytes(b"video")
            worker = DeliveryWorker(sender=AsyncMock(side_effect=error))
            with (
                patch("engines.delivery_worker.compress_for_delivery", new=AsyncMock(return_value=None)),
                patch("engines.delivery_worker.database.finish_delivery") as finish,
                patch("engines.delivery_worker.database.fail_delivery") as fail,
                patch("engines.delivery_worker.database.quarantine_delivery") as quarantine,
            ):
                await worker._deliver({
                    "id": "known-rejection-job", "output_path": str(output),
                    "delivery_worker_id": "owner-token", "delivery_attempts": 2,
                })
            finish.assert_not_called()
            return fail, quarantine

    async def test_explicit_retry_after_rejection_is_retried_with_server_delay(self):
        from engines.delivery_worker import RetryableDeliveryError
        fail, quarantine = await self._run_sender_error(
            RetryableDeliveryError("rate limited", retry_after_seconds=75)
        )
        fail.assert_called_once()
        self.assertEqual(fail.call_args.args[3], 75)
        self.assertTrue(fail.call_args.kwargs["retry_on_error"])
        quarantine.assert_not_called()

    async def test_explicit_permanent_telegram_rejection_is_not_quarantined_or_retried(self):
        from engines.delivery_worker import PermanentDeliveryError
        fail, quarantine = await self._run_sender_error(
            PermanentDeliveryError("chat forbidden")
        )
        fail.assert_called_once()
        self.assertFalse(fail.call_args.kwargs["retry_on_error"])
        quarantine.assert_not_called()

    async def test_network_failure_remains_quarantined_as_ambiguous(self):
        fail, quarantine = await self._run_sender_error(ConnectionError("connection reset"))
        fail.assert_not_called()
        quarantine.assert_called_once()


class DeliveryAttachedPictureProbeValidationTests(unittest.IsolatedAsyncioTestCase):
    async def test_attached_picture_only_probe_result_is_rejected_and_cleaned(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import AsyncMock, patch
        from engines.delivery_worker import compress_for_delivery, MAX_UPLOAD_BYTES, PermanentDeliveryError

        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "large.mp4"
            source.write_bytes(b"x" * (MAX_UPLOAD_BYTES + 1))
            commands = []

            class FakeProcess:
                returncode = 0
                async def communicate(self): return b"", b""

            class AttachedPictureProbe:
                returncode = 0
                async def communicate(self):
                    return b'{"streams":[{"codec_type":"video","disposition":{"attached_pic":1}}]}', b""

            async def spawn(*args, **kwargs):
                commands.append(args)
                if args[0] == "ffprobe":
                    return AttachedPictureProbe()
                Path(args[-1]).write_bytes(b"not-a-real-video")
                return FakeProcess()

            with (
                patch("engines.delivery_worker.asyncio.create_subprocess_exec", side_effect=spawn),
                patch("engines.delivery_worker._verify_render_decode", new=AsyncMock()) as decode,
            ):
                with self.assertRaises(PermanentDeliveryError):
                    await compress_for_delivery(source)
            self.assertEqual(sum(args[0] == "ffmpeg" for args in commands), 6)
            self.assertEqual(sum(args[0] == "ffprobe" for args in commands), 6)
            decode.assert_not_awaited()
            self.assertEqual(list(Path(tmp).glob("*.delivery.mp4")), [])



class TelegramDeliverySenderClassificationTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        import os
        os.environ.setdefault("TELEGRAM_BOT_TOKEN", "123456:TEST_TOKEN")
        import bot
        cls.bot_module = bot

    async def test_retry_after_is_classified_as_safe_retry_with_exact_delay(self):
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import AsyncMock
        from telegram.error import RetryAfter
        from engines.delivery_worker import RetryableDeliveryError, MAX_UPLOAD_BYTES

        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "ready.mp4"
            video.write_bytes(b"video")
            app = SimpleNamespace(bot=SimpleNamespace(send_video=AsyncMock(side_effect=RetryAfter(73))))
            with self.assertRaises(RetryableDeliveryError) as raised:
                await self.bot_module.send_delivery(app, {"output_path": str(video), "user_id": 123})
            self.assertEqual(raised.exception.retry_after_seconds, 73)
            app.bot.send_video.assert_awaited_once()

    async def test_network_oserror_is_not_misclassified_as_permanent_file_failure(self):
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import AsyncMock
        from engines.delivery_worker import PermanentDeliveryError

        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "ready.mp4"
            video.write_bytes(b"video")
            app = SimpleNamespace(bot=SimpleNamespace(send_video=AsyncMock(side_effect=OSError("socket reset"))))
            with self.assertRaises(OSError):
                await self.bot_module.send_delivery(app, {"output_path": str(video), "user_id": 123})
            app.bot.send_video.assert_awaited_once()

    async def test_bad_request_is_permanent_and_oversize_is_rejected_before_api(self):
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import AsyncMock
        from telegram.error import BadRequest
        from engines.delivery_worker import PermanentDeliveryError, MAX_UPLOAD_BYTES

        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "ready.mp4"
            video.write_bytes(b"video")
            app = SimpleNamespace(bot=SimpleNamespace(send_video=AsyncMock(side_effect=BadRequest("invalid request"))))
            with self.assertRaises(PermanentDeliveryError):
                await self.bot_module.send_delivery(app, {"output_path": str(video), "user_id": 123})
            app.bot.send_video.assert_awaited_once()

            oversized = Path(directory) / "oversized.mp4"
            with oversized.open("wb") as stream:
                stream.truncate(MAX_UPLOAD_BYTES + 1)
            app.bot.send_video.reset_mock()
            with self.assertRaisesRegex(PermanentDeliveryError, "Versandlimit"):
                await self.bot_module.send_delivery(app, {"output_path": str(oversized), "user_id": 123})
            app.bot.send_video.assert_not_awaited()


class BoundedSubprocessOutputTests(unittest.IsolatedAsyncioTestCase):
    async def test_stream_reader_caps_retained_bytes_and_preserves_diagnostic_tail(self):
        from engines.delivery_worker import _read_stream_bounded

        reader = asyncio.StreamReader()
        reader.feed_data(b"a" * 64)
        reader.feed_data(b"b" * 64)
        reader.feed_eof()

        retained, overflow = await _read_stream_bounded(
            reader, 80, keep_tail=True
        )
        self.assertTrue(overflow)
        self.assertEqual(len(retained), 80)
        self.assertEqual(retained, b"a" * 16 + b"b" * 64)

    async def test_stream_reader_caps_probe_json_prefix_and_flags_overflow(self):
        from engines.delivery_worker import _read_stream_bounded

        reader = asyncio.StreamReader()
        reader.feed_data(b"x" * 100)
        reader.feed_eof()

        retained, overflow = await _read_stream_bounded(reader, 32)
        self.assertTrue(overflow)
        self.assertEqual(retained, b"x" * 32)

    async def test_communicate_bounded_drains_stdout_and_stderr_concurrently(self):
        from engines.delivery_worker import _communicate_bounded

        def stream(data):
            reader = asyncio.StreamReader()
            reader.feed_data(data)
            reader.feed_eof()
            return reader

        class Child:
            stdout = stream(b"o" * 128)
            stderr = stream(b"e" * 128)
            async def wait(self):
                return 0

        stdout, stderr, out_overflow, err_overflow = await _communicate_bounded(
            Child(), stdout_limit=64, stderr_limit=64
        )
        self.assertEqual(stdout, b"o" * 64)
        self.assertEqual(stderr, b"e" * 64)
        self.assertTrue(out_overflow)
        self.assertTrue(err_overflow)


if __name__ == "__main__":
    unittest.main()
