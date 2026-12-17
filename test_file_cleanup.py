import os
import multiprocessing
import tempfile
import unittest
from pathlib import Path

from engines.file_cleanup import (
    cleanup_delivered_outputs, cleanup_stale_uploads,
    cleanup_stale_delivery_artifacts,
)


class StaleUploadCleanupTests(unittest.TestCase):
    def test_removes_only_expired_unprotected_top_level_mp4_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            expired = root / "expired.mp4"
            fresh = root / "fresh.mp4"
            queued = root / "queued.mp4"
            other = root / "notes.txt"
            output_dir = root / "output"
            output_dir.mkdir()
            rendered = output_dir / "rendered.mp4"

            for path in (expired, fresh, queued, other, rendered):
                path.write_bytes(b"data")

            os.utime(expired, (100, 100))
            os.utime(queued, (100, 100))
            os.utime(fresh, (950, 950))
            removed = cleanup_stale_uploads(
                root,
                max_age_seconds=100,
                now=1000,
                protected_paths={str(queued.resolve())},
            )

            self.assertEqual(removed, 1)
            self.assertFalse(expired.exists())
            self.assertTrue(fresh.exists())
            self.assertTrue(queued.exists())
            self.assertTrue(other.exists())
            self.assertTrue(rendered.exists())

    def test_only_eligible_delivered_outputs_are_removed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "output"
            root.mkdir()
            delivered = root / "delivered.mp4"
            pending = root / "pending.mp4"
            outside = Path(directory) / "outside.mp4"
            for path in (delivered, pending, outside):
                path.write_bytes(b"video")
            removed = cleanup_delivered_outputs(
                root, {str(delivered), str(outside)}
            )
            self.assertEqual(removed, 1)
            self.assertFalse(delivered.exists())
            self.assertTrue(pending.exists())
            self.assertTrue(outside.exists())
            outside.unlink()

    def test_missing_directory_is_safe(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing"
            self.assertEqual(cleanup_stale_uploads(missing), 0)

    def test_rejects_nonpositive_or_non_integer_age(self):
        with tempfile.TemporaryDirectory() as directory:
            for value in (0, -1, True, 1.5, "3600", None):
                with self.subTest(value=value):
                    with self.assertRaises(ValueError):
                        cleanup_stale_uploads(directory, max_age_seconds=value)

    def test_rejects_invalid_current_time(self):
        with tempfile.TemporaryDirectory() as directory:
            for value in (True, float("nan"), float("inf"), "1000", object()):
                with self.subTest(value=repr(value)):
                    with self.assertRaises(ValueError):
                        cleanup_stale_uploads(directory, now=value)

    def test_stale_cleanup_skips_all_files_if_protected_path_cannot_resolve(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            expired = root / "expired.mp4"
            expired.write_bytes(b"keep")
            os.utime(expired, (100, 100))
            original_resolve = Path.resolve

            def fail_protected_path(path, *args, **kwargs):
                if str(path) == "protected.mp4":
                    raise PermissionError("blocked")
                return original_resolve(path, *args, **kwargs)

            with patch.object(Path, "resolve", fail_protected_path):
                removed = cleanup_stale_uploads(
                    root, max_age_seconds=10, now=1000,
                    protected_paths={"protected.mp4"},
                )

            self.assertEqual(removed, 0)
            self.assertTrue(expired.exists())

    def test_delivered_cleanup_skips_if_root_cannot_resolve(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "output"
            root.mkdir()
            candidate = root / "delivered.mp4"
            candidate.write_bytes(b"keep")
            original_resolve = Path.resolve

            def fail_root(path, *args, **kwargs):
                if path == root:
                    raise PermissionError("blocked")
                return original_resolve(path, *args, **kwargs)

            with patch.object(Path, "resolve", fail_root):
                removed = cleanup_delivered_outputs(root, {str(candidate)})

            self.assertEqual(removed, 0)
            self.assertTrue(candidate.exists())

    def test_stale_upload_cleanup_does_not_follow_symlinks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "uploads"
            root.mkdir()
            outside = Path(directory) / "outside.mp4"
            link = root / "linked.mp4"
            outside.write_bytes(b"keep")
            try:
                link.symlink_to(outside)
            except (OSError, NotImplementedError):
                self.skipTest("Symlinks are not supported")
            os.utime(link, (100, 100), follow_symlinks=False)
            removed = cleanup_stale_uploads(root, max_age_seconds=10, now=1000)
            self.assertEqual(removed, 0)
            self.assertTrue(link.is_symlink())
            self.assertTrue(outside.exists())

    def test_delivered_cleanup_does_not_follow_symlinks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "output"
            root.mkdir()
            outside = Path(directory) / "outside.mp4"
            link = root / "linked.mp4"
            outside.write_bytes(b"keep")
            try:
                link.symlink_to(outside)
            except (OSError, NotImplementedError):
                self.skipTest("Symlinks are not supported")
            removed = cleanup_delivered_outputs(root, {str(link)})
            self.assertEqual(removed, 0)
            self.assertTrue(link.is_symlink())
            self.assertTrue(outside.exists())

    def test_delivered_cleanup_handles_path_resolution_errors(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "output"
            root.mkdir()
            candidate = root / "delivered.mp4"
            candidate.write_bytes(b"keep")
            original_resolve = Path.resolve

            calls = 0

            def fail_candidate_parent(path, *args, **kwargs):
                nonlocal calls
                if path == candidate.parent:
                    calls += 1
                    if calls == 2:
                        raise OSError("permission denied")
                return original_resolve(path, *args, **kwargs)

            with patch.object(Path, "resolve", fail_candidate_parent):
                removed = cleanup_delivered_outputs(root, {str(candidate)})

            self.assertEqual(removed, 0)
            self.assertTrue(candidate.exists())

    def test_stale_cleanup_does_not_remove_fifo_named_mp4(self):
        if not hasattr(os, "mkfifo"):
            self.skipTest("FIFO files are not supported")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fifo = root / "pipe.mp4"
            os.mkfifo(fifo)
            removed = cleanup_stale_uploads(
                root, max_age_seconds=1, now=10_000
            )
            self.assertEqual(removed, 0)
            self.assertTrue(fifo.exists())

    def test_delivered_cleanup_does_not_remove_fifo_named_mp4(self):
        if not hasattr(os, "mkfifo"):
            self.skipTest("FIFO files are not supported")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "output"
            root.mkdir()
            fifo = root / "pipe.mp4"
            os.mkfifo(fifo)
            removed = cleanup_delivered_outputs(root, {str(fifo)})
            self.assertEqual(removed, 0)
            self.assertTrue(fifo.exists())

    def test_cleanup_refuses_symlinked_directory_roots(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            real_uploads = base / "real_uploads"
            real_outputs = base / "real_outputs"
            real_uploads.mkdir()
            real_outputs.mkdir()
            upload = real_uploads / "old.mp4"
            output = real_outputs / "delivered.mp4"
            upload.write_bytes(b"keep")
            output.write_bytes(b"keep")
            upload_link = base / "uploads_link"
            output_link = base / "outputs_link"
            try:
                upload_link.symlink_to(real_uploads, target_is_directory=True)
                output_link.symlink_to(real_outputs, target_is_directory=True)
            except (OSError, NotImplementedError):
                self.skipTest("Directory symlinks are not supported")

            self.assertEqual(
                cleanup_stale_uploads(upload_link, max_age_seconds=1, now=1000),
                0,
            )
            self.assertEqual(
                cleanup_delivered_outputs(output_link, {str(output)}),
                0,
            )
            self.assertTrue(upload.exists())
            self.assertTrue(output.exists())



def _cleanup_delivered_path_from_process(directory: str, candidate: str, result_queue) -> None:
    try:
        from engines.file_cleanup import cleanup_delivered_outputs
        result_queue.put(("ok", cleanup_delivered_outputs(directory, {candidate})))
    except BaseException as exc:
        result_queue.put(("error", f"{type(exc).__name__}: {exc}"))


class MultiProcessRetentionRaceTests(unittest.TestCase):
    def test_two_maintenance_processes_racing_to_delete_same_expired_output_are_safe(self):
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory) / "output"
            output_dir.mkdir()
            candidate = output_dir / "delivered.mp4"
            candidate.write_bytes(b"already-delivered")
            context = multiprocessing.get_context("spawn")
            results = context.Queue()
            processes = [
                context.Process(
                    target=_cleanup_delivered_path_from_process,
                    args=(str(output_dir), str(candidate), results),
                )
                for _ in range(2)
            ]
            try:
                for process in processes:
                    process.start()
                for process in processes:
                    process.join(timeout=15)
                self.assertTrue(all(not process.is_alive() for process in processes))
                self.assertEqual([process.exitcode for process in processes], [0, 0])
                received = [results.get(timeout=5) for _ in processes]
            finally:
                for process in processes:
                    if process.is_alive():
                        process.terminate()
                        process.join(timeout=5)
                results.close()
                results.join_thread()

            self.assertEqual([status for status, _ in received], ["ok", "ok"])
            self.assertEqual(sum(value for _, value in received), 1)
            self.assertFalse(candidate.exists())



class StaleRenderArtifactCleanupTests(unittest.TestCase):
    def test_removes_only_expired_uuid_processing_mp4s(self):
        from engines.file_cleanup import cleanup_stale_render_artifacts

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stale = root / ("final." + "a" * 32 + ".processing.mp4")
            fresh = root / ("active." + "b" * 32 + ".processing.mp4")
            malformed = root / "manual.processing.mp4"
            unrelated = root / "normal.mp4"
            for item in (stale, fresh, malformed, unrelated):
                item.write_bytes(b"data")
            os.utime(stale, (100, 100))
            os.utime(fresh, (99_900, 99_900))
            removed = cleanup_stale_render_artifacts(
                root, max_age_seconds=43_200, now=100_000
            )
            self.assertEqual(removed, 1)
            self.assertFalse(stale.exists())
            self.assertTrue(fresh.exists())
            self.assertTrue(malformed.exists())
            self.assertTrue(unrelated.exists())

    def test_never_unlinks_symlink_or_fifo_renderer_temp(self):
        from engines.file_cleanup import cleanup_stale_render_artifacts

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            outside = root / "outside.mp4"
            link = root / ("linked." + "c" * 32 + ".processing.mp4")
            outside.write_bytes(b"keep")
            try:
                link.symlink_to(outside)
            except (OSError, NotImplementedError):
                self.skipTest("Symlinks are not supported")
            os.utime(link, (100, 100), follow_symlinks=False)
            self.assertEqual(
                cleanup_stale_render_artifacts(root, max_age_seconds=1, now=1000),
                0,
            )
            self.assertTrue(link.is_symlink())
            self.assertEqual(outside.read_bytes(), b"keep")

            if not hasattr(os, "mkfifo"):
                self.skipTest("FIFO files are not supported")
            fifo = root / ("pipe." + "d" * 32 + ".processing.mp4")
            os.mkfifo(fifo)
            os.utime(fifo, (100, 100))
            self.assertEqual(
                cleanup_stale_render_artifacts(root, max_age_seconds=1, now=1000),
                0,
            )
            self.assertTrue(fifo.exists())

    def test_rejects_invalid_age_and_time_values(self):
        from engines.file_cleanup import cleanup_stale_render_artifacts

        with tempfile.TemporaryDirectory() as directory:
            for age in (0, -1, True, 1.5):
                with self.subTest(age=age), self.assertRaises(ValueError):
                    cleanup_stale_render_artifacts(directory, max_age_seconds=age)
            for now in (True, float("nan"), float("inf"), "100"):
                with self.subTest(now=now), self.assertRaises(ValueError):
                    cleanup_stale_render_artifacts(directory, now=now)


    def test_refuses_symlinked_render_artifact_root(self):
        from engines.file_cleanup import cleanup_stale_render_artifacts

        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            real_root = base / "real-output"
            real_root.mkdir()
            stale = real_root / ("render." + "f" * 32 + ".processing.mp4")
            stale.write_bytes(b"keep")
            os.utime(stale, (1, 1))
            linked_root = base / "linked-output"
            try:
                linked_root.symlink_to(real_root, target_is_directory=True)
            except (OSError, NotImplementedError):
                self.skipTest("Directory symlinks are not supported")

            self.assertEqual(
                cleanup_stale_render_artifacts(
                    linked_root, max_age_seconds=1, now=1000
                ),
                0,
            )
            self.assertTrue(stale.exists())

    def test_rejects_extreme_integer_render_cleanup_clock(self):
        from engines.file_cleanup import cleanup_stale_render_artifacts

        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "Zeitstempel"):
                cleanup_stale_render_artifacts(
                    directory, max_age_seconds=10, now=10 ** 1000
                )



class StaleDeliveryArtifactCleanupTests(unittest.TestCase):
    def test_removes_only_old_uuid_delivery_copies_and_preserves_active_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stale = root / ("render." + "a" * 32 + ".delivery.mp4")
            fresh = root / ("render." + "b" * 32 + ".delivery.mp4")
            active = root / ("active." + "c" * 32 + ".delivery.mp4")
            unrelated = root / "notes.delivery.mp4"
            for path in (stale, fresh, active, unrelated):
                path.write_bytes(b"artifact")
            os.utime(stale, (100, 100))
            os.utime(active, (100, 100))
            os.utime(fresh, (950, 950))
            removed = cleanup_stale_delivery_artifacts(
                root, max_age_seconds=100, now=1000,
                protected_paths={str(root / "active.mp4")},
            )
            self.assertEqual(removed, 1)
            self.assertFalse(stale.exists())
            self.assertTrue(fresh.exists())
            self.assertTrue(active.exists())
            self.assertTrue(unrelated.exists())

    def test_does_not_follow_symlink_or_remove_fifo_delivery_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            outside = Path(directory).parent / (Path(directory).name + "-outside.mp4")
            outside.write_bytes(b"outside")
            link = root / ("render." + "d" * 32 + ".delivery.mp4")
            try:
                link.symlink_to(outside)
            except (OSError, NotImplementedError):
                outside.unlink(missing_ok=True)
                self.skipTest("Symlinks are not supported")
            os.utime(link, (1, 1), follow_symlinks=False)
            self.assertEqual(cleanup_stale_delivery_artifacts(root, max_age_seconds=1, now=1000), 0)
            self.assertTrue(link.is_symlink())
            self.assertTrue(outside.exists())
            outside.unlink(missing_ok=True)

    def test_invalid_age_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            for age in (0, -1, True, 1.5, "10"):
                with self.subTest(age=age), self.assertRaises(ValueError):
                    cleanup_stale_delivery_artifacts(directory, max_age_seconds=age)

    def test_extreme_integer_clock_is_rejected_without_overflow(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "Zeitstempel"):
                cleanup_stale_delivery_artifacts(
                    directory, max_age_seconds=10, now=10 ** 1000
                )



class StartupRenderArtifactRecoveryTests(unittest.IsolatedAsyncioTestCase):
    async def test_post_init_cleans_old_render_temporaries_immediately(self):
        import os
        from contextlib import nullcontext
        from unittest.mock import AsyncMock, patch
        os.environ.setdefault("TELEGRAM_BOT_TOKEN", "123456:TEST_TOKEN")
        import bot

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "output"
            output.mkdir()
            old = output / ("render." + "e" * 32 + ".processing.mp4")
            old.write_bytes(b"stale")
            os.utime(old, (1, 1))
            with (
                patch.object(bot, "VIDEO_DIR", root),
                patch.object(bot.database, "initialize"),
                patch.object(bot.database, "active_input_paths", return_value=set()),
                patch.object(bot.database, "delivered_output_paths_older_than", return_value=set()),
                patch.object(bot.database, "active_delivery_output_paths", return_value=set()),
                patch.object(bot.database, "render_maintenance_guard", return_value=nullcontext(True)),
                patch.object(bot, "create_worker", return_value=type("W", (), {"start": AsyncMock()})()),
                patch.object(bot, "DeliveryWorker", return_value=type("D", (), {"start": AsyncMock()})()),
                patch.object(bot.asyncio, "create_task", side_effect=lambda coro: coro.close()),
            ):
                app = type("App", (), {"bot_data": {}})()
                await bot.post_init(app)
            self.assertFalse(old.exists())


class PeriodicRenderArtifactRecoveryTests(unittest.IsolatedAsyncioTestCase):
    async def test_maintenance_loop_reclaims_stale_render_files(self):
        import asyncio
        import os
        from contextlib import nullcontext
        from unittest.mock import AsyncMock, patch
        os.environ.setdefault("TELEGRAM_BOT_TOKEN", "123456:TEST_TOKEN")
        import bot

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "output"
            output.mkdir()
            stale = output / ("periodic." + "f" * 32 + ".processing.mp4")
            stale.write_bytes(b"stale")
            os.utime(stale, (1, 1))

            sleep_calls = 0
            async def stop_after_one_cycle(_seconds):
                nonlocal sleep_calls
                sleep_calls += 1
                if sleep_calls > 1:
                    raise asyncio.CancelledError

            with (
                patch.object(bot, "VIDEO_DIR", root),
                patch.object(bot.database, "active_input_paths", return_value=set()),
                patch.object(bot.database, "delivered_output_paths_older_than", return_value=set()),
                patch.object(bot.database, "active_delivery_output_paths", return_value=set()),
                patch.object(bot.database, "render_maintenance_guard", return_value=nullcontext(True)),
                patch.object(bot.asyncio, "sleep", side_effect=stop_after_one_cycle),
            ):
                with self.assertRaises(asyncio.CancelledError):
                    await bot.maintenance_loop(type("App", (), {"bot_data": {}})())

            self.assertFalse(stale.exists())


class ActiveRenderRetentionRaceTests(unittest.IsolatedAsyncioTestCase):
    async def test_maintenance_skips_stale_render_cleanup_while_another_instance_renders(self):
        import asyncio
        import os
        from contextlib import nullcontext
        from unittest.mock import patch

        os.environ.setdefault("TELEGRAM_BOT_TOKEN", "123456:TEST_TOKEN")
        import bot

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "output"
            output.mkdir()
            active = output / ("active." + "a" * 32 + ".processing.mp4")
            active.write_bytes(b"still-being-written")
            os.utime(active, (1, 1))

            sleeps = 0

            async def stop_after_cycle(_seconds):
                nonlocal sleeps
                sleeps += 1
                if sleeps > 1:
                    raise asyncio.CancelledError

            with (
                patch.object(bot, "VIDEO_DIR", root),
                patch.object(bot.database, "active_input_paths", return_value=set()),
                patch.object(bot.database, "delivered_output_paths_older_than", return_value=set()),
                patch.object(bot.database, "active_delivery_output_paths", return_value=set()),
                patch.object(bot.database, "render_maintenance_guard", return_value=nullcontext(False)),
                patch.object(bot.asyncio, "sleep", side_effect=stop_after_cycle),
            ):
                with self.assertRaises(asyncio.CancelledError):
                    await bot.maintenance_loop(type("App", (), {"bot_data": {}})())

            self.assertTrue(
                active.exists(),
                "a maintenance instance must not delete an old artifact while another bot renders",
            )


if __name__ == "__main__":
    unittest.main()
