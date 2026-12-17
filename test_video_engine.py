import asyncio
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from engines.video_engine import (
    render_video, probe_video, _run, _build_command,
    _validate_audio_video_start_sync, _stream_duration_seconds, _stream_start_seconds,
    _hardware_video_bitrate_mbps,
)


    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg is required for loop termination E2E")
    async def test_infinite_ffmpeg_audio_loop_timeout_and_cancellation_reap_process(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "short-loop-source.wav"
            await _run([
                "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                "-f", "lavfi", "-i",
                "sine=frequency=440:sample_rate=48000:duration=0.25",
                "-c:a", "pcm_s16le", str(source),
            ])
            loop_command = [
                "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
                "-re", "-stream_loop", "-1", "-i", str(source),
                "-f", "null", "-",
            ]
            real_spawn = asyncio.create_subprocess_exec
            spawned = []

            async def capture_process(*args, **kwargs):
                process = await real_spawn(*args, **kwargs)
                spawned.append(process)
                return process

            with patch(
                "engines.video_engine.asyncio.create_subprocess_exec",
                side_effect=capture_process,
            ):
                with self.assertRaisesRegex(RuntimeError, "Rendering-Zeitlimit"):
                    await _run(loop_command, timeout=1.0)

            self.assertEqual(len(spawned), 1)
            timed_out = spawned.pop()
            self.assertIsNotNone(timed_out.returncode, "timed-out loop process must be reaped")
            await timed_out.wait()

            started = asyncio.Event()

            async def capture_cancelled_process(*args, **kwargs):
                process = await real_spawn(*args, **kwargs)
                spawned.append(process)
                started.set()
                return process

            with patch(
                "engines.video_engine.asyncio.create_subprocess_exec",
                side_effect=capture_cancelled_process,
            ):
                task = asyncio.create_task(_run(loop_command, timeout=30))
                await asyncio.wait_for(started.wait(), timeout=10)
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task

            self.assertEqual(len(spawned), 1)
            cancelled = spawned.pop()
            self.assertIsNotNone(cancelled.returncode, "cancelled loop process must be reaped")
            await cancelled.wait()


class VideoProcessContractTests(unittest.IsolatedAsyncioTestCase):
    async def test_child_wait_after_pipe_eof_is_bounded_and_reaped(self):
        class EOFReader:
            async def read(self, _size):
                return b""
        class Child:
            stdout = EOFReader()
            stderr = EOFReader()
            returncode = None
            def __init__(self):
                self.stopped = asyncio.Event()
                self.terminated = False
                self.reaped = False
            def terminate(self):
                self.terminated = True
                self.returncode = -15
                self.stopped.set()
            def kill(self):
                self.returncode = -9
                self.stopped.set()
            async def wait(self):
                await self.stopped.wait()
                self.reaped = True
                return self.returncode
        child = Child()
        with patch("engines.video_engine.asyncio.create_subprocess_exec", new=AsyncMock(return_value=child)):
            with self.assertRaisesRegex(RuntimeError, "Rendering-Zeitlimit"):
                await _run(["ffmpeg", "-version"], timeout=0.02)
        self.assertTrue(child.terminated)
        self.assertTrue(child.reaped)

    async def test_compat_adapter_normalizes_none_streams_and_rejects_nonbytes(self):
        class Adapter:
            stdout = None
            stderr = None
            returncode = 0
            async def communicate(self):
                return None, None
            async def wait(self):
                return 0
        with patch("engines.video_engine.asyncio.create_subprocess_exec", new=AsyncMock(return_value=Adapter())):
            self.assertEqual(await _run(["ffmpeg", "-version"]), "")

        class InvalidAdapter(Adapter):
            async def communicate(self):
                return "not-bytes", b""
        with patch("engines.video_engine.asyncio.create_subprocess_exec", new=AsyncMock(return_value=InvalidAdapter())):
            with self.assertRaisesRegex(RuntimeError, "ungültige Prozessausgabedaten"):
                await _run(["ffmpeg", "-version"])

    async def test_invalid_timeout_is_rejected_before_child_creation(self):
        for timeout in (True, 0, -1, float("nan"), float("inf"), 3601, 10**1000):
            with self.subTest(timeout=timeout), patch(
                "engines.video_engine.asyncio.create_subprocess_exec",
                new=AsyncMock(),
            ) as spawn:
                with self.assertRaisesRegex(ValueError, "Zeitlimit"):
                    await _run(["ffmpeg", "-version"], timeout=timeout)
                spawn.assert_not_awaited()

    async def test_invalid_argument_vector_is_rejected_before_child_creation(self):
        for command in ([], ["ffmpeg", ""], ["ffmpeg", "bad\x00arg"], ["ffmpeg", 7]):
            with self.subTest(command=command), patch(
                "engines.video_engine.asyncio.create_subprocess_exec",
                new=AsyncMock(),
            ) as spawn:
                with self.assertRaisesRegex(ValueError, "Prozessargumente"):
                    await _run(command)
                spawn.assert_not_awaited()


    async def test_native_tool_starts_in_its_own_process_session(self):
        class Adapter:
            stdout = None
            stderr = None
            returncode = 0
            async def communicate(self):
                return b"", b""
            async def wait(self):
                return 0

        spawn = AsyncMock(return_value=Adapter())
        with patch("engines.video_engine.asyncio.create_subprocess_exec", new=spawn):
            self.assertEqual(await _run(["ffmpeg", "-version"]), "")
        self.assertTrue(spawn.await_args.kwargs["start_new_session"])

    async def test_process_group_reaper_signals_descendants_and_reaps_leader(self):
        import signal
        from engines.process_control import terminate_process_tree

        class GroupChild:
            pid = 43210
            returncode = None
            def __init__(self):
                self.stopped = asyncio.Event()
                self.reaped = False
            async def wait(self):
                await self.stopped.wait()
                self.reaped = True
                self.returncode = -signal.SIGTERM
                return self.returncode

        child = GroupChild()
        sent = []
        group_alive = True
        def signal_group(pgid, sig):
            nonlocal group_alive
            sent.append((pgid, sig))
            if sig == signal.SIGTERM:
                group_alive = False
                child.stopped.set()
            elif sig == 0 and not group_alive:
                raise ProcessLookupError
            elif sig == signal.SIGKILL:
                raise ProcessLookupError

        with patch("engines.process_control.os.killpg", side_effect=signal_group):
            await terminate_process_tree(child, grace_seconds=0.1)
        self.assertEqual(sent, [(43210, signal.SIGTERM), (43210, 0)])
        self.assertTrue(child.reaped)

    async def test_leader_exit_does_not_skip_kill_for_ignoring_descendant(self):
        import signal
        from engines.process_control import terminate_process_tree

        class GroupChild:
            pid = 43211
            returncode = None
            def __init__(self):
                self.stopped = asyncio.Event()
                self.reaped = False
            async def wait(self):
                await self.stopped.wait()
                self.reaped = True
                self.returncode = -signal.SIGTERM
                return self.returncode

        child = GroupChild()
        sent = []
        def signal_group(pgid, sig):
            sent.append((pgid, sig))
            if sig == signal.SIGTERM:
                # The leader exits, but a simulated descendant keeps the group alive.
                child.stopped.set()
            elif sig == 0:
                return
            elif sig == signal.SIGKILL:
                raise ProcessLookupError

        with patch("engines.process_control.os.killpg", side_effect=signal_group):
            await terminate_process_tree(child, grace_seconds=0.01)
        self.assertEqual(sent[0], (43211, signal.SIGTERM))
        self.assertIn((43211, signal.SIGKILL), sent)
        self.assertTrue(child.reaped)

    async def test_shared_reaper_supports_kill_only_process_adapter(self):
        from engines.video_engine import _terminate_subprocess
        class KillOnlyChild:
            returncode = None
            def __init__(self):
                self.killed = False
                self.reaped = False
            def kill(self):
                self.killed = True
                self.returncode = -9
            async def wait(self):
                self.reaped = True
                return self.returncode
        child = KillOnlyChild()
        await _terminate_subprocess(child, grace_seconds=0.1)
        self.assertTrue(child.killed)
        self.assertTrue(child.reaped)



    async def test_repeated_cancellation_still_kills_real_process_group_descendants(self):
        import os
        import sys
        from engines.process_control import terminate_process_tree

        if os.name != "posix" or not Path("/proc").is_dir():
            self.skipTest("Linux /proc process-state inspection is required")
        with tempfile.TemporaryDirectory() as directory:
            pid_file = Path(directory) / "repeated-cancel-grandchild.pid"
            grandchild_code = (
                "import os,signal,time; "
                "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                f"open({str(pid_file)!r}, 'w').write(str(os.getpid())); "
                "time.sleep(60)"
            )
            parent_code = (
                "import subprocess,sys,time; "
                f"subprocess.Popen([sys.executable, '-c', {grandchild_code!r}]); "
                "time.sleep(60)"
            )
            process = await asyncio.create_subprocess_exec(
                sys.executable, "-c", parent_code,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
                start_new_session=True,
            )
            try:
                deadline = asyncio.get_running_loop().time() + 5
                while not pid_file.exists():
                    if asyncio.get_running_loop().time() >= deadline:
                        self.fail("grandchild did not publish its PID")
                    await asyncio.sleep(0.01)
                grandchild_pid = int(pid_file.read_text(encoding="ascii"))
                cleanup = asyncio.create_task(
                    terminate_process_tree(process, grace_seconds=0.25)
                )
                await asyncio.sleep(0.03)
                cleanup.cancel()
                await asyncio.sleep(0.03)
                cleanup.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await asyncio.wait_for(cleanup, timeout=3)
                self.assertIsNotNone(process.returncode)

                deadline = asyncio.get_running_loop().time() + 2
                while True:
                    stat_path = Path(f"/proc/{grandchild_pid}/stat")
                    if not stat_path.exists():
                        break
                    fields = stat_path.read_text(encoding="ascii").split()
                    if len(fields) > 2 and fields[2] == "Z":
                        break
                    if asyncio.get_running_loop().time() >= deadline:
                        self.fail("grandchild survived repeated cancellation during cleanup")
                    await asyncio.sleep(0.02)
            finally:
                if process.returncode is None:
                    await terminate_process_tree(process, grace_seconds=0.1)

class RealProcessTreeTerminationTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_grandchild_ignoring_sigterm_is_killed_after_leader_exits(self):
        import os
        import sys
        from engines.process_control import terminate_process_tree

        if os.name != "posix" or not Path("/proc").is_dir():
            self.skipTest("Linux /proc process-state inspection is required")
        with tempfile.TemporaryDirectory() as directory:
            pid_file = Path(directory) / "grandchild.pid"
            grandchild_code = (
                "import os,signal,time; "
                "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                f"open({str(pid_file)!r}, 'w').write(str(os.getpid())); "
                "time.sleep(60)"
            )
            parent_code = (
                "import subprocess,sys,time; "
                f"subprocess.Popen([sys.executable, '-c', {grandchild_code!r}]); "
                "time.sleep(60)"
            )
            process = await asyncio.create_subprocess_exec(
                sys.executable, "-c", parent_code,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
                start_new_session=True,
            )
            try:
                deadline = asyncio.get_running_loop().time() + 5
                while not pid_file.exists():
                    if process.returncode is not None:
                        self.fail("process-group leader exited before grandchild became ready")
                    if asyncio.get_running_loop().time() >= deadline:
                        self.fail("grandchild did not publish its PID")
                    await asyncio.sleep(0.01)
                grandchild_pid = int(pid_file.read_text(encoding="ascii"))
                await terminate_process_tree(process, grace_seconds=0.1)
                self.assertIsNotNone(process.returncode)

                deadline = asyncio.get_running_loop().time() + 2
                while True:
                    stat_path = Path(f"/proc/{grandchild_pid}/stat")
                    if not stat_path.exists():
                        break
                    fields = stat_path.read_text(encoding="ascii").split()
                    if len(fields) > 2 and fields[2] == "Z":
                        break
                    if asyncio.get_running_loop().time() >= deadline:
                        self.fail("SIGTERM-ignoring grandchild survived process-tree termination")
                    await asyncio.sleep(0.02)
            finally:
                if process.returncode is None:
                    await terminate_process_tree(process, grace_seconds=0.1)

    async def test_process_group_signal_retries_eintr_before_reaping_leader(self):
        import errno
        import signal
        from engines.process_control import terminate_process_tree

        class Child:
            pid = 43212
            returncode = None
            async def wait(self):
                self.returncode = -signal.SIGTERM
                return self.returncode

        child = Child()
        calls = []
        def interrupted_then_gone(pgid, sig):
            calls.append((pgid, sig))
            if len(calls) == 1:
                raise InterruptedError(errno.EINTR, "interrupted signal")
            raise ProcessLookupError

        with patch("engines.process_control.os.killpg", side_effect=interrupted_then_gone):
            await terminate_process_tree(child, grace_seconds=0.1)
        self.assertEqual(calls, [(43212, signal.SIGTERM), (43212, signal.SIGTERM)])
        self.assertIsNotNone(child.returncode)


class VideoFilterSafetyTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.source = Path(self.temp_dir.name) / "input.mp4"
        self.source.write_bytes(b"placeholder")
        self.output = Path(self.temp_dir.name) / "output.mp4"
        self.decode_verification_patcher = patch(
            "engines.video_engine._verify_render_decode",
            new=AsyncMock(return_value=None),
        )
        self.decode_verification_patcher.start()
        self.addCleanup(self.decode_verification_patcher.stop)

    async def test_probe_normalizes_numeric_overflow_in_format_metadata(self):
        cases = (
            '{"format":{"duration":' + str(10**1000) + '},"streams":[]}',
            '{"format":{"size":' + str(10**1000) + '},"streams":[]}',
        )
        for payload in cases:
            async def fake_run(_command, timeout=1800):
                return payload
            with self.subTest(payload=payload[:80]), patch("engines.video_engine._run", side_effect=fake_run):
                with self.assertRaisesRegex(RuntimeError, "FFprobe-(Videodauer|Dateigröße)"):
                    await probe_video(self.source)

    async def test_probe_rejects_malformed_attached_picture_disposition(self):
        cases = (
            '{"streams":[{"codec_type":"video","disposition":null}]}',
            '{"streams":[{"codec_type":"video","disposition":{"attached_pic":true}}]}',
            '{"streams":[{"codec_type":"video","disposition":{"attached_pic":2}}]}',
        )
        for payload in cases:
            async def fake_run(_command, timeout=1800):
                return payload
            with self.subTest(payload=payload), patch("engines.video_engine._run", side_effect=fake_run):
                with self.assertRaisesRegex(RuntimeError, "(?i)disposition"):
                    await probe_video(self.source)

    async def test_probe_rejects_invalid_audio_sample_rate(self):
        async def fake_run(_command, timeout=1800):
            return '{"streams":[{"codec_type":"audio","sample_rate":"0","channels":2}]}'

        with patch("engines.video_engine._run", side_effect=fake_run):
            with self.assertRaisesRegex(RuntimeError, "Samplerate"):
                await probe_video(self.source)

    async def test_probe_converts_overflowing_audio_sample_rate_to_runtime_error(self):
        async def fake_run(_command, timeout=1800):
            return '{"streams":[{"codec_type":"audio","sample_rate":1e999,"channels":2}]}'

        with patch("engines.video_engine._run", side_effect=fake_run):
            with self.assertRaisesRegex(RuntimeError, "Samplerate"):
                await probe_video(self.source)

    async def test_probe_rejects_invalid_audio_channel_metadata(self):
        cases = (
            '{"streams":[{"codec_type":"audio","sample_rate":"48000","channels":0}]}',
            '{"streams":[{"codec_type":"audio","sample_rate":"48000","channels":true}]}',
            '{"streams":[{"codec_type":"audio","channel_layout":4}]}',
        )
        for payload in cases:
            with self.subTest(payload=payload):
                async def fake_run(_command, timeout=1800):
                    return payload

                with patch("engines.video_engine._run", side_effect=fake_run):
                    with self.assertRaisesRegex(RuntimeError, "Audio-"):
                        await probe_video(self.source)

    async def test_invalid_numeric_parameter_types_are_rejected(self):
        invalid_cases = (
            {"width": True},
            {"height": 1080.0},
            {"width": 8192},
            {"width": 7680, "height": 4322},
            {"remove_audio": "false"},
            {"fps": True},
            {"crf": 19.0},
            {"speed": True},
            {"speed": float("nan")},
            {"speed": 10 ** 1000},
            {"trim_start_seconds": 10 ** 1000},
            {"trim_end_seconds": 10 ** 1000},
            {"trim_start_seconds": "2"},
            {"trim_start_seconds": True},
            {"trim_end_seconds": "8"},
            {"trim_end_seconds": True},
        )
        for options in invalid_cases:
            with self.subTest(options=options):
                with self.assertRaises(ValueError):
                    await render_video(self.source, self.output, **options)

    async def test_symlink_input_is_rejected(self):
        link = Path(self.temp_dir.name) / "input-link.mp4"
        try:
            link.symlink_to(self.source)
        except (OSError, NotImplementedError):
            self.skipTest("Symlinks are not supported")
        with self.assertRaisesRegex(ValueError, "Symbolische Links"):
            await render_video(link, self.output)

    async def test_fifo_output_target_is_rejected_before_render(self):
        import os

        fifo = Path(self.temp_dir.name) / "output-fifo.mp4"
        try:
            os.mkfifo(fifo)
        except (AttributeError, OSError, NotImplementedError):
            self.skipTest("FIFO special files are not supported")

        with patch("engines.video_engine._run") as run:
            with self.assertRaisesRegex(ValueError, "reguläre Datei"):
                await render_video(self.source, fifo)
        run.assert_not_called()

    async def test_symlink_output_is_rejected_without_touching_target(self):
        target = Path(self.temp_dir.name) / "important.mp4"
        target.write_bytes(b"keep")
        link = Path(self.temp_dir.name) / "output-link.mp4"
        try:
            link.symlink_to(target)
        except (OSError, NotImplementedError):
            self.skipTest("Symlinks are not supported")
        with self.assertRaisesRegex(ValueError, "Symbolische Links"):
            await render_video(self.source, link)
        self.assertEqual(target.read_bytes(), b"keep")
        self.assertTrue(link.is_symlink())

    async def test_probe_rejects_symlink_media_source(self):
        link = Path(self.temp_dir.name) / "probe-link.mp4"
        try:
            link.symlink_to(self.source)
        except (OSError, NotImplementedError):
            self.skipTest("Symlinks are not supported")
        with patch("engines.video_engine._run") as run:
            with self.assertRaisesRegex(ValueError, "Symbolische Links"):
                await probe_video(link)
            run.assert_not_awaited()

    async def test_output_leaf_symlink_swap_during_lstat_never_overwrites_target(self):
        import os
        import stat

        victim = Path(self.temp_dir.name) / "victim.mp4"
        victim.write_bytes(b"must-survive")
        self.output.write_bytes(b"prior-output")
        original_lstat = Path.lstat
        swapped = {"done": False}

        calls = {"output": 0}

        def racing_lstat(path, *args, **kwargs):
            result = original_lstat(path, *args, **kwargs)
            if path.absolute() == self.output.absolute():
                calls["output"] += 1
                # Swap the leaf immediately after lstat returns a regular file.
                # os.replace must replace that directory entry, never follow it.
                if calls["output"] == 1 and stat.S_ISREG(result.st_mode):
                    swapped["done"] = True
                    self.output.unlink()
                    self.output.symlink_to(victim)
            return result

        async def fake_run(command, timeout=1800):
            Path(command[-1]).write_bytes(b"rendered-video" * 256)
            return ""

        async def fake_probe(_path):
            return {
                "format": {"duration": "4"},
                "streams": [{
                    "codec_type": "video", "width": 1080, "height": 1920,
                    "avg_frame_rate": "30/1", "duration": "4",
                }],
            }

        with patch.object(Path, "lstat", racing_lstat), patch(
            "engines.video_engine._run", side_effect=fake_run
        ), patch("engines.video_engine.probe_video", side_effect=fake_probe):
            result = await render_video(self.source, self.output)

        self.assertTrue(swapped["done"])
        self.assertTrue(result["success"])
        self.assertEqual(victim.read_bytes(), b"must-survive")
        self.assertFalse(self.output.is_symlink())
        self.assertTrue(self.output.is_file())

    async def test_render_uses_unique_temporary_output_paths(self):
        paths = []

        async def fake_run(command, timeout=1800):
            paths.append(command[-1])
            Path(command[-1]).write_bytes(b"x" * 2048)
            return ""

        async def fake_probe(path):
            duration = "12" if Path(path) == self.source else "4"
            return {
                "format": {"duration": duration},
                "streams": [{
                    "codec_type": "video",
                    "width": 1080,
                    "height": 1920,
                }],
            }

        with patch("engines.video_engine._run", side_effect=fake_run), patch(
            "engines.video_engine.probe_video", side_effect=fake_probe
        ):
            await render_video(self.source, self.output)
            await render_video(self.source, self.output)

        self.assertEqual(len(paths), 2)
        self.assertNotEqual(paths[0], paths[1])
        self.assertTrue(all(".processing.mp4" in path for path in paths))

    async def test_render_decode_verification_checks_all_streams_with_ffmpeg(self):
        self.decode_verification_patcher.stop()
        calls = []

        async def fake_run(command, timeout=1800):
            calls.append((command, timeout))
            return ""

        from engines.video_engine import _verify_render_decode
        with patch("engines.video_engine._run", side_effect=fake_run):
            await _verify_render_decode(self.source)

        self.assertEqual(len(calls), 1)
        command, timeout = calls[0]
        self.assertEqual(timeout, 1800)
        self.assertIn("-xerror", command)
        self.assertIn("-err_detect", command)
        self.assertIn("explode", command)
        self.assertIn("0:V:0", command)
        self.assertNotIn("0:v:0", command)  # Exclude attached-picture streams
        self.assertIn("0:a?", command)
        self.assertEqual(command[-2:], ["null", "-"])

    async def test_render_decode_verification_rejects_symlink(self):
        self.decode_verification_patcher.stop()
        link = Path(self.temp_dir.name) / "decode-link.mp4"
        try:
            link.symlink_to(self.source)
        except (OSError, NotImplementedError):
            self.skipTest("Symlinks are not supported")
        from engines.video_engine import _verify_render_decode

        with patch("engines.video_engine._run") as run:
            with self.assertRaisesRegex(RuntimeError, "reguläre Videodatei"):
                await _verify_render_decode(link)
            run.assert_not_awaited()

    async def test_render_decode_failure_prevents_atomic_publication(self):
        async def fake_run(command, timeout=1800):
            if command[-1] != "-":
                Path(command[-1]).write_bytes(b"x" * 2048)
            elif "-f" in command and "null" in command:
                raise RuntimeError("decodierbarer Stream fehlt")
            return ""

        async def fake_probe(_path):
            return {
                "format": {"duration": "4"},
                "streams": [{
                    "codec_type": "video",
                    "width": 1080,
                    "height": 1920,
                    "avg_frame_rate": "30/1",
                }],
            }

        self.decode_verification_patcher.stop()
        with patch("engines.video_engine._run", side_effect=fake_run), patch(
            "engines.video_engine.probe_video", side_effect=fake_probe
        ):
            with self.assertRaisesRegex(RuntimeError, "decodierbarer Stream fehlt"):
                await render_video(self.source, self.output)

        self.assertFalse(self.output.exists())
        self.assertFalse(list(Path(self.temp_dir.name).glob("*.processing.mp4")))

    async def test_probe_rejects_malformed_ffprobe_json(self):
        for payload in ("not-json", "[]", '{"streams": null}', '{"streams": [], "format": null}', '{"streams": [null]}', '{"streams": ["video"]}', '{"streams": [{"codec_type": 7}]}'):
            with self.subTest(payload=payload):
                with patch("engines.video_engine._run", return_value=payload):
                    with self.assertRaises(RuntimeError):
                        await probe_video(self.source)

    async def test_probe_rejects_nonfinite_or_malformed_numeric_metadata(self):
        invalid_payloads = (
            '{"streams": [], "format": {"duration": "nan"}}',
            '{"streams": [], "format": {"duration": "inf"}}',
            '{"streams": [], "format": {"duration": "unknown"}}',
            '{"streams": [], "format": {"size": "-1"}}',
            '{"streams": [], "format": {"size": 1.5}}',
            '{"streams": [], "format": {"size": true}}',
            '{"streams": [], "format": {"duration": true}}',
            '{"streams": [{"codec_type": "video", "width": "1920"}]}',
            '{"streams": [{"codec_type": "video", "height": 0}]}',
            '{"streams": [{"codec_type": "video", "avg_frame_rate": "nan"}]}',
            '{"streams": [{"codec_type": "video", "avg_frame_rate": "1/0"}]}',
            '{"streams": [{"codec_type": "video", "avg_frame_rate": "-1/1"}]}',
            '{"streams": [{"codec_type": "video", "avg_frame_rate": true}]}',
        )
        for payload in invalid_payloads:
            with self.subTest(payload=payload), patch(
                "engines.video_engine._run", return_value=payload
            ):
                with self.assertRaisesRegex(RuntimeError, "ungültig"):
                    await probe_video(self.source)

    async def test_probe_returns_validated_metadata(self):
        payload = '{"streams": [{"codec_type": "video"}], "format": {"duration": "3"}}'
        with patch("engines.video_engine._run", return_value=payload):
            metadata = await probe_video(self.source)
        self.assertEqual(metadata["format"]["duration"], "3")
        self.assertEqual(metadata["streams"][0]["codec_type"], "video")

    async def test_safe_color_temperature_presets_are_accepted(self):
        async def fake_run(command, timeout=1800):
            Path(command[-1]).write_bytes(b"x" * 2048)
            return ""

        async def fake_probe(_path):
            return {
                "format": {"duration": "12"},
                "streams": [{
                    "codec_type": "video",
                    "width": 1080,
                    "height": 1920,
                }],
            }

        presets = (
            "colorbalance=rs=0.08:gs=0.01:bs=-0.08:rm=0.05:gm=0.00:bm=-0.05",
            "colorbalance=rs=-0.06:gs=0.00:bs=0.08:rm=-0.04:gm=0.00:bm=0.05",
        )
        with patch("engines.video_engine._run", side_effect=fake_run), patch(
            "engines.video_engine.probe_video", side_effect=fake_probe
        ):
            for preset in presets:
                result = await render_video(
                    self.source,
                    self.output,
                    video_filters=[preset],
                )
                self.assertTrue(result["success"])

    async def test_fixed_loudness_normalization_filter_is_accepted(self):
        async def fake_run(command, timeout=1800):
            Path(command[-1]).write_bytes(b"x" * 2048)
            return ""

        async def fake_probe(_path):
            return {
                "format": {"duration": "12"},
                "streams": [{"codec_type": "video", "width": 1080, "height": 1920}],
            }

        with patch("engines.video_engine._run", side_effect=fake_run), patch(
            "engines.video_engine.probe_video", side_effect=fake_probe
        ):
            result = await render_video(
                self.source,
                self.output,
                audio_filters=["loudnorm=I=-16:TP=-1.5:LRA=11"],
            )
        self.assertTrue(result["success"])

    async def test_loudness_filter_does_not_accept_extra_options(self):
        with self.assertRaisesRegex(ValueError, "Nicht erlaubter Audioeffekt"):
            await render_video(
                self.source,
                self.output,
                audio_filters=["loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json"],
            )

    async def test_video_filtergraph_injection_is_rejected(self):
        payloads = (
            "eq=contrast=1.2,drawtext=text=INJECTED",
            "eq=contrast=1.2;[0:v]null",
            "eq=contrast=1.2[unsafe]",
            "eq=contrast=1.2\nmovie=secret.mp4",
        )
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "Nicht erlaubter Videoeffekt"):
                    await render_video(
                        self.source,
                        self.output,
                        video_filters=[payload],
                    )

    async def test_audio_filtergraph_injection_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Nicht erlaubter Audioeffekt"):
            await render_video(
                self.source,
                self.output,
                audio_filters=["volume=1.5,amovie=secret.mp4"],
            )


    async def test_timed_out_ffmpeg_process_is_gracefully_terminated_and_reaped(self):
        class FakeProcess:
            def __init__(self):
                self.terminated = False
                self.killed = False
                self.waited = False

            async def communicate(self):
                raise asyncio.TimeoutError()

            def terminate(self):
                self.terminated = True

            def kill(self):
                self.killed = True

            async def wait(self):
                self.waited = True
                return -15

        process = FakeProcess()
        with patch(
            "engines.video_engine.asyncio.create_subprocess_exec",
            return_value=process,
        ):
            with self.assertRaisesRegex(RuntimeError, "Zeitlimit"):
                await _run(["ffmpeg", "-version"], timeout=0.01)

        self.assertTrue(process.terminated)
        self.assertFalse(process.killed)
        self.assertTrue(process.waited)

    async def test_cancelled_ffmpeg_process_is_terminated(self):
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

        process = FakeProcess()
        with patch(
            "engines.video_engine.asyncio.create_subprocess_exec",
            return_value=process,
        ):
            task = asyncio.create_task(_run(["ffmpeg", "-version"]))
            await asyncio.sleep(0)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task

        self.assertTrue(process.terminated)
        self.assertTrue(process.waited)

    async def test_repeated_cancellation_does_not_orphan_ffmpeg_process(self):
        exited = asyncio.Event()
        cleanup_started = asyncio.Event()
        state = {"terminated": False, "waited": False}

        class FakeProcess:
            async def communicate(self):
                await asyncio.Event().wait()

            def terminate(self):
                state["terminated"] = True

            def kill(self):
                exited.set()

            async def wait(self):
                state["waited"] = True
                cleanup_started.set()
                await exited.wait()
                return -15

        process = FakeProcess()
        with patch(
            "engines.video_engine.asyncio.create_subprocess_exec",
            return_value=process,
        ):
            task = asyncio.create_task(_run(["ffmpeg", "-version"]))
            await asyncio.sleep(0)
            task.cancel()
            await asyncio.wait_for(cleanup_started.wait(), timeout=1)
            task.cancel()
            await asyncio.sleep(0)
            self.assertFalse(task.done())
            self.assertTrue(state["terminated"])
            exited.set()
            with self.assertRaises(asyncio.CancelledError):
                await task

        self.assertTrue(state["waited"])

    async def test_triple_cancellation_still_reaps_ffmpeg_child(self):
        exited = asyncio.Event()
        cleanup_started = asyncio.Event()
        state = {"waited": False, "terminated": False}

        class FakeProcess:
            async def communicate(self):
                await asyncio.Event().wait()
            def terminate(self):
                state["terminated"] = True
            def kill(self):
                exited.set()
            async def wait(self):
                state["waited"] = True
                cleanup_started.set()
                await exited.wait()
                return -9

        process = FakeProcess()
        with patch("engines.video_engine.asyncio.create_subprocess_exec", return_value=process):
            task = asyncio.create_task(_run(["ffmpeg", "-version"]))
            await asyncio.sleep(0)
            task.cancel()
            await asyncio.wait_for(cleanup_started.wait(), timeout=1)
            task.cancel()
            await asyncio.sleep(0)
            task.cancel()
            await asyncio.sleep(0)
            self.assertFalse(task.done())
            self.assertTrue(state["waited"])
            exited.set()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=1)
        self.assertTrue(state["terminated"])
        self.assertTrue(state["waited"])

    async def test_new_safe_filters_are_accepted(self):
        async def fake_run(command, timeout=1800):
            Path(command[-1]).write_bytes(b"x" * 2048)
            return ""

        async def fake_probe(_path):
            return {
                "format": {"duration": "12.5"},
                "streams": [{
                    "codec_type": "video",
                    "width": 1080,
                    "height": 1920,
                }]
            }

        with patch("engines.video_engine._run", side_effect=fake_run), patch(
            "engines.video_engine.probe_video", side_effect=fake_probe
        ):
            result = await render_video(
                self.source,
                self.output,
                video_filters=[
                    "colorchannelmixer=.393:.769:.189:0:.349:.686:.168:0:.272:.534:.131",
                    "VIDEO_FADE_IN_1S",
                    "vflip",
                ],
                audio_filters=["AUDIO_FADE_IN_1S"],
            )

        self.assertTrue(result["success"])
        self.assertTrue(self.output.is_file())

    async def test_fade_out_markers_use_actual_video_end_time(self):
        commands = []

        async def fake_run(command, timeout=1800):
            commands.append(command)
            Path(command[-1]).write_bytes(b"x" * 2048)
            return ""

        async def fake_probe(_path):
            return {
                "format": {"duration": "12.5"},
                "streams": [{
                    "codec_type": "video",
                    "width": 1080,
                    "height": 1920,
                }],
            }

        with patch("engines.video_engine._run", side_effect=fake_run), patch(
            "engines.video_engine.probe_video", side_effect=fake_probe
        ):
            await render_video(
                self.source,
                self.output,
                video_filters=["VIDEO_FADE_OUT_1S"],
                audio_filters=["AUDIO_FADE_OUT_1S"],
            )

        command_text = " ".join(commands[-1])
        self.assertIn("fade=t=out:st=11.5:d=1", command_text)
        self.assertIn("afade=t=out:st=11.5:d=1", command_text)

    async def test_custom_fade_duration_is_clamped_to_short_output(self):
        commands = []

        async def fake_run(command, timeout=1800):
            commands.append(command)
            Path(command[-1]).write_bytes(b"x" * 2048)
            return ""

        async def fake_probe(_path):
            return {
                "format": {"duration": "0.6"},
                "streams": [{"codec_type": "video", "width": 1080, "height": 1920}],
            }

        with patch("engines.video_engine._run", side_effect=fake_run), patch(
            "engines.video_engine.probe_video", side_effect=fake_probe
        ):
            await render_video(
                self.source,
                self.output,
                video_filters=["VIDEO_FADE_OUT_4S"],
            )

        command_text = " ".join(commands[-1])
        self.assertIn("fade=t=out:st=0:d=0.6", command_text)

    async def test_custom_fade_out_markers_render_requested_durations(self):
        commands = []

        async def fake_run(command, timeout=1800):
            commands.append(command)
            Path(command[-1]).write_bytes(b"x" * 2048)
            return ""

        async def fake_probe(_path):
            return {
                "format": {"duration": "12.5"},
                "streams": [{"codec_type": "video", "width": 1080, "height": 1920}],
            }

        with patch("engines.video_engine._run", side_effect=fake_run), patch(
            "engines.video_engine.probe_video", side_effect=fake_probe
        ):
            await render_video(
                self.source,
                self.output,
                video_filters=["VIDEO_FADE_OUT_3S"],
                audio_filters=["AUDIO_FADE_OUT_2S"],
            )

        command_text = " ".join(commands[-1])
        self.assertIn("fade=t=out:st=9.5:d=3", command_text)
        self.assertIn("afade=t=out:st=10.5:d=2", command_text)

    async def test_fade_out_respects_speed_adjusted_output_duration(self):
        commands = []

        async def fake_run(command, timeout=1800):
            commands.append(command)
            Path(command[-1]).write_bytes(b"x" * 2048)
            return ""

        async def fake_probe(path):
            duration = "12" if Path(path) == self.source else "4"
            return {
                "format": {"duration": duration},
                "streams": [{
                    "codec_type": "video",
                    "width": 1080,
                    "height": 1920,
                }],
            }

        with patch("engines.video_engine._run", side_effect=fake_run), patch(
            "engines.video_engine.probe_video", side_effect=fake_probe
        ):
            await render_video(
                self.source,
                self.output,
                speed=2.0,
                trim_start_seconds=2.0,
                trim_end_seconds=10.0,
                video_filters=["VIDEO_FADE_OUT_1S"],
            )

        command = commands[-1]
        command_text = " ".join(command)
        # 8 Sekunden Quellmaterial werden bei 2x zu 4 Sekunden Ausgabe.
        # Der Fade muss nach setpts auf der 4-Sekunden-Ausgabetimeline laufen.
        self.assertIn("fade=t=out:st=3:d=1", command_text)
        video_chain = command[command.index("-vf") + 1]
        self.assertLess(video_chain.index("setpts=PTS/2.0"), video_chain.index("fade=t=out:st=3:d=1"))

    async def test_fade_in_runs_after_speed_change_on_output_timeline(self):
        commands = []

        async def fake_run(command, timeout=1800):
            commands.append(command)
            Path(command[-1]).write_bytes(b"x" * 2048)
            return ""

        async def fake_probe(path):
            duration = "8" if Path(path) == self.source else "4"
            return {
                "format": {"duration": duration},
                "streams": [{
                    "codec_type": "video",
                    "width": 1080,
                    "height": 1920,
                }],
            }

        with patch("engines.video_engine._run", side_effect=fake_run), patch(
            "engines.video_engine.probe_video", side_effect=fake_probe
        ):
            await render_video(
                self.source,
                self.output,
                speed=2.0,
                video_filters=["VIDEO_FADE_IN_2S"],
            )

        video_chain = commands[-1][commands[-1].index("-vf") + 1]
        self.assertLess(video_chain.index("setpts=PTS/2.0"), video_chain.index("fade=t=in:st=0:d=2"))

    async def test_fade_in_marker_resolves_to_safe_filter_and_duration(self):
        commands = []

        async def fake_run(command, timeout=1800):
            commands.append(command)
            Path(command[-1]).write_bytes(b"x" * 2048)
            return ""

        async def fake_probe(_path):
            return {
                "format": {"duration": "8"},
                "streams": [{
                    "codec_type": "video", "width": 1080, "height": 1920,
                    "avg_frame_rate": "30/1",
                }],
            }

        with patch("engines.video_engine._run", side_effect=fake_run), patch(
            "engines.video_engine.probe_video", side_effect=fake_probe
        ):
            await render_video(
                self.source, self.output,
                video_filters=["VIDEO_FADE_IN_3S"],
                audio_filters=["AUDIO_FADE_IN_2S"],
            )

        command = commands[-1]
        self.assertIn("fade=t=in:st=0:d=3", command[command.index("-vf") + 1])
        self.assertIn("afade=t=in:st=0:d=2", command[command.index("-af") + 1])

    async def test_fade_out_requires_valid_finite_source_duration(self):
        async def fake_probe(_path):
            return {
                "format": {"duration": "nan"},
                "streams": [],
            }

        with patch(
            "engines.video_engine.probe_video", side_effect=fake_probe
        ), patch("engines.video_engine._run") as run:
            with self.assertRaisesRegex(ValueError, "Ungültige Videodauer"):
                await render_video(
                    self.source,
                    self.output,
                    video_filters=["VIDEO_FADE_OUT_1S"],
                )
            run.assert_not_awaited()

    async def test_fade_out_marker_cannot_be_extended(self):
        with self.assertRaisesRegex(ValueError, "Nicht erlaubter Videoeffekt"):
            await render_video(
                self.source,
                self.output,
                video_filters=["VIDEO_FADE_OUT_1S:st=0"],
            )

    async def test_trim_range_is_passed_to_ffmpeg(self):
        commands = []

        async def fake_run(command, timeout=1800):
            commands.append(command)
            Path(command[-1]).write_bytes(b"x" * 2048)
            return ""

        async def fake_probe(path):
            duration = "30" if Path(path) == self.source else "15"
            return {
                "format": {"duration": duration},
                "streams": [{
                    "codec_type": "video",
                    "width": 1080,
                    "height": 1920,
                }],
            }

        with patch("engines.video_engine._run", side_effect=fake_run), patch(
            "engines.video_engine.probe_video", side_effect=fake_probe
        ):
            await render_video(
                self.source,
                self.output,
                trim_start_seconds=5,
                trim_end_seconds=20,
            )

        command = commands[-1]
        input_index = command.index("-i")
        self.assertLess(command.index("-ss"), input_index)
        self.assertLess(command.index("-t"), input_index)
        self.assertEqual(command[command.index("-ss") + 1], "5")
        self.assertEqual(command[command.index("-t") + 1], "15")

    async def test_trim_is_source_duration_before_speedup(self):
        commands = []

        async def fake_run(command, timeout=1800):
            commands.append(command)
            Path(command[-1]).write_bytes(b"x" * 2048)
            return ""

        async def fake_probe(path):
            duration = "30" if Path(path) == self.source else "5"
            return {
                "format": {"duration": duration},
                "streams": [{"codec_type": "video", "width": 1080, "height": 1920}],
            }

        with patch("engines.video_engine._run", side_effect=fake_run), patch(
            "engines.video_engine.probe_video", side_effect=fake_probe
        ):
            await render_video(
                self.source, self.output,
                speed=2.0, trim_start_seconds=4, trim_end_seconds=14,
            )

        command = commands[-1]
        self.assertLess(command.index("-ss"), command.index("-i"))
        self.assertLess(command.index("-t"), command.index("-i"))
        graph = command[command.index("-vf") + 1]
        self.assertIn("setpts=PTS/2.0", graph)
        self.assertIn("atempo=2", command[command.index("-af") + 1])

    async def test_invalid_trim_range_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Endzeitpunkt"):
            await render_video(
                self.source,
                self.output,
                trim_start_seconds=10,
                trim_end_seconds=5,
            )

    async def test_known_filter_prefixes_cannot_carry_extra_options(self):
        for value in (
            "eq=contrast=1.2:eval=frame",
            "hue=s=0:eval=frame",
            "fade=t=in:st=0:d=1:alpha=1",
            "gblur=sigma=2:steps=10",
            "colorbalance=rs=0.08:gs=0.02:bs=-0.08:rm=0.06:gm=0.01:bm=-0.06:pl=1",
        ):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "Nicht erlaubter Videoeffekt"):
                    await render_video(
                        self.source,
                        self.output,
                        video_filters=[value],
                    )

    async def test_valid_volume_filters_within_zero_to_two_are_accepted(self):
        for value in ("volume=0", "volume=0.5", "volume=1.5", "volume=2"):
            with self.subTest(value=value):
                async def fake_run(command, timeout=1800):
                    Path(command[-1]).write_bytes(b"x" * 2048)
                    return ""

                async def fake_probe(_path):
                    return {
                        "format": {"duration": "12.5"},
                        "streams": [{
                            "codec_type": "video",
                            "width": 1080,
                            "height": 1920,
                        }],
                    }

                with patch("engines.video_engine._run", side_effect=fake_run), patch(
                    "engines.video_engine.probe_video", side_effect=fake_probe
                ):
                    result = await render_video(
                        self.source,
                        self.output,
                        audio_filters=[value],
                    )
                self.assertTrue(result["success"])

    async def test_volume_filter_is_bounded_and_fully_parsed(self):
        for value in ("volume=-1", "volume=2.1", "volume=1:eval=frame", "volume=nan"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "Nicht erlaubter Audioeffekt"):
                    await render_video(
                        self.source,
                        self.output,
                        audio_filters=[value],
                    )

    async def test_unimplemented_high_risk_filters_are_rejected(self):
        # Nicht implementierte Filter werden nicht freigegeben, solange
        # ihre Parameter nicht aus festen, sicheren Vorlagen stammen.
        for value in (
            "drawtext=text=hello",
            "overlay=movie=secret.mp4",
            "lut3d=file.cube",
            "chromakey=0x00ff00",
            "curves=preset=strong_contrast",
            "rotate=PI/2",
            "delogo=x=1:y=1:w=10:h=10",
        ):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "Nicht erlaubter Videoeffekt"):
                    await render_video(
                        self.source,
                        self.output,
                        video_filters=[value],
                    )

    async def test_empty_filter_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Nicht erlaubter Videoeffekt"):
            await render_video(
                self.source,
                self.output,
                video_filters=[""],
            )


    async def test_render_rejects_symlink_artifact_and_preserves_target(self):
        target = Path(self.temp_dir.name) / "artifact-target.mp4"
        target.write_bytes(b"x" * 2048)
        async def fake_run(command, timeout=1800):
            try:
                Path(command[-1]).symlink_to(target)
            except (OSError, NotImplementedError):
                self.skipTest("Symlinks are not supported")
            return ""

        async def fake_probe(_path):
            return {
                "format": {"duration": "12"},
                "streams": [{"codec_type": "video", "width": 1080, "height": 1920}],
            }

        with patch("engines.video_engine._run", side_effect=fake_run), patch(
            "engines.video_engine.probe_video", side_effect=fake_probe
        ):
            with self.assertRaisesRegex(RuntimeError, "Ungültige Ausgabedatei"):
                await render_video(self.source, self.output)

        self.assertEqual(target.read_bytes(), b"x" * 2048)
        self.assertFalse(self.output.exists())
        self.assertFalse(list(Path(self.temp_dir.name).glob("*.processing.mp4")))

    async def test_render_rejects_missing_or_zero_duration_artifact(self):
        for metadata in (
            {"streams": [{"codec_type": "video", "width": 1080, "height": 1920}]},
            {"format": {"duration": "0"}, "streams": [{"codec_type": "video", "width": 1080, "height": 1920}]},
        ):
            async def fake_run(command, timeout=1800):
                Path(command[-1]).write_bytes(b"x" * 2048)
                return ""

            async def fake_probe(_path, payload=metadata):
                return payload

            with self.subTest(metadata=metadata), patch(
                "engines.video_engine._run", side_effect=fake_run
            ), patch("engines.video_engine.probe_video", side_effect=fake_probe):
                with self.assertRaisesRegex(RuntimeError, "gültige Dauer"):
                    await render_video(self.source, self.output)
                self.assertFalse(self.output.exists())

    async def test_software_preference_skips_hardware_encoder_attempt(self):
        calls = []

        async def fake_run(command, timeout=1800):
            encoder = command[command.index("-c:v") + 1]
            calls.append(encoder)
            Path(command[-1]).write_bytes(b"valid-output" * 200)
            return ""

        metadata = {
            "format": {"duration": "8.0"},
            "streams": [{
                "codec_type": "video",
                "width": 1080,
                "height": 1920,
            }],
        }
        with patch("engines.video_engine._run", side_effect=fake_run), patch(
            "engines.video_engine.probe_video", new=AsyncMock(return_value=metadata)
        ), patch("engines.video_engine._verify_render_decode", new=AsyncMock()):
            result = await render_video(
                self.source, self.output, encoder_preference="software"
            )

        self.assertEqual(calls, ["libx264"])
        self.assertEqual(result["encoder"], "libx264")

    async def test_encoder_timeout_falls_back_and_cleans_partial_artifact(self):
        calls = []

        async def fake_run(command, timeout=1800):
            encoder = command[command.index("-c:v") + 1]
            calls.append(encoder)
            Path(command[-1]).write_bytes(b"partial" * 300)
            if encoder == "h264_mediacodec":
                raise RuntimeError("Rendering-Zeitlimit überschritten")
            Path(command[-1]).write_bytes(b"valid-output" * 200)
            return ""

        async def fake_probe(_path):
            return {
                "format": {"duration": "8.0"},
                "streams": [{
                    "codec_type": "video",
                    "width": 1080,
                    "height": 1920,
                }],
            }

        with patch("engines.video_engine._run", side_effect=fake_run), patch(
            "engines.video_engine.probe_video", side_effect=fake_probe
        ):
            result = await render_video(self.source, self.output)

        self.assertEqual(calls, ["h264_mediacodec", "libx264"])
        self.assertEqual(result["encoder"], "libx264")
        self.assertTrue(self.output.is_file())
        self.assertFalse(list(Path(self.temp_dir.name).glob("*.processing.mp4")))

    async def test_invalid_render_keeps_previous_output_untouched(self):
        self.output.write_bytes(b"previous-good-video" * 128)

        async def fake_run(command, timeout=1800):
            Path(command[-1]).write_bytes(b"x" * 2048)
            return ""

        async def fake_probe(_path):
            return {
                "format": {"duration": "nan"},
                "streams": [{
                    "codec_type": "video",
                    "width": 1080,
                    "height": 1920,
                }],
            }

        previous = self.output.read_bytes()
        with patch("engines.video_engine._run", side_effect=fake_run), patch(
            "engines.video_engine.probe_video", side_effect=fake_probe
        ):
            with self.assertRaisesRegex(RuntimeError, "gültige Dauer"):
                await render_video(self.source, self.output)

        self.assertEqual(self.output.read_bytes(), previous)
        self.assertFalse(list(Path(self.temp_dir.name).glob("*.processing.mp4")))

    async def test_render_uses_lanczos_scaling(self):
        captured = {}

        async def fake_run(command, timeout=1800):
            captured["command"] = command
            Path(command[-1]).write_bytes(b"x" * 2048)
            return ""

        async def fake_probe(_path):
            return {
                "format": {"duration": "12"},
                "streams": [{
                    "codec_type": "video",
                    "width": 1080,
                    "height": 1920,
                }],
            }

        with patch("engines.video_engine._run", side_effect=fake_run), patch(
            "engines.video_engine.probe_video", side_effect=fake_probe
        ):
            result = await render_video(self.source, self.output)

        self.assertTrue(result["success"])
        scale_filter = captured["command"][captured["command"].index("-vf") + 1]
        self.assertIn("flags=lanczos", scale_filter)
        self.assertIn("force_original_aspect_ratio=increase", scale_filter)


    async def test_fit_mode_adds_letterbox_padding_without_crop(self):
        captured = {}

        async def fake_run(command, timeout=1800):
            captured["command"] = command
            Path(command[-1]).write_bytes(b"x" * 2048)
            return ""

        async def fake_probe(_path):
            return {
                "format": {"duration": "12"},
                "streams": [{"codec_type": "video", "width": 1920, "height": 1080}],
            }

        with patch("engines.video_engine._run", side_effect=fake_run), patch(
            "engines.video_engine.probe_video", side_effect=fake_probe
        ):
            result = await render_video(
                self.source, self.output, width=1920, height=1080, fit_mode="fit"
            )

        self.assertTrue(result["success"])
        graph = captured["command"][captured["command"].index("-vf") + 1]
        self.assertIn("force_original_aspect_ratio=decrease", graph)
        self.assertIn("pad=1920:1080:(ow-iw)/2:(oh-ih)/2:color=black", graph)
        self.assertNotIn("crop=1920:1080", graph)


    async def test_fit_mode_supports_allowlisted_white_padding(self):
        captured = {}

        async def fake_run(command, timeout=1800):
            captured["command"] = command
            Path(command[-1]).write_bytes(b"x" * 2048)
            return ""

        async def fake_probe(_path):
            return {
                "format": {"duration": "12"},
                "streams": [{"codec_type": "video", "width": 1920, "height": 1080}],
            }

        with patch("engines.video_engine._run", side_effect=fake_run), patch(
            "engines.video_engine.probe_video", side_effect=fake_probe
        ):
            result = await render_video(
                self.source, self.output, width=1920, height=1080,
                fit_mode="fit", pad_color="white"
            )

        self.assertTrue(result["success"])
        graph = captured["command"][captured["command"].index("-vf") + 1]
        self.assertIn("color=white", graph)


    async def test_audio_resampler_is_always_enabled_to_correct_timestamp_drift(self):
        for speed, audio_filters in ((1.0, []), (2.0, ["volume=0.8"])):
            command = _build_command(
                self.source, self.output, [], audio_filters,
                1080, 1920, 30, speed, False, "libx264", 19, 0.0, None,
            )
            chain = command[command.index("-af") + 1]
            self.assertTrue(chain.endswith("aresample=async=1"))
            self.assertEqual(audio_filters, [] if speed == 1.0 else ["volume=0.8"])

    async def test_build_command_does_not_mutate_audio_filters_for_speed(self):
        audio_filters = ["volume=0.8"]
        command = _build_command(
            self.source,
            self.output,
            [],
            audio_filters,
            1080,
            1920,
            30,
            2.0,
            False,
            "h264_mediacodec",
            19,
            0.0,
            None,
        )
        audio_chain = command[command.index("-af") + 1]
        self.assertEqual(audio_chain, "atempo=2,volume=0.8,aresample=async=1")
        self.assertEqual(audio_filters, ["volume=0.8"])

    async def test_hardware_fallback_does_not_duplicate_audio_speed_filters(self):
        commands = []

        async def fake_run(command, timeout=1800):
            commands.append(command)
            if len(commands) == 1:
                raise RuntimeError("simulated hardware encoder failure")
            Path(command[-1]).write_bytes(b"x" * 2048)
            return ""

        async def fake_probe(path):
            duration = "8" if Path(path) == self.source else "4"
            return {
                "format": {"duration": duration},
                "streams": [{
                    "codec_type": "video",
                    "width": 1080,
                    "height": 1920,
                    "avg_frame_rate": "30/1",
                }],
            }

        with patch("engines.video_engine._run", side_effect=fake_run), patch(
            "engines.video_engine.probe_video", side_effect=fake_probe
        ):
            await render_video(
                self.source,
                self.output,
                speed=2.0,
                audio_filters=["volume=0.8"],
            )

        self.assertEqual(len(commands), 2)
        for command in commands:
            audio_chain = command[command.index("-af") + 1]
            self.assertEqual(audio_chain, "atempo=2,volume=0.8,aresample=async=1")

    async def test_hardware_encoder_bitrate_tracks_quality_profile(self):
        for crf, expected_bitrate in ((16, "14M"), (19, "10M"), (22, "7M"), (28, "4M")):
            with self.subTest(crf=crf):
                command = _build_command(
                    self.source,
                    self.output,
                    [],
                    [],
                    1080,
                    1920,
                    30,
                    1.0,
                    False,
                    "h264_mediacodec",
                    crf,
                    0.0,
                    None,
                )
                bitrate_index = command.index("-b:v") + 1
                self.assertEqual(command[bitrate_index], expected_bitrate)

    async def test_hardware_encoder_bitrate_scales_with_frame_rate(self):
        self.assertEqual(_hardware_video_bitrate_mbps(1080, 1920, 15, 19), 5)
        self.assertEqual(_hardware_video_bitrate_mbps(1080, 1920, 30, 19), 10)
        self.assertEqual(_hardware_video_bitrate_mbps(1080, 1920, 60, 19), 20)
        self.assertEqual(_hardware_video_bitrate_mbps(1080, 1920, 60, 25), 10)

    async def test_hardware_encoder_bitrate_scales_with_output_resolution(self):
        command = _build_command(
            self.source,
            self.output,
            [],
            [],
            720,
            1280,
            30,
            1.0,
            False,
            "h264_mediacodec",
            19,
            0.0,
            None,
        )
        self.assertEqual(command[command.index("-b:v") + 1], "4M")

    async def test_render_rejects_wrong_duration_after_trim_and_speed_change(self):
        async def fake_run(command, timeout=1800):
            Path(command[-1]).write_bytes(b"x" * 2048)
            return ""

        async def fake_probe(path):
            duration = "12" if Path(path) == self.source else "8"
            return {
                "format": {"duration": duration},
                "streams": [{
                    "codec_type": "video",
                    "width": 1080,
                    "height": 1920,
                    "avg_frame_rate": "30/1",
                }],
            }

        with patch("engines.video_engine._run", side_effect=fake_run), patch(
            "engines.video_engine.probe_video", side_effect=fake_probe
        ):
            with self.assertRaisesRegex(RuntimeError, "Falsche Ausgabe-Dauer"):
                await render_video(
                    self.source,
                    self.output,
                    speed=2.0,
                    trim_start_seconds=2.0,
                    trim_end_seconds=10.0,
                )

        self.assertFalse(self.output.exists())

    async def test_long_render_does_not_use_percentage_based_duration_drift_tolerance(self):
        async def fake_run(command, timeout=1800):
            Path(command[-1]).write_bytes(b"x" * 2048)
            return ""

        async def fake_probe(path):
            duration = "600" if Path(path) == self.source else "305"
            return {
                "format": {"duration": duration},
                "streams": [{
                    "codec_type": "video",
                    "width": 1080,
                    "height": 1920,
                    "avg_frame_rate": "30/1",
                }],
            }

        with patch("engines.video_engine._run", side_effect=fake_run), patch(
            "engines.video_engine.probe_video", side_effect=fake_probe
        ):
            # 600 s at 2x should produce 300 s. The previous 2% allowance
            # accepted 305 s (5 s drift); the fixed tolerance must reject it.
            with self.assertRaisesRegex(RuntimeError, "Falsche Ausgabe-Dauer"):
                await render_video(self.source, self.output, speed=2.0)
        self.assertFalse(self.output.exists())

    async def test_render_accepts_expected_duration_with_small_container_tolerance(self):
        async def fake_run(command, timeout=1800):
            Path(command[-1]).write_bytes(b"x" * 2048)
            return ""

        async def fake_probe(path):
            duration = "12" if Path(path) == self.source else "4.04"
            return {
                "format": {"duration": duration},
                "streams": [{
                    "codec_type": "video",
                    "width": 1080,
                    "height": 1920,
                    "avg_frame_rate": "30/1",
                }],
            }

        with patch("engines.video_engine._run", side_effect=fake_run), patch(
            "engines.video_engine.probe_video", side_effect=fake_probe
        ):
            result = await render_video(
                self.source,
                self.output,
                speed=2.0,
                trim_start_seconds=2.0,
                trim_end_seconds=10.0,
            )

        self.assertTrue(result["success"])
        self.assertTrue(self.output.exists())

    async def test_render_rejects_audio_stream_when_audio_removal_requested(self):
        async def fake_run(command, timeout=1800):
            Path(command[-1]).write_bytes(b"x" * 2048)
            return ""

        async def fake_probe(_path):
            return {
                "format": {"duration": "4"},
                "streams": [
                    {
                        "codec_type": "video",
                        "width": 1080,
                        "height": 1920,
                        "avg_frame_rate": "30/1",
                    },
                    {"codec_type": "audio"},
                ],
            }

        with patch("engines.video_engine._run", side_effect=fake_run), patch(
            "engines.video_engine.probe_video", side_effect=fake_probe
        ):
            with self.assertRaisesRegex(RuntimeError, "Audio sollte entfernt werden"):
                await render_video(
                    self.source,
                    self.output,
                    remove_audio=True,
                )

        self.assertFalse(self.output.exists())

    async def test_render_rejects_multiple_video_output_streams(self):
        async def fake_run(command, timeout=1800):
            Path(command[-1]).write_bytes(b"x" * 2048)
            return ""

        async def fake_probe(_path):
            stream = {
                "codec_type": "video",
                "width": 1080,
                "height": 1920,
                "avg_frame_rate": "30/1",
            }
            return {
                "format": {"duration": "4"},
                "streams": [dict(stream), dict(stream)],
            }

        with patch("engines.video_engine._run", side_effect=fake_run), patch(
            "engines.video_engine.probe_video", side_effect=fake_probe
        ):
            with self.assertRaisesRegex(RuntimeError, "Anzahl von Video-Ausgabespuren"):
                await render_video(self.source, self.output)

        self.assertFalse(self.output.exists())

    async def test_render_preserves_existing_output_when_video_stream_is_truncated(self):
        self.output.write_bytes(b"previous-valid-output")

        async def fake_run(command, timeout=1800):
            Path(command[-1]).write_bytes(b"x" * 2048)
            return ""

        async def fake_probe(_path):
            return {
                "format": {"duration": "4"},
                "streams": [{
                    "codec_type": "video",
                    "width": 1080,
                    "height": 1920,
                    "avg_frame_rate": "30/1",
                    "duration": "2",
                }],
            }

        with patch("engines.video_engine._run", side_effect=fake_run), patch(
            "engines.video_engine.probe_video", side_effect=fake_probe
        ):
            with self.assertRaisesRegex(RuntimeError, "Video-/Container-Dauer"):
                await render_video(self.source, self.output)

        self.assertEqual(self.output.read_bytes(), b"previous-valid-output")
        self.assertEqual(list(self.output.parent.glob(self.output.stem + ".*.processing" + self.output.suffix)), [])

    async def test_render_rejects_video_stream_with_truncated_duration(self):
        async def fake_run(command, timeout=1800):
            Path(command[-1]).write_bytes(b"x" * 2048)
            return ""

        async def fake_probe(_path):
            return {
                "format": {"duration": "4"},
                "streams": [{
                    "codec_type": "video",
                    "width": 1080,
                    "height": 1920,
                    "avg_frame_rate": "30/1",
                    "duration": "2",
                }],
            }

        with patch("engines.video_engine._run", side_effect=fake_run), patch(
            "engines.video_engine.probe_video", side_effect=fake_probe
        ):
            with self.assertRaisesRegex(RuntimeError, "Video-/Container-Dauer"):
                await render_video(self.source, self.output)

        self.assertFalse(self.output.exists())

    async def test_render_accepts_video_stream_duration_within_tolerance(self):
        async def fake_run(command, timeout=1800):
            Path(command[-1]).write_bytes(b"x" * 2048)
            return ""

        async def fake_probe(_path):
            return {
                "format": {"duration": "4"},
                "streams": [{
                    "codec_type": "video",
                    "width": 1080,
                    "height": 1920,
                    "avg_frame_rate": "30/1",
                    "duration": "4.04",
                }],
            }

        with patch("engines.video_engine._run", side_effect=fake_run), patch(
            "engines.video_engine.probe_video", side_effect=fake_probe
        ):
            result = await render_video(self.source, self.output)

        self.assertTrue(result["success"])
        self.assertTrue(self.output.exists())

    async def test_render_rejects_invalid_video_stream_duration(self):
        for invalid_duration in ("nan", "0", True, "unknown", 10 ** 10000):
            async def fake_run(command, timeout=1800):
                Path(command[-1]).write_bytes(b"x" * 2048)
                return ""

            async def fake_probe(_path, duration=invalid_duration):
                return {
                    "format": {"duration": "4"},
                    "streams": [{
                        "codec_type": "video",
                        "width": 1080,
                        "height": 1920,
                        "duration": duration,
                    }],
                }

            with self.subTest(duration=invalid_duration), patch(
                "engines.video_engine._run", side_effect=fake_run
            ), patch("engines.video_engine.probe_video", side_effect=fake_probe):
                with self.assertRaisesRegex(RuntimeError, "Video-Ausgabespur"):
                    await render_video(self.source, self.output)
                self.assertFalse(self.output.exists())

    async def test_render_rejects_output_with_wrong_or_invalid_frame_rate(self):
        for frame_rate in ("24/1", "30.6", "nan", "0/0", "120/1"):
            async def fake_run(command, timeout=1800):
                Path(command[-1]).write_bytes(b"x" * 2048)
                return ""

            async def fake_probe(_path, rate=frame_rate):
                return {
                    "format": {"duration": "4"},
                    "streams": [{
                        "codec_type": "video",
                        "width": 1080,
                        "height": 1920,
                        "avg_frame_rate": rate,
                    }],
                }

            with self.subTest(frame_rate=frame_rate), patch(
                "engines.video_engine._run", side_effect=fake_run
            ), patch(
                "engines.video_engine.probe_video", side_effect=fake_probe
            ):
                with self.assertRaisesRegex(RuntimeError, "Bildrate"):
                    await render_video(self.source, self.output, fps=30)
                self.assertFalse(self.output.exists())

    async def test_render_accepts_output_frame_rate_within_target_tolerance(self):
        async def fake_run(command, timeout=1800):
            Path(command[-1]).write_bytes(b"x" * 2048)
            return ""

        async def fake_probe(_path):
            return {
                "format": {"duration": "4"},
                "streams": [{
                    "codec_type": "video",
                    "width": 1080,
                    "height": 1920,
                    "avg_frame_rate": "30.4",
                }],
            }

        with patch("engines.video_engine._run", side_effect=fake_run), patch(
            "engines.video_engine.probe_video", side_effect=fake_probe
        ):
            result = await render_video(self.source, self.output, fps=30)

        self.assertTrue(result["success"])
        self.assertTrue(self.output.exists())

    async def test_render_requires_48000_hz_for_reported_output_audio(self):
        for sample_rate, should_succeed in (("44100", False), ("48000", True)):
            with self.subTest(sample_rate=sample_rate):
                async def fake_run(command, timeout=1800):
                    Path(command[-1]).write_bytes(b"x" * 2048)
                    return ""

                async def fake_probe(_path):
                    return {
                        "format": {"duration": "4"},
                        "streams": [
                            {
                                "codec_type": "video",
                                "width": 1080,
                                "height": 1920,
                                "avg_frame_rate": "30/1",
                            },
                            {"codec_type": "audio", "sample_rate": sample_rate},
                        ],
                    }

                with patch("engines.video_engine._run", side_effect=fake_run), patch(
                    "engines.video_engine.probe_video", side_effect=fake_probe
                ):
                    if should_succeed:
                        result = await render_video(
                            self.source, self.output, fps=30, expected_audio=True
                        )
                        self.assertTrue(result["success"])
                        self.output.unlink()
                    else:
                        with self.assertRaisesRegex(RuntimeError, "48000 Hz"):
                            await render_video(
                                self.source, self.output, fps=30, expected_audio=True
                            )
                        self.assertFalse(self.output.exists())

    async def test_render_accepts_audio_track_that_ends_before_video(self):
        async def fake_run(command, timeout=1800):
            Path(command[-1]).write_bytes(b"x" * 2048)
            return ""

        async def fake_probe(_path):
            return {
                "format": {"duration": "4"},
                "streams": [
                    {
                        "codec_type": "video",
                        "width": 1080,
                        "height": 1920,
                        "avg_frame_rate": "30/1",
                    },
                    {"codec_type": "audio", "duration": "2"},
                ],
            }

        with patch("engines.video_engine._run", side_effect=fake_run), patch(
            "engines.video_engine.probe_video", side_effect=fake_probe
        ):
            result = await render_video(
                self.source,
                self.output,
                expected_audio=True,
            )

        self.assertTrue(result["success"])
        self.assertTrue(self.output.exists())

    async def test_render_accepts_audio_stream_duration_within_muxing_tolerance(self):
        async def fake_run(command, timeout=1800):
            Path(command[-1]).write_bytes(b"x" * 2048)
            return ""

        async def fake_probe(_path):
            return {
                "format": {"duration": "4"},
                "streams": [
                    {
                        "codec_type": "video",
                        "width": 1080,
                        "height": 1920,
                        "avg_frame_rate": "30/1",
                    },
                    {"codec_type": "audio", "duration": "4.04"},
                ],
            }

        with patch("engines.video_engine._run", side_effect=fake_run), patch(
            "engines.video_engine.probe_video", side_effect=fake_probe
        ):
            result = await render_video(
                self.source,
                self.output,
                expected_audio=True,
            )

        self.assertTrue(result["success"])
        self.assertTrue(self.output.exists())

    async def test_render_accepts_multiple_audio_tracks_with_independent_start_pts_and_timebases(self):
        async def fake_run(command, timeout=1800):
            Path(command[-1]).write_bytes(b"x" * 2048)
            return ""

        async def fake_probe(_path):
            return {
                "format": {"duration": "10"},
                "streams": [
                    {
                        "codec_type": "video", "width": 1080, "height": 1920,
                        "avg_frame_rate": "30/1", "start_time": "0",
                        "duration": "10",
                    },
                    {
                        "codec_type": "audio", "start_time": "0",
                        "duration_ts": "10000030", "time_base": "1/1000003",
                        "sample_rate": "48000",
                    },
                    {
                        "codec_type": "audio", "start_pts": "2000006",
                        "duration_ts": "8000024", "time_base": "1/1000003",
                        "sample_rate": "48000",
                    },
                ],
            }

        with patch("engines.video_engine._run", side_effect=fake_run), patch(
            "engines.video_engine.probe_video", side_effect=fake_probe
        ):
            result = await render_video(
                self.source, self.output, expected_audio=True
            )

        self.assertTrue(result["success"])
        self.assertEqual(
            len([s for s in result["metadata"]["streams"] if s["codec_type"] == "audio"]),
            2,
        )

    async def test_render_rejects_audio_track_whose_offset_and_duration_overrun_video(self):
        async def fake_run(command, timeout=1800):
            Path(command[-1]).write_bytes(b"x" * 2048)
            return ""

        async def fake_probe(_path):
            return {
                "format": {"duration": "10"},
                "streams": [
                    {
                        "codec_type": "video", "width": 1080, "height": 1920,
                        "avg_frame_rate": "30/1", "start_time": "0",
                        "duration": "10",
                    },
                    {
                        "codec_type": "audio", "start_time": "2",
                        "duration": "9", "sample_rate": "48000",
                    },
                ],
            }

        with patch("engines.video_engine._run", side_effect=fake_run), patch(
            "engines.video_engine.probe_video", side_effect=fake_probe
        ):
            with self.assertRaisesRegex(RuntimeError, "Audio-Ausgabespur endet nach dem Videoende"):
                await render_video(self.source, self.output, expected_audio=True)

        self.assertFalse(self.output.exists())

    async def test_render_rejects_missing_expected_audio_stream(self):
        async def fake_run(command, timeout=1800):
            Path(command[-1]).write_bytes(b"x" * 2048)
            return ""

        async def fake_probe(_path):
            return {
                "format": {"duration": "4"},
                "streams": [{
                    "codec_type": "video",
                    "width": 1080,
                    "height": 1920,
                    "avg_frame_rate": "30/1",
                }],
            }

        with patch("engines.video_engine._run", side_effect=fake_run), patch(
            "engines.video_engine.probe_video", side_effect=fake_probe
        ):
            with self.assertRaisesRegex(RuntimeError, "erwartete Audiospur fehlt"):
                await render_video(
                    self.source,
                    self.output,
                    expected_audio=True,
                )

        self.assertFalse(self.output.exists())

    async def test_render_rejects_non_boolean_expected_audio_contract(self):
        with self.assertRaisesRegex(ValueError, "expected_audio muss bool"):
            await render_video(
                self.source,
                self.output,
                expected_audio=1,
            )

    async def test_render_accepts_output_without_audio_when_removal_requested(self):
        async def fake_run(command, timeout=1800):
            Path(command[-1]).write_bytes(b"x" * 2048)
            return ""

        async def fake_probe(_path):
            return {
                "format": {"duration": "4"},
                "streams": [{
                    "codec_type": "video",
                    "width": 1080,
                    "height": 1920,
                    "avg_frame_rate": "30/1",
                }],
            }

        with patch("engines.video_engine._run", side_effect=fake_run), patch(
            "engines.video_engine.probe_video", side_effect=fake_probe
        ):
            result = await render_video(
                self.source,
                self.output,
                remove_audio=True,
            )

        self.assertTrue(result["success"])
        self.assertTrue(self.output.exists())

    async def test_render_rejects_wrong_output_frame_rate(self):
        async def fake_run(command, timeout=1800):
            Path(command[-1]).write_bytes(b"x" * 2048)
            return ""

        async def fake_probe(_path):
            return {
                "format": {"duration": "8"},
                "streams": [{
                    "codec_type": "video",
                    "width": 1080,
                    "height": 1920,
                    "avg_frame_rate": "24/1",
                }],
            }

        with patch("engines.video_engine._run", side_effect=fake_run), patch(
            "engines.video_engine.probe_video", side_effect=fake_probe
        ):
            with self.assertRaisesRegex(RuntimeError, "Bildrate"):
                await render_video(
                    self.source, self.output, width=1080, height=1920, fps=30
                )

        self.assertFalse(self.output.exists())

    async def test_reverse_filters_are_allowlisted(self):
        command = _build_command(
            self.source,
            self.output,
            ["reverse"],
            ["areverse"],
            1080,
            1920,
            30,
            1.0,
            False,
            "libx264",
            19,
            0.0,
            None,
        )
        self.assertIn("reverse", command)
        self.assertIn("areverse", command[command.index("-af") + 1])

    async def test_reverse_filter_injection_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Nicht erlaubter Videoeffekt"):
            await render_video(self.source, self.output, video_filters=["reverse=bad"])

    async def test_invalid_encoder_preference_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "encoder_preference"):
            await render_video(
                self.source, self.output, encoder_preference="prefer-hardware-ish"
            )

    async def test_invalid_pad_color_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "pad_color"):
            await render_video(self.source, self.output, fit_mode="fit", pad_color="red")

    async def test_invalid_fit_mode_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "fit_mode"):
            await render_video(self.source, self.output, fit_mode="stretch")


    async def test_probe_converts_deeply_nested_json_into_controlled_runtime_error(self):
        nested = '{"streams":[],"unexpected":' + '[' * 1200 + '0' + ']' * 1200 + '}'
        with patch("engines.video_engine._run", new=AsyncMock(return_value=nested)):
            with self.assertRaisesRegex(RuntimeError, "ungültige Metadaten"):
                await probe_video(self.source)


class VideoUnexpectedTransportFailureTests(unittest.IsolatedAsyncioTestCase):
    async def test_run_reaps_child_when_communicate_raises_unexpected_oserror(self):
        class BrokenChild:
            returncode = None
            def __init__(self):
                self.terminated = False
                self.reaped = False
            async def communicate(self):
                raise OSError("pipe transport broke")
            def terminate(self):
                self.terminated = True
                self.returncode = -15
            def kill(self):
                self.returncode = -9
            async def wait(self):
                self.reaped = True
                return self.returncode
        child = BrokenChild()
        with patch("engines.video_engine.asyncio.create_subprocess_exec", new=AsyncMock(return_value=child)):
            with self.assertRaisesRegex(OSError, "transport broke"):
                await _run(["ffmpeg", "-version"])
        self.assertTrue(child.terminated)
        self.assertTrue(child.reaped)

    async def test_native_tool_stdout_and_stderr_are_size_capped_while_reading(self):
        from engines.video_engine import MAX_PROCESS_STDOUT_BYTES, MAX_PROCESS_STDERR_BYTES

        def stream(payload):
            reader = asyncio.StreamReader()
            reader.feed_data(payload)
            reader.feed_eof()
            return reader

        class CompletedChild:
            returncode = 0
            def __init__(self, stdout, stderr):
                self.stdout, self.stderr = stdout, stderr
            def terminate(self):
                self.returncode = -15
            def kill(self):
                self.returncode = -9
            async def wait(self):
                return self.returncode

        for stdout, stderr, expected in (
            (b"x" * (MAX_PROCESS_STDOUT_BYTES + 1), b"", "stdout.*16-MiB"),
            (b"", b"x" * (MAX_PROCESS_STDERR_BYTES + 1), "stderr.*8-MiB"),
        ):
            child = CompletedChild(stream(stdout), stream(stderr))
            with patch("engines.video_engine.asyncio.create_subprocess_exec",
                       new=AsyncMock(return_value=child)):
                with self.assertRaisesRegex(RuntimeError, expected):
                    await _run(["ffprobe", "-version"])




class VideoPipeFailureReapingTests(unittest.IsolatedAsyncioTestCase):
    async def test_unexpected_communicate_oserror_terminates_and_reaps_ffmpeg(self):
        class BrokenChild:
            returncode = None
            def __init__(self):
                self.terminated = False
                self.reaped = False
            async def communicate(self):
                raise OSError("video pipe transport broke")
            def terminate(self):
                self.terminated = True
                self.returncode = -15
            def kill(self):
                self.returncode = -9
            async def wait(self):
                self.reaped = True
                return self.returncode
        child = BrokenChild()
        with patch("engines.video_engine.asyncio.create_subprocess_exec",
                   new=AsyncMock(return_value=child)):
            with self.assertRaisesRegex(OSError, "video pipe transport broke"):
                await _run(["ffmpeg", "-version"], timeout=5)
        self.assertTrue(child.terminated)
        self.assertTrue(child.reaped)


class VideoCommandResourceGuardTests(unittest.IsolatedAsyncioTestCase):
    async def test_argument_count_size_and_total_are_rejected_before_spawn(self):
        from engines.video_engine import _run
        spawn = AsyncMock()
        cases = (
            (["ffmpeg"] + ["x"] * 512, "512-Argument-Limit"),
            (["ffmpeg", "x" * (64 * 1024 + 1)], "64-KiB-Limit"),
            (["ffmpeg"] + ["x" * 60_000] * 5, "Gesamtlimit von 256 KiB"),
            (["ffmpeg", "\ud800"], "gültiges UTF-8"),
        )
        with patch("engines.video_engine.asyncio.create_subprocess_exec", new=spawn):
            for command, message in cases:
                with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                    await _run(command)
        spawn.assert_not_awaited()


class VideoAudioContractConsistencyTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.source = Path(self.tempdir.name) / "input.mp4"
        self.output = Path(self.tempdir.name) / "output.mp4"
        self.source.write_bytes(b"source")

    def tearDown(self):
        self.tempdir.cleanup()

    async def test_remove_audio_cannot_claim_audio_is_expected(self):
        with self.assertRaisesRegex(ValueError, "widerspricht remove_audio"):
            await render_video(self.source, self.output, remove_audio=True, expected_audio=True)

    async def test_audio_filters_cannot_claim_audio_absent_without_removal(self):
        with self.assertRaisesRegex(ValueError, "Audiofilter widersprechen expected_audio=False"):
            await render_video(self.source, self.output, audio_filters=["volume=0.5"], expected_audio=False)

    async def test_remove_audio_with_explicit_absent_audio_contract_is_valid(self):
        async def fake_run(command, timeout=1800):
            Path(command[-1]).write_bytes(b"x" * 2048)
            return ""
        async def fake_probe(_path):
            return {"format":{"duration":"4"},"streams":[{"codec_type":"video","width":1080,"height":1920,"avg_frame_rate":"30/1"}]}
        with patch("engines.video_engine._run", side_effect=fake_run), patch("engines.video_engine.probe_video", side_effect=fake_probe):
            result = await render_video(self.source, self.output, remove_audio=True, expected_audio=False)
        self.assertTrue(result["success"])


class VideoFilterContainerContractTests(unittest.IsolatedAsyncioTestCase):
    async def test_filter_arguments_must_be_lists_not_strings_or_tuples(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "input.mp4"
            source.write_bytes(b"stub")
            output = Path(temp) / "output.mp4"
            for kwargs, message in (
                ({"video_filters": "eq=contrast=1.1"}, "video_filters muss eine Liste sein"),
                ({"audio_filters": ("volume=0.8",)}, "audio_filters muss eine Liste sein"),
            ):
                with self.subTest(kwargs=kwargs), patch("engines.video_engine._run") as run:
                    with self.assertRaisesRegex(ValueError, message):
                        await render_video(source, output, **kwargs)
                    run.assert_not_awaited()
            self.assertFalse(output.exists())

class VideoDecodeValidationStreamMappingTests(unittest.IsolatedAsyncioTestCase):
    async def test_decode_validation_maps_primary_video_without_attached_pictures(self):
        from engines.video_engine import _verify_render_decode
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "render.mp4"
            source.write_bytes(b"fixture")
            with patch("engines.video_engine._run", new=AsyncMock(return_value="")) as run:
                await _verify_render_decode(source)
            command = run.await_args.args[0]
            self.assertIn("-nostdin", command)
            self.assertIn("0:V:0", command)
            self.assertNotIn("0:v:0", command)


class VideoAttachedPictureMappingTests(unittest.TestCase):
    def test_build_command_selects_real_video_not_attached_cover_art(self):
        command = _build_command(
            source=Path("input.mp4"), temporary=Path("render.mp4"),
            filters=["fps=30"], audio_filters=[], width=1080, height=1920,
            fps=30, speed=1.0, remove_audio=False, encoder="libx264",
            crf=19, trim_start_seconds=0.0, trim_duration_seconds=None,
        )
        self.assertIn("-nostdin", command)
        self.assertIn("0:V:0", command)
        self.assertNotIn("0:v:0", command)


class VideoSinglePipeStallTests(unittest.IsolatedAsyncioTestCase):
    async def test_one_eof_pipe_does_not_mask_other_pipe_timeout(self):
        class EOFReader:
            async def read(self, _size): return b""
        class StalledReader:
            async def read(self, _size): await asyncio.Event().wait()
        class Child:
            returncode = None
            stdout = EOFReader()
            stderr = StalledReader()
            def __init__(self): self.reaped = False
            def terminate(self): self.returncode = -15
            def kill(self): self.returncode = -9
            async def wait(self): self.reaped = True; return self.returncode
        child = Child()
        with patch("engines.video_engine.asyncio.create_subprocess_exec", new=AsyncMock(return_value=child)):
            with self.assertRaisesRegex(RuntimeError, "Rendering-Zeitlimit"):
                await _run(["ffmpeg", "-version"], timeout=0.02)
        self.assertTrue(child.reaped)


class VideoReaderFailurePrecedenceTests(unittest.IsolatedAsyncioTestCase):
    async def test_stdout_limit_is_not_misreported_as_sibling_pipe_timeout(self):
        class OverflowReader:
            def __init__(self): self.total = 0
            async def read(self, size):
                self.total += size
                return b"x" * size if self.total <= 16 * 1024**2 else b"x"
        class BlockedReader:
            async def read(self, _size): await asyncio.Event().wait()
        class Child:
            returncode = None
            stdout = OverflowReader()
            stderr = BlockedReader()
            def terminate(self): self.returncode = -15
            def kill(self): self.returncode = -9
            async def wait(self): return self.returncode
        child = Child()
        with patch("engines.video_engine.asyncio.create_subprocess_exec", new=AsyncMock(return_value=child)):
            with self.assertRaisesRegex(RuntimeError, "stdout überschreitet"):
                await _run(["ffmpeg", "-version"], timeout=2)


class RealMediaRotationAndMultiAudioIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_phone_rotation_metadata_and_two_audio_tracks_render_without_loss(self):
        import json

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "rotated-multitrack.mp4"
            output = root / "rendered.mp4"

            base = root / "base-multitrack.mp4"
            create = await asyncio.create_subprocess_exec(
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=25:duration=2",
                "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100:duration=2",
                "-f", "lavfi", "-i", "sine=frequency=880:sample_rate=44100:duration=2",
                "-map", "0:v:0", "-map", "1:a:0", "-map", "2:a:0",
                "-disposition:a:0", "default", "-disposition:a:1", "0",
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-shortest", str(base),
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            )
            _, create_error = await asyncio.wait_for(create.communicate(), timeout=90)
            self.assertEqual(create.returncode, 0, create_error.decode(errors="replace")[-2000:])
            # MP4 muxer writes display-matrix rotation on stream-copy/remux;
            # setting rotate metadata while encoding is not reliable.
            remux = await asyncio.create_subprocess_exec(
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-display_rotation:v:0", "90",
                "-i", str(base), "-map", "0", "-c", "copy", str(source),
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            )
            _, remux_error = await asyncio.wait_for(remux.communicate(), timeout=60)
            self.assertEqual(remux.returncode, 0, remux_error.decode(errors="replace")[-2000:])

            probe = await asyncio.create_subprocess_exec(
                "ffprobe", "-v", "error", "-show_entries",
                "stream=codec_type:stream_side_data=rotation",
                "-of", "json", str(source),
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            )
            probe_out, probe_err = await asyncio.wait_for(probe.communicate(), timeout=30)
            self.assertEqual(probe.returncode, 0, probe_err.decode(errors="replace"))
            source_info = json.loads(probe_out.decode())
            self.assertTrue(
                any("rotation" in side for stream in source_info.get("streams", [])
                    for side in stream.get("side_data_list", [])),
                "fixture must contain display-matrix rotation metadata",
            )
            self.assertEqual(
                sum(stream.get("codec_type") == "audio" for stream in source_info["streams"]),
                2,
            )

            result = await render_video(
                source, output, width=360, height=640, fps=25, crf=23,
            )
            self.assertTrue(result["success"])
            rendered = await probe_video(output)
            self.assertEqual(
                sum(stream.get("codec_type") == "video" for stream in rendered["streams"]),
                1,
            )
            self.assertEqual(
                sum(stream.get("codec_type") == "audio" for stream in rendered["streams"]),
                2,
                "all source audio tracks should remain mapped through the render",
            )
            video = next(stream for stream in rendered["streams"] if stream.get("codec_type") == "video")
            self.assertEqual((video["width"], video["height"]), (360, 640))
            self.assertTrue(output.is_file())



    async def test_vfr_input_with_resampled_audio_renders_cfr_without_long_drift(self):
        import shutil
        if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
            self.skipTest("FFmpeg/FFprobe required")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, output = root / "vfr-source.mp4", root / "cfr-output.mp4"
            create = await asyncio.create_subprocess_exec(
                "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30:duration=180",
                "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100:duration=180",
                "-vf", "settb=1/120,setpts=N*4+floor(N/2)",
                "-fps_mode", "vfr",
                "-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264",
                "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(source),
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            )
            _, create_error = await asyncio.wait_for(create.communicate(), timeout=90)
            self.assertEqual(create.returncode, 0, create_error.decode(errors="replace")[-2000:])
            probe = await probe_video(source)
            source_video = next(item for item in probe["streams"] if item.get("codec_type") == "video")
            self.assertNotEqual(source_video.get("avg_frame_rate"), source_video.get("r_frame_rate"),
                                "synthetic source must exercise variable frame timing")
            result = await render_video(
                source, output, width=360, height=640, fps=30, crf=23,
                encoder_preference="software", expected_audio=True,
            )
            self.assertTrue(result["success"])
            rendered = await probe_video(output)
            video = next(item for item in rendered["streams"] if item.get("codec_type") == "video")
            audio = next(item for item in rendered["streams"] if item.get("codec_type") == "audio")
            self.assertEqual(video.get("avg_frame_rate"), "30/1")
            self.assertEqual(audio.get("sample_rate"), "48000")
            self.assertGreaterEqual(float(video["duration"]), 179.7)
            self.assertGreaterEqual(float(audio["duration"]), 179.7)
            self.assertLessEqual(abs(float(video["duration"]) - float(audio["duration"])), 0.25)


class VideoEncoderResourceBoundTests(unittest.TestCase):
    def _command(self, encoder):
        from pathlib import Path
        return _build_command(
            source=Path("input.mp4"), temporary=Path("output.mp4"),
            filters=["scale=1080:1920"], audio_filters=[],
            width=1080, height=1920, fps=30, speed=1.0,
            remove_audio=True, encoder=encoder, crf=19,
            trim_start_seconds=0.0, trim_duration_seconds=None,
        )

    def test_filter_thread_count_is_bounded_for_all_encoders(self):
        for encoder in ("libx264", "h264_mediacodec"):
            command = self._command(encoder)
            index = command.index("-filter_threads")
            self.assertEqual(command[index + 1], "2")

    def test_software_encoder_thread_count_is_bounded(self):
        command = self._command("libx264")
        index = command.index("-threads")
        self.assertEqual(command[index + 1], "2")

    def test_hardware_encoder_does_not_receive_software_thread_option(self):
        command = self._command("h264_mediacodec")
        self.assertNotIn("-threads", command)


class VideoPixelFormatCompatibilityTests(unittest.IsolatedAsyncioTestCase):
    async def test_render_rejects_non_yuv420p_output_before_publication(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "input.mp4"
            output = Path(directory) / "output.mp4"
            source.write_bytes(b"source")

            async def fake_run(command, timeout=1800):
                Path(command[-1]).write_bytes(b"x" * 2048)
                return ""

            async def fake_probe(_path):
                return {
                    "format": {"duration": "4"},
                    "streams": [{
                        "codec_type": "video",
                        "width": 1080,
                        "height": 1920,
                        "avg_frame_rate": "30/1",
                        "pix_fmt": "yuv444p",
                    }],
                }

            with patch("engines.video_engine._run", side_effect=fake_run), patch(
                "engines.video_engine.probe_video", side_effect=fake_probe
            ):
                with self.assertRaisesRegex(RuntimeError, "Pixelformat"):
                    await render_video(source, output, width=1080, height=1920, fps=30)
            self.assertFalse(output.exists())

    async def test_probe_rejects_non_string_pixel_format_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "probe-pixfmt-fixture.mp4"
            source.write_bytes(b"fixture")
            payload = '{"streams":[{"codec_type":"video","pix_fmt":false}]}'
            with patch("engines.video_engine._run", new=AsyncMock(return_value=payload)):
                with self.assertRaisesRegex(RuntimeError, "Pixelformat"):
                    await probe_video(source)


class StreamDurationMetadataTests(unittest.TestCase):
    def test_reads_duration_ticks_when_ffprobe_omits_decimal_duration(self):
        self.assertAlmostEqual(
            _stream_duration_seconds({"duration_ts": "28800000", "time_base": "1/48000"}),
            600.0,
        )
        self.assertAlmostEqual(_stream_duration_seconds({"duration": "4.25"}), 4.25)

    def test_exact_duration_ticks_take_precedence_over_rounded_decimal(self):
        stream = {
            "duration": "600.000001",
            "duration_ts": "60000000",
            "time_base": "1/100000",
        }
        self.assertEqual(_stream_duration_seconds(stream), 600.0)

    def test_malformed_tick_metadata_falls_back_to_valid_decimal_duration(self):
        self.assertEqual(_stream_duration_seconds({
            "duration": "12.5", "duration_ts": "bad", "time_base": "1/90000"
        }), 12.5)

    def test_rejects_missing_malformed_or_nonpositive_stream_duration(self):
        for stream in (
            {}, {"duration": "nan"}, {"duration": "0"},
            {"duration_ts": "bad", "time_base": "1/90000"},
            {"duration_ts": "90000", "time_base": "0/1"},
            {"duration_ts": True, "time_base": "1/90000"},
        ):
            with self.subTest(stream=stream):
                self.assertIsNone(_stream_duration_seconds(stream))


class AudioVideoStartSyncTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.source = Path(self.temp_dir.name) / "input.mp4"
        self.output = Path(self.temp_dir.name) / "output.mp4"
        self.source.write_bytes(b"placeholder")

    def test_rejects_invalid_sync_tolerance_without_type_or_overflow_leaks(self):
        for value in (True, False, "0.25", None, float("nan"),
                      float("inf"), -0.01, 10 ** 1000):
            with self.subTest(value=repr(value)), self.assertRaisesRegex(
                ValueError, "Synchronisationstoleranz"
            ):
                _validate_audio_video_start_sync(
                    [{"start_time": "0"}], [{"start_time": "0"}], value
                )

    def test_accepts_intentional_audio_track_start_offset(self):
        _validate_audio_video_start_sync(
            [{"start_time": "0.000"}],
            [{"start_time": "0.400"}],
            0.25,
        )

    def test_rejects_audio_start_outside_known_video_timeline(self):
        with self.assertRaisesRegex(RuntimeError, "nach dem Videoende"):
            _validate_audio_video_start_sync(
                [{"start_time": "0.0", "duration": "3.0"}],
                [{"start_time": "3.5", "duration": "0.5"}],
                0.25,
            )

    def test_allows_delayed_short_audio_track_inside_video_timeline(self):
        _validate_audio_video_start_sync(
            [{"start_time": "0.0", "duration": "3.0"}],
            [{"start_time": "0.5", "duration": "1.5"}],
            0.25,
        )

    def test_reads_unusual_timebase_start_pts_exactly(self):
        self.assertAlmostEqual(
            _stream_start_seconds({"start_pts": "2000006", "time_base": "1/1000003"}),
            2.0,
        )

    def test_reads_negative_start_pts_and_rejects_malformed_timebase(self):
        self.assertAlmostEqual(
            _stream_start_seconds({"start_pts": -21000, "time_base": "1/1000000"}),
            -0.021,
        )
        with self.assertRaisesRegex(RuntimeError, "Timebase"):
            _stream_start_seconds({"start_pts": "12", "time_base": "1/0"})

    def test_accepts_codec_delay_inside_sync_tolerance(self):
        _validate_audio_video_start_sync(
            [{"start_time": "0.000"}],
            [{"start_time": "0.021"}],
            0.25,
        )

    def test_missing_start_timestamps_remain_compatible(self):
        _validate_audio_video_start_sync(
            [{"codec_type": "video"}],
            [{"codec_type": "audio"}],
            0.25,
        )

    def test_partial_start_timestamp_metadata_fails_closed(self):
        with self.assertRaisesRegex(RuntimeError, "Startzeit fehlt"):
            _validate_audio_video_start_sync(
                [{"start_time": "0.0"}], [{"codec_type": "audio"}], 0.25
            )
        with self.assertRaisesRegex(RuntimeError, "Startzeit fehlt"):
            _validate_audio_video_start_sync(
                [{"codec_type": "video"}],
                [{"start_time": "0.0"}], 0.25
            )

    def test_rejects_non_finite_or_boolean_start_timestamps(self):
        for value in (True, "nan", "inf", "not-a-time"):
            with self.subTest(value=value), self.assertRaisesRegex(RuntimeError, "Startzeit"):
                _validate_audio_video_start_sync(
                    [{"start_time": "0"}],
                    [{"start_time": value}],
                    0.25,
                )

    def test_render_command_caps_input_decoder_threads(self):
        command = _build_command(
            source=Path("input.mp4"),
            temporary=Path("output.mp4"),
            filters=["scale=720:1280"],
            audio_filters=[],
            width=720,
            height=1280,
            fps=30,
            speed=1.0,
            remove_audio=False,
            encoder="libx264",
            crf=19,
            trim_start_seconds=0,
            trim_duration_seconds=None,
        )
        input_index = command.index("-i")
        self.assertIn(["-threads:v:0", "2"], [
            command[index:index + 2] for index in range(input_index)
        ])


    async def test_render_rejects_multi_second_audio_drift_on_long_video(self):
        async def fake_run(command, timeout=1800):
            Path(command[-1]).write_bytes(b"x" * 2048)
            return ""

        async def fake_probe(_path):
            return {
                "format": {"duration": "600"},
                "streams": [
                    {
                        "codec_type": "video",
                        "width": 1080,
                        "height": 1920,
                        "avg_frame_rate": "30/1",
                        "start_time": "0",
                        "duration": "600",
                    },
                    {"codec_type": "audio", "start_time": "5", "duration": "600"},
                ],
            }

        with patch("engines.video_engine._run", side_effect=fake_run), patch(
            "engines.video_engine.probe_video", side_effect=fake_probe
        ):
            with self.assertRaisesRegex(RuntimeError, "endet nach dem Videoende"):
                await render_video(self.source, self.output, expected_audio=True)

        self.assertFalse(self.output.exists())


    async def test_render_rejects_missing_stream_durations_even_when_container_is_long(self):
        async def fake_run(command, timeout=1800):
            Path(command[-1]).write_bytes(b"x" * 2048)
            return ""

        async def fake_probe(_path):
            return {
                "format": {"duration": "600"},
                "streams": [
                    {"codec_type": "video", "width": 1080, "height": 1920,
                     "avg_frame_rate": "30/1", "start_time": "0"},
                    {"codec_type": "audio", "start_time": "0", "sample_rate": "48000"},
                ],
            }

        with patch("engines.video_engine._run", side_effect=fake_run), patch(
            "engines.video_engine.probe_video", side_effect=fake_probe
        ):
            with self.assertRaisesRegex(RuntimeError, "prüfbare Dauer"):
                await render_video(self.source, self.output, expected_audio=True)
        self.assertFalse(self.output.exists())


class ProbeStreamStartTimeValidationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.source = Path(self.temp_dir.name) / "input.mp4"
        self.source.write_bytes(b"placeholder")

    async def test_probe_accepts_finite_negative_and_positive_stream_start_times(self):
        payload = (
            '{"streams":[{"codec_type":"video","start_time":"-0.021"},'
            '{"codec_type":"audio","start_time":0.0}]}'
        )
        with patch("engines.video_engine._run", new=AsyncMock(return_value=payload)):
            metadata = await probe_video(self.source)
        self.assertEqual(len(metadata["streams"]), 2)

    async def test_probe_rejects_nonfinite_boolean_and_malformed_stream_start_times(self):
        for value in ('"nan"', '"inf"', "1e999", "true", '"N/A"'):
            payload = (
                '{"streams":[{"codec_type":"video","start_time":' + value + '}]}'
            )
            with self.subTest(value=value), patch(
                "engines.video_engine._run", new=AsyncMock(return_value=payload)
            ):
                with self.assertRaisesRegex(RuntimeError, "Streamstartzeit"):
                    await probe_video(self.source)


class ProbeStreamTimebaseRequestTests(unittest.IsolatedAsyncioTestCase):
    async def test_probe_requests_stream_index_duration_ticks_and_time_base(self):
        import json

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "timebase.mp4"
            source.write_bytes(b"placeholder")
            captured = {}

            async def fake_run(command, timeout=60):
                captured["command"] = command
                return json.dumps({
                    "format": {"duration": "1"},
                    "streams": [
                        {
                            "index": 2, "codec_type": "audio",
                            "duration_ts": "48000", "time_base": "1/48000",
                        },
                        {
                            "index": 3, "codec_type": "audio",
                            "duration_ts": "24000", "time_base": "1/24000",
                        },
                    ],
                })

            with patch("engines.video_engine._run", side_effect=fake_run):
                metadata = await probe_video(source)

            entries = captured["command"][captured["command"].index("-show_entries") + 1]
            self.assertIn("index", entries)
            self.assertIn("duration_ts", entries)
            self.assertIn("time_base", entries)
            self.assertEqual(
                [_stream_duration_seconds(stream) for stream in metadata["streams"]],
                [1.0, 1.0],
            )

    async def test_probe_rejects_malformed_timebase_even_when_decimal_duration_exists(self):
        import json
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "malformed-timebase.mp4"
            source.write_bytes(b"placeholder")
            for value in ("0/1", "1/0", "not-a-timebase", "1/-90000", True, "x" * 65):
                payload = json.dumps({
                    "format": {"duration": "1"},
                    "streams": [{
                        "codec_type": "audio", "duration": "1",
                        "start_time": "0", "time_base": value,
                    }],
                })
                with self.subTest(time_base=value), patch(
                    "engines.video_engine._run", new=AsyncMock(return_value=payload)
                ):
                    with self.assertRaisesRegex(RuntimeError, "Timebase"):
                        await probe_video(source)

    async def test_probe_accepts_exact_large_denominator_timebase(self):
        import json
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "exact-timebase.mp4"
            source.write_bytes(b"placeholder")
            payload = json.dumps({
                "format": {"duration": "1"},
                "streams": [{
                    "codec_type": "video", "duration": "1",
                    "start_time": "0", "time_base": "1/1000003",
                }],
            })
            with patch("engines.video_engine._run", new=AsyncMock(return_value=payload)):
                metadata = await probe_video(source)
            self.assertEqual(metadata["streams"][0]["time_base"], "1/1000003")


if __name__ == "__main__":
    unittest.main()
