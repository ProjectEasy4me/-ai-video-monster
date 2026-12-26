import asyncio
import os
import threading
import tempfile
import unittest
import time as time_module
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import engines.agnes_engine as agnes_engine
from engines.agnes_engine import generate_video
from engines.errors import PermanentJobError


class AgnesApiResponseTests(unittest.TestCase):
    def test_api_response_reads_until_eof_after_short_chunks(self):
        class FakeResponse:
            def __init__(self):
                self.chunks = iter((b'{"status":', b'"ok"}', b""))
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False
            def read(self, _size):
                return next(self.chunks)

        with patch("engines.agnes_engine._safe_urlopen", return_value=FakeResponse()):
            result = agnes_engine._request(
                "GET", "https://api.example/status", "test-key"
            )
        self.assertEqual(result, {"status": "ok"})

    def test_api_response_limit_is_enforced_across_chunks(self):
        class FakeResponse:
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False
            def read(self, size):
                return b"x" * size

        with patch("engines.agnes_engine._safe_urlopen", return_value=FakeResponse()):
            with self.assertRaisesRegex(ValueError, "überschreitet 1 MB"):
                agnes_engine._request(
                    "GET", "https://api.example/status", "test-key"
                )


    def test_permanent_client_errors_are_not_retried(self):
        from urllib.error import HTTPError
        from engines.errors import PermanentJobError

        error = HTTPError(
            "https://api.example/status", 401, "Unauthorized", {}, None
        )
        with patch("engines.agnes_engine._safe_urlopen", side_effect=error):
            with self.assertRaisesRegex(PermanentJobError, "HTTP 401"):
                agnes_engine._request(
                    "GET", "https://api.example/status", "test-key"
                )

    def test_retry_after_delay_is_parsed_and_bounded(self):
        from urllib.error import HTTPError

        cases = (
            ({"Retry-After": "17"}, 17.0),
            ({"Retry-After": "999"}, 60.0),
            ({"Retry-After": "-5"}, 1.0),
            ({"Retry-After": "not-a-date"}, 8.0),
            ({}, 8.0),
        )
        for headers, expected in cases:
            with self.subTest(headers=headers):
                error = HTTPError(
                    "https://api.example/status", 429, "Rate limited", headers, None
                )
                self.assertEqual(
                    agnes_engine._retry_after_seconds(error), expected
                )

    def test_retry_after_http_date_is_supported(self):
        from urllib.error import HTTPError

        error = HTTPError(
            "https://api.example/status",
            429,
            "Rate limited",
            {"Retry-After": "Thu, 01 Jan 1970 00:02:40 GMT"},
            None,
        )
        with patch("engines.agnes_engine.time.time", return_value=100.0):
            self.assertEqual(agnes_engine._retry_after_seconds(error), 60.0)

    def test_rate_limit_and_server_errors_remain_retryable(self):
        from urllib.error import HTTPError

        for status in (408, 429, 500, 503):
            with self.subTest(status=status):
                error = HTTPError(
                    "https://api.example/status", status, "Temporary", {}, None
                )
                with patch("engines.agnes_engine._safe_urlopen", side_effect=error):
                    with self.assertRaises(HTTPError) as caught:
                        agnes_engine._request(
                            "GET", "https://api.example/status", "test-key"
                        )
                self.assertEqual(caught.exception.code, status)


class AgnesRetrySafetyTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.environment = patch.dict(os.environ, {"AGNES_API_KEY": "test-key"})
        self.environment.start()
        self.addCleanup(self.environment.stop)

    async def test_transient_poll_network_error_retries_same_provider_job(self):
        from urllib.error import URLError
        from engines.errors import PermanentJobError

        request = Mock(side_effect=[
            {"video_id": "job-123"},
            URLError(TimeoutError("temporary timeout")),
            {"status": "failed"},
        ])
        destination = Path(self.temp.name) / "generated.mp4"
        with patch.object(agnes_engine, "API_BASE", "https://api.example"), \
             patch.object(agnes_engine, "_request", request), \
             patch.object(agnes_engine.asyncio, "sleep", new_callable=AsyncMock):
            with self.assertRaises(PermanentJobError):
                await generate_video("test prompt", destination, timeout=30)

        self.assertEqual(request.call_count, 3)
        calls = request.call_args_list
        self.assertEqual([call.args[0] for call in calls], ["POST", "GET", "GET"])
        self.assertEqual(calls[1].args[1], calls[2].args[1])
        self.assertIn("job-123", calls[1].args[1])

    async def test_ambiguous_submission_transport_error_is_not_retryable(self):
        from urllib.error import URLError
        from engines.errors import PermanentJobError

        request = Mock(side_effect=URLError(TimeoutError("response lost")))
        destination = Path(self.temp.name) / "generated.mp4"
        with patch.object(agnes_engine, "API_BASE", "https://api.example"), \
             patch.object(agnes_engine, "_request", request):
            with self.assertRaisesRegex(PermanentJobError, "kein automatischer Neuversuch"):
                await generate_video("test prompt", destination, timeout=30)
        self.assertEqual(request.call_count, 1)
        self.assertEqual(request.call_args.args[0], "POST")

    async def test_missing_provider_job_id_is_not_retryable(self):
        from engines.errors import PermanentJobError

        request = Mock(return_value={"status": "queued"})
        destination = Path(self.temp.name) / "generated.mp4"
        with patch.object(agnes_engine, "API_BASE", "https://api.example"), \
             patch.object(agnes_engine, "_request", request):
            with self.assertRaisesRegex(PermanentJobError, "sicherer automatischer Neuversuch ist nicht möglich"):
                await generate_video("test prompt", destination, timeout=30)
        self.assertEqual(request.call_count, 1)
        self.assertEqual(request.call_args.args[0], "POST")

    async def test_download_failure_after_provider_acceptance_is_not_retryable(self):
        from engines.errors import PermanentJobError

        request = Mock(side_effect=[
            {"video_id": "job-456"},
            {"status": "completed", "url": "https://cdn.example/video.mp4"},
        ])
        destination = Path(self.temp.name) / "generated.mp4"
        with patch.object(agnes_engine, "API_BASE", "https://api.example"), \
             patch.object(agnes_engine, "_request", request), \
             patch.object(agnes_engine, "_download", side_effect=OSError("disk full")), \
             patch.object(agnes_engine.asyncio, "sleep", new_callable=AsyncMock):
            with self.assertRaisesRegex(PermanentJobError, "automatischer Neuversuch gesperrt"):
                await generate_video("test prompt", destination, timeout=30)
        self.assertEqual(request.call_count, 2)
        self.assertFalse(destination.exists())

    def test_only_transient_network_failures_are_retryable(self):
        import ssl
        from urllib.error import URLError

        self.assertTrue(
            agnes_engine._is_transient_poll_network_error(
                URLError(TimeoutError("timed out"))
            )
        )
        self.assertTrue(
            agnes_engine._is_transient_poll_network_error(
                URLError(ConnectionError("reset"))
            )
        )
        self.assertFalse(
            agnes_engine._is_transient_poll_network_error(
                URLError(ssl.SSLError("certificate verify failed"))
            )
        )


class AgnesAndroidLinkatFallbackTests(unittest.TestCase):
    def test_bionic_linkat_fallback_publishes_without_overwriting(self):
        import ctypes
        import os
        from types import SimpleNamespace

        real_link = getattr(os, "link", None)
        if real_link is None:
            self.skipTest("os.link ist auf Android/Bionic nicht verfügbar; No-Replace wird separat über renameat2 getestet")

        class FakeLinkat:
            argtypes = None
            restype = None

            def __call__(self, source_dir, source, destination_dir, destination, flags):
                self.asserted = (source_dir, destination_dir, flags)
                try:
                    real_link(os.fsdecode(source), os.fsdecode(destination))
                    return 0
                except OSError as exc:
                    ctypes.set_errno(exc.errno)
                    return -1

        linkat = FakeLinkat()
        libc = SimpleNamespace(linkat=linkat)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, destination = root / "download.part", root / "video.mp4"
            source.write_bytes(b"new-video")
            with patch("engines.agnes_engine.os.link", None, create=True), patch(
                "engines.agnes_engine.ctypes.CDLL", return_value=libc
            ):
                agnes_engine._link_without_overwrite(source, destination)
                self.assertEqual(destination.read_bytes(), b"new-video")
                # Recreate the source inode: writing in place would also
                # mutate the hard-linked destination and invalidate the test.
                source.unlink()
                source.write_bytes(b"second-video")
                with self.assertRaises(FileExistsError):
                    agnes_engine._link_without_overwrite(source, destination)
            self.assertEqual(destination.read_bytes(), b"new-video")
            self.assertEqual(linkat.asserted, (-100, -100, 0))

    def test_missing_linkat_uses_renameat2_without_overwriting(self):
        import ctypes
        import errno
        import os
        from types import SimpleNamespace

        class FakeRenameat2:
            argtypes = None
            restype = None

            def __init__(self):
                self.calls = []

            def __call__(self, source_dir, source, destination_dir, destination, flags):
                self.calls.append((source_dir, destination_dir, flags))
                source_path = Path(os.fsdecode(source))
                destination_path = Path(os.fsdecode(destination))

                if os.path.lexists(destination_path):
                    ctypes.set_errno(errno.EEXIST)
                    return -1

                os.rename(source_path, destination_path)
                return 0

        renameat2 = FakeRenameat2()
        libc = SimpleNamespace(renameat2=renameat2)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "download.part"
            destination = root / "video.mp4"
            source.write_bytes(b"new-video")

            with patch("engines.agnes_engine.os.link", None, create=True), patch(
                "engines.agnes_engine.ctypes.CDLL", return_value=libc
            ):
                agnes_engine._link_without_overwrite(source, destination)

                self.assertEqual(destination.read_bytes(), b"new-video")
                self.assertFalse(source.exists())

                source.write_bytes(b"second-video")
                with self.assertRaises(FileExistsError):
                    agnes_engine._link_without_overwrite(source, destination)

            self.assertEqual(destination.read_bytes(), b"new-video")
            self.assertEqual(
                renameat2.calls,
                [(-100, -100, 1), (-100, -100, 1)],
            )

    def test_missing_linkat_renameat2_rejects_racing_destination(self):
        import ctypes
        import errno
        import os
        from types import SimpleNamespace

        class FakeRenameat2:
            argtypes = None
            restype = None

            def __call__(self, source_dir, source, destination_dir, destination, flags):
                self.asserted = (source_dir, destination_dir, flags)
                ctypes.set_errno(errno.EEXIST)
                return -1

        renameat2 = FakeRenameat2()

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "download.part"
            destination = root / "video.mp4"
            source.write_bytes(b"new-video")
            destination.write_bytes(b"existing-video")

            with patch("engines.agnes_engine.os.link", None, create=True), patch(
                "engines.agnes_engine.ctypes.CDLL",
                return_value=SimpleNamespace(renameat2=renameat2),
            ):
                with self.assertRaises(FileExistsError):
                    agnes_engine._link_without_overwrite(source, destination)

            self.assertEqual(destination.read_bytes(), b"existing-video")
            self.assertTrue(source.exists())
            self.assertEqual(renameat2.asserted, (-100, -100, 1))

    def test_missing_bionic_linkat_fallback_fails_with_enosys(self):
        import errno
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, destination = root / "source", root / "destination"
            source.write_bytes(b"data")
            with patch("engines.agnes_engine.os.link", None, create=True), patch(
                "engines.agnes_engine.ctypes.CDLL", return_value=SimpleNamespace()
            ):
                with self.assertRaises(OSError) as caught:
                    agnes_engine._link_without_overwrite(source, destination)
            self.assertEqual(caught.exception.errno, errno.ENOSYS)
            self.assertFalse(destination.exists())


    def test_bionic_linkat_fallback_retries_eintr(self):
        import ctypes
        import errno
        import os
        from types import SimpleNamespace

        real_link = getattr(os, "link", None)
        if real_link is None:
            self.skipTest("os.link ist auf Android/Bionic nicht verfügbar; No-Replace wird separat über renameat2 getestet")
        calls = {"count": 0}
        class LinkAt:
            argtypes = None
            restype = None
            def __call__(self, oldfd, oldpath, newfd, newpath, flags):
                calls["count"] += 1
                if calls["count"] == 1:
                    ctypes.set_errno(errno.EINTR)
                    return -1
                real_link(os.fsdecode(oldpath), os.fsdecode(newpath))
                return 0

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "download.part"
            destination = Path(directory) / "video.mp4"
            source.write_bytes(b"after-interrupted-linkat")
            with patch("engines.agnes_engine.os.link", None, create=True), patch(
                "engines.agnes_engine.ctypes.CDLL",
                return_value=SimpleNamespace(linkat=LinkAt()),
            ):
                agnes_engine._link_without_overwrite(source, destination)
            self.assertEqual(calls["count"], 2)
            self.assertEqual(destination.read_bytes(), b"after-interrupted-linkat")


class AgnesParameterValidationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.environment = patch.dict(
            os.environ,
            {"AGNES_API_KEY": "test-key-not-used"},
        )
        self.environment.start()

    async def asyncTearDown(self):
        self.environment.stop()

    def test_private_and_local_download_hosts_are_rejected(self):
        for url in (
            "https://127.0.0.1/video.mp4",
            "https://10.0.0.8/video.mp4",
            "https://192.168.1.2/video.mp4",
            "https://[::1]/video.mp4",
            "https://localhost/video.mp4",
            "https://printer.local/video.mp4",
            "https://service.internal/video.mp4",
        ):
            with self.subTest(url=url):
                with self.assertRaises(ValueError):
                    agnes_engine._validate_public_https_url(url, "Video-URL")

    def test_public_https_hosts_are_accepted(self):
        for url in (
            "https://cdn.example/video.mp4",
            "https://8.8.8.8/video.mp4",
            "https://[2606:4700:4700::1111]/video.mp4",
        ):
            with self.subTest(url=url):
                agnes_engine._validate_public_https_url(url, "Video-URL")

    def test_malformed_url_is_rejected(self):
        for url in ("https://example.com:bad/video.mp4", "https:///video.mp4"):
            with self.subTest(url=url):
                with self.assertRaises(ValueError):
                    agnes_engine._validate_public_https_url(url, "Video-URL")

    def test_download_rejects_malformed_and_unsupported_transfer_headers(self):
        class FakeHeaders(dict):
            def __init__(self, values, all_values=None):
                super().__init__(values)
                self._all_values = all_values or {}
            def get_all(self, name):
                return self._all_values.get(name)

        class FakeResponse:
            def __init__(self, headers):
                self.headers = headers
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False
            def geturl(self):
                return "https://cdn.example/video.mp4"
            def read(self, _size):
                return b"video-data"

        cases = (
            ({"Transfer-Encoding": "gzip"}, {}),
            (
                {"Content-Length": "5", "Transfer-Encoding": "chunked"},
                {},
            ),
            (
                {"Content-Length": "5"},
                {"Content-Length": ["5", "5"]},
            ),
            (
                {"Transfer-Encoding": "chunked"},
                {"Transfer-Encoding": ["chunked", "chunked"]},
            ),
            ({"Content-Length": "+5"}, {}),
            ({"Content-Length": "5, 5"}, {}),
        )
        for values, all_values in cases:
            with self.subTest(values=values, all_values=all_values):
                with tempfile.TemporaryDirectory() as directory:
                    destination = Path(directory) / "video.mp4"
                    headers = FakeHeaders(values, all_values)
                    with patch(
                        "engines.agnes_engine._safe_urlopen",
                        return_value=FakeResponse(headers),
                    ):
                        with self.assertRaises(ValueError):
                            agnes_engine._download(
                                "https://cdn.example/video.mp4", destination
                            )
                    self.assertFalse(destination.exists())
                    self.assertEqual(list(Path(directory).glob("*.part")), [])

    def test_download_never_overwrites_destination_created_during_transfer(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "video.mp4"

            class FakeResponse:
                headers = {}
                def __enter__(self):
                    self.read_count = 0
                    return self
                def __exit__(self, *args):
                    return False
                def geturl(self):
                    return "https://cdn.example/video.mp4"
                def read(self, _size):
                    self.read_count += 1
                    if self.read_count == 1:
                        return b"downloaded-video"
                    destination.write_bytes(b"other-job-output")
                    return b""

            with patch(
                "engines.agnes_engine._safe_urlopen",
                return_value=FakeResponse(),
            ):
                with self.assertRaises(FileExistsError):
                    agnes_engine._download(
                        "https://cdn.example/video.mp4", destination
                    )

            self.assertEqual(destination.read_bytes(), b"other-job-output")
            self.assertEqual(list(Path(directory).glob("*.part")), [])

    def test_download_rejects_content_length_mismatch_and_cleans_partial_file(self):
        class FakeResponse:
            headers = {"Content-Length": "100"}
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False
            def geturl(self):
                return "https://cdn.example/video.mp4"
            def read(self, _size):
                if hasattr(self, "sent"):
                    return b""
                self.sent = True
                return b"short"

        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "video.mp4"
            with patch(
                "engines.agnes_engine._safe_urlopen",
                return_value=FakeResponse(),
            ):
                with self.assertRaisesRegex(RuntimeError, "unvollständig"):
                    agnes_engine._download(
                        "https://cdn.example/video.mp4", destination
                    )
            self.assertFalse(destination.exists())
            self.assertEqual(list(Path(directory).glob("*.part")), [])

    def test_text_and_structured_error_payloads_are_rejected(self):
        class FakeResponse:
            def __init__(self, content_type):
                self.headers = {"Content-Type": content_type}
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False
            def geturl(self):
                return "https://cdn.example/video.mp4"
            def read(self, _size):
                return b'{"error":"not a video"}'

        for content_type in (
            "text/plain; charset=utf-8",
            "application/problem+json",
            "application/vnd.provider.error+xml",
        ):
            with self.subTest(content_type=content_type):
                with tempfile.TemporaryDirectory() as directory:
                    destination = Path(directory) / "video.mp4"
                    with patch(
                        "engines.agnes_engine._safe_urlopen",
                        return_value=FakeResponse(content_type),
                    ):
                        with self.assertRaisesRegex(ValueError, "Fehlerantwort"):
                            agnes_engine._download(
                                "https://cdn.example/video.mp4", destination
                            )
                    self.assertFalse(destination.exists())
                    self.assertEqual(list(Path(directory).glob("*.part")), [])

    def test_redirect_to_private_host_is_rejected_before_download(self):
        class FakeResponse:
            headers = {}
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False
            def geturl(self):
                return "https://127.0.0.1/redirected.mp4"

        with tempfile.TemporaryDirectory() as directory:
            with patch("engines.agnes_engine._safe_urlopen", return_value=FakeResponse()):
                with self.assertRaisesRegex(ValueError, "nicht öffentliche IP"):
                    agnes_engine._download(
                        "https://cdn.example/video.mp4",
                        Path(directory) / "video.mp4",
                    )

    async def test_blank_api_key_is_rejected(self):
        with patch.dict(os.environ, {"AGNES_API_KEY": "   "}):
            with self.assertRaisesRegex(RuntimeError, "fehlt oder ist ungültig"):
                await generate_video("Test prompt", "unused.mp4")

    async def test_invalid_aspect_ratio_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Seitenverhältnis"):
            await generate_video(
                "Test prompt",
                "unused.mp4",
                aspect_ratio="4:3",
            )

    async def test_invalid_resolution_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Videoauflösung"):
            await generate_video(
                "Test prompt",
                "unused.mp4",
                size="4K",
            )

    async def test_flash_model_rejects_1080p(self):
        with self.assertRaisesRegex(ValueError, "nur 720P"):
            await generate_video(
                "Test prompt",
                "unused.mp4",
                size="1080P",
            )

    async def test_standard_model_submits_1080p_payload(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "generated.mp4"
            captured_payload = {}

            async def fake_to_thread(function, *args):
                if function is agnes_engine._request:
                    method, _url, _key, *payload = args
                    if method == "POST":
                        captured_payload.update(payload[0])
                        return {"video_id": "test-video-id"}
                    return {
                        "status": "completed",
                        "url": "https://cdn.example/video.mp4",
                    }
                if function is agnes_engine._download:
                    args[1].write_bytes(b"generated-video")
                    return None
                raise AssertionError(f"Unexpected thread function: {function}")

            with patch("engines.agnes_engine.asyncio.to_thread", side_effect=fake_to_thread):
                with patch("engines.agnes_engine.asyncio.sleep", new_callable=AsyncMock):
                    result = await generate_video(
                        "A cinematic sports car",
                        destination,
                        model="agnes-video-2.5",
                        seconds=12,
                        aspect_ratio="16:9",
                        size="1080P",
                    )

            self.assertEqual(captured_payload["model"], "agnes-video-2.5")
            self.assertEqual(captured_payload["size"], "1080P")
            self.assertEqual(result, str(destination))
            self.assertEqual(destination.read_bytes(), b"generated-video")

    async def test_existing_destination_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "existing.mp4"
            destination.write_bytes(b"keep-me")
            with patch("engines.agnes_engine.asyncio.to_thread") as request:
                with self.assertRaisesRegex(FileExistsError, "existiert bereits"):
                    await generate_video("Test prompt", destination)
                request.assert_not_called()
            self.assertEqual(destination.read_bytes(), b"keep-me")

    async def test_symlink_destination_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "target.mp4"
            target.write_bytes(b"keep-me")
            link = Path(directory) / "linked.mp4"
            try:
                link.symlink_to(target)
            except (OSError, NotImplementedError):
                self.skipTest("Symlinks werden auf diesem System nicht unterstützt")
            with patch("engines.agnes_engine.asyncio.to_thread") as request:
                with self.assertRaisesRegex(ValueError, "Symlink-Ausgabepfade"):
                    await generate_video("Test prompt", link)
                request.assert_not_called()
            self.assertEqual(target.read_bytes(), b"keep-me")

    async def test_empty_prompt_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "leer"):
            await generate_video("", "unused.mp4")

    async def test_prompt_over_limit_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "4000 Zeichen"):
            await generate_video("x" * 4001, "unused.mp4")

    async def test_non_string_prompt_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Zeichenkette"):
            await generate_video(None, "unused.mp4")

    async def test_timeout_must_be_exact_positive_integer(self):
        for timeout in (True, 1.5, "10"):
            with self.subTest(timeout=timeout):
                with self.assertRaisesRegex(ValueError, "ganze Zahl"):
                    await generate_video(
                        "Test prompt", "unused.mp4", timeout=timeout
                    )

    async def test_seconds_outside_supported_range_are_rejected_before_request(self):
        for seconds in (3, 13):
            with self.subTest(seconds=seconds):
                with patch("engines.agnes_engine._request") as request:
                    with self.assertRaisesRegex(ValueError, "zwischen 4 und 12"):
                        await generate_video(
                            "Test prompt",
                            "unused.mp4",
                            seconds=seconds,
                        )
                    request.assert_not_called()

    async def test_minimum_and_maximum_seconds_are_accepted_by_validation(self):
        for seconds in (4, 12):
            with self.subTest(seconds=seconds):
                with patch(
                    "engines.agnes_engine.asyncio.to_thread",
                    new_callable=AsyncMock,
                ) as to_thread:
                    to_thread.side_effect = AssertionError("Stop after validation")
                    with self.assertRaisesRegex(PermanentJobError, "kein automatischer Neuversuch|automatischer Neuversuch gesperrt"):
                        await generate_video(
                            "Test prompt",
                            "unused.mp4",
                            seconds=seconds,
                        )
                    to_thread.assert_awaited_once()

    async def test_seconds_must_be_exact_integer(self):
        with self.assertRaisesRegex(ValueError, "ganze Zahl"):
            await generate_video(
                "Test prompt", "unused.mp4", seconds=True
            )

    async def test_insecure_api_base_is_rejected_before_request(self):
        with patch("engines.agnes_engine.API_BASE", "http://api.example"):
            with self.assertRaisesRegex(ValueError, "HTTPS"):
                await generate_video("Test prompt", "unused.mp4")

    async def test_api_base_with_credentials_is_rejected(self):
        with patch(
            "engines.agnes_engine.API_BASE",
            "https://user:password@api.example",
        ):
            with self.assertRaisesRegex(ValueError, "HTTPS"):
                await generate_video("Test prompt", "unused.mp4")

    async def test_api_base_rejects_query_and_fragment(self):
        for api_base in (
            "https://api.example?redirect=https://other.example",
            "https://api.example#fragment",
        ):
            with self.subTest(api_base=api_base):
                with patch("engines.agnes_engine.API_BASE", api_base):
                    with self.assertRaisesRegex(ValueError, "Query oder Fragment"):
                        await generate_video("Test prompt", "unused.mp4")

    async def test_nonpositive_timeout_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Zeitlimit"):
            await generate_video(
                "Test prompt",
                "unused.mp4",
                timeout=0,
            )


    async def test_invalid_create_response_is_rejected_cleanly(self):
        for response in (None, [], "invalid", {"video_id": 123}, {"video_id": "  "}):
            with self.subTest(response=response):
                with patch(
                    "engines.agnes_engine.asyncio.to_thread",
                    new_callable=AsyncMock,
                    return_value=response,
                ):
                    with self.assertRaisesRegex(PermanentJobError, "nicht eindeutig bestätigt|keine Auftrags-ID"):
                        await generate_video("Test prompt", "unused.mp4")

    async def test_invalid_status_response_is_rejected_cleanly(self):
        for response in (None, [], "invalid", {}, {"status": 123}):
            with self.subTest(response=response):
                async def fake_to_thread(function, *args):
                    if args[0] == "POST":
                        return {"video_id": "valid-id"}
                    return response

                with patch(
                    "engines.agnes_engine.asyncio.to_thread",
                    side_effect=fake_to_thread,
                ):
                    with patch("engines.agnes_engine.asyncio.sleep", new_callable=AsyncMock):
                        with self.assertRaisesRegex(PermanentJobError, "automatischer Neuversuch gesperrt"):
                            await generate_video("Test prompt", "unused.mp4")

    async def test_provider_error_body_is_never_exposed(self):
        secret = "token=provider-secret https://private.example/internal"

        async def fake_to_thread(function, *args):
            if args[0] == "POST":
                return {"video_id": "valid-id"}
            return {"status": "failed", "error": secret}

        with patch(
            "engines.agnes_engine.asyncio.to_thread",
            side_effect=fake_to_thread,
        ):
            with patch("engines.agnes_engine.asyncio.sleep", new_callable=AsyncMock):
                with self.assertRaises(PermanentJobError) as caught:
                    await generate_video("Test prompt", "unused.mp4")
        message = str(caught.exception)
        self.assertIn("Status: failed", message)
        self.assertNotIn("provider-secret", message)
        self.assertNotIn("private.example", message)
        self.assertNotIn("internal", message)

    async def test_non_string_provider_error_uses_generic_failure(self):
        async def fake_to_thread(function, *args):
            if args[0] == "POST":
                return {"video_id": "valid-id"}
            return {"status": "failed", "error": {"unexpected": "object"}}

        with patch(
            "engines.agnes_engine.asyncio.to_thread",
            side_effect=fake_to_thread,
        ):
            with patch("engines.agnes_engine.asyncio.sleep", new_callable=AsyncMock):
                with self.assertRaisesRegex(PermanentJobError, "automatischer Neuversuch gesperrt"):
                    await generate_video("Test prompt", "unused.mp4")

    async def test_transient_poll_errors_retry_existing_generation_without_resubmitting(self):
        from urllib.error import HTTPError

        for status_code in (408, 429, 500, 503):
            with self.subTest(status=status_code), tempfile.TemporaryDirectory() as directory:
                destination = Path(directory) / "generated.mp4"
                create_requests = 0
                poll_requests = 0

                async def fake_to_thread(function, *args):
                    nonlocal create_requests, poll_requests
                    if function is agnes_engine._request:
                        if args[0] == "POST":
                            create_requests += 1
                            return {"video_id": "existing-job-id"}
                        poll_requests += 1
                        if poll_requests == 1:
                            raise HTTPError(
                                "https://api.example/status",
                                status_code,
                                "Temporary",
                                {},
                                None,
                            )
                        return {
                            "status": "completed",
                            "url": "https://cdn.example/video.mp4",
                        }
                    if function is agnes_engine._download:
                        args[1].write_bytes(b"generated-video")
                        return None
                    raise AssertionError(f"Unexpected thread function: {function}")

                with patch("engines.agnes_engine.asyncio.to_thread", side_effect=fake_to_thread):
                    with patch("engines.agnes_engine.asyncio.sleep", new_callable=AsyncMock) as sleep:
                        result = await generate_video(
                            "A cinematic sports car",
                            destination,
                            timeout=30,
                        )

                self.assertEqual(result, str(destination))
                self.assertEqual(create_requests, 1)
                self.assertEqual(poll_requests, 2)
                self.assertEqual(sleep.await_count, 2)
                self.assertEqual(destination.read_bytes(), b"generated-video")

    async def test_polling_honors_retry_after_without_creating_another_job(self):
        from urllib.error import HTTPError

        create_requests = 0
        poll_requests = 0

        async def fake_to_thread(function, *args):
            nonlocal create_requests, poll_requests
            if function is agnes_engine._request:
                if args[0] == "POST":
                    create_requests += 1
                    return {"video_id": "same-job"}
                poll_requests += 1
                if poll_requests == 1:
                    raise HTTPError(
                        "https://api.example/status",
                        429,
                        "Rate limited",
                        {"Retry-After": "17"},
                        None,
                    )
                return {
                    "status": "completed",
                    "url": "https://cdn.example/video.mp4",
                }
            if function is agnes_engine._download:
                args[1].write_bytes(b"video")
                return None
            raise AssertionError(f"Unexpected thread function: {function}")

        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "generated.mp4"
            with patch("engines.agnes_engine.asyncio.to_thread", side_effect=fake_to_thread):
                with patch("engines.agnes_engine.asyncio.sleep", new_callable=AsyncMock) as sleep:
                    await generate_video(
                        "A cinematic sports car",
                        destination,
                        timeout=60,
                    )

            self.assertEqual([call.args[0] for call in sleep.await_args_list], [8.0, 17.0])
            self.assertEqual(create_requests, 1)
            self.assertEqual(poll_requests, 2)
            self.assertEqual(destination.read_bytes(), b"video")

    async def test_nontransient_poll_http_error_is_not_retried(self):
        from urllib.error import HTTPError

        async def fake_to_thread(function, *args):
            if function is agnes_engine._request and args[0] == "POST":
                return {"video_id": "existing-job-id"}
            if function is agnes_engine._request:
                raise HTTPError(
                    "https://api.example/status", 404, "Not Found", {}, None
                )
            raise AssertionError(f"Unexpected thread function: {function}")

        with patch("engines.agnes_engine.asyncio.to_thread", side_effect=fake_to_thread):
            with patch("engines.agnes_engine.asyncio.sleep", new_callable=AsyncMock) as sleep:
                with self.assertRaises(PermanentJobError):
                    await generate_video("A cinematic sports car", "unused.mp4")
        sleep.assert_awaited_once()

    async def test_creation_request_timeout_is_bounded_by_generation_deadline(self):
        captured = {}

        async def fake_to_thread(function, *args):
            captured["method"] = args[0]
            captured["timeout"] = args[4]
            return {"video_id": "created-id"}

        with patch(
            "engines.agnes_engine.asyncio.to_thread",
            side_effect=fake_to_thread,
        ):
            with patch("engines.agnes_engine.asyncio.sleep", new_callable=AsyncMock):
                with patch.object(
                    agnes_engine, "time",
                    SimpleNamespace(monotonic=Mock(side_effect=[10.0, 23.0]), time=time_module.time),
                ):
                    with self.assertRaisesRegex(PermanentJobError, "kein automatischer Neuversuch|automatischer Neuversuch gesperrt"):
                        await generate_video(
                            "Test prompt", "unused.mp4", timeout=12
                        )

        self.assertEqual(captured, {"method": "POST", "timeout": 12.0})

    async def test_generation_deadline_includes_creation_request(self):
        async def fake_to_thread(function, *args):
            self.assertIs(function, agnes_engine._request)
            self.assertEqual(args[0], "POST")
            return {"video_id": "created-id"}

        with tempfile.TemporaryDirectory() as directory:
            with patch(
                "engines.agnes_engine.asyncio.to_thread",
                side_effect=fake_to_thread,
            ) as to_thread:
                with patch.object(
                    agnes_engine, "time",
                    SimpleNamespace(monotonic=Mock(side_effect=[0.0, 2.0]), time=time_module.time),
                ):
                    with self.assertRaisesRegex(PermanentJobError, "automatischer Neuversuch gesperrt"):
                        await generate_video(
                            "Test prompt",
                            Path(directory) / "video.mp4",
                            timeout=1,
                        )
            to_thread.assert_awaited_once()

    async def test_poll_request_timeout_is_bounded_by_remaining_deadline(self):
        captured_timeouts = []

        async def fake_to_thread(function, *args):
            if args[0] == "POST":
                return {"video_id": "valid-id"}
            captured_timeouts.append(args[4])
            return {"status": "failed", "error": "stop"}

        with tempfile.TemporaryDirectory() as directory:
            with patch(
                "engines.agnes_engine.asyncio.to_thread",
                side_effect=fake_to_thread,
            ):
                with patch("engines.agnes_engine.asyncio.sleep", new_callable=AsyncMock):
                    with patch.object(
                        agnes_engine, "time",
                        SimpleNamespace(monotonic=Mock(side_effect=[0.0, 0.0, 3.0]), time=time_module.time),
                    ):
                        with self.assertRaisesRegex(PermanentJobError, "automatischer Neuversuch gesperrt"):
                            await generate_video(
                                "Test prompt",
                                Path(directory) / "video.mp4",
                                timeout=10,
                            )
        self.assertEqual(captured_timeouts, [7.0])

    async def test_polling_does_not_make_request_after_deadline(self):
        async def fake_to_thread(function, *args):
            self.assertEqual(args[0], "POST")
            return {"video_id": "valid-id"}

        with tempfile.TemporaryDirectory() as directory:
            with patch(
                "engines.agnes_engine.asyncio.to_thread",
                side_effect=fake_to_thread,
            ) as to_thread:
                with patch(
                    "engines.agnes_engine.asyncio.sleep",
                    new_callable=AsyncMock,
                ) as sleep:
                    with patch.object(
                        agnes_engine, "time",
                        SimpleNamespace(monotonic=Mock(side_effect=[0.0, 0.0, 1.0]), time=time_module.time),
                    ):
                        with self.assertRaisesRegex(PermanentJobError, "automatischer Neuversuch gesperrt"):
                            await generate_video(
                                "Test prompt",
                                Path(directory) / "video.mp4",
                                timeout=1,
                            )
            to_thread.assert_awaited_once()
            sleep.assert_awaited_once_with(1)

    async def test_completed_response_uses_video_url_when_primary_url_is_blank(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "generated.mp4"

            async def fake_to_thread(function, *args):
                if function is agnes_engine._request:
                    if args[0] == "POST":
                        return {"video_id": "valid-id"}
                    return {
                        "status": "completed",
                        "url": "   ",
                        "video_url": "https://cdn.example/video.mp4",
                    }
                if function is agnes_engine._download:
                    self.assertEqual(args[0], "https://cdn.example/video.mp4")
                    args[1].write_bytes(b"video")
                    return None
                raise AssertionError(f"Unexpected thread function: {function}")

            with patch("engines.agnes_engine.asyncio.to_thread", side_effect=fake_to_thread):
                with patch("engines.agnes_engine.asyncio.sleep", new_callable=AsyncMock):
                    result = await generate_video("Test prompt", destination)

            self.assertEqual(result, str(destination))
            self.assertEqual(destination.read_bytes(), b"video")

    async def test_completed_response_requires_string_video_url(self):
        for value in (None, 123, [], "  "):
            with self.subTest(value=value):
                async def fake_to_thread(function, *args):
                    if args[0] == "POST":
                        return {"video_id": "valid-id"}
                    return {"status": "completed", "url": value}

                with patch(
                    "engines.agnes_engine.asyncio.to_thread",
                    side_effect=fake_to_thread,
                ):
                    with patch("engines.agnes_engine.asyncio.sleep", new_callable=AsyncMock):
                        with self.assertRaisesRegex(PermanentJobError, "automatischer Neuversuch gesperrt"):
                            await generate_video("Test prompt", "unused.mp4")


class AgnesThreadCancellationTests(unittest.IsolatedAsyncioTestCase):
    async def test_cancellation_waits_for_blocking_thread_and_consumes_late_result(self):
        started = threading.Event()
        release = threading.Event()
        finished = threading.Event()

        def blocking_operation():
            started.set()
            release.wait(timeout=3)
            finished.set()
            return "finished"

        task = asyncio.create_task(
            agnes_engine._to_thread_cancellation_safe(blocking_operation)
        )
        try:
            self.assertTrue(await asyncio.to_thread(started.wait, 1))
            task.cancel()
            await asyncio.sleep(0)
            self.assertFalse(
                task.done(),
                "cancellation must not detach a still-running OS thread",
            )
            # A second cancellation request must not detach the same worker.
            task.cancel()
            await asyncio.sleep(0)
            self.assertFalse(task.done())
        finally:
            release.set()

        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(finished.is_set())


if __name__ == "__main__":
    unittest.main()
