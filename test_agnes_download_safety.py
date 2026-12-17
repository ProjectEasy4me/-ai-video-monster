import multiprocessing
import os
import tempfile
import time
import unittest
import ssl
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request

from engines.errors import PermanentJobError

from engines import agnes_engine, atomic_files



def _run_parallel_agnes_download(destination, event_log, barrier=None):
    # Exercise the production _download wrapper and its process lease while
    # replacing only the network/body routine with a deterministic slow writer.
    from engines import agnes_engine

    def fake_download_body(url, output_path, *, directory_fd=None):
        with open(event_log, "a", encoding="utf-8") as stream:
            stream.write("start\n")
            stream.flush()
        if barrier is not None:
            barrier.wait(timeout=5)
        time.sleep(0.2)
        with open(event_log, "a", encoding="utf-8") as stream:
            stream.write("end\n")
            stream.flush()
        return str(output_path)

    agnes_engine._download_with_lease = fake_download_body
    agnes_engine._download("https://cdn.example/video.mp4", Path(destination))


class FakeResponse:
    def __init__(self, chunks, headers=None, final_url=None, status=200):
        self.chunks = list(chunks)
        self.headers = headers or {}
        self.final_url = final_url
        self.status = status
        self.closed = False

    def geturl(self):
        return self.final_url or "https://cdn.example/video.mp4"

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.closed = True
        return False

    def read(self, size=-1):
        return self.chunks.pop(0) if self.chunks else b""


class DuplicateContentTypeHeaders(dict):
    def get_all(self, name):
        if name.lower() == "content-type":
            return ["video/mp4", "application/pdf"]
        return None


class DuplicateContentEncodingHeaders(dict):
    def get_all(self, name):
        if name.lower() == "content-encoding":
            return ["identity", "gzip"]
        return None


class DuplicateContentLengthHeaders(dict):
    def get_all(self, name):
        if name.lower() == "content-length":
            return ["8", "9"]
        return None


class DuplicateTransferEncodingHeaders(dict):
    def get_all(self, name):
        if name.lower() == "transfer-encoding":
            return ["chunked", "chunked"]
        return None


class AgnesDownloadSafetyTests(unittest.TestCase):

    def test_parallel_agnes_download_wrappers_in_separate_processes_are_serialized(self):
        if "fork" not in multiprocessing.get_all_start_methods():
            self.skipTest("fork-based process isolation unavailable")
        context = multiprocessing.get_context("fork")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / "render.mp4"
            event_log = root / "events.log"
            processes = [
                context.Process(
                    target=_run_parallel_agnes_download,
                    args=(str(destination), str(event_log)),
                )
                for _ in range(2)
            ]
            for process in processes:
                process.start()
            for process in processes:
                process.join(10)
            for process in processes:
                if process.is_alive():
                    process.terminate()
                    process.join()
                    self.fail("parallel Agnes download process timed out")
                self.assertEqual(process.exitcode, 0)
            events = event_log.read_text(encoding="utf-8").splitlines()
            self.assertEqual(events.count("start"), 2)
            self.assertEqual(events.count("end"), 2)
            self.assertEqual(events, ["start", "end", "start", "end"])

    def test_parallel_agnes_downloads_for_distinct_destinations_overlap_across_processes(self):
        if "fork" not in multiprocessing.get_all_start_methods():
            self.skipTest("fork-based process isolation unavailable")
        context = multiprocessing.get_context("fork")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            event_log = root / "events.log"
            barrier = context.Barrier(2)
            processes = [
                context.Process(
                    target=_run_parallel_agnes_download,
                    args=(str(root / f"render-{index}.mp4"), str(event_log), barrier),
                )
                for index in range(2)
            ]
            for process in processes:
                process.start()
            for process in processes:
                process.join(10)
            for process in processes:
                if process.is_alive():
                    process.terminate()
                    process.join()
                    self.fail("distinct-destination Agnes processes did not finish")
                self.assertEqual(process.exitcode, 0)
            events = event_log.read_text(encoding="utf-8").splitlines()
            self.assertEqual(events.count("start"), 2)
            self.assertEqual(events.count("end"), 2)

    def test_download_parent_swap_aborts_without_writing_into_replacement_directory(self):
        import errno
        import os

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            parent = root / "output"
            displaced = root / "displaced"
            parent.mkdir()
            destination = parent / "video.mp4"

            class SwappingResponse(FakeResponse):
                def __init__(self):
                    super().__init__([b"video-payload"], headers={"Content-Length": "13"})
                    self.swapped = False

                def read(self, size=-1):
                    if not self.swapped:
                        os.replace(parent, displaced)
                        parent.mkdir()
                        self.swapped = True
                    return super().read(size)

            response = SwappingResponse()
            with patch.object(agnes_engine, "_safe_urlopen", return_value=response):
                with self.assertRaises(OSError) as caught:
                    agnes_engine._download(
                        "https://cdn.example/video.mp4", destination
                    )

            self.assertIn(caught.exception.errno, (getattr(errno, "ESTALE", errno.EIO), errno.EIO))
            self.assertTrue(response.closed)
            self.assertFalse(destination.exists())
            self.assertEqual(list(parent.iterdir()), [])
            self.assertFalse(any(item.name.endswith(".part") for item in displaced.iterdir()))

    def test_parent_swap_after_publication_is_quarantined_without_retry(self):
        for destination_existed in (False, True):
            with self.subTest(destination_existed=destination_existed):
                with tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    parent = root / "output"
                    displaced = root / "displaced"
                    parent.mkdir()
                    destination = parent / "video.mp4"
                    if destination_existed:
                        destination.write_bytes(b"old-video")
                    response = FakeResponse(
                        [b"new-video"], headers={"Content-Length": "9"}
                    )

                    def swap_parent():
                        os.replace(parent, displaced)
                        parent.mkdir()

                    real_linkat = atomic_files.linkat_without_overwrite
                    real_renameat = atomic_files._renameat_replace

                    def publish_new(fd, source_name, destination_name):
                        result = real_linkat(fd, source_name, destination_name)
                        swap_parent()
                        return result

                    def publish_existing(fd, source_name, destination_name):
                        result = real_renameat(fd, source_name, destination_name)
                        swap_parent()
                        return result

                    publisher = (
                        atomic_files, "_renameat_replace", publish_existing
                    ) if destination_existed else (
                        atomic_files, "linkat_without_overwrite", publish_new
                    )
                    with patch.object(
                        agnes_engine, "_safe_urlopen", return_value=response
                    ), patch.object(
                        publisher[0], publisher[1], side_effect=publisher[2]
                    ):
                        with self.assertRaises(PermanentJobError):
                            agnes_engine._download(
                                "https://cdn.example/video.mp4", destination
                            )

                    self.assertTrue(response.closed)
                    self.assertEqual(
                        (displaced / "video.mp4").read_bytes(), b"new-video"
                    )
                    self.assertEqual(list(parent.iterdir()), [])
                    self.assertFalse(
                        any(item.name.endswith(".part") for item in displaced.iterdir())
                    )

    def test_temp_name_collision_does_not_unlink_preexisting_file(self):
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "video.mp4"
            temporary = Path(directory) / f".{destination.name}.{'a' * 32}.part"
            temporary.write_bytes(b"belongs-to-another-operation")
            response = FakeResponse([b"new-video"], headers={"Content-Length": "8"})

            with patch.object(
                agnes_engine.uuid, "uuid4", return_value=SimpleNamespace(hex="a" * 32)
            ), patch.object(agnes_engine, "_safe_urlopen", return_value=response):
                with self.assertRaises(FileExistsError):
                    agnes_engine._download(
                        "https://cdn.example/video.mp4", destination
                    )

            self.assertTrue(response.closed)
            self.assertFalse(destination.exists())
            self.assertEqual(
                temporary.read_bytes(), b"belongs-to-another-operation"
            )

    def test_parent_swap_immediately_after_link_publication_is_quarantined_without_retry(self):
        import os

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            parent = root / "output"
            displaced = root / "displaced"
            parent.mkdir()
            destination = parent / "video.mp4"
            response = FakeResponse([b"published-before-parent-swap"])
            real_link = atomic_files.linkat_without_overwrite

            def publish_then_swap(directory_fd, source_name, destination_name):
                real_link(directory_fd, source_name, destination_name)
                os.replace(parent, displaced)
                parent.mkdir()

            with patch.object(
                agnes_engine, "_safe_urlopen", return_value=response
            ), patch.object(
                atomic_files, "linkat_without_overwrite", side_effect=publish_then_swap
            ):
                with self.assertRaises(PermanentJobError):
                    agnes_engine._download(
                        "https://cdn.example/video.mp4", destination
                    )

            self.assertTrue(response.closed)
            self.assertEqual(
                (displaced / "video.mp4").read_bytes(),
                b"published-before-parent-swap",
            )
            self.assertFalse(any(item.name.endswith(".part") for item in displaced.iterdir()))
            self.assertEqual(list(parent.iterdir()), [])

    def test_permanent_api_error_is_not_retryable(self):
        error = HTTPError(
            "https://api.example/v1/videos", 401, "unauthorized", None, None
        )
        with patch.object(agnes_engine, "_safe_urlopen", side_effect=error):
            with self.assertRaises(PermanentJobError):
                agnes_engine._request(
                    "POST", "https://api.example/v1/videos", "bad-key", {}
                )
        self.assertTrue(error.closed)

    def test_additional_client_errors_are_not_retryable(self):
        for status in (400, 402, 405, 409, 410, 413, 415, 416, 418, 422, 423, 425, 426, 428, 431, 451):
            with self.subTest(status=status):
                error = HTTPError(
                    "https://api.example/v1/videos", status, "client error", None, None
                )
                with patch.object(agnes_engine, "_safe_urlopen", side_effect=error):
                    with self.assertRaises(PermanentJobError):
                        agnes_engine._request(
                            "POST", "https://api.example/v1/videos", "test-key", {}
                        )
                self.assertTrue(error.closed)

    def test_rate_limit_and_request_timeout_remain_retryable(self):
        for status in (408, 429):
            with self.subTest(status=status):
                error = HTTPError(
                    "https://api.example/v1/videos", status, "temporary", None, None
                )
                with patch.object(agnes_engine, "_safe_urlopen", side_effect=error):
                    with self.assertRaises(HTTPError):
                        agnes_engine._request(
                            "POST", "https://api.example/v1/videos", "test-key", {}
                        )
                self.assertTrue(error.closed)

    def test_server_error_remains_retryable(self):
        error = HTTPError(
            "https://api.example/v1/videos", 503, "unavailable", None, None
        )
        with patch.object(agnes_engine, "_safe_urlopen", side_effect=error):
            with self.assertRaises(HTTPError):
                agnes_engine._request(
                    "POST", "https://api.example/v1/videos", "test-key", {}
                )
        self.assertTrue(error.closed)

    def test_redirect_handler_blocks_private_network_targets(self):
        handler = agnes_engine._SafeRedirectHandler()
        request = Request("https://cdn.example/start")
        for target in (
            "https://127.0.0.1/secret",
            "https://192.168.0.10/secret",
            "https://localhost/secret",
        ):
            with self.subTest(target=target):
                with self.assertRaises(ValueError):
                    handler.redirect_request(
                        request, None, 302, "Found", {}, target
                    )

    def test_api_response_is_closed_after_successful_json_parse(self):
        response = FakeResponse([b'{"status":"completed"}'])
        with patch.object(agnes_engine, "_safe_urlopen", return_value=response):
            agnes_engine._request(
                "GET", "https://api.example/status", "test-key"
            )
        self.assertTrue(response.closed)

    def test_api_response_is_closed_after_oversized_body(self):
        oversized = b"{" + (b" " * agnes_engine.MAX_API_RESPONSE_BYTES) + b"}"
        response = FakeResponse([oversized])
        with patch.object(agnes_engine, "_safe_urlopen", return_value=response):
            with self.assertRaisesRegex(ValueError, "überschreitet 1 MB"):
                agnes_engine._request(
                    "GET", "https://api.example/status", "test-key"
                )
        self.assertTrue(response.closed)

    def test_api_response_is_closed_after_invalid_json(self):
        response = FakeResponse([b"not-json"])
        with patch.object(agnes_engine, "_safe_urlopen", return_value=response):
            with self.assertRaises(ValueError):
                agnes_engine._request(
                    "GET", "https://api.example/status", "test-key"
                )
        self.assertTrue(response.closed)

    def test_api_response_size_is_limited_before_json_parsing(self):
        oversized = b"{" + (b" " * agnes_engine.MAX_API_RESPONSE_BYTES) + b"}"
        response = FakeResponse([oversized])
        with patch.object(agnes_engine, "_safe_urlopen", return_value=response):
            with self.assertRaisesRegex(ValueError, "überschreitet 1 MB"):
                agnes_engine._request(
                    "GET", "https://api.example/status", "test-key"
                )

    def test_api_response_json_is_parsed_within_limit(self):
        response = FakeResponse([b'{"status":"completed"}'])
        with patch.object(agnes_engine, "_safe_urlopen", return_value=response):
            result = agnes_engine._request(
                "GET", "https://api.example/status", "test-key"
            )
        self.assertEqual(result, {"status": "completed"})

    def test_api_redirect_to_different_host_is_blocked(self):
        handler = agnes_engine._SafeRedirectHandler(allow_cross_host=False)
        request = Request("https://api.example/start")
        with self.assertRaisesRegex(ValueError, "anderen Ursprung"):
            handler.redirect_request(
                request, None, 302, "Found", {}, "https://attacker.example/steal"
            )

    def test_api_redirect_to_same_host_on_different_port_is_blocked(self):
        handler = agnes_engine._SafeRedirectHandler(allow_cross_host=False)
        request = Request("https://api.example/start")
        with self.assertRaisesRegex(ValueError, "anderen Ursprung"):
            handler.redirect_request(
                request, None, 302, "Found", {}, "https://api.example:8443/steal"
            )

    def test_api_redirect_to_same_origin_with_default_port_is_allowed(self):
        handler = agnes_engine._SafeRedirectHandler(allow_cross_host=False)
        request = Request("https://api.example/start")
        redirected = handler.redirect_request(
            request, None, 302, "Found", {}, "https://api.example:443/v2/status"
        )
        self.assertEqual(redirected.full_url, "https://api.example:443/v2/status")

    def test_api_redirect_to_same_host_is_allowed(self):
        handler = agnes_engine._SafeRedirectHandler(allow_cross_host=False)
        request = Request("https://api.example/start")
        redirected = handler.redirect_request(
            request, None, 302, "Found", {}, "https://api.example/v2/status"
        )
        self.assertEqual(redirected.full_url, "https://api.example/v2/status")

    def test_dns_resolution_rejects_private_addresses_even_in_mixed_answers(self):
        records = [
            (agnes_engine.socket.AF_INET, agnes_engine.socket.SOCK_STREAM, 6, "", ("8.8.8.8", 443)),
            (agnes_engine.socket.AF_INET, agnes_engine.socket.SOCK_STREAM, 6, "", ("10.0.0.7", 443)),
        ]
        with patch.object(agnes_engine.socket, "getaddrinfo", return_value=records) as resolve:
            with self.assertRaisesRegex(ValueError, "nicht öffentliche IP"):
                agnes_engine._resolve_public_https_addresses("cdn.example", 443)
        resolve.assert_called_once_with("cdn.example", 443, type=agnes_engine.socket.SOCK_STREAM)

    def test_dns_resolution_returns_only_validated_socket_addresses(self):
        records = [
            (agnes_engine.socket.AF_INET, agnes_engine.socket.SOCK_STREAM, 6, "", ("8.8.8.8", 443)),
            (agnes_engine.socket.AF_INET, agnes_engine.socket.SOCK_STREAM, 6, "", ("8.8.8.8", 443)),
        ]
        with patch.object(agnes_engine.socket, "getaddrinfo", return_value=records) as resolve:
            addresses = agnes_engine._resolve_public_https_addresses("cdn.example", 443)
        self.assertEqual(len(addresses), 1)
        self.assertEqual(addresses[0][3], ("8.8.8.8", 443))
        resolve.assert_called_once()

    def test_pinned_https_connection_uses_validated_ip_and_original_tls_hostname(self):
        class FakeSocket:
            def __init__(self):
                self.connected_to = None
                self.closed = False

            def settimeout(self, value):
                self.timeout = value

            def connect(self, address):
                self.connected_to = address

            def close(self):
                self.closed = True

        class FakeTLSContext:
            def __init__(self):
                self.server_hostname = None
                self.check_hostname = True

            def wrap_socket(self, raw_socket, server_hostname):
                self.server_hostname = server_hostname
                return ("tls", raw_socket)

        raw_socket = FakeSocket()
        tls_context = FakeTLSContext()
        pinned = ((
            agnes_engine.socket.AF_INET,
            agnes_engine.socket.SOCK_STREAM,
            6,
            ("8.8.8.8", 443),
        ),)
        connection = agnes_engine._PinnedHTTPSConnection(
            "cdn.example", 443, pinned, timeout=5, context=tls_context
        )
        with patch.object(agnes_engine.socket, "socket", return_value=raw_socket):
            connection.connect()
        self.assertEqual(raw_socket.connected_to, ("8.8.8.8", 443))
        self.assertEqual(tls_context.server_hostname, "cdn.example")
        self.assertEqual(connection.sock, ("tls", raw_socket))

    def test_safe_urlopen_disables_ambient_proxies_and_uses_pinned_handler(self):
        class FakeOpener:
            def open(self, request, timeout):
                return ("opened", request.full_url, timeout)

        opener = FakeOpener()
        request = Request("https://cdn.example/video.mp4")
        with patch.object(agnes_engine, "build_opener", return_value=opener) as build:
            result = agnes_engine._safe_urlopen(request, timeout=7)

        self.assertEqual(result, ("opened", request.full_url, 7))
        handlers = build.call_args.args
        proxy_handlers = [
            handler for handler in handlers
            if isinstance(handler, agnes_engine.ProxyHandler)
        ]
        self.assertEqual(len(proxy_handlers), 1)
        self.assertEqual(proxy_handlers[0].proxies, {})
        self.assertTrue(any(
            isinstance(handler, agnes_engine._PinnedHTTPSHandler)
            for handler in handlers
        ))

    def test_rejects_https_port_zero_instead_of_using_default_port(self):
        with self.assertRaisesRegex(ValueError, "Port 0"):
            agnes_engine._validate_public_https_url(
                "https://cdn.example:0/video.mp4", "Video-URL"
            )

    def test_dns_resolution_rejects_ipv4_mapped_private_ipv6(self):
        records = [(
            agnes_engine.socket.AF_INET6,
            agnes_engine.socket.SOCK_STREAM,
            6,
            "",
            ("::ffff:10.0.0.8", 443, 0, 0),
        )]
        with patch.object(agnes_engine.socket, "getaddrinfo", return_value=records):
            with self.assertRaisesRegex(ValueError, "nicht öffentliche IP"):
                agnes_engine._resolve_public_https_addresses("cdn.example", 443)

    def test_pinned_https_handler_resolves_host_before_building_connection(self):
        pinned = ((
            agnes_engine.socket.AF_INET,
            agnes_engine.socket.SOCK_STREAM,
            6,
            ("8.8.8.8", 443),
        ),)
        handler = agnes_engine._PinnedHTTPSHandler()
        request = Request("https://cdn.example/video.mp4")

        def build_connection(factory, received_request, **kwargs):
            self.assertIs(received_request, request)
            return factory(
                "cdn.example",
                timeout=kwargs["timeout"] if "timeout" in kwargs else 9,
                context=kwargs["context"],
                check_hostname=kwargs["check_hostname"],
            )

        with patch.object(
            agnes_engine, "_resolve_public_https_addresses", return_value=pinned
        ) as resolve, patch.object(
            handler, "do_open", side_effect=build_connection
        ):
            connection = handler.https_open(request)

        resolve.assert_called_once_with("cdn.example", 443)
        self.assertIsInstance(connection, agnes_engine._PinnedHTTPSConnection)
        self.assertEqual(connection._pinned_addresses, pinned)
        connection.close()

    def test_pinned_connection_falls_back_only_to_another_validated_address(self):
        class FakeSocket:
            def __init__(self, fail):
                self.fail = fail
                self.closed = False
                self.connected_to = None

            def settimeout(self, value):
                self.timeout = value

            def connect(self, address):
                self.connected_to = address
                if self.fail:
                    raise OSError("connection refused")

            def close(self):
                self.closed = True

        first = FakeSocket(True)
        second = FakeSocket(False)
        sockets = iter((first, second))
        context = type("TLSContext", (), {
            "check_hostname": True,
            "wrap_socket": lambda self, sock, server_hostname: ("tls", sock, server_hostname),
        })()
        pins = (
            (agnes_engine.socket.AF_INET, agnes_engine.socket.SOCK_STREAM, 6, ("8.8.8.8", 443)),
            (agnes_engine.socket.AF_INET, agnes_engine.socket.SOCK_STREAM, 6, ("1.1.1.1", 443)),
        )
        connection = agnes_engine._PinnedHTTPSConnection(
            "cdn.example", 443, pins, timeout=4, context=context
        )
        with patch.object(agnes_engine.socket, "socket", side_effect=lambda *args: next(sockets)):
            connection.connect()
        self.assertTrue(first.closed)
        self.assertEqual(first.connected_to, ("8.8.8.8", 443))
        self.assertEqual(second.connected_to, ("1.1.1.1", 443))
        self.assertEqual(connection.sock[2], "cdn.example")

    def test_pinned_connection_closes_socket_after_tls_handshake_failure(self):
        class FakeSocket:
            closed = False

            def settimeout(self, value):
                self.timeout = value

            def connect(self, address):
                self.connected_to = address

            def close(self):
                self.closed = True

        class BrokenTLSContext:
            check_hostname = True

            def wrap_socket(self, raw_socket, server_hostname):
                raise ssl.SSLError("certificate verify failed")

        raw_socket = FakeSocket()
        pins = ((
            agnes_engine.socket.AF_INET,
            agnes_engine.socket.SOCK_STREAM,
            6,
            ("8.8.8.8", 443),
        ),)
        connection = agnes_engine._PinnedHTTPSConnection(
            "cdn.example", 443, pins, timeout=4, context=BrokenTLSContext()
        )
        with patch.object(agnes_engine.socket, "socket", return_value=raw_socket):
            with self.assertRaises(agnes_engine.ssl.SSLError):
                connection.connect()
        self.assertTrue(raw_socket.closed)

    def test_pinned_connection_closes_each_failed_socket_and_raises_last_error(self):
        class BrokenSocket:
            def __init__(self, message):
                self.message = message
                self.closed = False

            def settimeout(self, value):
                self.timeout = value

            def connect(self, address):
                raise OSError(self.message)

            def close(self):
                self.closed = True

        sockets = [BrokenSocket("first failure"), BrokenSocket("last failure")]
        pins = tuple(
            (agnes_engine.socket.AF_INET, agnes_engine.socket.SOCK_STREAM, 6, (ip, 443))
            for ip in ("8.8.8.8", "1.1.1.1")
        )
        context = type("TLSContext", (), {"check_hostname": True})()
        connection = agnes_engine._PinnedHTTPSConnection(
            "cdn.example", 443, pins, timeout=4, context=context
        )
        with patch.object(agnes_engine.socket, "socket", side_effect=sockets):
            with self.assertRaisesRegex(OSError, "last failure"):
                connection.connect()
        self.assertTrue(all(sock.closed for sock in sockets))

    def test_pinned_handler_resolves_each_redirect_host_independently(self):
        first_pin = ((
            agnes_engine.socket.AF_INET,
            agnes_engine.socket.SOCK_STREAM,
            6,
            ("8.8.8.8", 443),
        ),)
        second_pin = ((
            agnes_engine.socket.AF_INET,
            agnes_engine.socket.SOCK_STREAM,
            6,
            ("1.1.1.1", 443),
        ),)
        handler = agnes_engine._PinnedHTTPSHandler()
        requests = (
            Request("https://cdn.example/start"),
            Request("https://cdn.example/redirected"),
        )
        connections = []

        def capture(factory, request, **kwargs):
            connection = factory(
                agnes_engine.urlsplit(request.full_url).hostname,
                timeout=5,
                context=kwargs["context"],
                check_hostname=kwargs["check_hostname"],
            )
            connections.append(connection)
            return connection

        with patch.object(
            agnes_engine, "_resolve_public_https_addresses",
            side_effect=(first_pin, second_pin),
        ) as resolve, patch.object(handler, "do_open", side_effect=capture):
            for request in requests:
                handler.https_open(request)

        self.assertEqual(
            [call.args for call in resolve.call_args_list],
            [("cdn.example", 443), ("cdn.example", 443)],
        )
        self.assertEqual(connections[0]._pinned_addresses, first_pin)
        self.assertEqual(connections[1]._pinned_addresses, second_pin)
        for connection in connections:
            connection.close()

    def test_pinned_connection_supports_validated_ipv6_socket_addresses(self):
        class FakeSocket:
            def settimeout(self, value):
                self.timeout = value

            def connect(self, address):
                self.connected_to = address

            def close(self):
                self.closed = True

        raw_socket = FakeSocket()
        context = type("TLSContext", (), {
            "check_hostname": True,
            "wrap_socket": lambda self, sock, server_hostname: ("tls", sock, server_hostname),
        })()
        sockaddr = ("2606:4700:4700::1111", 443, 0, 0)
        pin = ((
            agnes_engine.socket.AF_INET6,
            agnes_engine.socket.SOCK_STREAM,
            6,
            sockaddr,
        ),)
        connection = agnes_engine._PinnedHTTPSConnection(
            "cdn.example", 443, pin, timeout=3, context=context
        )
        with patch.object(agnes_engine.socket, "socket", return_value=raw_socket) as create:
            connection.connect()
        create.assert_called_once_with(
            agnes_engine.socket.AF_INET6,
            agnes_engine.socket.SOCK_STREAM,
            6,
        )
        self.assertEqual(raw_socket.connected_to, sockaddr)
        self.assertEqual(connection.sock[2], "cdn.example")

    def test_socket_close_error_does_not_hide_connect_failure_or_block_fallback(self):
        class FakeSocket:
            def __init__(self, fail, close_fails=False):
                self.fail = fail
                self.close_fails = close_fails
                self.closed = False

            def settimeout(self, value):
                self.timeout = value

            def connect(self, address):
                if self.fail:
                    raise OSError("connect failed")

            def close(self):
                self.closed = True
                if self.close_fails:
                    raise OSError("close failed")

        first = FakeSocket(True, close_fails=True)
        second = FakeSocket(False)
        sockets = iter((first, second))
        context = type("TLSContext", (), {
            "check_hostname": True,
            "wrap_socket": lambda self, sock, server_hostname: ("tls", sock),
        })()
        pins = (
            (agnes_engine.socket.AF_INET, agnes_engine.socket.SOCK_STREAM, 6, ("8.8.8.8", 443)),
            (agnes_engine.socket.AF_INET, agnes_engine.socket.SOCK_STREAM, 6, ("1.1.1.1", 443)),
        )
        connection = agnes_engine._PinnedHTTPSConnection(
            "cdn.example", 443, pins, timeout=3, context=context
        )
        with patch.object(agnes_engine.socket, "socket", side_effect=lambda *args: next(sockets)):
            connection.connect()
        self.assertTrue(first.closed)
        self.assertIsNotNone(connection.sock)

    def test_dns_resolution_rejects_address_family_mismatch(self):
        records = [(
            agnes_engine.socket.AF_INET,
            agnes_engine.socket.SOCK_STREAM,
            6,
            "",
            ("2606:4700:4700::1111", 443, 0, 0),
        )]
        with patch.object(agnes_engine.socket, "getaddrinfo", return_value=records):
            with self.assertRaisesRegex(ValueError, "ungültige IP-Adresse"):
                agnes_engine._resolve_public_https_addresses("cdn.example", 443)

    def test_dns_resolution_rejects_non_tcp_socket_records(self):
        records = [(
            agnes_engine.socket.AF_INET,
            agnes_engine.socket.SOCK_DGRAM,
            17,
            "",
            ("8.8.8.8", 443),
        )]
        with patch.object(agnes_engine.socket, "getaddrinfo", return_value=records):
            with self.assertRaisesRegex(ValueError, "ungültige IP-Adresse"):
                agnes_engine._resolve_public_https_addresses("cdn.example", 443)

    def test_pinned_https_handler_keeps_certificate_and_hostname_verification_enabled(self):
        handler = agnes_engine._PinnedHTTPSHandler()
        self.assertTrue(handler._context.check_hostname)
        self.assertEqual(handler._context.verify_mode, ssl.CERT_REQUIRED)
        self.assertTrue(handler._check_hostname)

    def test_redirect_handler_bounds_chain_length_and_repeated_targets(self):
        handler = agnes_engine._SafeRedirectHandler()
        self.assertEqual(handler.max_redirections, 5)
        self.assertEqual(handler.max_repeats, 3)

    def test_dns_timeout_is_propagated_without_falling_back_to_unpinned_transport(self):
        error = agnes_engine.socket.gaierror(
            getattr(agnes_engine.socket, "EAI_AGAIN", -3),
            "temporary DNS failure",
        )
        with patch.object(agnes_engine.socket, "getaddrinfo", side_effect=error) as resolve:
            with self.assertRaises(agnes_engine.socket.gaierror):
                agnes_engine._resolve_public_https_addresses("cdn.example", 443)
        resolve.assert_called_once_with(
            "cdn.example", 443, type=agnes_engine.socket.SOCK_STREAM
        )

    def test_download_socket_abort_cleans_partial_file_and_preserves_existing_output(self):
        class InterruptedResponse(FakeResponse):
            def read(self, size=-1):
                if self.chunks:
                    return self.chunks.pop(0)
                raise ConnectionResetError("peer reset during body")

        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "video.mp4"
            destination.write_bytes(b"previous-good-video")
            response = InterruptedResponse([b"partial-video"])
            with patch.object(agnes_engine, "_safe_urlopen", return_value=response):
                with self.assertRaisesRegex(ConnectionResetError, "peer reset"):
                    agnes_engine._download(
                        "https://cdn.example/video.mp4", destination
                    )
            self.assertTrue(response.closed)
            self.assertEqual(destination.read_bytes(), b"previous-good-video")
            self.assertEqual(list(Path(directory).glob("*.part")), [])
            self.assertEqual(
                list(Path(directory).glob(".video.mp4.*.part")), []
            )

    def test_download_dns_failure_does_not_create_partial_output(self):
        error = agnes_engine.socket.gaierror(
            getattr(agnes_engine.socket, "EAI_AGAIN", -3),
            "temporary DNS failure",
        )
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "video.mp4"
            with patch.object(
                agnes_engine, "_safe_urlopen", side_effect=error
            ) as open_url:
                with self.assertRaises(agnes_engine.socket.gaierror):
                    agnes_engine._download(
                        "https://cdn.example/video.mp4", destination
                    )
            open_url.assert_called_once()
            self.assertFalse(destination.exists())
            self.assertEqual(
                [path.name for path in Path(directory).iterdir() if path.name != f".{destination.name}.avm-writer.lock"],
                [".video.mp4.avm-writer.lock"],
            )

    def test_api_request_rejects_private_target_before_network_access(self):
        with patch.object(agnes_engine, "build_opener") as opener:
            with self.assertRaisesRegex(ValueError, "nicht öffentliche IP"):
                agnes_engine._request(
                    "GET", "https://127.0.0.1/private", "test-key"
                )
            opener.assert_not_called()

    def test_rejects_ambiguous_or_malformed_url_authority(self):
        for url in (
            "https://@cdn.example/video.mp4",
            "https://cdn.example\\\\@127.0.0.1/video.mp4",
            "https://cdn.example/video.mp4\\\\@127.0.0.1",
            "https://cdn.example\\@127.0.0.1/video.mp4",
            "https://cdn.example/video.mp4\\@127.0.0.1",
            "https://cdn.example/video.mp4\n",
            "https://cdn.example:bad/video.mp4",
            "https:///video.mp4",
        ):
            with self.subTest(url=url):
                with self.assertRaises(ValueError):
                    agnes_engine._validate_public_https_url(url, "Video-URL")

    def test_rejects_non_string_url(self):
        for url in (None, 123, b"https://cdn.example/video.mp4"):
            with self.subTest(url=url):
                with self.assertRaises(ValueError):
                    agnes_engine._validate_public_https_url(url, "Video-URL")

    def test_rejects_non_https_url(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                agnes_engine._download(
                    "http://cdn.example/video.mp4",
                    Path(directory) / "video.mp4",
                )

    def test_rejects_credentials_in_url(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                agnes_engine._download(
                    "https://user:pass@cdn.example/video.mp4",
                    Path(directory) / "video.mp4",
                )

    def test_rejects_redirect_to_insecure_url(self):
        with tempfile.TemporaryDirectory() as directory:
            response = FakeResponse(
                [], final_url="http://internal.example/video.mp4"
            )
            with patch.object(agnes_engine, "_safe_urlopen", return_value=response):
                with self.assertRaisesRegex(ValueError, "Weiterleitung"):
                    agnes_engine._download(
                        "https://cdn.example/video.mp4",
                        Path(directory) / "video.mp4",
                    )
            self.assertTrue(response.closed)

    def test_rejects_redirect_with_url_credentials(self):
        with tempfile.TemporaryDirectory() as directory:
            response = FakeResponse(
                [], final_url="https://user:pass@cdn.example/video.mp4"
            )
            with patch.object(agnes_engine, "_safe_urlopen", return_value=response):
                with self.assertRaisesRegex(ValueError, "Weiterleitung"):
                    agnes_engine._download(
                        "https://cdn.example/video.mp4",
                        Path(directory) / "video.mp4",
                    )

    def test_rejects_declared_oversized_download_before_reading(self):
        with tempfile.TemporaryDirectory() as directory:
            response = FakeResponse([], {
                "Content-Length": str(agnes_engine.MAX_GENERATED_VIDEO_BYTES + 1)
            })
            with patch.object(agnes_engine, "_safe_urlopen", return_value=response):
                with self.assertRaisesRegex(ValueError, "512 MB"):
                    agnes_engine._download(
                        "https://cdn.example/video.mp4",
                        Path(directory) / "video.mp4",
                    )
            self.assertFalse(any(path.name.endswith(".part") for path in Path(directory).iterdir()))

    def test_rejects_stream_that_exceeds_limit_and_cleans_partial_file(self):
        with tempfile.TemporaryDirectory() as directory:
            old_limit = agnes_engine.MAX_GENERATED_VIDEO_BYTES
            agnes_engine.MAX_GENERATED_VIDEO_BYTES = 5
            response = FakeResponse([b"1234", b"56"])
            try:
                with patch.object(agnes_engine, "_safe_urlopen", return_value=response):
                    with self.assertRaisesRegex(ValueError, "512 MB"):
                        agnes_engine._download(
                            "https://cdn.example/video.mp4",
                            Path(directory) / "video.mp4",
                        )
                self.assertTrue(response.closed)
                self.assertFalse((Path(directory) / "video.mp4.part").exists())
                self.assertFalse((Path(directory) / "video.mp4").exists())
            finally:
                agnes_engine.MAX_GENERATED_VIDEO_BYTES = old_limit

    def test_rejects_truncated_download_when_content_length_is_larger(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "video.mp4"
            response = FakeResponse(
                [b"short"],
                {"Content-Length": "100"},
            )
            with patch.object(agnes_engine, "_safe_urlopen", return_value=response):
                with self.assertRaisesRegex(RuntimeError, "unvollständig"):
                    agnes_engine._download(
                        "https://cdn.example/video.mp4",
                        destination,
                    )
            self.assertFalse(destination.exists())
            self.assertFalse(any(path.name.endswith(".part") for path in Path(directory).iterdir()))

    def test_accepts_download_matching_declared_content_length(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "video.mp4"
            response = FakeResponse(
                [b"1234", b"5678"],
                {"Content-Length": "8"},
            )
            with patch.object(agnes_engine, "_safe_urlopen", return_value=response):
                agnes_engine._download(
                    "https://cdn.example/video.mp4",
                    destination,
                )
            self.assertEqual(destination.read_bytes(), b"12345678")

    def test_temporary_cleanup_failure_is_non_fatal(self):
        path = Path("unremovable-video.part")
        with patch.object(Path, "unlink", side_effect=PermissionError("denied")):
            agnes_engine._remove_temporary_file(path)

    def test_rejects_html_or_json_error_body_as_video(self):
        for content_type in ("text/html; charset=utf-8", "application/json", "text/xml"):
            with self.subTest(content_type=content_type), tempfile.TemporaryDirectory() as directory:
                destination = Path(directory) / "video.mp4"
                response = FakeResponse([b"<html>error</html>"], {"Content-Type": content_type})
                with patch.object(agnes_engine, "_safe_urlopen", return_value=response):
                    with self.assertRaisesRegex(ValueError, "statt Videodaten eine Fehlerantwort"):
                        agnes_engine._download("https://cdn.example/video.mp4", destination)
                self.assertTrue(response.closed)
                self.assertFalse(destination.exists())
                self.assertFalse(any(path.name.endswith(".part") for path in Path(directory).iterdir()))

    def test_rejects_partial_content_response_before_reading_body(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "video.mp4"
            response = FakeResponse(
                [b"partial-video-range"],
                {"Content-Length": "19"},
                status=206,
            )
            with patch.object(agnes_engine, "_safe_urlopen", return_value=response):
                with self.assertRaisesRegex(RuntimeError, "unerwarteten HTTP-Status"):
                    agnes_engine._download(
                        "https://cdn.example/video.mp4", destination
                    )
            self.assertTrue(response.closed)
            self.assertEqual(response.chunks, [b"partial-video-range"])
            self.assertFalse(destination.exists())
            self.assertFalse(any(path.name.endswith(".part") for path in Path(directory).iterdir()))

    def test_downloads_valid_https_video_atomically(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "video.mp4"
            response = FakeResponse([b"video-bytes"])
            with patch.object(agnes_engine, "_safe_urlopen", return_value=response):
                agnes_engine._download("https://cdn.example/video.mp4", destination)
            self.assertEqual(destination.read_bytes(), b"video-bytes")
            self.assertFalse(any(path.name.endswith(".part") for path in Path(directory).iterdir()))

    def test_download_does_not_overwrite_destination_created_mid_transfer(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "video.mp4"

            class RacingResponse(FakeResponse):
                def read(self, size=-1):
                    chunk = super().read(size)
                    if not chunk and not destination.exists():
                        destination.write_bytes(b"other-job-output")
                    return chunk

            response = RacingResponse([b"downloaded-video"])
            with patch.object(agnes_engine, "_safe_urlopen", return_value=response):
                with self.assertRaises(FileExistsError):
                    agnes_engine._download(
                        "https://cdn.example/video.mp4", destination
                    )

            self.assertTrue(response.closed)
            self.assertEqual(destination.read_bytes(), b"other-job-output")
            self.assertFalse(any(path.name.endswith(".part") for path in Path(directory).iterdir()))

    def test_downloads_use_unique_temporary_files(self):
        with tempfile.TemporaryDirectory() as directory:
            opened = []
            original_open = Path.open

            def track_open(path, mode="r", *args, **kwargs):
                if mode == "xb":
                    opened.append(path.name)
                return original_open(path, mode, *args, **kwargs)

            with patch.object(Path, "open", new=track_open), patch.object(
                agnes_engine,
                "_safe_urlopen",
                side_effect=[
                    FakeResponse([b"first"]),
                    FakeResponse([b"second"]),
                ],
            ):
                agnes_engine._download(
                    "https://cdn.example/one.mp4",
                    Path(directory) / "one.mp4",
                )
                agnes_engine._download(
                    "https://cdn.example/two.mp4",
                    Path(directory) / "two.mp4",
                )

            self.assertEqual(len(opened), 2)
            self.assertNotEqual(opened[0], opened[1])
            self.assertTrue(all(name.endswith(".part") for name in opened))

    def test_rejects_content_length_combined_with_transfer_encoding(self):
        with tempfile.TemporaryDirectory() as directory:
            response = FakeResponse(
                [b"12345678"],
                {
                    "Content-Length": "8",
                    "Transfer-Encoding": "chunked",
                },
            )
            with patch.object(agnes_engine, "_safe_urlopen", return_value=response):
                with self.assertRaisesRegex(ValueError, "dürfen nicht gemeinsam"):
                    agnes_engine._download(
                        "https://cdn.example/video.mp4",
                        Path(directory) / "video.mp4",
                    )
            self.assertTrue(response.closed)
            self.assertFalse((Path(directory) / "video.mp4").exists())
            self.assertFalse(any(path.name.endswith(".part") for path in Path(directory).iterdir()))

    def test_rejects_unsupported_transfer_encoding(self):
        with tempfile.TemporaryDirectory() as directory:
            response = FakeResponse(
                [b"12345678"], {"Transfer-Encoding": "gzip"}
            )
            with patch.object(agnes_engine, "_safe_urlopen", return_value=response):
                with self.assertRaisesRegex(ValueError, "Nicht unterstützte Transfer-Encoding"):
                    agnes_engine._download(
                        "https://cdn.example/video.mp4",
                        Path(directory) / "video.mp4",
                    )
            self.assertTrue(response.closed)
            self.assertFalse((Path(directory) / "video.mp4").exists())
            self.assertFalse(any(path.name.endswith(".part") for path in Path(directory).iterdir()))

    def test_rejects_duplicate_transfer_encoding_headers(self):
        with tempfile.TemporaryDirectory() as directory:
            response = FakeResponse(
                [b"12345678"],
                DuplicateTransferEncodingHeaders({"Transfer-Encoding": "chunked"}),
            )
            with patch.object(agnes_engine, "_safe_urlopen", return_value=response):
                with self.assertRaisesRegex(ValueError, "Mehrfache Transfer-Encoding"):
                    agnes_engine._download(
                        "https://cdn.example/video.mp4",
                        Path(directory) / "video.mp4",
                    )
            self.assertTrue(response.closed)
            self.assertFalse((Path(directory) / "video.mp4").exists())
            self.assertFalse(any(path.name.endswith(".part") for path in Path(directory).iterdir()))

    def test_rejects_duplicate_content_type_headers(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "video.mp4"
            response = FakeResponse(
                [b"payload-must-not-be-read"],
                DuplicateContentTypeHeaders({"Content-Type": "video/mp4"}),
            )
            with patch.object(agnes_engine, "_safe_urlopen", return_value=response):
                with self.assertRaisesRegex(ValueError, "Mehrfache Content-Type"):
                    agnes_engine._download(
                        "https://cdn.example/video.mp4", destination
                    )
            self.assertTrue(response.closed)
            self.assertEqual(response.chunks, [b"payload-must-not-be-read"])
            self.assertFalse(destination.exists())
            self.assertFalse(any(path.name.endswith(".part") for path in Path(directory).iterdir()))

    def test_rejects_unsupported_content_encoding_before_download(self):
        for content_encoding in ("gzip", "br", "identity, gzip", ""):
            with self.subTest(content_encoding=content_encoding), tempfile.TemporaryDirectory() as directory:
                destination = Path(directory) / "video.mp4"
                response = FakeResponse(
                    [b"payload-must-not-be-read"],
                    {"Content-Encoding": content_encoding},
                )
                with patch.object(agnes_engine, "_safe_urlopen", return_value=response):
                    with self.assertRaisesRegex(ValueError, "Nicht unterstützte Content-Encoding"):
                        agnes_engine._download(
                            "https://cdn.example/video.mp4", destination
                        )
                self.assertTrue(response.closed)
                self.assertEqual(response.chunks, [b"payload-must-not-be-read"])
                self.assertFalse(destination.exists())
                self.assertFalse(any(path.name.endswith(".part") for path in Path(directory).iterdir()))

    def test_accepts_identity_content_encoding(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "video.mp4"
            response = FakeResponse(
                [b"video-payload"],
                {"Content-Encoding": " identity "},
            )
            with patch.object(agnes_engine, "_safe_urlopen", return_value=response):
                agnes_engine._download(
                    "https://cdn.example/video.mp4", destination
                )
            self.assertTrue(response.closed)
            self.assertEqual(destination.read_bytes(), b"video-payload")

    def test_rejects_duplicate_content_encoding_headers(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "video.mp4"
            response = FakeResponse(
                [b"payload-must-not-be-read"],
                DuplicateContentEncodingHeaders({"Content-Encoding": "identity"}),
            )
            with patch.object(agnes_engine, "_safe_urlopen", return_value=response):
                with self.assertRaisesRegex(ValueError, "Mehrfache Content-Encoding"):
                    agnes_engine._download(
                        "https://cdn.example/video.mp4", destination
                    )
            self.assertTrue(response.closed)
            self.assertEqual(response.chunks, [b"payload-must-not-be-read"])
            self.assertFalse(destination.exists())
            self.assertFalse(any(path.name.endswith(".part") for path in Path(directory).iterdir()))

    def test_rejects_duplicate_content_length_headers(self):
        with tempfile.TemporaryDirectory() as directory:
            response = FakeResponse(
                [b"12345678"],
                DuplicateContentLengthHeaders({"Content-Length": "8"}),
            )
            with patch.object(agnes_engine, "_safe_urlopen", return_value=response):
                with self.assertRaisesRegex(ValueError, "Mehrfache Content-Length"):
                    agnes_engine._download(
                        "https://cdn.example/video.mp4",
                        Path(directory) / "video.mp4",
                    )
            self.assertTrue(response.closed)
            self.assertFalse((Path(directory) / "video.mp4").exists())
            self.assertFalse(any(path.name.endswith(".part") for path in Path(directory).iterdir()))

    def test_rejects_invalid_content_length(self):
        for invalid in ("", "not-a-number", "+12", " 12", "１２"):
            with self.subTest(content_length=invalid):
                with tempfile.TemporaryDirectory() as directory:
                    response = FakeResponse([], {"Content-Length": invalid})
                    with patch.object(agnes_engine, "_safe_urlopen", return_value=response):
                        with self.assertRaisesRegex(ValueError, "Content-Length"):
                            agnes_engine._download(
                                "https://cdn.example/video.mp4",
                                Path(directory) / "video.mp4",
                            )


    def test_accepts_valid_chunked_transfer_encoding(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "video.mp4"
            response = FakeResponse(
                [b"chunked", b"-video"],
                {"Transfer-Encoding": " CHUNKED "},
            )
            with patch.object(agnes_engine, "_safe_urlopen", return_value=response):
                agnes_engine._download(
                    "https://cdn.example/video.mp4",
                    destination,
                )
            self.assertTrue(response.closed)
            self.assertEqual(destination.read_bytes(), b"chunked-video")
            self.assertFalse(any(path.name.endswith(".part") for path in Path(directory).iterdir()))

    def test_failed_download_preserves_existing_destination(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "video.mp4"
            destination.write_bytes(b"previous-valid-video")
            response = FakeResponse(
                [b"truncated"],
                {"Content-Length": "100"},
            )
            with patch.object(agnes_engine, "_safe_urlopen", return_value=response):
                with self.assertRaisesRegex(RuntimeError, "unvollständig"):
                    agnes_engine._download(
                        "https://cdn.example/video.mp4",
                        destination,
                    )
            self.assertTrue(response.closed)
            self.assertEqual(destination.read_bytes(), b"previous-valid-video")
            self.assertFalse(any(path.name.endswith(".part") for path in Path(directory).iterdir()))


    def test_rejects_empty_video_and_removes_temporary_file(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "video.mp4"
            response = FakeResponse([])
            with patch.object(agnes_engine, "_safe_urlopen", return_value=response):
                with self.assertRaisesRegex(RuntimeError, "leere Videodatei"):
                    agnes_engine._download(
                        "https://cdn.example/video.mp4",
                        destination,
                    )
            self.assertTrue(response.closed)
            self.assertFalse(destination.exists())
            self.assertFalse(any(path.name.endswith(".part") for path in Path(directory).iterdir()))


    def test_rejects_zero_content_length_as_empty_video(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "video.mp4"
            response = FakeResponse([], {"Content-Length": "0"})
            with patch.object(agnes_engine, "_safe_urlopen", return_value=response):
                with self.assertRaisesRegex(RuntimeError, "leere Videodatei"):
                    agnes_engine._download(
                        "https://cdn.example/video.mp4",
                        destination,
                    )
            self.assertTrue(response.closed)
            self.assertFalse(destination.exists())
            self.assertFalse(any(path.name.endswith(".part") for path in Path(directory).iterdir()))

    def test_successful_download_atomically_replaces_existing_video(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "video.mp4"
            destination.write_bytes(b"old-video")
            response = FakeResponse([b"new-video"])
            with patch.object(agnes_engine, "_safe_urlopen", return_value=response):
                agnes_engine._download(
                    "https://cdn.example/video.mp4",
                    destination,
                )
            self.assertTrue(response.closed)
            self.assertEqual(destination.read_bytes(), b"new-video")
            self.assertEqual(
                sorted(
                    path.name for path in Path(directory).iterdir() if path.name != f".{destination.name}.avm-writer.lock"
                    if path.name != ".video.mp4.avm-writer.lock"
                ),
                ["video.mp4"],
            )


    def test_rejects_declared_non_video_content_types_before_download(self):
        for content_type in (
            "application/pdf",
            "application/zip",
            "image/jpeg",
            "audio/mpeg",
        ):
            with self.subTest(content_type=content_type), tempfile.TemporaryDirectory() as directory:
                destination = Path(directory) / "video.mp4"
                response = FakeResponse(
                    [b"payload-must-not-be-read"],
                    {"Content-Type": content_type},
                )
                with patch.object(agnes_engine, "_safe_urlopen", return_value=response):
                    with self.assertRaisesRegex(ValueError, "nicht unterstützten Dateityp"):
                        agnes_engine._download(
                            "https://cdn.example/video.mp4", destination
                        )
                self.assertTrue(response.closed)
                self.assertEqual(response.chunks, [b"payload-must-not-be-read"])
                self.assertFalse(destination.exists())
                self.assertFalse(any(path.name.endswith(".part") for path in Path(directory).iterdir()))

    def test_accepts_video_and_generic_binary_content_types(self):
        for content_type in (
            "video/mp4",
            "video/quicktime",
            "application/mp4",
            "application/octet-stream",
            "application/x-mp4",
            "binary/octet-stream",
        ):
            with self.subTest(content_type=content_type), tempfile.TemporaryDirectory() as directory:
                destination = Path(directory) / "video.mp4"
                response = FakeResponse(
                    [b"video-payload"],
                    {"Content-Type": content_type + "; charset=binary"},
                )
                with patch.object(agnes_engine, "_safe_urlopen", return_value=response):
                    agnes_engine._download(
                        "https://cdn.example/video.mp4", destination
                    )
                self.assertTrue(response.closed)
                self.assertEqual(destination.read_bytes(), b"video-payload")


class AgnesParallelDownloadLeaseTests(unittest.TestCase):
    def test_same_destination_downloads_are_serialized(self):
        import threading
        import time
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "video.mp4"
            entered = []
            active = {"count": 0, "maximum": 0}
            errors = []
            guard = threading.Lock()
            both_started = threading.Barrier(3)

            def fake_download(_url, output, *, directory_fd=None):
                with guard:
                    active["count"] += 1
                    active["maximum"] = max(active["maximum"], active["count"])
                    entered.append(output)
                time.sleep(0.08)
                with guard:
                    active["count"] -= 1

            def worker():
                try:
                    both_started.wait()
                    agnes_engine._download("https://cdn.example/video.mp4", destination)
                except BaseException as exc:
                    errors.append(exc)

            with patch.object(
                atomic_files, "recover_publish_temporary_files", return_value=()
            ), patch.object(agnes_engine, "_download_with_lease", side_effect=fake_download):
                threads = [threading.Thread(target=worker) for _ in range(2)]
                for thread in threads:
                    thread.start()
                both_started.wait()
                for thread in threads:
                    thread.join(timeout=5)
            self.assertTrue(all(not thread.is_alive() for thread in threads))
            self.assertEqual(errors, [])
            self.assertEqual(len(entered), 2)
            self.assertEqual(active["maximum"], 1)

    def test_real_agnes_download_bodies_are_serialized_for_same_destination(self):
        import threading
        import time

        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "video.mp4"
            first_inside = threading.Event()
            release_first = threading.Event()
            guard = threading.Lock()
            state = {"calls": 0, "active": 0, "maximum": 0, "closed": 0}
            errors = []

            class BlockingResponse(FakeResponse):
                def __init__(self, payload, block):
                    super().__init__([payload], headers={"Content-Length": str(len(payload))})
                    self.block = block

                def __enter__(self):
                    with guard:
                        state["active"] += 1
                        state["maximum"] = max(state["maximum"], state["active"])
                    return self

                def __exit__(self, *args):
                    with guard:
                        state["active"] -= 1
                        state["closed"] += 1
                    return super().__exit__(*args)

                def read(self, size=-1):
                    if self.block:
                        first_inside.set()
                        if not release_first.wait(5):
                            raise TimeoutError("test did not release first download")
                    return super().read(size)

            def fake_urlopen(request, timeout):
                with guard:
                    state["calls"] += 1
                    call = state["calls"]
                return BlockingResponse(
                    b"first-video" if call == 1 else b"second-video",
                    block=(call == 1),
                )

            def worker():
                try:
                    agnes_engine._download(
                        "https://cdn.example/video.mp4", destination
                    )
                except BaseException as exc:
                    errors.append(exc)

            with patch.object(agnes_engine, "_safe_urlopen", side_effect=fake_urlopen):
                first = threading.Thread(target=worker)
                second = threading.Thread(target=worker)
                first.start()
                self.assertTrue(first_inside.wait(5), "first download never entered response read")
                second.start()
                time.sleep(0.1)
                self.assertEqual(state["calls"], 1, "second download entered while first held the lease")
                release_first.set()
                first.join(5)
                second.join(5)

            self.assertFalse(first.is_alive())
            self.assertFalse(second.is_alive())
            self.assertEqual(errors, [])
            self.assertEqual(state["calls"], 2)
            self.assertEqual(state["maximum"], 1)
            self.assertEqual(state["closed"], 2)
            self.assertEqual(destination.read_bytes(), b"second-video")

    def test_same_destination_downloads_are_serialized_through_parent_symlink_alias(self):
        import threading
        import time
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            alias = root / "alias"
            try:
                alias.symlink_to(root, target_is_directory=True)
            except (OSError, NotImplementedError):
                self.skipTest("Directory symlinks unavailable")
            destinations = [root / "video.mp4", alias / "video.mp4"]
            active = {"count": 0, "maximum": 0}
            errors = []
            guard = threading.Lock()
            start = threading.Barrier(3)

            def fake_download(_url, output, *, directory_fd=None):
                with guard:
                    active["count"] += 1
                    active["maximum"] = max(active["maximum"], active["count"])
                time.sleep(0.06)
                with guard:
                    active["count"] -= 1

            def worker(destination):
                try:
                    start.wait()
                    agnes_engine._download("https://cdn.example/video.mp4", destination)
                except BaseException as exc:
                    errors.append(exc)

            with patch.object(
                atomic_files, "recover_publish_temporary_files", return_value=()
            ), patch.object(
                agnes_engine, "_download_with_lease", side_effect=fake_download
            ):
                threads = [
                    threading.Thread(target=worker, args=(destination,))
                    for destination in destinations
                ]
                for thread in threads:
                    thread.start()
                start.wait()
                for thread in threads:
                    thread.join(timeout=5)
            self.assertTrue(all(not thread.is_alive() for thread in threads))
            self.assertEqual(errors, [])
            self.assertEqual(active["maximum"], 1)

    def test_different_destination_downloads_can_run_concurrently(self):
        import threading
        with tempfile.TemporaryDirectory() as directory:
            destinations = [
                Path(directory) / "first.mp4",
                Path(directory) / "second.mp4",
            ]
            both_inside = threading.Barrier(2)
            completed = []
            errors = []

            def fake_download(_url, output, *, directory_fd=None):
                both_inside.wait(timeout=3)
                completed.append(output)

            def worker(destination):
                try:
                    agnes_engine._download("https://cdn.example/video.mp4", destination)
                except BaseException as exc:
                    errors.append(exc)

            with patch.object(
                atomic_files, "recover_publish_temporary_files", return_value=()
            ), patch.object(agnes_engine, "_download_with_lease", side_effect=fake_download):
                threads = [
                    threading.Thread(target=worker, args=(destination,))
                    for destination in destinations
                ]
                for thread in threads:
                    thread.start()
                for thread in threads:
                    thread.join(timeout=5)
            self.assertTrue(all(not thread.is_alive() for thread in threads))
            self.assertEqual(errors, [])
            self.assertEqual(set(completed), set(destinations))


class AgnesWriterLeaseIntegrationTests(unittest.TestCase):
    def test_download_runs_recovery_then_holds_exclusive_writer_lease(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "video.mp4"
            events = []

            def fake_download(_url, output, *, directory_fd=None):
                events.append("download")
                with self.assertRaises(BlockingIOError):
                    with atomic_files.destination_writer_lease(
                        output, blocking=False
                    ):
                        self.fail("download did not hold its destination lease")

            def fake_recovery(output):
                events.append("recovery")
                self.assertEqual(output, destination)
                return ()

            with patch.object(
                atomic_files, "recover_publish_temporary_files",
                side_effect=fake_recovery,
            ) as recovery, patch.object(
                agnes_engine, "_download_with_lease", side_effect=fake_download
            ):
                agnes_engine._download("https://cdn.example/video.mp4", destination)

            self.assertEqual(events, ["recovery", "download"])
            recovery.assert_called_once_with(destination)

    def test_failed_download_releases_writer_lease_for_following_recovery(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "video.mp4"
            with patch.object(
                atomic_files, "recover_publish_temporary_files", return_value=()
            ), patch.object(
                agnes_engine, "_download_with_lease",
                side_effect=RuntimeError("simulated download failure"),
            ):
                with self.assertRaisesRegex(RuntimeError, "simulated"):
                    agnes_engine._download("https://cdn.example/video.mp4", destination)
            with atomic_files.destination_writer_lease(destination, blocking=False):
                self.assertTrue(True)



class AgnesAtomicLinkFallbackTests(unittest.TestCase):
    def test_android_linkat_fallback_publishes_without_overwriting(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "video.mp4"
            response = FakeResponse([b"fallback-video"])
            with patch.object(agnes_engine.os, "link", None, create=True), patch.object(
                agnes_engine, "_safe_urlopen", return_value=response
            ):
                agnes_engine._download("https://cdn.example/video.mp4", destination)
            self.assertEqual(destination.read_bytes(), b"fallback-video")
            self.assertEqual(list(Path(directory).glob("*.part")), [])

    def test_android_linkat_fallback_rejects_racing_destination(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "video.mp4"

            class RacingResponse(FakeResponse):
                def read(self, size=-1):
                    chunk = super().read(size)
                    if not chunk and not destination.exists():
                        destination.write_bytes(b"other-job-output")
                    return chunk

            response = RacingResponse([b"downloaded-video"])
            with patch.object(agnes_engine.os, "link", None, create=True), patch.object(
                agnes_engine, "_safe_urlopen", return_value=response
            ):
                with self.assertRaises(FileExistsError):
                    agnes_engine._download("https://cdn.example/video.mp4", destination)
            self.assertEqual(destination.read_bytes(), b"other-job-output")
            self.assertEqual(list(Path(directory).glob("*.part")), [])



class AgnesNetworkBoundaryRegressionTests(unittest.TestCase):
    def test_dns_temporary_failure_stops_before_socket_connection(self):
        handler = agnes_engine._PinnedHTTPSHandler()
        request = Request("https://cdn.example/video.mp4")
        dns_error = agnes_engine.socket.gaierror(
            getattr(agnes_engine.socket, "EAI_AGAIN", -3),
            "temporary DNS failure",
        )
        with patch.object(
            agnes_engine.socket, "getaddrinfo", side_effect=dns_error
        ), patch.object(handler, "do_open") as open_connection:
            with self.assertRaises(agnes_engine.socket.gaierror):
                handler.https_open(request)
        open_connection.assert_not_called()

    def test_redirect_handler_rejects_https_to_http_downgrade(self):
        handler = agnes_engine._SafeRedirectHandler()
        request = Request("https://cdn.example/start")
        with self.assertRaisesRegex(ValueError, "sichere öffentliche HTTPS-Adresse"):
            handler.redirect_request(
                request, None, 302, "Found", {},
                "http://cdn.example/video.mp4",
            )

    def test_interrupted_stream_preserves_previous_video_and_removes_partial_file(self):
        class InterruptedResponse(FakeResponse):
            def __init__(self):
                super().__init__([b"first-chunk"])
                self.read_count = 0

            def read(self, size=-1):
                self.read_count += 1
                if self.read_count == 1:
                    return super().read(size)
                raise ConnectionResetError("connection reset during body")

        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "video.mp4"
            destination.write_bytes(b"previous-complete-video")
            response = InterruptedResponse()
            with patch.object(
                agnes_engine, "_safe_urlopen", return_value=response
            ):
                with self.assertRaises(ConnectionResetError):
                    agnes_engine._download(
                        "https://cdn.example/video.mp4", destination
                    )
            self.assertTrue(response.closed)
            self.assertEqual(
                destination.read_bytes(), b"previous-complete-video"
            )
            self.assertEqual(
                sorted(
                    path.name for path in Path(directory).iterdir() if path.name != f".{destination.name}.avm-writer.lock"
                    if path.name != ".video.mp4.avm-writer.lock"
                ),
                ["video.mp4"],
            )

    def test_keyboard_interrupt_during_stream_cleans_partial_file_and_releases_lease(self):
        class CancelledResponse(FakeResponse):
            def __init__(self):
                super().__init__([b"partial-video"])
                self.read_count = 0

            def read(self, size=-1):
                self.read_count += 1
                if self.read_count == 1:
                    return super().read(size)
                raise KeyboardInterrupt("simulated task cancellation")

        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "video.mp4"
            destination.write_bytes(b"previous-complete-video")
            response = CancelledResponse()
            with patch.object(
                agnes_engine, "_safe_urlopen", return_value=response
            ):
                with self.assertRaisesRegex(KeyboardInterrupt, "simulated task cancellation"):
                    agnes_engine._download(
                        "https://cdn.example/video.mp4", destination
                    )

            self.assertTrue(response.closed)
            self.assertEqual(destination.read_bytes(), b"previous-complete-video")
            self.assertEqual(list(Path(directory).glob(".video.mp4.*.part")), [])
            with atomic_files.destination_writer_lease(destination, blocking=False):
                pass

    def test_rejects_downgraded_final_response_url_before_reading_body(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "video.mp4"
            response = FakeResponse(
                [b"must-not-be-read"],
                final_url="http://cdn.example/video.mp4",
            )
            with patch.object(
                agnes_engine, "_safe_urlopen", return_value=response
            ):
                with self.assertRaisesRegex(ValueError, "sichere öffentliche HTTPS-Adresse"):
                    agnes_engine._download(
                        "https://cdn.example/video.mp4", destination
                    )
            self.assertTrue(response.closed)
            self.assertEqual(response.chunks, [b"must-not-be-read"])
            self.assertFalse(destination.exists())
            self.assertEqual(
                [path.name for path in Path(directory).iterdir() if path.name != f".{destination.name}.avm-writer.lock"],
                [".video.mp4.avm-writer.lock"],
            )



class AgnesDownloadRaceAndLimitTests(unittest.TestCase):
    def test_stream_over_limit_preserves_existing_destination_and_cleans_temp(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "video.mp4"
            destination.write_bytes(b"previous-valid-video")
            old_limit = agnes_engine.MAX_GENERATED_VIDEO_BYTES
            agnes_engine.MAX_GENERATED_VIDEO_BYTES = 5
            response = FakeResponse([b"1234", b"56"])
            try:
                with patch.object(
                    agnes_engine, "_safe_urlopen", return_value=response
                ):
                    with self.assertRaisesRegex(ValueError, "512 MB"):
                        agnes_engine._download(
                            "https://cdn.example/video.mp4", destination
                        )
                self.assertTrue(response.closed)
                self.assertEqual(
                    destination.read_bytes(), b"previous-valid-video"
                )
                self.assertEqual(
                    [path.name for path in Path(directory).iterdir() if path.name != f".{destination.name}.avm-writer.lock"],
                    ["video.mp4"],
                )
            finally:
                agnes_engine.MAX_GENERATED_VIDEO_BYTES = old_limit

    def test_existing_destination_replaced_during_download_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / "video.mp4"
            destination.write_bytes(b"original-video")

            class ExistingTargetRacingResponse(FakeResponse):
                def read(self, size=-1):
                    chunk = super().read(size)
                    if not chunk and destination.read_bytes() == b"original-video":
                        destination.unlink()
                        destination.write_bytes(b"other-job-video")
                    return chunk

            response = ExistingTargetRacingResponse([b"downloaded-video"])
            with patch.object(agnes_engine, "_safe_urlopen", return_value=response):
                with self.assertRaisesRegex(FileExistsError, "changed during download"):
                    agnes_engine._download(
                        "https://cdn.example/video.mp4", destination
                    )
            self.assertTrue(response.closed)
            self.assertEqual(destination.read_bytes(), b"other-job-video")
            self.assertEqual(
                sorted(
                    path.name for path in root.iterdir() if path.name != f".{destination.name}.avm-writer.lock"
                    if path.name != ".video.mp4.avm-writer.lock"
                ),
                ["video.mp4"],
            )

    def test_existing_destination_replaced_with_symlink_during_download_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / "video.mp4"
            target = root / "other-job.mp4"
            destination.write_bytes(b"original-video")
            target.write_bytes(b"other-job-video")

            class ExistingTargetSymlinkRacingResponse(FakeResponse):
                def read(self, size=-1):
                    chunk = super().read(size)
                    if not chunk and destination.exists() and not destination.is_symlink():
                        destination.unlink()
                        destination.symlink_to(target)
                    return chunk

            response = ExistingTargetSymlinkRacingResponse([b"downloaded-video"])
            with patch.object(agnes_engine, "_safe_urlopen", return_value=response):
                with self.assertRaisesRegex(FileExistsError, "changed during download"):
                    agnes_engine._download(
                        "https://cdn.example/video.mp4", destination
                    )
            self.assertTrue(response.closed)
            self.assertTrue(destination.is_symlink())
            self.assertEqual(target.read_bytes(), b"other-job-video")
            self.assertEqual(
                sorted(
                    path.name for path in root.iterdir() if path.name != f".{destination.name}.avm-writer.lock"
                    if path.name != ".video.mp4.avm-writer.lock"
                ),
                ["other-job.mp4", "video.mp4"],
            )

    def test_destination_symlink_created_during_download_is_not_replaced(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / "video.mp4"
            target = root / "other-job.mp4"
            target.write_bytes(b"other-job-video")

            class SymlinkRacingResponse(FakeResponse):
                def read(self, size=-1):
                    chunk = super().read(size)
                    if not chunk and not destination.exists() and not destination.is_symlink():
                        destination.symlink_to(target)
                    return chunk

            response = SymlinkRacingResponse([b"downloaded-video"])
            with patch.object(
                agnes_engine, "_safe_urlopen", return_value=response
            ):
                with self.assertRaises(FileExistsError):
                    agnes_engine._download(
                        "https://cdn.example/video.mp4", destination
                    )

            self.assertTrue(response.closed)
            self.assertTrue(destination.is_symlink())
            self.assertEqual(target.read_bytes(), b"other-job-video")
            self.assertEqual(
                sorted(
                    path.name for path in root.iterdir() if path.name != f".{destination.name}.avm-writer.lock"
                    if path.name != ".video.mp4.avm-writer.lock"
                ),
                ["other-job.mp4", "video.mp4"],
            )

    def test_declared_size_over_limit_rejects_before_reading_and_preserves_output(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "video.mp4"
            destination.write_bytes(b"previous-valid-video")
            response = FakeResponse(
                [b"must-not-be-read"],
                {
                    "Content-Length": str(
                        agnes_engine.MAX_GENERATED_VIDEO_BYTES + 1
                    )
                },
            )
            with patch.object(
                agnes_engine, "_safe_urlopen", return_value=response
            ):
                with self.assertRaisesRegex(ValueError, "512 MB"):
                    agnes_engine._download(
                        "https://cdn.example/video.mp4", destination
                    )
            self.assertTrue(response.closed)
            self.assertEqual(response.chunks, [b"must-not-be-read"])
            self.assertEqual(
                destination.read_bytes(), b"previous-valid-video"
            )
            self.assertEqual(
                [path.name for path in Path(directory).iterdir() if path.name != f".{destination.name}.avm-writer.lock"],
                ["video.mp4"],
            )



class AgnesAtomicPublishDurabilityTests(unittest.TestCase):
    def test_durable_replace_rejects_destination_inode_replacement(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / ".video.part"
            destination = root / "video.mp4"
            destination.write_bytes(b"old-video")
            expected_identity = atomic_files.capture_destination_identity(destination)
            source.write_bytes(b"new-video")
            destination.unlink()
            destination.write_bytes(b"other-job-video")
            with patch.object(atomic_files.os, "replace") as replace:
                with self.assertRaises(FileExistsError):
                    atomic_files.durable_replace(
                        source,
                        destination,
                        expected_destination_identity=expected_identity,
                    )
            replace.assert_not_called()
            self.assertEqual(source.read_bytes(), b"new-video")
            self.assertEqual(destination.read_bytes(), b"other-job-video")

    def test_durable_replace_rejects_in_place_destination_modification(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / ".video.part"
            destination = root / "video.mp4"
            destination.write_bytes(b"old-video")
            expected_identity = atomic_files.capture_destination_identity(destination)
            source.write_bytes(b"new-video")
            destination.write_bytes(b"other-job-wrote-in-place")
            with patch.object(atomic_files.os, "replace") as replace:
                with self.assertRaises(FileExistsError):
                    atomic_files.durable_replace(
                        source,
                        destination,
                        expected_destination_identity=expected_identity,
                    )
            replace.assert_not_called()
            self.assertEqual(source.read_bytes(), b"new-video")
            self.assertEqual(destination.read_bytes(), b"other-job-wrote-in-place")

    def test_durable_replace_rejects_destination_symlink_swap(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / ".video.part"
            destination = root / "video.mp4"
            target = root / "other-job.mp4"
            destination.write_bytes(b"old-video")
            target.write_bytes(b"other-job-video")
            expected_identity = atomic_files.capture_destination_identity(destination)
            source.write_bytes(b"new-video")
            destination.unlink()
            destination.symlink_to(target)
            with patch.object(atomic_files.os, "replace") as replace:
                with self.assertRaises(FileExistsError):
                    atomic_files.durable_replace(
                        source,
                        destination,
                        expected_destination_identity=expected_identity,
                    )
            replace.assert_not_called()
            self.assertEqual(source.read_bytes(), b"new-video")
            self.assertTrue(destination.is_symlink())
            self.assertEqual(target.read_bytes(), b"other-job-video")

    def test_file_fsync_failure_prevents_atomic_replacement(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / ".video.part"
            destination = root / "video.mp4"
            source.write_bytes(b"new-video")
            destination.write_bytes(b"old-video")
            with patch.object(
                atomic_files, "_fsync_fd", side_effect=OSError("disk flush failed")
            ), patch.object(atomic_files.os, "replace") as replace:
                with self.assertRaisesRegex(OSError, "disk flush failed"):
                    atomic_files.durable_replace(source, destination)
            replace.assert_not_called()
            self.assertEqual(source.read_bytes(), b"new-video")
            self.assertEqual(destination.read_bytes(), b"old-video")

    def test_directory_fsync_io_failure_reports_degraded_durability_after_publish(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / ".video.part"
            destination = root / "video.mp4"
            source.write_bytes(b"new-video")
            with patch.object(
                atomic_files, "_fsync_directory_fd",
                side_effect=OSError("directory device I/O error"),
            ):
                durable = atomic_files.durable_replace(source, destination)
            self.assertFalse(durable)
            self.assertFalse(source.exists())
            self.assertEqual(destination.read_bytes(), b"new-video")

    def test_unsupported_directory_fsync_is_reported_without_undoing_publish(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / ".video.part"
            destination = root / "video.mp4"
            source.write_bytes(b"new-video")
            with patch.object(atomic_files, "_fsync_directory_fd", return_value=False):
                durable = atomic_files.durable_replace(source, destination)
            self.assertFalse(durable)
            self.assertFalse(source.exists())
            self.assertEqual(destination.read_bytes(), b"new-video")


    def test_existing_destination_directory_fsync_failure_does_not_report_download_failure(self):
        for failure in (OSError("directory device I/O error"), False):
            with self.subTest(failure=repr(failure)), tempfile.TemporaryDirectory() as directory:
                destination = Path(directory) / "video.mp4"
                destination.write_bytes(b"old-video")
                response = FakeResponse([b"replacement-video"])
                real_sync = atomic_files._fsync_directory_fd
                sync_calls = {"count": 0}

                def fail_publication_sync(fd, path):
                    sync_calls["count"] += 1
                    if sync_calls["count"] <= 2:
                        return real_sync(fd, path)
                    if isinstance(failure, BaseException):
                        raise failure
                    return failure

                with patch.object(
                    agnes_engine, "_safe_urlopen", return_value=response
                ), patch.object(
                    atomic_files, "_fsync_directory_fd", side_effect=fail_publication_sync
                ):
                    agnes_engine._download(
                        "https://cdn.example/video.mp4", destination
                    )

                self.assertTrue(response.closed)
                self.assertEqual(sync_calls["count"], 3)
                self.assertEqual(destination.read_bytes(), b"replacement-video")
                self.assertEqual(list(Path(directory).glob(".video.mp4.*.part")), [])

    def test_new_destination_directory_fsync_failure_does_not_report_download_failure(self):
        for failure in (
            OSError("directory device I/O error"),
            False,
        ):
            with self.subTest(failure=repr(failure)), tempfile.TemporaryDirectory() as directory:
                destination = Path(directory) / "video.mp4"
                response = FakeResponse([b"complete-video"])
                real_sync = atomic_files._fsync_directory_fd
                sync_calls = {"count": 0}

                def fail_publication_sync(fd, path):
                    sync_calls["count"] += 1
                    if sync_calls["count"] <= 2:
                        return real_sync(fd, path)
                    if isinstance(failure, BaseException):
                        raise failure
                    return failure

                with patch.object(
                    agnes_engine, "_safe_urlopen", return_value=response
                ), patch.object(
                    atomic_files, "_fsync_directory_fd", side_effect=fail_publication_sync
                ):
                    agnes_engine._download(
                        "https://cdn.example/video.mp4", destination
                    )

                self.assertTrue(response.closed)
                self.assertEqual(sync_calls["count"], 3)
                self.assertEqual(destination.read_bytes(), b"complete-video")
                self.assertEqual(list(Path(directory).glob(".video.mp4.*.part")), [])
                with atomic_files.destination_writer_lease(destination, blocking=False):
                    pass


    def test_new_destination_temp_unlink_failure_leaves_recoverable_alias_without_false_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "video.mp4"
            response = FakeResponse([b"complete-video"])
            real_unlink = os.unlink
            attempts = {"count": 0}

            def fail_once(path, *args, **kwargs):
                if str(path).startswith(".video.mp4.") and str(path).endswith(".part"):
                    attempts["count"] += 1
                    if attempts["count"] == 1:
                        raise OSError("simulated transient temp unlink failure")
                return real_unlink(path, *args, **kwargs)

            with patch.object(
                agnes_engine, "_safe_urlopen", return_value=response
            ), patch.object(os, "unlink", side_effect=fail_once):
                agnes_engine._download(
                    "https://cdn.example/video.mp4", destination
                )

            self.assertEqual(attempts["count"], 1)
            self.assertEqual(destination.read_bytes(), b"complete-video")
            orphans = list(Path(directory).glob(".video.mp4.*.part"))
            self.assertEqual(len(orphans), 1)
            self.assertEqual(
                atomic_files.recover_publish_temporary_files(destination, min_age_seconds=0),
                tuple(orphans),
            )
            with atomic_files.destination_writer_lease(destination, blocking=False):
                pass

    def test_process_crash_after_link_publication_recovers_young_alias(self):
        import subprocess
        import sys

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / "video.mp4"
            temporary = root / f".video.mp4.{'a' * 32}.part"
            child = """
import os
import sys
from pathlib import Path
from unittest.mock import patch
from engines import agnes_engine, atomic_files
destination = Path(sys.argv[1])
temporary = Path(sys.argv[2])
with atomic_files.destination_writer_lease(destination):
    temporary.write_bytes(b"published-before-crash")
    # Force the ctypes/libc linkat path, rather than Python's os.link wrapper.
    with patch.object(agnes_engine.os, "link", None, create=True):
        agnes_engine._link_without_overwrite(temporary, destination)
    os._exit(87)
"""
            process = subprocess.run(
                [sys.executable, "-c", child, str(destination), str(temporary)],
                cwd=Path(__file__).resolve().parent,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(process.returncode, 87, process.stderr)
            self.assertTrue(destination.is_file())
            self.assertTrue(temporary.is_file())
            self.assertEqual(destination.stat().st_ino, temporary.stat().st_ino)

            # A just-published hardlink alias is recognizable by inode and
            # removable immediately; no 24-hour orphan delay is necessary.
            syncs = []
            real_sync = atomic_files._fsync_directory_fd

            def recording_sync(fd, path):
                syncs.append(path)
                return real_sync(fd, path)

            with patch.object(
                atomic_files, "_fsync_directory_fd", side_effect=recording_sync
            ):
                removed = atomic_files.recover_publish_temporary_files(
                    destination, min_age_seconds=24 * 60 * 60
                )
            self.assertEqual(syncs, [root, root])
            self.assertEqual(removed, (temporary,))
            self.assertTrue(destination.is_file())
            self.assertEqual(destination.read_bytes(), b"published-before-crash")
            self.assertFalse(temporary.exists())

    def test_process_crash_after_native_renameat2_publication_resyncs_destination(self):
        import ctypes
        import errno
        import subprocess
        import sys
        import textwrap

        libc = ctypes.CDLL(None, use_errno=True)
        if getattr(libc, "renameat2", None) is None:
            self.skipTest("Host libc does not export renameat2")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / "video.mp4"
            temporary = root / f".video.mp4.{'b' * 32}.part"
            child = textwrap.dedent("""
                import ctypes, errno, os, sys
                from pathlib import Path
                from types import SimpleNamespace
                from unittest.mock import patch
                from engines import agnes_engine
                libc = ctypes.CDLL(None, use_errno=True)
                native_renameat2 = libc.renameat2
                def denied_linkat(*args):
                    ctypes.set_errno(errno.EPERM)
                    return -1
                shim = SimpleNamespace(
                    linkat=denied_linkat, renameat2=native_renameat2
                )
                source = Path(sys.argv[1])
                destination = Path(sys.argv[2])
                source.write_bytes(b"published-by-renameat2")
                with patch.object(agnes_engine.os, "link", None, create=True), patch.object(
                    agnes_engine.ctypes, "CDLL", return_value=shim
                ):
                    agnes_engine._link_without_overwrite(source, destination)
                    os._exit(92)
            """)
            process = subprocess.run(
                [sys.executable, "-c", child, str(temporary), str(destination)],
                cwd=Path(__file__).resolve().parent,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(process.returncode, 92, process.stderr)
            self.assertTrue(destination.is_file())
            self.assertFalse(temporary.exists())
            self.assertEqual(destination.read_bytes(), b"published-by-renameat2")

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

            self.assertEqual(syncs, [root, root])
            self.assertEqual(destination.read_bytes(), b"published-by-renameat2")

    def test_persistent_temp_unlink_and_directory_fsync_failures_leave_recoverable_orphan(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "video.mp4"
            response = FakeResponse([b"published-video"])
            real_unlink = os.unlink
            failures = {"unlink": 0}
            real_sync = atomic_files._fsync_directory_fd
            sync_calls = {"count": 0}

            def fail_temp_unlink(path, *args, **kwargs):
                if str(path).startswith(".video.mp4.") and str(path).endswith(".part"):
                    failures["unlink"] += 1
                    raise OSError("simulated persistent temp unlink failure")
                return real_unlink(path, *args, **kwargs)

            def fail_publication_sync(fd, path):
                sync_calls["count"] += 1
                if sync_calls["count"] <= 2:
                    return real_sync(fd, path)
                raise OSError("simulated post-publication directory fsync failure")

            with patch.object(
                agnes_engine, "_safe_urlopen", return_value=response
            ), patch.object(
                atomic_files, "_fsync_directory_fd", side_effect=fail_publication_sync
            ), patch.object(os, "unlink", side_effect=fail_temp_unlink):
                agnes_engine._download(
                    "https://cdn.example/video.mp4", destination
                )

            self.assertEqual(failures["unlink"], 1)
            self.assertEqual(destination.read_bytes(), b"published-video")
            orphans = list(Path(directory).glob(".video.mp4.*.part"))
            self.assertEqual(len(orphans), 1)
            removed = atomic_files.recover_publish_temporary_files(
                destination, min_age_seconds=0
            )
            self.assertEqual(removed, tuple(orphans))
            self.assertEqual(list(Path(directory).glob(".video.mp4.*.part")), [])
            self.assertEqual(destination.read_bytes(), b"published-video")


class AgnesBionicNativeFallbackRegressionTests(unittest.TestCase):
    def test_linkat_fallback_retries_eintr_on_bionic_style_libc(self):

        import ctypes
        import errno
        import os
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / ".video.part"
            destination = Path(directory) / "video.mp4"
            source.write_bytes(b"retry-video")
            real_link = os.link
            calls = {"count": 0}

            def fake_linkat(old_dir, old_name, new_dir, new_name, flags):
                calls["count"] += 1
                if calls["count"] == 1:
                    ctypes.set_errno(errno.EINTR)
                    return -1
                real_link(os.fsdecode(old_name), os.fsdecode(new_name))
                return 0

            libc = SimpleNamespace(linkat=fake_linkat)
            with patch.object(agnes_engine.os, "link", None, create=True), patch.object(
                agnes_engine.ctypes, "CDLL", return_value=libc
            ):
                agnes_engine._link_without_overwrite(source, destination)

            self.assertEqual(calls["count"], 2)
            self.assertEqual(destination.read_bytes(), b"retry-video")
            self.assertEqual(source.read_bytes(), b"retry-video")

    def test_linkat_permission_denial_uses_renameat2_noreplace(self):
        import ctypes
        import errno
        import os
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / ".video.part"
            destination = Path(directory) / "video.mp4"
            source.write_bytes(b"fallback-video")
            real_link = os.link
            calls = {"linkat": 0, "renameat2": 0}

            def denied_linkat(*args):
                calls["linkat"] += 1
                ctypes.set_errno(errno.EPERM)
                return -1

            def fake_renameat2(old_dir, old_name, new_dir, new_name, flags):
                calls["renameat2"] += 1
                self.assertEqual(flags, 1)
                real_link(os.fsdecode(old_name), os.fsdecode(new_name))
                os.unlink(os.fsdecode(old_name))
                return 0

            libc = SimpleNamespace(
                linkat=denied_linkat, renameat2=fake_renameat2
            )
            with patch.object(agnes_engine.os, "link", None, create=True), patch.object(
                agnes_engine.ctypes, "CDLL", return_value=libc
            ):
                agnes_engine._link_without_overwrite(source, destination)

            self.assertEqual(calls, {"linkat": 1, "renameat2": 1})
            self.assertEqual(destination.read_bytes(), b"fallback-video")
            self.assertFalse(source.exists())

    def test_linkat_and_renameat2_missing_fails_closed_with_enosys(self):
        import errno
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / ".video.part"
            destination = Path(directory) / "video.mp4"
            source.write_bytes(b"must-not-publish")
            with patch.object(agnes_engine.os, "link", None, create=True), patch.object(
                agnes_engine.ctypes, "CDLL", return_value=SimpleNamespace()
            ):
                with self.assertRaises(OSError) as caught:
                    agnes_engine._link_without_overwrite(source, destination)
            self.assertEqual(caught.exception.errno, errno.ENOSYS)
            self.assertTrue(source.exists())
            self.assertFalse(destination.exists())



    def test_renameat2_fallback_retries_eintr(self):
        import ctypes
        import errno
        import os
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / ".video.part"
            destination = Path(directory) / "video.mp4"
            source.write_bytes(b"retry-rename-video")
            real_link = os.link
            calls = {"count": 0}

            def denied_linkat(*args):
                ctypes.set_errno(errno.EPERM)
                return -1

            def fake_renameat2(old_dir, old_name, new_dir, new_name, flags):
                calls["count"] += 1
                self.assertEqual(flags, 1)
                if calls["count"] == 1:
                    ctypes.set_errno(errno.EINTR)
                    return -1
                real_link(os.fsdecode(old_name), os.fsdecode(new_name))
                os.unlink(os.fsdecode(old_name))
                return 0

            libc = SimpleNamespace(linkat=denied_linkat, renameat2=fake_renameat2)
            with patch.object(agnes_engine.os, "link", None, create=True), patch.object(
                agnes_engine.ctypes, "CDLL", return_value=libc
            ):
                agnes_engine._link_without_overwrite(source, destination)

            self.assertEqual(calls["count"], 2)
            self.assertEqual(destination.read_bytes(), b"retry-rename-video")
            self.assertFalse(source.exists())

    def test_renameat2_fallback_rejects_existing_destination_without_consuming_source(self):
        import ctypes
        import errno
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / ".video.part"
            destination = Path(directory) / "video.mp4"
            source.write_bytes(b"new-video")
            destination.write_bytes(b"existing-video")

            def denied_linkat(*args):
                ctypes.set_errno(errno.EPERM)
                return -1

            def no_replace_conflict(*args):
                ctypes.set_errno(errno.EEXIST)
                return -1

            libc = SimpleNamespace(
                linkat=denied_linkat, renameat2=no_replace_conflict
            )
            with patch.object(agnes_engine.os, "link", None, create=True), patch.object(
                agnes_engine.ctypes, "CDLL", return_value=libc
            ):
                with self.assertRaises(FileExistsError):
                    agnes_engine._link_without_overwrite(source, destination)

            self.assertEqual(source.read_bytes(), b"new-video")
            self.assertEqual(destination.read_bytes(), b"existing-video")

    def test_unexpected_linkat_io_error_does_not_attempt_renameat2(self):
        import ctypes
        import errno
        from types import SimpleNamespace
        from unittest.mock import Mock

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / ".video.part"
            destination = Path(directory) / "video.mp4"
            source.write_bytes(b"must-not-publish")
            renameat2 = Mock()

            def failed_linkat(*args):
                ctypes.set_errno(errno.EIO)
                return -1

            libc = SimpleNamespace(linkat=failed_linkat, renameat2=renameat2)
            with patch.object(agnes_engine.os, "link", None, create=True), patch.object(
                agnes_engine.ctypes, "CDLL", return_value=libc
            ):
                with self.assertRaises(OSError) as caught:
                    agnes_engine._link_without_overwrite(source, destination)

            self.assertEqual(caught.exception.errno, errno.EIO)
            renameat2.assert_not_called()
            self.assertTrue(source.exists())
            self.assertFalse(destination.exists())

    def test_native_renameat2_noreplace_publishes_and_consumes_source(self):
        import ctypes
        import errno
        from types import SimpleNamespace

        libc = ctypes.CDLL(None, use_errno=True)
        native_renameat2 = getattr(libc, "renameat2", None)
        if native_renameat2 is None:
            self.skipTest("Host libc does not export renameat2")

        def denied_linkat(*args):
            ctypes.set_errno(errno.EPERM)
            return -1

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / ".video.part"
            destination = Path(directory) / "video.mp4"
            source.write_bytes(b"native-renameat2-video")
            shim = SimpleNamespace(
                linkat=denied_linkat, renameat2=native_renameat2
            )
            with patch.object(agnes_engine.os, "link", None, create=True), patch.object(
                agnes_engine.ctypes, "CDLL", return_value=shim
            ):
                agnes_engine._link_without_overwrite(source, destination)

            self.assertFalse(source.exists())
            self.assertEqual(destination.read_bytes(), b"native-renameat2-video")

    def test_native_renameat2_noreplace_preserves_existing_destination(self):
        import ctypes
        import errno
        from types import SimpleNamespace

        libc = ctypes.CDLL(None, use_errno=True)
        native_renameat2 = getattr(libc, "renameat2", None)
        if native_renameat2 is None:
            self.skipTest("Host libc does not export renameat2")

        def denied_linkat(*args):
            ctypes.set_errno(errno.EPERM)
            return -1

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / ".video.part"
            destination = Path(directory) / "video.mp4"
            source.write_bytes(b"new-video")
            destination.write_bytes(b"existing-video")
            shim = SimpleNamespace(
                linkat=denied_linkat, renameat2=native_renameat2
            )
            with patch.object(agnes_engine.os, "link", None, create=True), patch.object(
                agnes_engine.ctypes, "CDLL", return_value=shim
            ):
                with self.assertRaises(FileExistsError):
                    agnes_engine._link_without_overwrite(source, destination)

            self.assertEqual(source.read_bytes(), b"new-video")
            self.assertEqual(destination.read_bytes(), b"existing-video")

    def test_linkat_permission_denial_without_renameat2_fails_closed(self):
        import ctypes
        import errno
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / ".video.part"
            destination = Path(directory) / "video.mp4"
            source.write_bytes(b"must-not-publish")

            def denied_linkat(*args):
                ctypes.set_errno(errno.EPERM)
                return -1

            with patch.object(agnes_engine.os, "link", None, create=True), patch.object(
                agnes_engine.ctypes, "CDLL",
                return_value=SimpleNamespace(linkat=denied_linkat),
            ):
                with self.assertRaises(OSError) as caught:
                    agnes_engine._link_without_overwrite(source, destination)

            self.assertEqual(caught.exception.errno, errno.EPERM)
            self.assertTrue(source.exists())
            self.assertFalse(destination.exists())

    def test_real_android_bionic_renameat2_noreplace_publishes_and_consumes_source(self):
        import ctypes
        import errno
        import sys
        from types import SimpleNamespace

        android_api = getattr(sys, "getandroidapilevel", None)
        if not callable(android_api):
            self.skipTest("Not running on Android/Bionic")
        if android_api() < 30:
            self.skipTest("Bionic renameat2 is available from API level 30")
        libc = ctypes.CDLL(None, use_errno=True)
        native_renameat2 = getattr(libc, "renameat2", None)
        if native_renameat2 is None:
            self.skipTest("Bionic libc does not export renameat2")

        def denied_linkat(*args):
            ctypes.set_errno(errno.EPERM)
            return -1

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / ".video.part"
            destination = Path(directory) / "video.mp4"
            source.write_bytes(b"android-native-renameat2-video")
            shim = SimpleNamespace(
                linkat=denied_linkat, renameat2=native_renameat2
            )
            with patch.object(agnes_engine.os, "link", None, create=True), patch.object(
                agnes_engine.ctypes, "CDLL", return_value=shim
            ):
                agnes_engine._link_without_overwrite(source, destination)

            self.assertFalse(source.exists())
            self.assertEqual(
                destination.read_bytes(), b"android-native-renameat2-video"
            )

    def test_real_android_bionic_renameat2_noreplace_fallback(self):
        import ctypes
        import errno
        import sys
        from types import SimpleNamespace

        android_api = getattr(sys, "getandroidapilevel", None)
        if not callable(android_api):
            self.skipTest("Not running on Android/Bionic")
        if android_api() < 30:
            self.skipTest("Bionic renameat2 is available from API level 30")
        libc = ctypes.CDLL(None, use_errno=True)
        native_renameat2 = getattr(libc, "renameat2", None)
        if native_renameat2 is None:
            self.skipTest("Bionic libc does not export renameat2")

        def denied_linkat(*args):
            ctypes.set_errno(errno.EPERM)
            return -1

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / ".video.part"
            destination = Path(directory) / "video.mp4"
            source.write_bytes(b"new-video")
            destination.write_bytes(b"existing-video")
            shim = SimpleNamespace(
                linkat=denied_linkat, renameat2=native_renameat2
            )
            with patch.object(agnes_engine.os, "link", None, create=True), patch.object(
                agnes_engine.ctypes, "CDLL", return_value=shim
            ):
                with self.assertRaises(FileExistsError):
                    agnes_engine._link_without_overwrite(source, destination)

            self.assertEqual(source.read_bytes(), b"new-video")
            self.assertEqual(destination.read_bytes(), b"existing-video")

    def test_real_android_bionic_linkat_fallback_is_no_replace(self):
        import sys

        android_api = getattr(sys, "getandroidapilevel", None)
        if not callable(android_api):
            self.skipTest("Not running on Android/Bionic")
        if android_api() < 21:
            self.skipTest("Bionic linkat is available from API level 21")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / ".video.part"
            destination = root / "video.mp4"
            source.write_bytes(b"android-video")
            # Force the ctypes/Bionic path even on Android Python builds that
            # also expose os.link; otherwise the native fallback stays untested.
            with patch.object(agnes_engine.os, "link", None, create=True):
                agnes_engine._link_without_overwrite(source, destination)
                self.assertEqual(destination.read_bytes(), b"android-video")
                self.assertEqual(source.read_bytes(), b"android-video")

                other = root / ".other.part"
                other.write_bytes(b"must-remain")
                with self.assertRaises(FileExistsError):
                    agnes_engine._link_without_overwrite(other, destination)
                self.assertEqual(destination.read_bytes(), b"android-video")
                self.assertEqual(other.read_bytes(), b"must-remain")




if __name__ == "__main__":
    unittest.main()
