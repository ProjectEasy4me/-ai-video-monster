from __future__ import annotations

import asyncio
import ctypes
import errno
import json
import ipaddress
import math
import stat
import logging
import os
import time
import uuid
from pathlib import Path
from email.utils import parsedate_to_datetime
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, build_opener, HTTPRedirectHandler, HTTPSHandler, ProxyHandler
from urllib.error import HTTPError, URLError
import socket
import http.client

from engines.errors import PermanentJobError
import engines.atomic_files as atomic_files
from engines.atomic_files import durable_replace

logger = logging.getLogger(__name__)

MAX_GENERATED_VIDEO_BYTES = 512 * 1024 * 1024
MAX_API_RESPONSE_BYTES = 1024 * 1024


async def _to_thread_cancellation_safe(function, *args, **kwargs):
    """Wait for a blocking worker-thread operation to finish before propagating cancellation.

    Cancelling asyncio.to_thread() only cancels the awaiter, not the underlying
    OS thread. Leaving a POST or download detached can submit an untracked
    provider job or leave a .part file being written after processor cleanup.
    """
    operation = asyncio.create_task(asyncio.to_thread(function, *args, **kwargs))
    try:
        return await asyncio.shield(operation)
    except asyncio.CancelledError:
        # Repeated shutdown/cancel requests must not detach the thread either.
        while not operation.done():
            try:
                await asyncio.shield(operation)
            except asyncio.CancelledError:
                continue
            except BaseException:
                break
        # Consume any late worker exception; cancellation remains authoritative.
        try:
            operation.result()
        except BaseException:
            pass
        raise



def _link_without_overwrite(source: Path, destination: Path) -> None:
    """Atomically publish a same-filesystem file without replacing a racing target.

    If the filesystem denies hard links, try the native RENAME_NOREPLACE
    operation. This also covers Android builds where Python exposes os.link
    but the underlying filesystem rejects it while Bionic exports renameat2.
    """
    fallback_errors = {errno.EPERM, errno.EACCES, errno.ENOSYS}
    fallback_errors.update(
        value for value in (getattr(errno, "EOPNOTSUPP", None), getattr(errno, "ENOTSUP", None))
        if value is not None
    )
    libc = None

    def load_libc():
        nonlocal libc
        if libc is None:
            libc = ctypes.CDLL(None, use_errno=True)
        return libc

    def rename_without_overwrite(original_error: int) -> None:
        # RENAME_NOREPLACE (1) publishes and consumes the source atomically
        # without replacing a destination created by another process.
        renameat2 = getattr(load_libc(), "renameat2", None)
        if renameat2 is None:
            error_number = original_error or errno.ENOSYS
            raise OSError(error_number, os.strerror(error_number), str(destination))
        renameat2.argtypes = (
            ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p,
            ctypes.c_uint,
        )
        renameat2.restype = ctypes.c_int
        while True:
            result = renameat2(
                -100, os.fsencode(source), -100, os.fsencode(destination), 1
            )
            if result == 0:
                return
            rename_error = ctypes.get_errno()
            if rename_error == errno.EINTR:
                continue
            raise OSError(rename_error, os.strerror(rename_error), str(destination))

    link = getattr(os, "link", None)
    if callable(link):
        try:
            link(source, destination)
            return
        except OSError as exc:
            if exc.errno not in fallback_errors:
                raise
            rename_without_overwrite(exc.errno)
            return

    libc = load_libc()
    linkat = getattr(libc, "linkat", None)
    if linkat is None:
        rename_without_overwrite(errno.ENOSYS)
        return
    linkat.argtypes = (
        ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_int
    )
    linkat.restype = ctypes.c_int
    # Linux/Android AT_FDCWD. Both paths are in the same directory.
    while True:
        result = linkat(-100, os.fsencode(source), -100, os.fsencode(destination), 0)
        if result == 0:
            return
        error_number = ctypes.get_errno()
        # ctypes bypasses Python's PEP 475 syscall retry wrapper.
        if error_number == errno.EINTR:
            continue
        if error_number in fallback_errors:
            rename_without_overwrite(error_number)
            return
        raise OSError(error_number, os.strerror(error_number), str(destination))


def _remove_temporary_file(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        logger.warning(
            "Temporäre Agnes-Datei konnte nicht entfernt werden: %s",
            path,
            exc_info=True,
        )


API_BASE = os.getenv(
    "AGNES_API_BASE",
    "https://apihub.agnes-ai.com"
).rstrip("/")


def _resolve_public_https_addresses(hostname: str, port: int):
    """Resolve once and reject the entire answer if any address is non-public."""
    try:
        records = socket.getaddrinfo(
            hostname, port, type=socket.SOCK_STREAM
        )
    except OSError:
        raise
    addresses = []
    seen = set()
    for family, socktype, protocol, _canonical_name, sockaddr in records:
        try:
            if family not in (socket.AF_INET, socket.AF_INET6):
                raise ValueError("Unbekannte DNS-Adressfamilie.")
            if socktype != socket.SOCK_STREAM:
                raise ValueError("DNS lieferte keinen TCP-Socket.")
            address = ipaddress.ip_address(sockaddr[0].split("%", 1)[0])
            if address.version != (4 if family == socket.AF_INET else 6):
                raise ValueError("DNS-Adressfamilie und IP-Version stimmen nicht überein.")
            if int(sockaddr[1]) != int(port):
                raise ValueError("DNS lieferte einen abweichenden Zielport.")
        except (ValueError, TypeError, AttributeError, IndexError) as exc:
            raise ValueError("DNS lieferte eine ungültige IP-Adresse oder Socket-Adresse.") from exc
        if (
            not address.is_global
            or address.is_multicast
            or address.is_unspecified
            or address.is_loopback
            or address.is_link_local
            or address.is_reserved
        ):
            raise ValueError(
                "Agnes-DNS lieferte eine nicht öffentliche IP-Adresse."
            )
        key = (family, socktype, protocol, sockaddr)
        if key not in seen:
            seen.add(key)
            addresses.append((family, socktype, protocol, sockaddr))
    if not addresses:
        raise OSError("Agnes-DNS lieferte keine verwendbare IP-Adresse.")
    return tuple(addresses)


def _close_socket_quietly(sock) -> None:
    try:
        sock.close()
    except OSError:
        # Cleanup must not hide the original connect/TLS failure or prevent
        # trying the next already-validated address.
        logger.debug("Agnes-Socket konnte nicht sauber geschlossen werden.", exc_info=True)


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    """Connect only to prevalidated DNS results while retaining hostname TLS."""

    def __init__(self, host, port, pinned_addresses, **kwargs):
        super().__init__(host, port=port, **kwargs)
        self._pinned_addresses = tuple(pinned_addresses)

    def connect(self):
        last_error = None
        raw_socket = None
        for family, socktype, protocol, sockaddr in self._pinned_addresses:
            candidate = None
            try:
                candidate = socket.socket(family, socktype, protocol)
                if self.timeout is not socket._GLOBAL_DEFAULT_TIMEOUT:
                    candidate.settimeout(self.timeout)
                if self.source_address:
                    candidate.bind(self.source_address)
                candidate.connect(sockaddr)
                raw_socket = candidate
                break
            except OSError as exc:
                last_error = exc
                if candidate is not None:
                    _close_socket_quietly(candidate)
        if raw_socket is None:
            if last_error is not None:
                raise last_error
            raise OSError("Keine vorab geprüfte Agnes-IP-Adresse verfügbar.")

        try:
            self.sock = self._context.wrap_socket(
                raw_socket, server_hostname=self.host
            )
        except BaseException:
            _close_socket_quietly(raw_socket)
            raise


class _PinnedHTTPSHandler(HTTPSHandler):
    """urllib HTTPS handler that pins each request/redirect to its DNS answer."""

    def https_open(self, request):
        parsed = urlsplit(request.full_url)
        hostname = parsed.hostname
        port = parsed.port if parsed.port is not None else 443
        pinned_addresses = _resolve_public_https_addresses(hostname, port)
        return self.do_open(
            lambda _host, **kwargs: _PinnedHTTPSConnection(
                hostname, port, pinned_addresses, **kwargs
            ),
            request,
            context=self._context,
        )


class _SafeRedirectHandler(HTTPRedirectHandler):
    # Bound redirect work even when every hop is individually valid. urllib
    # enforces these limits before following the next Location.
    max_redirections = 5
    max_repeats = 3

    def __init__(self, *, allow_cross_host: bool = True):
        super().__init__()
        self.allow_cross_host = allow_cross_host

    def redirect_request(self, request, response, code, message, headers, new_url):
        _validate_public_https_url(new_url, "Weiterleitungsziel")
        if not self.allow_cross_host:
            original = urlsplit(request.full_url)
            redirected = urlsplit(new_url)
            original_origin = (
                original.scheme.lower(),
                (original.hostname or "").rstrip(".").lower(),
                original.port or (443 if original.scheme.lower() == "https" else 80),
            )
            redirected_origin = (
                redirected.scheme.lower(),
                (redirected.hostname or "").rstrip(".").lower(),
                redirected.port or (443 if redirected.scheme.lower() == "https" else 80),
            )
            if original_origin != redirected_origin:
                raise ValueError(
                    "Agnes-API-Weiterleitung auf einen anderen Ursprung wurde blockiert."
                )
        return super().redirect_request(
            request, response, code, message, headers, new_url
        )


def _safe_urlopen(request, timeout: int, *, allow_cross_host: bool = True):
    _validate_public_https_url(request.full_url, "Anfrage-URL")
    # Do not let ambient HTTP(S)_PROXY settings move the connection outside
    # the DNS-pinned socket path. TLS still validates the original hostname.
    opener = build_opener(
        ProxyHandler({}),
        _SafeRedirectHandler(allow_cross_host=allow_cross_host),
        _PinnedHTTPSHandler(),
    )
    return opener.open(request, timeout=timeout)


def _is_transient_poll_network_error(error: BaseException) -> bool:
    """Retry only transport failures that may recover while polling the same job."""
    if isinstance(error, (TimeoutError, ConnectionError)):
        return True
    if not isinstance(error, URLError):
        return False
    reason = error.reason
    if isinstance(reason, (TimeoutError, ConnectionError)):
        return True
    if isinstance(reason, OSError):
        return reason.errno in {
            errno.ECONNRESET,
            errno.ETIMEDOUT,
            errno.EHOSTUNREACH,
            errno.ENETUNREACH,
            errno.ENETDOWN,
            errno.ECONNREFUSED,
            errno.EPIPE,
            getattr(socket, "EAI_AGAIN", -9999),
        }
    return False


def _retry_after_seconds(error: HTTPError) -> float:
    """Return a bounded delay for a transient HTTP response."""
    headers = error.headers
    raw_value = headers.get("Retry-After") if headers is not None else None
    if not isinstance(raw_value, str) or not raw_value.strip():
        return 8.0

    value = raw_value.strip()
    try:
        delay = float(value)
    except ValueError:
        try:
            retry_at = parsedate_to_datetime(value)
            delay = retry_at.timestamp() - time.time()
        except (TypeError, ValueError, OverflowError):
            return 8.0

    if not math.isfinite(delay):
        return 8.0
    return min(60.0, max(1.0, delay))


def _request(method: str, url: str, key: str, payload=None, timeout: float = 90):
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }

    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")

    request = Request(
        url,
        data=data,
        headers=headers,
        method=method,
    )

    try:
        with _safe_urlopen(request, timeout=timeout, allow_cross_host=False) as response:
            # Read in bounded chunks: HTTP responses are allowed to return fewer
            # bytes than requested before EOF, so a single read can truncate JSON.
            chunks = []
            total = 0
            while total <= MAX_API_RESPONSE_BYTES:
                remaining = MAX_API_RESPONSE_BYTES + 1 - total
                chunk = response.read(min(64 * 1024, remaining))
                if not chunk:
                    break
                chunks.append(chunk)
                total += len(chunk)
            if total > MAX_API_RESPONSE_BYTES:
                raise ValueError("Agnes-API-Antwort überschreitet 1 MB.")
            return json.loads(b"".join(chunks))
    except HTTPError as exc:
        # HTTPError hält die Antwortverbindung offen, bis sie geschlossen wird.
        exc.close()
        # Ungültige Eingaben/Zugangsdaten werden durch Wiederholung nicht besser.
        if 400 <= exc.code < 500 and exc.code not in (408, 429):
            raise PermanentJobError(
                f"Agnes hat den Auftrag abgelehnt (HTTP {exc.code})."
            ) from exc
        # 408, 429 und 5xx bleiben vorübergehende Fehler und werden erneut versucht.
        raise


def _validate_public_https_url(url: str, description: str) -> None:
    if (
        not isinstance(url, str)
        or not url
        or any(ord(character) <= 32 or ord(character) == 127 for character in url)
        or "\\" in url
    ):
        raise ValueError(f"Ungültige {description}.")

    try:
        parsed = urlsplit(url)
        hostname = parsed.hostname
        # Accessing .port validates malformed syntax.
        parsed_port = parsed.port
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Ungültige {description}.") from exc

    if parsed_port == 0:
        raise ValueError("HTTPS-Port 0 ist ungültig.")

    if (
        parsed.scheme.lower() != "https"
        or not parsed.netloc
        or not hostname
        or "@" in parsed.netloc
        or parsed.username is not None
        or parsed.password is not None
        or hostname.rstrip(".").lower() == "localhost"
        or hostname.rstrip(".").lower().endswith((".localhost", ".local", ".internal"))
    ):
        raise ValueError(f"Agnes lieferte keine sichere öffentliche HTTPS-Adresse ({description}).")

    try:
        address = ipaddress.ip_address(hostname)
    except ValueError:
        return
    if not address.is_global:
        raise ValueError(f"Agnes lieferte eine nicht öffentliche IP-Adresse ({description}).")


def _download_with_lease(url: str, destination: Path, *, directory_fd: int | None = None):
    _validate_public_https_url(url, "Video-URL")

    request = Request(
        url,
        headers={"User-Agent": "AI-VIDEO-MONSTER/1.0"},
    )

    if directory_fd is None:
        raise OSError(errno.ENOTSUP, "Agnes download requires a pinned writer-lease directory")
    atomic_files._assert_pinned_directory_path(destination.parent, directory_fd)

    # Snapshot the destination relative to the pinned directory. No pathname
    # lookup is allowed to redirect this transaction after lease acquisition.
    try:
        existing = os.stat(destination.name, dir_fd=directory_fd, follow_symlinks=False)
    except FileNotFoundError:
        existing = None
    if existing is not None and not stat.S_ISREG(existing.st_mode):
        raise ValueError("Existing Agnes destination must be a regular file")
    destination_identity = None if existing is None else (
        existing.st_dev,
        existing.st_ino,
        getattr(existing, "st_ctime_ns", int(existing.st_ctime * 1_000_000_000)),
        existing.st_size,
    )
    destination_existed = existing is not None
    temporary_name = f".{destination.name}.{uuid.uuid4().hex}.part"
    temporary_created = False

    try:
        with _safe_urlopen(request, timeout=600) as response:
            # A 206 response is only a byte range, not the complete video.
            # No Range header is sent, so accepting it could publish a truncated
            # artifact even when its Content-Length matches the received bytes.
            response_status = getattr(response, "status", 200)
            if response_status != 200:
                raise RuntimeError(
                    f"Agnes-Video-Download lieferte einen unerwarteten HTTP-Status ({response_status})."
                )
            # urllib follows redirects automatically; validate the final URL too.
            final_url = response.geturl() if hasattr(response, "geturl") else url
            _validate_public_https_url(final_url, "Weiterleitungsziel")
            content_type = response.headers.get("Content-Type")
            if isinstance(content_type, str):
                media_type = content_type.split(";", 1)[0].strip().lower()
                # CDNs may return structured error documents with vendor-specific
                # media types (for example application/problem+json). Reject
                # text and structured JSON/XML responses, not just common names.
                if (
                    media_type.startswith("text/")
                    or media_type in ("application/json", "application/xml")
                    or media_type.endswith(("+json", "+xml"))
                ):
                    raise ValueError(
                        "Agnes-Video-Download lieferte statt Videodaten eine Fehlerantwort."
                    )
                # Reject explicit non-video media types before reading a
                # potentially very large response. Generic binary types are
                # common for signed CDN URLs and remain supported.
                if media_type and not (
                    media_type.startswith("video/")
                    or media_type in (
                        "application/mp4",
                        "application/octet-stream",
                        "application/x-mp4",
                        "binary/octet-stream",
                    )
                ):
                    raise ValueError(
                        "Agnes-Video-Download lieferte einen nicht unterstützten Dateityp."
                    )
            header_values = getattr(response.headers, "get_all", None)
            if callable(header_values):
                content_types = header_values("Content-Type") or []
                content_encodings = header_values("Content-Encoding") or []
                content_lengths = header_values("Content-Length") or []
                transfer_encodings = header_values("Transfer-Encoding") or []
                if len(content_types) > 1:
                    raise ValueError("Mehrfache Content-Type-Angaben der Video-URL.")
                if len(content_encodings) > 1:
                    raise ValueError("Mehrfache Content-Encoding-Angaben der Video-URL.")
                if len(content_lengths) > 1:
                    raise ValueError("Mehrfache Content-Length-Angaben der Video-URL.")
                if len(transfer_encodings) > 1:
                    raise ValueError("Mehrfache Transfer-Encoding-Angaben der Video-URL.")
            content_encoding = response.headers.get("Content-Encoding")
            # urllib does not transparently decode HTTP content codings. Reject
            # compressed/unknown representations so the saved bytes are the
            # actual media payload that downstream ffprobe expects.
            if content_encoding is not None and (
                not isinstance(content_encoding, str)
                or content_encoding.strip().lower() != "identity"
            ):
                raise ValueError(
                    "Nicht unterstützte Content-Encoding-Angabe der Video-URL."
                )
            declared_size = response.headers.get("Content-Length")
            transfer_encoding = response.headers.get("Transfer-Encoding")
            if transfer_encoding is not None and (
                not isinstance(transfer_encoding, str)
                or transfer_encoding.strip().lower() != "chunked"
            ):
                raise ValueError("Nicht unterstützte Transfer-Encoding-Angabe der Video-URL.")
            if declared_size is not None and transfer_encoding is not None:
                raise ValueError(
                    "Content-Length und Transfer-Encoding dürfen nicht gemeinsam gesetzt sein."
                )
            if declared_size is not None:
                if (
                    not isinstance(declared_size, str)
                    or not declared_size.isascii()
                    or not declared_size.isdecimal()
                ):
                    raise ValueError("Ungültige Content-Length der Video-URL.")
                try:
                    declared_bytes = int(declared_size)
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        "Ungültige Content-Length der Video-URL."
                    ) from exc
                if declared_bytes < 0:
                    raise ValueError("Ungültige Content-Length der Video-URL.")
                if declared_bytes > MAX_GENERATED_VIDEO_BYTES:
                    raise ValueError("Generiertes Video überschreitet 512 MB.")

            total = 0
            temporary_fd = os.open(
                temporary_name,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
                | getattr(os, "O_CLOEXEC", 0),
                0o600,
                dir_fd=directory_fd,
            )
            temporary_created = True
            with os.fdopen(temporary_fd, "wb") as output:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > MAX_GENERATED_VIDEO_BYTES:
                        raise ValueError("Generiertes Video überschreitet 512 MB.")
                    output.write(chunk)
                output.flush()
                atomic_files._fsync_fd(output.fileno())

        temporary_stat = os.stat(
            temporary_name, dir_fd=directory_fd, follow_symlinks=False
        )
        if not stat.S_ISREG(temporary_stat.st_mode) or temporary_stat.st_size == 0:
            raise RuntimeError("Agnes lieferte eine leere Videodatei.")

        actual_size = temporary_stat.st_size
        if declared_size is not None and actual_size != declared_bytes:
            raise RuntimeError(
                "Der Video-Download ist unvollständig: Content-Length stimmt nicht."
            )

        # If the directory path was exchanged while the network request was
        # active, do not publish into a detached directory and then return a
        # pathname that now resolves elsewhere.
        atomic_files._assert_pinned_directory_path(destination.parent, directory_fd)
        if destination_existed:
            durable = durable_replace(
                Path(temporary_name),
                Path(destination.name),
                expected_destination_identity=destination_identity,
                directory_fd=directory_fd,
            )
            if not durable:
                logger.warning(
                    "Agnes video was published over an existing destination, but "
                    "directory fsync did not confirm crash durability: %s",
                    destination,
                )
        else:
            atomic_files.linkat_without_overwrite(
                directory_fd, temporary_name, destination.name
            )
            try:
                os.unlink(temporary_name, dir_fd=directory_fd)
            except OSError:
                # Destination is already visible. Keep any hardlink alias for
                # descriptor-relative orphan recovery; do not retry publication.
                logger.warning(
                    "Agnes-Video wurde veröffentlicht, aber die temporäre "
                    "Dateiverknüpfung konnte nicht entfernt werden: %s",
                    temporary_name,
                    exc_info=True,
                )
            try:
                if not atomic_files._fsync_directory_fd(directory_fd, destination.parent):
                    logger.warning(
                        "Agnes-Video wurde veröffentlicht, aber Directory-fsync "
                        "wird vom Dateisystem nicht unterstützt: %s",
                        destination,
                    )
            except OSError:
                logger.warning(
                    "Agnes-Video wurde veröffentlicht, aber Directory-fsync "
                    "schlug fehl; Crash-Dauerhaftigkeit ist nicht bestätigt: %s",
                    destination,
                    exc_info=True,
                )
        try:
            atomic_files._assert_pinned_directory_path(destination.parent, directory_fd)
        except OSError as exc:
            # Publication is already committed to the pinned directory inode,
            # but the requested pathname now resolves elsewhere. Do not report
            # success for an output the caller cannot reach, and do not retry
            # an already-published provider result automatically.
            raise PermanentJobError(
                "Agnes-Video wurde veröffentlicht, aber das Ausgabeverzeichnis "
                "wurde während des Vorgangs ausgetauscht; kein automatischer Neuversuch."
            ) from exc

    except BaseException:
        if temporary_created:
            try:
                os.unlink(temporary_name, dir_fd=directory_fd)
            except OSError:
                pass
        raise


def _download(url: str, destination: Path):
    """Serialize download and publication with recovery for this destination."""
    destination = Path(destination)
    destination = destination.parent.resolve() / destination.name
    # Clean only crash leftovers older than the recovery grace period. Recovery
    # takes the same cooperative lease as writers, then releases it before this
    # download acquires the lease for its entire lifetime.
    atomic_files.recover_publish_temporary_files(destination)
    with atomic_files.destination_writer_lease(destination) as directory_fd:
        return _download_with_lease(url, destination, directory_fd=directory_fd)


async def generate_video(
    prompt: str,
    output_path: str | Path,
    model: str = "agnes-video-2.5-flash",
    seconds: int = 5,
    aspect_ratio: str = "9:16",
    size: str = "720P",
    timeout: int = 1200,
) -> str:
    key = os.getenv("AGNES_API_KEY")

    if not isinstance(key, str) or not key.strip():
        raise RuntimeError("AGNES_API_KEY fehlt oder ist ungültig.")
    key = key.strip()

    if not isinstance(prompt, str):
        raise ValueError("Der Videoprompt muss eine Zeichenkette sein.")

    if not prompt.strip():
        raise ValueError("Der Videoprompt ist leer.")

    if len(prompt.strip()) > 4000:
        raise ValueError("Der Videoprompt darf maximal 4000 Zeichen haben.")

    if aspect_ratio not in ("9:16", "16:9", "1:1"):
        raise ValueError("Nicht unterstütztes Seitenverhältnis.")

    if size not in ("720P", "1080P"):
        raise ValueError("Nicht unterstützte Videoauflösung.")

    if type(timeout) is not int or timeout < 1:
        raise ValueError("Das Zeitlimit muss eine positive ganze Zahl sein.")

    if type(seconds) is not int:
        raise ValueError("Die Videodauer muss eine ganze Zahl sein.")

    _validate_public_https_url(API_BASE, "AGNES_API_BASE")
    parsed_api_base = urlsplit(API_BASE)
    if parsed_api_base.query or parsed_api_base.fragment:
        raise ValueError("AGNES_API_BASE darf keine Query oder Fragment enthalten.")

    if model not in (
        "agnes-video-2.5-flash",
        "agnes-video-2.5",
    ):
        raise ValueError("Nicht unterstütztes Agnes-Videomodell.")

    if not 4 <= seconds <= 12:
        raise ValueError("Videodauer muss zwischen 4 und 12 Sekunden liegen.")

    if model.endswith("-flash") and size != "720P":
        raise ValueError("Das Flash-Modell unterstützt hier nur 720P.")

    # Do not silently overwrite an existing artifact or follow a caller-supplied
    # symlink. Each generation must own a fresh, predictable output file.
    requested_destination = Path(output_path)
    if requested_destination.is_symlink():
        raise ValueError("Symlink-Ausgabepfade sind nicht erlaubt.")
    destination = requested_destination.resolve()
    if destination.exists():
        raise FileExistsError("Die Agnes-Ausgabedatei existiert bereits.")
    destination.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "model": model,
        "prompt": prompt.strip(),
        "mode": "text",
        "seconds": str(seconds),
        "size": size,
        "aspect_ratio": aspect_ratio,
        "n": 1,
    }

    create_url = f"{API_BASE}/v1/videos"

    logger.info("Agnes-Videoauftrag wird erstellt: %s", model)

    # The caller's timeout covers submission as well as status polling. Bound
    # the potentially blocking creation request by the same overall deadline.
    started = time.monotonic()
    try:
        created = await _to_thread_cancellation_safe(
            _request,
            "POST",
            create_url,
            key,
            payload,
            min(90.0, float(timeout)),
        )
    except Exception as exc:
        # A transport error can happen after the provider accepted the POST.
        # Without a returned video_id we cannot safely resume or deduplicate it.
        raise PermanentJobError(
            "Agnes-Auftrag konnte nicht eindeutig bestätigt werden; "
            "aus Kostenschutz erfolgt kein automatischer Neuversuch."
        ) from exc

    if not isinstance(created, dict):
        raise PermanentJobError(
            "Agnes hat die Auftragserstellung nicht eindeutig bestätigt; "
            "aus Kostenschutz erfolgt kein automatischer Neuversuch."
        )

    video_id = created.get("video_id")
    if not isinstance(video_id, str) or not video_id.strip():
        raise PermanentJobError(
            "Agnes hat keine Auftrags-ID zurückgegeben; "
            "ein sicherer automatischer Neuversuch ist nicht möglich."
        )
    video_id = video_id.strip()

    poll_url = (
        f"{API_BASE}/agnesapi?"
        + urlencode({
            "video_id": video_id,
            "model_name": model,
        })
    )

    poll_delay = 8.0

    try:
        while True:
            remaining = timeout - (time.monotonic() - started)
            if remaining <= 0:
                break
            await asyncio.sleep(min(poll_delay, remaining))
            poll_delay = 8.0
            remaining = timeout - (time.monotonic() - started)
            if remaining <= 0:
                break
    
            # Keep each network poll bounded by the remaining overall generation time.
            request_timeout = min(90.0, remaining)
            try:
                result = await _to_thread_cancellation_safe(
                    _request,
                    "GET",
                    poll_url,
                    key,
                    None,
                    request_timeout,
                )
            except HTTPError as exc:
                # Temporary polling failures must not restart the whole generation
                # job (which could submit a second billable video request).
                if exc.code not in (408, 429) and not 500 <= exc.code <= 599:
                    raise
                poll_delay = _retry_after_seconds(exc)
                logger.warning(
                    "Agnes-Statusabfrage vorübergehend fehlgeschlagen (HTTP %s); "
                    "der bestehende Auftrag wird in %.1f Sekunden erneut abgefragt.",
                    exc.code,
                    poll_delay,
                )
                continue
            except (URLError, TimeoutError, ConnectionError) as exc:
                if not _is_transient_poll_network_error(exc):
                    raise
                poll_delay = 8.0
                logger.warning(
                    "Agnes-Statusabfrage hatte einen vorübergehenden Netzwerkfehler; "
                    "derselbe Auftrag wird erneut abgefragt (%s).",
                    type(exc).__name__,
                )
                continue
    
            if not isinstance(result, dict):
                raise RuntimeError("Agnes lieferte eine ungültige Statusantwort für den Videoauftrag.")
    
            raw_status = result.get("status")
            if not isinstance(raw_status, str) or not raw_status.strip():
                raise RuntimeError("Agnes lieferte keinen gültigen Auftragsstatus.")
            status = raw_status.strip().lower()
            logger.info("Agnes-Video %s: %s", video_id, status)
    
            if status == "completed":
                video_url = result.get("url")
                if not isinstance(video_url, str) or not video_url.strip():
                    video_url = result.get("video_url")
    
                if not isinstance(video_url, str) or not video_url.strip():
                    raise RuntimeError("Agnes meldet completed, aber keine gültige Video-URL.")
                video_url = video_url.strip()
    
                await _to_thread_cancellation_safe(
                    _download,
                    video_url,
                    destination,
                )
    
                logger.info("Agnes-Video gespeichert: %s", destination)
                return str(destination)
    
            if status in ("failed", "error", "cancelled"):
                # Provider error bodies are untrusted and may contain credentials,
                # URLs, prompt fragments or internal infrastructure details. Keep
                # them out of persisted job errors and worker logs.
                raise PermanentJobError(
                    f"Agnes-Videogenerierung fehlgeschlagen (Status: {status}); "
                    "automatischer Neuversuch gesperrt."
                )
    
        raise TimeoutError("Agnes-Videogenerierung hat das Zeitlimit überschritten.")
    except PermanentJobError:
        raise
    except Exception as exc:
        # Once the provider has accepted a job, any terminal polling/download
        # failure must not make Worker resubmit a second billable generation.
        raise PermanentJobError(
            "Agnes-Auftrag wurde angenommen, konnte aber nicht sicher "
            "abgeschlossen werden; automatischer Neuversuch gesperrt."
        ) from exc


# === Stage 2e: Delegation an lokale Pipeline (überschreibt Cloud-Version oben) ===
async def generate_video(
    prompt: str,
    output_path: str | Path,
    model: str = "agnes-video-2.5-flash",
    seconds: int = 5,
    aspect_ratio: str = "9:16",
    size: str = "720P",
    timeout: int = 1200,
) -> str:
    """Delegiert an das lokale Backend (kostenlos)."""
    from engines.local_video_engine import generate_video as local_generate
    return await local_generate(
        prompt=prompt,
        output_path=output_path,
        model=model,
        seconds=seconds,
        aspect_ratio=aspect_ratio,
        size=size,
        timeout=timeout,
    )
