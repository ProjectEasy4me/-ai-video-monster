from __future__ import annotations

import asyncio
import ctypes
import errno
import json
import ipaddress
import math
import logging
import os
import time
import uuid
from pathlib import Path
from email.utils import parsedate_to_datetime
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, build_opener, HTTPRedirectHandler
from urllib.error import HTTPError, URLError
import socket

from engines.errors import PermanentJobError
from engines.atomic_files import durable_replace, fsync_file, fsync_directory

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

    Android may omit os.link or restrict hardlinks. Prefer linkat, then use
    renameat2 with RENAME_NOREPLACE as the atomic no-overwrite fallback.
    """
    link = getattr(os, "link", None)
    if callable(link):
        link(source, destination)
        return

    libc = ctypes.CDLL(None, use_errno=True)

    def rename_without_overwrite(original_error: int) -> None:
        renameat2 = getattr(libc, "renameat2", None)
        if renameat2 is None:
            error_number = original_error or errno.ENOSYS
            raise OSError(
                error_number, os.strerror(error_number), str(destination)
            )

        renameat2.argtypes = (
            ctypes.c_int, ctypes.c_char_p,
            ctypes.c_int, ctypes.c_char_p, ctypes.c_uint,
        )
        renameat2.restype = ctypes.c_int

        while True:
            result = renameat2(
                -100, os.fsencode(source),
                -100, os.fsencode(destination), 1,
            )
            if result == 0:
                return
            error_number = ctypes.get_errno()
            if error_number == errno.EINTR:
                continue
            raise OSError(
                error_number, os.strerror(error_number), str(destination)
            )

    linkat = getattr(libc, "linkat", None)
    if linkat is None:
        rename_without_overwrite(errno.ENOSYS)
        return

    linkat.argtypes = (
        ctypes.c_int, ctypes.c_char_p,
        ctypes.c_int, ctypes.c_char_p, ctypes.c_int,
    )
    linkat.restype = ctypes.c_int

    while True:
        result = linkat(
            -100, os.fsencode(source),
            -100, os.fsencode(destination), 0,
        )
        if result == 0:
            return

        error_number = ctypes.get_errno()
        if error_number == errno.EINTR:
            continue
        if error_number in (errno.EPERM, errno.EACCES):
            rename_without_overwrite(error_number)
            return
        raise OSError(
            error_number, os.strerror(error_number), str(destination)
        )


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


class _SafeRedirectHandler(HTTPRedirectHandler):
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
    opener = build_opener(
        _SafeRedirectHandler(allow_cross_host=allow_cross_host)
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
        # Accessing .port also validates malformed port syntax.
        parsed.port
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Ungültige {description}.") from exc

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


def _download(url: str, destination: Path):
    _validate_public_https_url(url, "Video-URL")

    request = Request(
        url,
        headers={"User-Agent": "AI-VIDEO-MONSTER/1.0"},
    )

    # Preserve the helper's established replace behavior for a destination
    # that already exists when the download starts, while refusing to clobber
    # a new destination created concurrently by another job.
    destination_existed = destination.exists() or destination.is_symlink()
    temporary = destination.with_name(
        f".{destination.name}.{uuid.uuid4().hex}.part"
    )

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
            with temporary.open("xb") as output:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > MAX_GENERATED_VIDEO_BYTES:
                        raise ValueError("Generiertes Video überschreitet 512 MB.")
                    output.write(chunk)

        if not temporary.is_file() or temporary.stat().st_size == 0:
            raise RuntimeError("Agnes lieferte eine leere Videodatei.")

        actual_size = temporary.stat().st_size
        if declared_size is not None and actual_size != declared_bytes:
            raise RuntimeError(
                "Der Video-Download ist unvollständig: Content-Length stimmt nicht."
            )

        if destination_existed:
            # Flush file contents before replacement and the parent directory after it.
            durable_replace(temporary, destination)
        else:
            # Preserve no-overwrite publication while persisting the new directory entry.
            fsync_file(temporary)
            _link_without_overwrite(temporary, destination)
            temporary.unlink(missing_ok=True)
            fsync_directory(destination.parent)

    except BaseException:
        _remove_temporary_file(temporary)
        raise


async def generate_video(
    prompt: str,
    output_path: str | Path,
    model: str = "agnes-video-2.5-flash",
    seconds: int = 5,
    aspect_ratio: str = "9:16",
    size: str = "720P",
    timeout: int = 1200,
) -> str:
    """Delegiert an den lokalen Backend (kostenlos). Signatur bleibt identisch."""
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




# === STAGE 1.5: Bezahlte Agnes-API deaktiviert ===
async def _request(method, url, key, payload, timeout):
    raise RuntimeError(
        "Bezahlte Agnes-API ist deaktiviert (Stage 1.5). "
        "Text-zu-Video laeuft lokal ueber engines/local_video_engine."
    )

def _download(url, destination, max_bytes=None):
    raise RuntimeError("Bezahlte Agnes-Downloads sind deaktiviert (Stage 1.5).")
