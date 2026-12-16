from __future__ import annotations

import asyncio
import json
import logging
import os
import socket
import stat
import uuid
from pathlib import Path
from typing import Callable, Awaitable

from engines import database
from engines.video_engine import _verify_render_decode
from engines.ffmpeg_resources import ffmpeg_process_slot

logger = logging.getLogger(__name__)

Sender = Callable[[dict], Awaitable[None]]


class PermanentDeliveryError(RuntimeError):
    """A delivery failure that cannot succeed by retrying unchanged."""


class RetryableDeliveryError(RuntimeError):
    """A Telegram rejection that is safe to retry after the supplied delay."""

    def __init__(self, message: str, retry_after_seconds: int):
        if type(retry_after_seconds) is not int or not 1 <= retry_after_seconds <= 86400:
            raise ValueError("retry_after_seconds muss zwischen 1 und 86400 liegen")
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds


HEARTBEAT_INTERVAL = 20
HEARTBEAT_MAX_CONSECUTIVE_FAILURES = 3
IDLE_INTERVAL = 3
SENDER_CANCEL_GRACE_SECONDS = 1.0


async def _cancel_sender_bounded(sender_task: asyncio.Task) -> bool:
    """Cancel an in-flight sender, but don't let cancellation-resistant code wedge the worker forever.

    A sender that suppresses CancelledError cannot be forcibly stopped by asyncio.
    We bound the join and rely on the delivery row being marked ambiguous/manual
    (never automatically retried) by the caller before relinquishing ownership.
    """
    if sender_task.done():
        await asyncio.gather(sender_task, return_exceptions=True)
        return True
    sender_task.cancel()
    done, _ = await asyncio.wait(
        {sender_task}, timeout=SENDER_CANCEL_GRACE_SECONDS
    )
    if not done:
        logger.error(
            "Telegram-Sender ignoriert Cancellation; Ergebnis bleibt unklar, "
            "keine automatische Wiederholung zulässig"
        )
        return False
    await asyncio.gather(sender_task, return_exceptions=True)
    return True


def _delivery_retry_delay(attempts: int) -> int:
    """Use short, increasing delays without waiting longer than one minute."""
    if type(attempts) is not int or attempts < 1:
        raise ValueError("attempts muss eine positive ganze Zahl sein")
    return min(10 * attempts, 60)


def _require_regular_file(path: Path, label: str) -> None:
    try:
        mode = path.lstat().st_mode
    except OSError as exc:
        raise FileNotFoundError(f"{label} nicht gefunden: {path}") from exc
    if not stat.S_ISREG(mode):
        raise ValueError(f"{label} muss eine reguläre Datei ohne Symlink sein")


async def _terminate_subprocess(process, grace_seconds: float = 5) -> None:
    """Stop and reap a child process, even if cleanup itself is cancelled."""
    async def stop_and_reap() -> None:
        wait_task = asyncio.create_task(process.wait())
        try:
            process.terminate()
        except ProcessLookupError:
            await wait_task
            return

        try:
            await asyncio.wait_for(
                asyncio.shield(wait_task),
                timeout=grace_seconds,
            )
        except asyncio.TimeoutError:
            try:
                process.kill()
            except ProcessLookupError:
                pass
            await asyncio.shield(wait_task)

    cleanup_task = asyncio.create_task(stop_and_reap())
    interrupted = False
    while not cleanup_task.done():
        try:
            await asyncio.shield(cleanup_task)
        except asyncio.CancelledError:
            # A second shutdown/cancel request must not orphan the OS process.
            interrupted = True

    # Propagate cleanup errors rather than silently claiming the child was reaped.
    cleanup_task.result()
    if interrupted:
        raise asyncio.CancelledError


async def _read_stream_bounded(
    stream, max_bytes: int, *, keep_tail: bool = False
) -> tuple[bytes, bool]:
    """Drain a subprocess pipe while retaining at most max_bytes in memory."""
    if type(max_bytes) is not int or max_bytes < 1:
        raise ValueError("max_bytes muss eine positive ganze Zahl sein")
    retained = bytearray()
    overflow = False
    while True:
        chunk = await stream.read(64 * 1024)
        if not chunk:
            break
        if keep_tail:
            retained.extend(chunk)
            if len(retained) > max_bytes:
                overflow = True
                del retained[:len(retained) - max_bytes]
        else:
            remaining = max_bytes - len(retained)
            if len(chunk) > remaining:
                overflow = True
            if remaining > 0:
                retained.extend(chunk[:remaining])
    return bytes(retained), overflow


async def _communicate_bounded(
    process, *, stdout_limit: int = 1024 * 1024,
    stderr_limit: int = 1024 * 1024,
) -> tuple[bytes, bytes, bool, bool]:
    """Read child output concurrently with fixed memory bounds per pipe."""
    # Lightweight process doubles in unit tests implement communicate() only.
    if not hasattr(process, "stdout") or not hasattr(process, "stderr"):
        stdout, stderr = await process.communicate()
        return stdout or b"", stderr or b"", False, False

    async def read_optional(stream, limit, keep_tail=False):
        if stream is None:
            return b"", False
        return await _read_stream_bounded(stream, limit, keep_tail=keep_tail)

    stdout_task = asyncio.create_task(
        read_optional(process.stdout, stdout_limit)
    )
    stderr_task = asyncio.create_task(
        read_optional(process.stderr, stderr_limit, keep_tail=True)
    )
    wait_task = asyncio.create_task(process.wait())
    try:
        (stdout, stdout_overflow), (stderr, stderr_overflow), _ = await asyncio.gather(
            stdout_task, stderr_task, wait_task
        )
        return stdout, stderr, stdout_overflow, stderr_overflow
    except BaseException:
        for task in (stdout_task, stderr_task, wait_task):
            if not task.done():
                task.cancel()
        await asyncio.gather(stdout_task, stderr_task, wait_task, return_exceptions=True)
        raise


def _cleanup_compressed_copy(path: Path, job_id: str) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        logger.warning(
            "Komprimierte Versandkopie für Auftrag %s konnte nicht gelöscht werden: %s",
            job_id,
            path,
            exc_info=True,
        )


def _cleanup_after_orphaned_sender(task: asyncio.Task, path: Path, job_id: str) -> None:
    """Keep the upload file alive until a cancellation-resistant sender exits."""
    try:
        task.result()
    except asyncio.CancelledError:
        pass
    except Exception:
        logger.exception("Entkoppelter Telegram-Sender endete mit Fehler: %s", job_id)
    _cleanup_compressed_copy(path, job_id)


class DeliveryWorker:
    def __init__(self, sender: Sender):
        self.sender = sender
        self.worker_id = (
            f"delivery-{socket.gethostname()}-{os.getpid()}-"
            f"{uuid.uuid4().hex[:8]}"
        )
        self.running = False
        self._stop_event = asyncio.Event()

    async def start(self):
        if self.running:
            return

        self._stop_event.clear()
        self.running = True
        logger.info("Versand-Worker gestartet: %s", self.worker_id)

        try:
            while not self._stop_event.is_set():
                try:
                    # Auch nach dem Start weiter pruefen: ein beim Start noch
                    # frischer Heartbeat kann erst spaeter veralten.
                    database.recover_stale_deliveries(120)
                    job = database.claim_next_delivery(self.worker_id)

                    if job is None:
                        await self._wait_for_stop(IDLE_INTERVAL)
                        continue

                    await self._deliver(job)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    # Ein voruebergehender Datenbankfehler darf den
                    # Versand-Worker nicht dauerhaft beenden.
                    logger.exception("Versand-Worker-Hauptschleife fehlgeschlagen")
                    await self._wait_for_stop(IDLE_INTERVAL)
        finally:
            self.running = False
            logger.info("Versand-Worker beendet")

    async def _wait_for_stop(self, timeout: int) -> None:
        try:
            await asyncio.wait_for(self._stop_event.wait(), timeout=timeout)
        except asyncio.TimeoutError:
            pass

    async def _deliver(self, job: dict):
        job_id = job["id"]
        lease_owner = job["delivery_worker_id"]
        lease_lost = asyncio.Event()
        heartbeat = asyncio.create_task(
            self._heartbeat_loop(job_id, lease_owner, lease_lost)
        )
        sent = False
        send_started = False
        sender_task: asyncio.Task | None = None
        original = Path(job["output_path"])
        compressed = None
        defer_compressed_cleanup = False

        try:
            _require_regular_file(original, "Ausgabevideo")

            compressed = await compress_for_delivery(original)
            if compressed is not None:
                job["output_path"] = str(compressed)
                logger.info("Video komprimiert: %s", job_id)

            # The lease may expire while FFmpeg is compressing the upload.
            # Do not even start a Telegram request after ownership was lost.
            if lease_lost.is_set():
                raise database.WorkerOwnershipError(
                    "Versand-Lease während der Komprimierung verloren; Upload nicht gestartet"
                )

            send_started = True
            sender_task = asyncio.create_task(self.sender(job))
            lease_wait_task = asyncio.create_task(lease_lost.wait())
            try:
                done, _ = await asyncio.wait(
                    (sender_task, lease_wait_task),
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if lease_wait_task in done and lease_lost.is_set():
                    sender_stopped = await _cancel_sender_bounded(sender_task)
                    if not sender_stopped:
                        defer_compressed_cleanup = compressed is not None
                        # A cancellation-resistant sender may still complete the
                        # remote Telegram request. Quarantine while this worker
                        # still owns the lease so stale recovery cannot resend it.
                        try:
                            database.quarantine_delivery(
                                job_id, lease_owner,
                                "Telegram-Sender ignoriert Cancellation; Versandstatus unklar; "
                                "manuelle Prüfung vor erneutem Senden erforderlich",
                            )
                        except database.WorkerOwnershipError:
                            # Another worker already owns the row; never mutate it.
                            logger.warning(
                                "Versand-Lease vor Quarantäne bereits übernommen: %s",
                                job_id,
                            )
                    raise database.WorkerOwnershipError(
                        "Versand-Lease während des Uploads verloren; Sender lokal abgebrochen"
                    )
                await sender_task
            finally:
                lease_wait_task.cancel()
                await asyncio.gather(lease_wait_task, return_exceptions=True)
            sent = True

            database.finish_delivery(job_id, lease_owner)
            logger.info("Video versendet: %s", job_id)

            # Das Original bleibt bis zur sieben Tage spaeteren
            # Retention-Bereinigung erhalten (erneuter Download/Support).

        except database.WorkerOwnershipError:
            # A stale/recovered lease belongs to another attempt now. Never
            # mutate that attempt's row from this late coroutine.
            logger.warning("Versand-Lease verloren; keine Statusänderung durch alten Owner: %s", job_id)
        except asyncio.CancelledError:
            # asyncio.wait() does not cancel its children when this parent
            # coroutine is cancelled. Stop and reap the in-flight Telegram
            # sender before releasing the lease; otherwise it can finish in
            # the background after an owner retry and create a duplicate send.
            if sender_task is not None and not sender_task.done():
                sender_stopped = await _cancel_sender_bounded(sender_task)
                if not sender_stopped:
                    defer_compressed_cleanup = compressed is not None
            if not sent:
                try:
                    if send_started:
                        database.quarantine_delivery(
                            job_id, lease_owner,
                            "Versandstatus nach Abbruch unklar; manuelle Prüfung vor erneutem Senden erforderlich",
                        )
                    else:
                        database.fail_delivery(
                            job_id, lease_owner,
                            "Versand vor dem Senden durch Worker-Stopp unterbrochen",
                            retry_delay_seconds=0, retry_on_error=True,
                        )
                except Exception:
                    logger.exception(
                        "Versandauftrag konnte beim Abbruch nicht freigegeben werden: %s",
                        job_id,
                    )
            raise
        except Exception as exc:
            logger.exception("Versand fehlgeschlagen: %s", job_id)
            if not sent:
                try:
                    # Telegram's explicit RetryAfter/BadRequest/Forbidden
                    # responses prove that this request was rejected. They
                    # are not ambiguous network outcomes and must not be
                    # quarantined as possible duplicate sends.
                    retryable_rejection = isinstance(exc, RetryableDeliveryError)
                    permanent_rejection = isinstance(exc, PermanentDeliveryError)
                    if send_started and not (retryable_rejection or permanent_rejection):
                        database.quarantine_delivery(
                            job_id, lease_owner,
                            f"{type(exc).__name__}: Versandantwort unklar; manuelle Prüfung vor erneutem Senden erforderlich",
                        )
                    else:
                        delay = (
                            exc.retry_after_seconds
                            if retryable_rejection
                            else _delivery_retry_delay(job.get("delivery_attempts", 1))
                        )
                        database.fail_delivery(
                            job_id,
                            lease_owner,
                            f"{type(exc).__name__}: {exc}",
                            delay,
                            retry_on_error=not permanent_rejection,
                        )
                except Exception:
                    logger.exception(
                        "Versandstatus konnte nicht aktualisiert werden"
                    )
            else:
                try:
                    database.quarantine_delivery(
                        job_id, lease_owner,
                        "Telegram-Versand wurde gestartet und war erfolgreich, aber der Abschluss konnte nicht gespeichert werden; manuelle Prüfung erforderlich",
                    )
                except Exception:
                    logger.exception(
                        "Erfolgreicher Telegram-Versand konnte nicht als "
                        "manuell zu prüfen markiert werden: %s",
                        job_id,
                    )
                logger.error(
                    "Telegram-Versand war erfolgreich, "
                    "aber Abschluss konnte nicht gespeichert werden. "
                    "Manuelle Prüfung erforderlich: %s",
                    job_id,
                )
        finally:
            # Auch bei Abbruch oder Fehler beim Speichern des Versandstatus
            # muss die temporäre Komprimierungskopie entfernt werden.
            if compressed is not None:
                if defer_compressed_cleanup and sender_task is not None:
                    sender_task.add_done_callback(
                        lambda task, path=compressed, identifier=job_id:
                            _cleanup_after_orphaned_sender(task, path, identifier)
                    )
                else:
                    _cleanup_compressed_copy(compressed, job_id)
            heartbeat.cancel()
            try:
                await heartbeat
            except asyncio.CancelledError:
                pass

    async def _heartbeat_loop(
        self, job_id: str, lease_owner: str, lease_lost: asyncio.Event | None = None
    ):
        consecutive_failures = 0
        while True:
            await asyncio.sleep(HEARTBEAT_INTERVAL)
            try:
                database.heartbeat_delivery(
                    job_id,
                    lease_owner,
                )
                consecutive_failures = 0
            except database.WorkerOwnershipError:
                logger.warning(
                    "Versand-Worker verlor Zuständigkeit: %s",
                    job_id,
                )
                if lease_lost is not None:
                    lease_lost.set()
                return
            except Exception:
                consecutive_failures += 1
                logger.exception(
                    "Versand-Heartbeat fehlgeschlagen (%s/%s): %s",
                    consecutive_failures,
                    HEARTBEAT_MAX_CONSECUTIVE_FAILURES,
                    job_id,
                )
                # Do not keep a potentially long Telegram upload alive when
                # SQLite cannot confirm ownership. Stop before stale recovery
                # can hand the same delivery to another worker.
                if consecutive_failures >= HEARTBEAT_MAX_CONSECUTIVE_FAILURES:
                    logger.error(
                        "Mehrere Versand-Heartbeats fehlgeschlagen; Upload wird gestoppt: %s",
                        job_id,
                    )
                    if lease_lost is not None:
                        lease_lost.set()
                    return

    def stop(self):
        self._stop_event.set()


MAX_UPLOAD_BYTES = 45 * 1024 * 1024


def _probe_has_real_video_stream(probe_data: object) -> bool:
    """Accept only well-formed ffprobe metadata with a non-cover-art video stream."""
    if not isinstance(probe_data, dict):
        return False
    streams = probe_data.get("streams")
    if not isinstance(streams, list):
        return False
    has_real_video = False
    for stream in streams:
        if not isinstance(stream, dict) or stream.get("codec_type") != "video":
            continue
        disposition = stream.get("disposition", {})
        if not isinstance(disposition, dict):
            return False
        attached_pic = disposition.get("attached_pic", 0)
        if type(attached_pic) is not int or attached_pic not in (0, 1):
            return False
        if attached_pic == 0:
            has_real_video = True
    # Validate every video stream before accepting the container. Returning
    # on the first playable stream could hide malformed later stream metadata.
    return has_real_video


async def compress_for_delivery(output: Path) -> Path | None:
    _require_regular_file(output, "Ausgabevideo")
    if output.stat().st_size <= MAX_UPLOAD_BYTES:
        # Small files previously bypassed the integrity checks used for
        # compressed files. Storage corruption after rendering could therefore
        # reach Telegram without even one decode pass.
        try:
            await _verify_render_decode(output)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            raise PermanentDeliveryError(
                "Ausgabevideo ist beschädigt oder nicht vollständig decodierbar; Upload abgebrochen"
            ) from exc
        return None

    compressed = output.with_name(
        f"{output.stem}.{uuid.uuid4().hex}.delivery.mp4"
    )

    invalid_video_artifact = False
    ffmpeg_errors = []
    try:
        compression_profiles = (
            (23, "128k"),
            (25, "128k"),
            (27, "96k"),
            (30, "64k"),
            (33, "64k"),
            (36, "48k"),
        )
        for crf, audio_bitrate in compression_profiles:
            _cleanup_compressed_copy(compressed, "compression")

            async with ffmpeg_process_slot():
                process = await asyncio.create_subprocess_exec(
                    "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                    "-filter_threads", "2",
                    "-i", str(output),
                    "-map", "0:V:0",
                    "-map", "0:a?",
                    "-c:v", "libx264",
                    "-threads", "2",
                    "-preset", "veryfast",
                    "-crf", str(crf),
                    "-c:a", "aac",
                    "-b:a", audio_bitrate,
                    "-movflags", "+faststart",
                    str(compressed),
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.PIPE,
                )

                try:
                    _, error, _, error_truncated = await asyncio.wait_for(
                        _communicate_bounded(
                            process, stdout_limit=64 * 1024,
                            stderr_limit=1024 * 1024,
                        ),
                        timeout=600,
                    )
                    if error_truncated:
                        logger.warning("FFmpeg-Fehlerausgabe wurde auf 1 MiB begrenzt")
                except asyncio.TimeoutError:
                    # The timeout path must reap the process even if another
                    # cancellation arrives while shutdown is in progress.
                    await _terminate_subprocess(process)
                    raise RuntimeError(
                        "FFmpeg-Komprimierung nach 10 Minuten abgebrochen"
                    )
                except asyncio.CancelledError:
                    # Beim Bot-Shutdown darf kein FFmpeg-Prozess verwaisen.
                    await _terminate_subprocess(process)
                    raise
                except BaseException:
                    # Pipe/transport errors are not limited to timeout/cancellation.
                    # Reap the encoder before its temporary path can be retried or removed.
                    await _terminate_subprocess(process)
                    raise

            if process.returncode != 0:
                error_text = error.decode(errors="replace")[-1000:]
                ffmpeg_errors.append(error_text)
                logger.warning(
                    "FFmpeg-Profil CRF %s fehlgeschlagen; nächstes Profil: %s",
                    crf,
                    error_text[-300:],
                )
                _cleanup_compressed_copy(compressed, "compression")
                continue

            try:
                _require_regular_file(compressed, "Komprimierte Ausgabe")
            except FileNotFoundError:
                continue

            # A zero/truncated MP4 can be reported as a successful FFmpeg
            # exit in edge cases (e.g. mocked/abrupt storage failures). Do not
            # hand an empty artifact to Telegram as "compressed".
            compressed_size = compressed.stat().st_size
            if compressed_size == 0:
                logger.warning(
                    "Komprimierungsprofil CRF %s lieferte eine unvollständige Datei",
                    crf,
                )
                _cleanup_compressed_copy(compressed, "compression")
                continue

            # Kandidaten oberhalb des Limits werden ohnehin verworfen;
            # ffprobe darauf zu starten wäre nur zusätzlicher Aufwand.
            if compressed_size > MAX_UPLOAD_BYTES:
                _cleanup_compressed_copy(compressed, "compression")
                continue

            # FFmpeg kann eine nicht-leere MP4-Datei hinterlassen, die
            # trotzdem keinen dekodierbaren Videostream enthält. Prüfe den
            # Container vor Übergabe an Telegram mit ffprobe.
            async with ffmpeg_process_slot():
                try:
                    probe = await asyncio.create_subprocess_exec(
                        "ffprobe", "-v", "error",
                        "-select_streams", "V:0",
                        "-show_entries", "stream=codec_type:stream_disposition=attached_pic",
                        "-of", "json",
                        str(compressed),
                        stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.PIPE,
                    )
                except OSError as exc:
                    raise PermanentDeliveryError(
                        "ffprobe ist nicht verfügbar; Videoprüfung kann nicht ausgeführt werden"
                    ) from exc
                try:
                    probe_stdout, _, probe_truncated, _ = await asyncio.wait_for(
                        _communicate_bounded(
                            probe, stdout_limit=1024 * 1024,
                            stderr_limit=256 * 1024,
                        ),
                        timeout=30,
                    )
                except asyncio.CancelledError:
                    # A cancelled delivery must not leave a detached ffprobe
                    # process running against a temporary artifact.
                    await _terminate_subprocess(probe)
                    raise
                except asyncio.TimeoutError:
                    # Keep timeout cleanup cancellation-safe just like shutdown.
                    await _terminate_subprocess(probe)
                    _cleanup_compressed_copy(compressed, "compression")
                    logger.warning(
                        "ffprobe-Zeitlimit für CRF %s; nächstes Profil",
                        crf,
                    )
                    continue
                except BaseException:
                    # A pipe read/transport failure can happen before communicate()
                    # returns; do not leave ffprobe attached to a temporary MP4.
                    await _terminate_subprocess(probe)
                    raise

            try:
                if probe_truncated:
                    raise json.JSONDecodeError("ffprobe output exceeds 1 MiB", "", 0)
                probe_data = json.loads(probe_stdout.decode(errors="replace"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                probe_data = None
            has_video = (
                probe.returncode == 0
                and _probe_has_real_video_stream(probe_data)
            )
            if not has_video:
                invalid_video_artifact = True
                logger.warning(
                    "Komprimierungsprofil CRF %s erzeugte keinen validen Videostream",
                    crf,
                )
                _cleanup_compressed_copy(compressed, "compression")
                continue

            # ffprobe stream metadata alone does not prove that encoded packets
            # can be decoded. Reject truncated/corrupt compressed candidates
            # before they are handed to Telegram.
            try:
                await _verify_render_decode(compressed)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                invalid_video_artifact = True
                logger.warning(
                    "Komprimierungsprofil CRF %s lieferte nicht vollständig "
                    "decodierbare Videodaten: %s",
                    crf,
                    exc,
                )
                _cleanup_compressed_copy(compressed, "compression")
                continue

            if compressed_size <= MAX_UPLOAD_BYTES:
                return compressed

        if invalid_video_artifact:
            raise PermanentDeliveryError(
                "Keine der sechs Komprimierungsstufen lieferte eine valide MP4 mit Videostream unter dem Upload-Limit"
            )
        if ffmpeg_errors:
            raise PermanentDeliveryError(
                "Alle sechs FFmpeg-Komprimierungsprofile scheiterten; letzter Fehler: "
                + ffmpeg_errors[-1]
            )
        raise PermanentDeliveryError(
            "Video bleibt auch nach sechs Komprimierungsstufen größer als das Telegram-Upload-Limit"
        )

    except BaseException:
        _cleanup_compressed_copy(compressed, "compression")
        raise
