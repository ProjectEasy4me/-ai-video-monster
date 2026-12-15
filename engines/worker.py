

from __future__ import annotations

import asyncio
import logging
import os
import signal
import socket
import time
import uuid

from typing import Optional, Callable, Awaitable, Any

from engines import database
from engines.errors import PermanentJobError

logger = logging.getLogger(__name__)

HEARTBEAT_INTERVAL = 20
HEARTBEAT_MAX_CONSECUTIVE_FAILURES = 3
STALE_TIMEOUT = 90
IDLE_INTERVAL = 3

Processor = Callable[[dict], Awaitable[str]]


PROCESSOR_CANCEL_GRACE_SECONDS = 1.0


def _consume_orphan_result(task: asyncio.Task) -> None:
    """Retrieve late exceptions from a processor that ignored cancellation."""
    try:
        task.result()
    except asyncio.CancelledError:
        pass
    except Exception:
        logger.exception("Abgebrochener Processor endete später mit einem Fehler")


async def _cancel_processor_bounded(task: asyncio.Task, job_id: str) -> None:
    """Request cancellation but never let cancellation-resistant code wedge the worker.

    Processor outputs are per-attempt UUID paths; a late task cannot overwrite a
    successor's artifact. A task that ignores cancellation is detached and its
    eventual exception is consumed.
    """
    if task.done():
        await asyncio.gather(task, return_exceptions=True)
        return
    task.cancel()
    done, _ = await asyncio.wait({task}, timeout=PROCESSOR_CANCEL_GRACE_SECONDS)
    if done:
        await asyncio.gather(task, return_exceptions=True)
        return
    logger.error(
        "Processor ignoriert Cancellation; Worker entkoppelt ihn nach Grace-Timeout: %s",
        job_id,
    )
    task.add_done_callback(_consume_orphan_result)


class Worker:
    def __init__(
        self,
        processor: Processor,
        worker_id: Optional[str] = None,
    ):
        self.processor = processor
        self.worker_id = (
            worker_id
            or f"{socket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        )
        self.running = False
        self.current_job: Optional[str] = None
        self._stop_event = asyncio.Event()
        self._active_task: Optional[asyncio.Task] = None

    async def start(self) -> None:
        if self.running:
            logger.warning("Worker läuft bereits: %s", self.worker_id)
            return

        database.initialize()
        self.running = True
        self._stop_event.clear()

        logger.info("Worker gestartet: %s", self.worker_id)

        try:
            while not self._stop_event.is_set():
                try:
                    database.recover_stale_jobs(STALE_TIMEOUT)
                    job = database.claim_next_job(self.worker_id)

                    if job is None:
                        await self._sleep(IDLE_INTERVAL)
                        continue

                    self.current_job = job["id"]
                    self._active_task = asyncio.create_task(
                        self._process_job(job)
                    )

                    await self._active_task

                except asyncio.CancelledError:
                    raise

                except Exception:
                    logger.exception("Worker-Hauptschleife fehlgeschlagen")
                    await self._sleep(IDLE_INTERVAL)

                finally:
                    self._active_task = None
                    self.current_job = None

        finally:
            self.running = False
            logger.info("Worker beendet: %s", self.worker_id)

    async def _process_job(self, job: dict) -> None:
        job_id = job["id"]
        claim_id = job["worker_claim_id"]
        if not isinstance(claim_id, str) or not claim_id:
            raise database.WorkerOwnershipError("Render-Claim-ID fehlt")

        lease_lost = asyncio.Event()
        heartbeat_task = asyncio.create_task(
            self._heartbeat_loop(job_id, claim_id, lease_lost)
        )
        processor_task = asyncio.create_task(self.processor(job))
        lease_wait_task = asyncio.create_task(lease_lost.wait())

        try:
            logger.info("Job gestartet: %s", job_id)

            done, _ = await asyncio.wait(
                (processor_task, lease_wait_task),
                return_when=asyncio.FIRST_COMPLETED,
            )
            if lease_wait_task in done and lease_lost.is_set() and not processor_task.done():
                await _cancel_processor_bounded(processor_task, job_id)
                raise database.WorkerOwnershipError(
                    "Job-Lease während der Verarbeitung verloren; Processor abgebrochen"
                )
            output_path = await processor_task

            if not output_path:
                raise RuntimeError(
                    "Processor hat keinen Ausgabepfad zurückgegeben"
                )

            # Abschluss und Versandfreigabe muessen gemeinsam committen.
            # So kann ein Shutdown keinen fertigen, aber unverarbeiteten Job
            # zwischen zwei getrennten Datenbanktransaktionen hinterlassen.
            database.complete_job_and_queue_delivery(
                job_id=job_id,
                worker_id=self.worker_id,
                output_path=output_path,
                claim_id=claim_id,
            )

            # Eingaben werden durch die zentrale, symlink-sichere
            # Retention-Bereinigung entfernt, nicht direkt anhand eines DB-Pfads.
            logger.info("Job abgeschlossen: %s", job_id)

        except asyncio.CancelledError:
            logger.warning("Job durch Worker-Stopp unterbrochen: %s", job_id)
            await _cancel_processor_bounded(processor_task, job_id)
            try:
                database.update_job(
                    job_id=job_id,
                    worker_id=self.worker_id,
                    error="Verarbeitung durch Worker-Stopp unterbrochen",
                    retry_on_error=True,
                    claim_id=claim_id,
                )
            except database.WorkerOwnershipError:
                logger.warning(
                    "Job-Zuständigkeit beim Abbruch bereits verloren: %s",
                    job_id,
                )
            except Exception:
                # Ein DB-Ausfall darf die Cancellation nicht in einen
                # normalen Fehler umwandeln oder den Shutdown verschlucken.
                logger.exception(
                    "Job konnte beim Abbruch nicht freigegeben werden: %s",
                    job_id,
                )
            raise

        except PermanentJobError as exc:
            logger.warning("Auftrag dauerhaft abgelehnt: %s: %s", job_id, exc)
            try:
                database.update_job(
                    job_id=job_id,
                    worker_id=self.worker_id,
                    error=f"{type(exc).__name__}: {exc}",
                    retry_on_error=False,
                    claim_id=claim_id,
                )
            except database.WorkerOwnershipError:
                logger.warning("Job-Zuständigkeit verloren: %s", job_id)

        except database.WorkerOwnershipError:
            # The lease was reclaimed by recovery/another worker. Do not write
            # retry/failure state using the stale owner's credentials.
            logger.warning("Job-Lease verloren; stale worker fenced: %s", job_id)

        except Exception as exc:
            logger.exception("Job fehlgeschlagen: %s", job_id)

            try:
                database.update_job(
                    job_id=job_id,
                    worker_id=self.worker_id,
                    error=f"{type(exc).__name__}: {exc}",
                    retry_on_error=not isinstance(exc, PermanentJobError),
                    claim_id=claim_id,
                )
            except database.WorkerOwnershipError:
                logger.warning(
                    "Job-Zuständigkeit verloren: %s",
                    job_id,
                )

        finally:
            lease_wait_task.cancel()
            await asyncio.gather(lease_wait_task, return_exceptions=True)
            heartbeat_task.cancel()
            try:
                await heartbeat_task
            except asyncio.CancelledError:
                pass

    async def _heartbeat_loop(
        self, job_id: str, claim_id: str | None = None,
        lease_lost: asyncio.Event | None = None
    ) -> None:
        consecutive_failures = 0
        while True:
            await asyncio.sleep(HEARTBEAT_INTERVAL)

            try:
                database.heartbeat_job(
                    job_id,
                    self.worker_id,
                    claim_id=claim_id,
                )
                consecutive_failures = 0
            except database.WorkerOwnershipError:
                logger.error(
                    "Heartbeat abgelehnt, Job gehört nicht mehr "
                    "diesem Worker: %s",
                    job_id,
                )
                if lease_lost is not None:
                    lease_lost.set()
                return
            except Exception:
                consecutive_failures += 1
                logger.exception(
                    "Heartbeat fehlgeschlagen (%s/%s): %s",
                    consecutive_failures,
                    HEARTBEAT_MAX_CONSECUTIVE_FAILURES,
                    job_id,
                )
                # Fail closed before the stale-lease cutoff: continuing a long
                # render without durable ownership risks two workers rendering
                # the same job after a recovery pass.
                if consecutive_failures >= HEARTBEAT_MAX_CONSECUTIVE_FAILURES:
                    logger.error(
                        "Mehrere Heartbeats in Folge fehlgeschlagen; Job wird gestoppt: %s",
                        job_id,
                    )
                    if lease_lost is not None:
                        lease_lost.set()
                    return

    async def _sleep(self, seconds: int) -> None:
        try:
            await asyncio.wait_for(
                self._stop_event.wait(),
                timeout=seconds,
            )
        except asyncio.TimeoutError:
            pass

    def stop(self) -> None:
        self._stop_event.set()

    async def run_forever(self) -> None:
        await self.start()


def create_worker(processor: Processor) -> Worker:
    return Worker(processor=processor)


async def example_processor(job: dict) -> str:
    """
    Nur ein Test-Processor.
    Führt keine KI-Videoverarbeitung aus.
    """
    await asyncio.sleep(2)

    raise NotImplementedError(
        "Noch keine Video-Engine angeschlossen"
    )
0

