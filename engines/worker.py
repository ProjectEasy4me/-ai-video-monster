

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
MAX_PARALLEL_JOBS = 2


def _configured_parallel_jobs() -> int:
    raw = os.getenv("MONSTER_MAX_PARALLEL_JOBS", "1")
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("MONSTER_MAX_PARALLEL_JOBS muss 1 oder 2 sein") from exc
    if str(value) != raw.strip() or value not in (1, MAX_PARALLEL_JOBS):
        raise ValueError("MONSTER_MAX_PARALLEL_JOBS muss 1 oder 2 sein")
    return value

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


_ORPHANED_PROCESSOR_SETTLERS: set[asyncio.Task] = set()


async def _await_task_shielded(task: asyncio.Future):
    """Finish an internal cleanup task despite repeated cancellation of its owner."""
    interrupted = False
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            interrupted = True
    return task.result(), interrupted


async def _cancel_processor_bounded(task: asyncio.Task, job_id: str) -> tuple[bool, bool]:
    """Request cancellation and report stop completion plus repeated cancellation."""
    if task.done():
        _consume_orphan_result(task)
        return True, False
    task.cancel()
    wait_task = asyncio.create_task(
        asyncio.wait({task}, timeout=PROCESSOR_CANCEL_GRACE_SECONDS)
    )
    (done, _), interrupted = await _await_task_shielded(wait_task)
    if done:
        _consume_orphan_result(task)
        return True, interrupted
    logger.error(
        "Processor ignoriert Cancellation; Job-Lease bleibt bis zum Ende des "
        "Orphan-Prozessors aktiv: %s",
        job_id,
    )
    task.add_done_callback(_consume_orphan_result)
    return False, interrupted


async def _settle_orphaned_processor(
    processor_task: asyncio.Task,
    heartbeat_task: asyncio.Task,
    job_id: str,
    worker_id: str,
    claim_id: str,
) -> None:
    """Keep renewing the lease until a cancellation-resistant processor exits."""
    try:
        outcome = (await asyncio.gather(processor_task, return_exceptions=True))[0]
        if isinstance(outcome, BaseException) and not isinstance(
            outcome, asyncio.CancelledError
        ):
            logger.warning(
                "Abgebrochener Processor endete nach dem Shutdown mit %s: %s",
                type(outcome).__name__,
                job_id,
            )
        try:
            database.update_job(
                job_id=job_id,
                worker_id=worker_id,
                error="Verarbeitung nach Worker-Stopp und verspäteter Cancellation beendet",
                retry_on_error=True,
                claim_id=claim_id,
            )
        except database.WorkerOwnershipError:
            logger.warning(
                "Orphan-Processor beendete sich nach Verlust seiner Lease: %s",
                job_id,
            )
        except Exception:
            logger.exception(
                "Job-Lease konnte nach Ende des Orphan-Processors nicht freigegeben werden: %s",
                job_id,
            )
    finally:
        heartbeat_task.cancel()
        await asyncio.gather(heartbeat_task, return_exceptions=True)


def _discard_orphaned_settler(task: asyncio.Task) -> None:
    _ORPHANED_PROCESSOR_SETTLERS.discard(task)
    _consume_orphan_result(task)


class Worker:
    def __init__(
        self,
        processor: Processor,
        worker_id: Optional[str] = None,
        max_concurrent_jobs: Optional[int] = None,
    ):
        self.processor = processor
        self.max_concurrent_jobs = (
            _configured_parallel_jobs()
            if max_concurrent_jobs is None else max_concurrent_jobs
        )
        if (type(self.max_concurrent_jobs) is not int
                or self.max_concurrent_jobs not in (1, MAX_PARALLEL_JOBS)):
            raise ValueError("max_concurrent_jobs muss 1 oder 2 sein")
        self.worker_id = (
            worker_id
            or f"{socket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        )
        self.running = False
        self.current_job: Optional[str] = None
        self._stop_event = asyncio.Event()
        self._active_task: Optional[asyncio.Task] = None
        self._active_tasks: set[asyncio.Task] = set()
        self._active_job_ids: dict[asyncio.Task, str] = {}

    def _refresh_active_job(self) -> None:
        """Keep legacy single-job status fields aligned with live parallel work."""
        for task, job_id in self._active_job_ids.items():
            if task in self._active_tasks and not task.done():
                self._active_task = task
                self.current_job = job_id
                return
        self._active_task = None
        self.current_job = None

    async def start(self) -> None:
        if self.running:
            logger.warning("Worker läuft bereits: %s", self.worker_id)
            return

        database.initialize()
        self.running = True
        self._stop_event.clear()
        self._active_tasks.clear()
        self._active_job_ids.clear()
        self._refresh_active_job()

        logger.info(
            "Worker gestartet: %s (max. %s parallele Jobs)",
            self.worker_id,
            self.max_concurrent_jobs,
        )

        try:
            while not self._stop_event.is_set():
                # Reap finished processors before admitting another job.
                finished = {task for task in self._active_tasks if task.done()}
                if finished:
                    await asyncio.gather(*finished, return_exceptions=True)
                    self._active_tasks.difference_update(finished)
                    for completed in finished:
                        self._active_job_ids.pop(completed, None)
                    self._refresh_active_job()

                try:
                    database.recover_stale_jobs(STALE_TIMEOUT)
                    while (
                        not self._stop_event.is_set()
                        and len(self._active_tasks) < self.max_concurrent_jobs
                    ):
                        job = database.claim_next_job(self.worker_id)
                        if job is None:
                            break
                        task = asyncio.create_task(
                            self._process_job(job),
                            name=f"monster-render-{job['id']}",
                        )
                        self._active_tasks.add(task)
                        self._active_job_ids[task] = job["id"]
                        self._refresh_active_job()
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.exception("Worker-Hauptschleife fehlgeschlagen")

                if self._stop_event.is_set():
                    break

                if self._active_tasks:
                    stop_waiter = asyncio.create_task(self._stop_event.wait())
                    try:
                        await asyncio.wait(
                            {*self._active_tasks, stop_waiter},
                            timeout=IDLE_INTERVAL,
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                    finally:
                        if not stop_waiter.done():
                            stop_waiter.cancel()
                        await asyncio.gather(stop_waiter, return_exceptions=True)
                else:
                    await self._sleep(IDLE_INTERVAL)

        finally:
            # Shutdown cancels every admitted job, not just the most recent one.
            # Shield the join: a second cancellation must not interrupt lease
            # hand-off, heartbeat transfer, or the worker's running-state reset.
            current_task = asyncio.current_task()
            initial_cancellations = (
                current_task.cancelling() if current_task is not None else 0
            )
            active = tuple(self._active_tasks)
            for task in active:
                task.cancel()
            interrupted = False
            if active:
                join_task = asyncio.gather(*active, return_exceptions=True)
                while not join_task.done():
                    try:
                        await asyncio.shield(join_task)
                    except asyncio.CancelledError:
                        interrupted = True
                join_task.result()
            self._active_tasks.clear()
            self._active_job_ids.clear()
            self._refresh_active_job()
            self.running = False
            logger.info("Worker beendet: %s", self.worker_id)
            if interrupted and initial_cancellations == 0:
                raise asyncio.CancelledError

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

        heartbeat_transferred = False
        try:
            logger.info("Job gestartet: %s", job_id)

            done, _ = await asyncio.wait(
                (processor_task, lease_wait_task),
                return_when=asyncio.FIRST_COMPLETED,
            )
            if lease_wait_task in done and lease_lost.is_set() and not processor_task.done():
                _, interrupted = await _cancel_processor_bounded(processor_task, job_id)
                if interrupted:
                    raise asyncio.CancelledError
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
            processor_stopped, _ = await _cancel_processor_bounded(processor_task, job_id)
            if processor_stopped:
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
            else:
                # The orphan may still consume CPU/network resources or call a
                # provider. Keep renewing its lease so another worker cannot
                # start the same job while the old processor is still alive.
                settler = asyncio.create_task(
                    _settle_orphaned_processor(
                        processor_task, heartbeat_task, job_id,
                        self.worker_id, claim_id,
                    ),
                    name=f"monster-orphan-settler-{job_id}",
                )
                _ORPHANED_PROCESSOR_SETTLERS.add(settler)
                settler.add_done_callback(_discard_orphaned_settler)
                heartbeat_transferred = True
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
            if not heartbeat_transferred:
                heartbeat_task.cancel()
                await asyncio.gather(heartbeat_task, return_exceptions=True)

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

