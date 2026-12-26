from __future__ import annotations

import asyncio
import logging
import os
import socket
import uuid
from pathlib import Path
from typing import Callable, Awaitable

from engines import database

logger = logging.getLogger(__name__)

Sender = Callable[[dict], Awaitable[None]]
HEARTBEAT_INTERVAL = 20
IDLE_INTERVAL = 3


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

        self.running = True
        database.recover_stale_deliveries(120)
        logger.info("Versand-Worker gestartet: %s", self.worker_id)

        try:
            while not self._stop_event.is_set():
                job = database.claim_next_delivery(self.worker_id)

                if job is None:
                    try:
                        await asyncio.wait_for(
                            self._stop_event.wait(),
                            timeout=IDLE_INTERVAL,
                        )
                    except asyncio.TimeoutError:
                        pass
                    continue

                await self._deliver(job)
        finally:
            self.running = False
            logger.info("Versand-Worker beendet")

    async def _deliver(self, job: dict):
        job_id = job["id"]
        heartbeat = asyncio.create_task(
            self._heartbeat_loop(job_id)
        )
        sent = False

        try:
            output = Path(job["output_path"])
            if not output.is_file():
                raise FileNotFoundError(str(output))

            await self.sender(job)
            sent = True

            database.finish_delivery(job_id, self.worker_id)
            logger.info("Video versendet: %s", job_id)

            try:
                output.unlink(missing_ok=True)
            except OSError:
                logger.warning(
                    "Ausgabedatei konnte nicht gelöscht werden: %s",
                    output,
                )

        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception("Versand fehlgeschlagen: %s", job_id)

            if not sent:
                try:
                    database.fail_delivery(
                        job_id,
                        self.worker_id,
                        f"{type(exc).__name__}: {exc}",
                        60,
                    )
                except Exception:
                    logger.exception(
                        "Versandstatus konnte nicht aktualisiert werden"
                    )
            else:
                logger.error(
                    "Telegram-Versand war erfolgreich, "
                    "aber Abschluss konnte nicht gespeichert werden. "
                    "Manuelle Prüfung erforderlich: %s",
                    job_id,
                )
        finally:
            heartbeat.cancel()
            try:
                await heartbeat
            except asyncio.CancelledError:
                pass

    async def _heartbeat_loop(self, job_id: str):
        while True:
            await asyncio.sleep(HEARTBEAT_INTERVAL)
            try:
                database.heartbeat_delivery(
                    job_id,
                    self.worker_id,
                )
            except database.WorkerOwnershipError:
                logger.warning(
                    "Versand-Worker verlor Zuständigkeit: %s",
                    job_id,
                )
                return

    def stop(self):
        self._stop_event.set()
