import asyncio
import tempfile
from unittest.mock import AsyncMock, patch
from pathlib import Path
from engines import database
from engines.delivery_worker import DeliveryWorker

async def main():
    old_db = database.DB_PATH
    try:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            database.DB_PATH = folder / "test.sqlite3"
            database.initialize()

            job_id = database.create_job(123456, "Delivery Simulation")
            job = database.claim_next_job("TEST_WORKER")

            video = folder / "video.mp4"
            video.write_bytes(b"SIMULATED_MP4")

            database.update_job(
                job_id=job_id,
                worker_id="TEST_WORKER",
                output_path=str(video),
                claim_id=job["worker_claim_id"],
            )

            received = []

            async def fake_sender(job):
                received.append(job["id"])

            worker = DeliveryWorker(fake_sender)
            delivery_job = database.claim_next_delivery(worker.worker_id)
            # This simulation uses a synthetic non-MP4 byte fixture.
            with patch(
                "engines.delivery_worker._verify_render_decode",
                new=AsyncMock(),
            ):
                await worker._deliver(delivery_job)

            result = database.get_job(job_id)
            print("VERSANDSTATUS:", result["delivery_status"])
            print("FAKE-SENDER AUFGERUFEN:", received == [job_id])
            print("WORKER-TEST BESTANDEN")

            assert result["delivery_status"] == "sent"
            assert received == [job_id]
            assert video.exists(), "Originalvideo muss bis zur Retention erhalten bleiben"
    finally:
        database.DB_PATH = old_db

asyncio.run(main())
