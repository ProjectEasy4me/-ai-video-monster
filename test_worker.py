import asyncio
import tempfile
from pathlib import Path
from engines import database
from engines.worker import Worker
from engines.errors import PermanentJobError

async def main():
    old_db = database.DB_PATH
    try:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            database.DB_PATH = folder / "test.sqlite3"
            database.initialize()
            input_video = folder / "input.mp4"
            input_video.write_bytes(b"SIMULATED_INPUT_MP4")
            job_id = database.create_job(
                123456,
                "Worker Simulation",
                input_path=str(input_video),
            )
            job = database.claim_next_job("TEST_WORKER")
            async def fake(job):
                p = folder / "test.mp4"
                p.write_bytes(b"SIMULATED_MP4")
                return str(p)
            worker = Worker(fake, "TEST_WORKER")
            await worker._process_job(job)
            result = database.get_job(job_id)
            print("STATUS:", result["status"])
            print("VERSAND:", result["delivery_status"])
            print("DATEI:", Path(result["output_path"]).is_file())
            assert result["status"] == "completed"
            assert result["delivery_status"] == "pending"
            assert input_video.is_file(), "Input muss bis zur Retention-Bereinigung erhalten bleiben"
            permanent_id = database.create_job(
                123456,
                "Permanent configuration error",
            )
            permanent_job = database.claim_next_job("TEST_WORKER")

            async def permanent_failure(_job):
                raise PermanentJobError("AGNES_API_KEY fehlt")

            permanent_worker = Worker(permanent_failure, "TEST_WORKER")
            await permanent_worker._process_job(permanent_job)
            permanent_result = database.get_job(permanent_id)
            assert permanent_result["status"] == "failed"
            assert permanent_result["attempts"] == 1
            assert "AGNES_API_KEY" in permanent_result["error"]
            print("PERMANENTER FEHLER OHNE RETRY BESTANDEN")
            transient_id = database.create_job(
                123456,
                "Temporary provider error",
            )
            transient_job = database.claim_next_job("TEST_WORKER")

            async def temporary_failure(_job):
                raise RuntimeError("Vorübergehender Providerfehler")

            transient_worker = Worker(temporary_failure, "TEST_WORKER")
            await transient_worker._process_job(transient_job)
            transient_result = database.get_job(transient_id)
            assert transient_result["status"] == "queued"
            assert transient_result["attempts"] == 1
            print("VORUEBERGEHENDER FEHLER WIRD ERNEUT VERSUCHT")

            print("WORKER-SIMULATION BESTANDEN")
    finally:
        database.DB_PATH = old_db

asyncio.run(main())
