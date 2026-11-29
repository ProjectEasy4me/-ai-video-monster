import asyncio
import tempfile
from pathlib import Path
from engines import database
from engines.worker import Worker

async def main():
    old_db = database.DB_PATH
    try:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            database.DB_PATH = folder / "test.sqlite3"
            database.initialize()
            job_id = database.create_job(123456, "Worker Simulation")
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
            print("WORKER-SIMULATION BESTANDEN")
    finally:
        database.DB_PATH = old_db

asyncio.run(main())
