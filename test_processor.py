import asyncio
import tempfile
from pathlib import Path
import engines.processor as processor

captured_generation = {}

async def fake_generate_video(**kwargs):
    captured_generation.update(kwargs)
    output = Path(kwargs["output_path"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(b"SIMULATED_MP4")
    return str(output)

async def main():
    original = processor.generate_video if hasattr(processor, "generate_video") else None

    import engines.agnes_engine as agnes
    old_generate = agnes.generate_video
    agnes.generate_video = fake_generate_video

    try:
        with tempfile.TemporaryDirectory() as folder:
            processor.OUTPUT_DIR = Path(folder)
            result = await processor.process_video_job({
                "id": "TEST123",
                "prompt": "Simulierter roter Sportwagen im Querformat 16:9",
                "input_path": "",
            })
            assert captured_generation["seconds"] == 12
            assert captured_generation["aspect_ratio"] == "16:9"
            assert captured_generation["size"] == "720P"
            print("ERGEBNIS:", result)
            print("DATEI EXISTIERT:", Path(result).is_file())
            print("DATEIGRÖSSE:", Path(result).stat().st_size)
            print("PROCESSOR-SIMULATION BESTANDEN")
    finally:
        agnes.generate_video = old_generate

asyncio.run(main())
