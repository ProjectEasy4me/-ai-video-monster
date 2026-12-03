import asyncio
import os
import tempfile
from pathlib import Path
import engines.processor as processor
from engines.errors import PermanentJobError

captured_generation = {}

async def fake_generate_video(**kwargs):
    captured_generation.update(kwargs)
    output = Path(kwargs["output_path"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(b"SIMULATED_MP4")
    return str(output)

async def verify_missing_api_key_fails_without_retries():
    old_api_key = os.environ.pop("AGNES_API_KEY", None)
    try:
        try:
            await processor.process_video_job({
                "id": "MISSING-KEY",
                "prompt": "Testvideo",
                "input_path": "",
            })
        except PermanentJobError as exc:
            assert "AGNES_API_KEY" in str(exc)
        else:
            raise AssertionError("Fehlender API-Key wurde nicht erkannt")
    finally:
        if old_api_key is not None:
            os.environ["AGNES_API_KEY"] = old_api_key


async def main():
    await verify_missing_api_key_fails_without_retries()
    original = processor.generate_video if hasattr(processor, "generate_video") else None

    import engines.agnes_engine as agnes
    old_generate = agnes.generate_video
    old_api_key = os.environ.get('AGNES_API_KEY')
    os.environ['AGNES_API_KEY'] = 'test-key-for-mocked-generation'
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

            async def fake_success_without_artifact(**kwargs):
                return str(kwargs["output_path"])

            agnes.generate_video = fake_success_without_artifact
            try:
                await processor.process_video_job({
                    "id": "MISSING-ARTIFACT",
                    "prompt": "Simulierter roter Sportwagen im Querformat 16:9",
                    "input_path": "",
                })
            except RuntimeError as exc:
                assert "Videodatei fehlt oder ist leer" in str(exc)
            else:
                raise AssertionError("Fehlendes Agnes-Artefakt wurde akzeptiert")
            assert len(list(Path(folder).glob("*.mp4"))) == 1
            print("AGNES-ARTEFAKTVALIDIERUNG BESTANDEN")
            print("PROCESSOR-SIMULATION BESTANDEN")
    finally:
        agnes.generate_video = old_generate
        if old_api_key is None:
            os.environ.pop('AGNES_API_KEY', None)
        else:
            os.environ['AGNES_API_KEY'] = old_api_key

asyncio.run(main())
