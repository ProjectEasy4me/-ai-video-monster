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


async def verify_external_generation_is_opt_in():
    old_api_key = os.environ.get("AGNES_API_KEY")
    old_allow_paid = os.environ.pop("AGNES_ALLOW_PAID", None)
    os.environ["AGNES_API_KEY"] = "test-key-not-used"
    try:
        try:
            await processor.process_video_job({
                "id": "COST-GUARD",
                "prompt": "Testvideo",
                "input_path": "",
            })
        except PermanentJobError as exc:
            assert "Kostenschutz" in str(exc)
            assert "AGNES_ALLOW_PAID=true" in str(exc)
        else:
            raise AssertionError("Externe Generierung war ohne Freigabe möglich")
    finally:
        if old_api_key is None:
            os.environ.pop("AGNES_API_KEY", None)
        else:
            os.environ["AGNES_API_KEY"] = old_api_key
        if old_allow_paid is not None:
            os.environ["AGNES_ALLOW_PAID"] = old_allow_paid


async def main():
    await verify_missing_api_key_fails_without_retries()
    await verify_external_generation_is_opt_in()
    original = processor.generate_video if hasattr(processor, "generate_video") else None

    import engines.agnes_engine as agnes
    old_generate = agnes.generate_video
    old_api_key = os.environ.get('AGNES_API_KEY')
    os.environ['AGNES_API_KEY'] = 'test-key-for-mocked-generation'
    old_allow_paid = os.environ.get('AGNES_ALLOW_PAID')
    os.environ['AGNES_ALLOW_PAID'] = 'true'
    agnes.generate_video = fake_generate_video

    try:
        original_probe = processor.probe_video
        async def fake_probe_video(_path):
            return {
                "streams": [{"codec_type": "video", "width": 1280, "height": 720}],
                "format": {"duration": "12.0", "format_name": "mp4"},
            }
        processor.probe_video = fake_probe_video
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
            except PermanentJobError as exc:
                assert "Videodatei fehlt, ist leer oder kein reguläres Artefakt" in str(exc)
            else:
                raise AssertionError("Fehlendes Agnes-Artefakt wurde akzeptiert")
            assert len(list(Path(folder).glob("*.mp4"))) == 1

            async def fake_file_without_video(**kwargs):
                output = Path(kwargs["output_path"])
                output.write_bytes(b"not a video")
                return str(output)

            agnes.generate_video = fake_file_without_video
            async def probe_without_video(_path):
                return {"streams": [], "format": {"duration": "5", "format_name": "mp4"}}
            processor.probe_video = probe_without_video
            try:
                await processor.process_video_job({
                    "id": "NO-VIDEO-STREAM",
                    "prompt": "Simulierter roter Sportwagen im Querformat 16:9",
                    "input_path": "",
                })
            except PermanentJobError as exc:
                assert "ohne gültigen Videostream" in str(exc)
            else:
                raise AssertionError("Agnes-Artefakt ohne Videostream wurde akzeptiert")
            assert len(list(Path(folder).glob("*.mp4"))) == 1
            print("AGNES-ARTEFAKTVALIDIERUNG BESTANDEN")
            print("PROCESSOR-SIMULATION BESTANDEN")
    finally:
        processor.probe_video = original_probe
        agnes.generate_video = old_generate
        if old_api_key is None:
            os.environ.pop('AGNES_API_KEY', None)
        else:
            os.environ['AGNES_API_KEY'] = old_api_key
        if old_allow_paid is None:
            os.environ.pop('AGNES_ALLOW_PAID', None)
        else:
            os.environ['AGNES_ALLOW_PAID'] = old_allow_paid

asyncio.run(main())
