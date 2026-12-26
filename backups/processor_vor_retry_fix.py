from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import Any

from engines.video_engine import render_video
from engines.prompt_engine import parse_prompt

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "videos" / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


async def process_video_job(job: dict[str, Any]) -> str:
    job_id = str(job["id"])
    input_path = Path(job["input_path"]).resolve()

    if not input_path.is_file():
        raise FileNotFoundError(f"Eingabevideo nicht gefunden: {input_path}")

    prompt = str(job.get("prompt", "")).strip()

    if not prompt:
        raise ValueError("Der Bearbeitungsauftrag ist leer.")

    options = parse_prompt(prompt)

    logger.info(
        "Prompt %s: Status=%s erkannt=%s nicht_verfügbar=%s",
        job_id,
        options["status"],
        options["recognized"],
        options["unsupported"],
    )

    if options["status"] in ("empty", "unrecognized", "unsupported"):
        raise ValueError(
            "Keine ausführbare Bearbeitung erkannt. "
            f"Nicht verfügbare Funktionen: {', '.join(options['unsupported']) or 'keine'}"
        )

    if options["unsupported"]:
        raise ValueError(
            "Der Auftrag enthält nicht verfügbare KI-Funktionen: "
            + ", ".join(options["unsupported"])
            + ". Es wurde kein unvollständiges Video erstellt."
        )

    if not options["recognized"]:
        raise ValueError("Es wurde keine ausführbare Bearbeitung erkannt.")

    output_path = OUTPUT_DIR / f"{uuid.uuid4().hex}.mp4"

    result = await render_video(
        input_path=input_path,
        output_path=output_path,
        width=1080,
        height=1920,
        fps=30,
        crf=19,
        video_filters=options["video_filters"],
        audio_filters=options["audio_filters"],
        speed=options["speed"],
        remove_audio=options["remove_audio"],
    )

    if not result.get("success"):
        raise RuntimeError(result.get("error", "Videoverarbeitung fehlgeschlagen"))

    return str(output_path)
