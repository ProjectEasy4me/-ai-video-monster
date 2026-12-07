from __future__ import annotations

import asyncio
import math
import os
import stat
from pathlib import Path
from typing import Any

from engines.video_engine import _terminate_subprocess

MODEL_INPUT = 320
MAX_FRAMES = 8
MAX_MODEL_BYTES = 512 * 1024 * 1024
FRAME_BYTES = MODEL_INPUT * MODEL_INPUT * 3
MAX_DETECTIONS = 20
DEFAULT_CONFIDENCE = 0.35
COCO_CLASSES = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
)
VEHICLE_IDS = {2, 3, 5, 7}


def _category(class_id: int) -> str:
    if class_id == 0:
        return "person"
    if class_id in VEHICLE_IDS:
        return "vehicle"
    return "object"


def _decode_yolov8(output: Any, *, confidence: float = DEFAULT_CONFIDENCE) -> list[dict[str, Any]]:
    """Decode a single-image YOLOv8 COCO-80 output tensor (no objectness column)."""
    try:
        shape = tuple(int(value) for value in output.shape)
    except (AttributeError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Das lokale Modell lieferte keinen gültigen Tensor.") from exc
    if len(shape) == 3 and shape[0] == 1 and shape[1] == 84:
        matrix = output[0].T
    elif len(shape) == 3 and shape[0] == 1 and shape[2] == 84:
        matrix = output[0]
    else:
        raise ValueError("Erwartet wird ein YOLOv8-COCO-80-Modell mit 84 Ausgabewerten.")
    if matrix.shape[0] > 10000:
        raise ValueError("Die Modellausgabe überschreitet das Kandidatenlimit.")

    candidates: list[dict[str, Any]] = []
    for row in matrix:
        values = [float(value) for value in row]
        if len(values) != 84 or not all(math.isfinite(value) for value in values):
            continue
        class_scores = values[4:]
        class_id = max(range(80), key=class_scores.__getitem__)
        score = class_scores[class_id]
        if not confidence <= score <= 1.0:
            continue
        center_x, center_y, width, height = values[:4]
        if width <= 0 or height <= 0:
            continue
        left = max(0.0, min(1.0, (center_x - width / 2) / MODEL_INPUT))
        top = max(0.0, min(1.0, (center_y - height / 2) / MODEL_INPUT))
        right = max(0.0, min(1.0, (center_x + width / 2) / MODEL_INPUT))
        bottom = max(0.0, min(1.0, (center_y + height / 2) / MODEL_INPUT))
        if right <= left or bottom <= top:
            continue
        area = (right - left) * (bottom - top)
        center_distance = math.sqrt((left + right - 1) ** 2 + (top + bottom - 1) ** 2) / math.sqrt(2)
        centrality = max(0.0, 1.0 - center_distance)
        composition = min(1.0, max(0.0, score * 0.55 + centrality * 0.25 + min(1.0, area * 2.0) * 0.20))
        candidates.append({
            "label": COCO_CLASSES[class_id],
            "category": _category(class_id),
            "confidence": round(score, 3),
            "box": [round(left, 4), round(top, 4), round(right, 4), round(bottom, 4)],
            "composition_score": round(composition, 3),
        })
    candidates.sort(key=lambda item: item["confidence"], reverse=True)
    return _nms(candidates)[:MAX_DETECTIONS]


def _iou(first: dict[str, Any], second: dict[str, Any]) -> float:
    a, b = first["box"], second["box"]
    width = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    union = ((a[2] - a[0]) * (a[3] - a[1])
             + (b[2] - b[0]) * (b[3] - b[1]) - intersection)
    return intersection / union if union > 0 else 0.0


def _nms(candidates: list[dict[str, Any]], threshold: float = 0.45) -> list[dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    for candidate in candidates:
        if all(candidate["label"] != prior["label"] or _iou(candidate, prior) <= threshold
               for prior in kept):
            kept.append(candidate)
        if len(kept) >= MAX_DETECTIONS:
            break
    return kept


def _scene_vision_scores(
    segments: list[dict[str, float | int]],
    samples: list[dict[str, Any]],
) -> dict[int, dict[str, Any]]:
    """Aggregate detections and composition proxies within each source scene."""
    result: dict[int, dict[str, Any]] = {}
    for segment in segments:
        start, end = float(segment["start_seconds"]), float(segment["end_seconds"])
        matching = [sample for sample in samples
                    if start <= sample["timestamp_seconds"] < end]
        if not matching:
            continue
        scores = [float(sample["composition_score"]) for sample in matching]
        categories = {"person": 0, "vehicle": 0, "object": 0}
        labels: set[str] = set()
        for sample in matching:
            for detection in sample["detections"]:
                category = detection["category"]
                categories[category] += 1
                labels.add(detection["label"])
        result[int(segment["index"])] = {
            "score": round(sum(scores) / len(scores), 3),
            "categories": categories,
            "labels": sorted(labels)[:12],
            "sample_count": len(matching),
        }
    return result


async def _extract_frames(input_path: Path, duration: float, timeout: float) -> bytes:
    """Extract at most eight 320x320 RGB frames; raw output is capped below 2.5 MiB."""
    rate = MAX_FRAMES / duration
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(input_path),
        "-vf", f"fps={rate:.10f},scale={MODEL_INPUT}:{MODEL_INPUT}:force_original_aspect_ratio=decrease,"
               f"pad={MODEL_INPUT}:{MODEL_INPUT}:(ow-iw)/2:(oh-ih)/2,format=rgb24",
        "-an", "-sn", "-dn", "-frames:v", str(MAX_FRAMES),
        "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ]
    process = await asyncio.create_subprocess_exec(
        *command, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        await _terminate_subprocess(process)
        raise RuntimeError("Zeitlimit für lokale Objekterkennung überschritten.")
    except asyncio.CancelledError:
        await _terminate_subprocess(process)
        raise
    if process.returncode != 0:
        detail = stderr.decode("utf-8", errors="replace")[-1000:] if stderr else ""
        raise RuntimeError(detail or "FFmpeg konnte keine Analysebilder extrahieren.")
    if len(stdout) > FRAME_BYTES * MAX_FRAMES or len(stdout) % FRAME_BYTES:
        raise RuntimeError("FFmpeg lieferte eine ungültige oder zu große Bildmenge.")
    if not stdout:
        raise RuntimeError("Für die lokale Objekterkennung wurden keine Bilder extrahiert.")
    return stdout


def _load_session(model_path: Path, cpu_threads: int):
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError("ONNX Runtime ist nicht installiert.") from exc
    options = ort.SessionOptions()
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    options.intra_op_num_threads = cpu_threads
    options.inter_op_num_threads = 1
    options.enable_mem_pattern = False
    options.enable_cpu_mem_arena = False
    session = ort.InferenceSession(
        str(model_path), sess_options=options, providers=["CPUExecutionProvider"],
    )
    providers = session.get_providers()
    if "CPUExecutionProvider" not in providers:
        raise RuntimeError("ONNX Runtime stellt keinen CPU-Provider bereit.")
    inputs = session.get_inputs()
    if len(inputs) != 1:
        raise ValueError("Das lokale Modell muss genau einen Bildeingang besitzen.")
    shape = inputs[0].shape
    if len(shape) != 4 or shape[1:] != [3, MODEL_INPUT, MODEL_INPUT]:
        raise ValueError("Das lokale Modell muss RGB-Bilder mit 320x320 Pixeln erwarten.")
    outputs = session.get_outputs()
    if len(outputs) != 1:
        raise ValueError("Das lokale Modell muss genau einen YOLO-Ausgang besitzen.")
    return session, inputs[0].name, outputs[0].name


def _infer_frames(raw_frames: bytes, duration: float, session: Any,
                  input_name: str, output_name: str) -> list[dict[str, Any]]:
    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("NumPy für die lokale Modellinferenz fehlt.") from exc
    samples: list[dict[str, Any]] = []
    count = len(raw_frames) // FRAME_BYTES
    for index in range(count):
        frame = np.frombuffer(
            raw_frames, dtype=np.uint8, count=FRAME_BYTES, offset=index * FRAME_BYTES,
        ).reshape(MODEL_INPUT, MODEL_INPUT, 3)
        tensor = np.ascontiguousarray(frame.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
        output = session.run([output_name], {input_name: tensor})[0]
        detections = _decode_yolov8(output)
        composition = max((item["composition_score"] for item in detections), default=0.0)
        samples.append({
            "timestamp_seconds": round(index * duration / MAX_FRAMES, 3),
            "detections": detections,
            "composition_score": composition,
        })
    return samples


async def analyze_local_objects(
    input_path: str | Path, duration: float,
) -> dict[str, Any]:
    """Run optional local YOLOv8-COCO ONNX inference, or return an explicit fallback status."""
    configured = os.environ.get("MONSTER_VISION_MODEL", "").strip()
    if not configured:
        return {"status": "disabled", "samples": [], "scene_scores": {}}
    raw_model = Path(configured).expanduser()
    if raw_model.is_symlink():
        raise ValueError("Das lokale Vision-Modell darf kein symbolischer Link sein.")
    try:
        mode = raw_model.lstat().st_mode
    except FileNotFoundError as exc:
        raise ValueError("Das konfigurierte lokale Vision-Modell wurde nicht gefunden.") from exc
    if not stat.S_ISREG(mode):
        raise ValueError("Das lokale Vision-Modell muss eine reguläre Datei sein.")
    model = raw_model.resolve()
    if model.stat().st_size <= 0 or model.stat().st_size > MAX_MODEL_BYTES:
        raise ValueError("Das lokale Vision-Modell muss zwischen 1 Byte und 512 MiB groß sein.")
    raw_threads = os.environ.get("MONSTER_VISION_CPU_THREADS", "1")
    if raw_threads not in ("1", "2"):
        raise ValueError("MONSTER_VISION_CPU_THREADS darf nur 1 oder 2 sein.")
    if isinstance(duration, bool) or not isinstance(duration, (int, float)) or not math.isfinite(duration) or not 0 < duration <= 600:
        raise ValueError("Die Videodauer für die lokale Objekterkennung ist ungültig.")
    frames = await _extract_frames(Path(input_path), float(duration), timeout=120.0)
    session, input_name, output_name = _load_session(model, int(raw_threads))
    samples = await asyncio.to_thread(
        _infer_frames, frames, float(duration), session, input_name, output_name,
    )
    return {"status": "onnx_yolov8_coco", "samples": samples}
