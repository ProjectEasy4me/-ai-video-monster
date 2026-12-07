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
        tracks: dict[str, dict[str, Any]] = {}
        for sample in matching:
            for detection in sample["detections"]:
                track_id = detection.get("track_id")
                if not isinstance(track_id, str):
                    continue
                item = tracks.setdefault(track_id, {
                    "track_id": track_id, "label": detection["label"],
                    "category": detection["category"], "sample_count": 0,
                })
                item["sample_count"] += 1
        result[int(segment["index"])] = {
            "score": round(sum(scores) / len(scores), 3),
            "categories": categories,
            "labels": sorted(labels)[:12],
            "sample_count": len(matching),
            "tracks": sorted(tracks.values(), key=lambda item: item["track_id"])[:MAX_DETECTIONS],
        }
    return result


# Tracking is deliberately conservative: IDs are temporary within one video only.
MAX_TRACKS = 40
MAX_TRACK_GAP_SECONDS = 120.0
TRACK_MATCH_SCORE = 0.52
CUT_MATCH_SCORE = 0.86


def _box_geometry(box: list[float]) -> tuple[float, float, float]:
    width = max(0.0, box[2] - box[0])
    height = max(0.0, box[3] - box[1])
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2, width * height)


def _track_score(previous: dict[str, Any], detection: dict[str, Any], *,
                 across_cut: bool) -> float | None:
    if previous["label"] != detection["label"]:
        return None
    old_box, new_box = previous["box"], detection["box"]
    overlap = _iou({"box": old_box}, {"box": new_box})
    old_x, old_y, old_area = _box_geometry(old_box)
    new_x, new_y, new_area = _box_geometry(new_box)
    if old_area <= 0 or new_area <= 0:
        return None
    center_distance = math.hypot(old_x - new_x, old_y - new_y)
    area_ratio = min(old_area, new_area) / max(old_area, new_area)
    if across_cut:
        # A cut changes viewpoint; only near-identical geometry is safe enough.
        if overlap < 0.55 or center_distance > 0.06 or area_ratio < 0.70:
            return None
        return 0.70 * overlap + 0.20 * (1.0 - center_distance / 0.06) + 0.10 * area_ratio
    if overlap < 0.10 and (center_distance > 0.08 or area_ratio < 0.50):
        return None
    return 0.65 * overlap + 0.25 * max(0.0, 1.0 - center_distance / 0.16) + 0.10 * area_ratio


def _track_detections(
    samples: list[dict[str, Any]],
    scene_changes: list[float] | None = None,
) -> list[dict[str, Any]]:
    """Attach bounded per-video temporary IDs; ambiguous matches start a new track."""
    if not isinstance(samples, list) or len(samples) > MAX_FRAMES:
        raise ValueError("Die Tracking-Bildmenge überschreitet das Limit.")
    cuts = [] if scene_changes is None else scene_changes
    if not isinstance(cuts, list) or len(cuts) > 100:
        raise ValueError("Die Tracking-Szenenwechsel sind ungültig.")
    checked_cuts: list[float] = []
    previous_cut = -1.0
    for value in cuts:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("Ein Tracking-Szenenwechsel ist ungültig.")
        value = float(value)
        if not math.isfinite(value) or value <= previous_cut:
            raise ValueError("Tracking-Szenenwechsel müssen endlich und aufsteigend sein.")
        checked_cuts.append(value)
        previous_cut = value

    ordered = sorted(samples, key=lambda item: float(item.get("timestamp_seconds", -1)))
    timestamps = [float(item.get("timestamp_seconds", -1)) for item in ordered]
    if any(not math.isfinite(value) or value < 0 for value in timestamps):
        raise ValueError("Ein Tracking-Zeitstempel ist ungültig.")
    if any(right <= left for left, right in zip(timestamps, timestamps[1:])):
        raise ValueError("Tracking-Zeitstempel müssen eindeutig und aufsteigend sein.")
    gaps = [right - left for left, right in zip(timestamps, timestamps[1:])]
    sample_gap = sorted(gaps)[len(gaps) // 2] if gaps else 1.0
    max_gap = min(MAX_TRACK_GAP_SECONDS, max(2.0, sample_gap * 1.75))

    active: list[dict[str, Any]] = []
    next_id = 1
    output: list[dict[str, Any]] = []
    for sample in ordered:
        timestamp = float(sample["timestamp_seconds"])
        scene_number = sum(1 for cut in checked_cuts if cut <= timestamp)
        detections = sample.get("detections", [])
        if not isinstance(detections, list) or len(detections) > MAX_DETECTIONS:
            raise ValueError("Die Tracking-Trefferliste ist ungültig.")
        active = [track for track in active
                  if timestamp - track["last_timestamp"] <= max_gap]
        candidates: list[tuple[float, int, int]] = []
        for detection_index, detection in enumerate(detections):
            if (not isinstance(detection, dict)
                    or not isinstance(detection.get("label"), str)
                    or not isinstance(detection.get("box"), list)
                    or len(detection["box"]) != 4):
                raise ValueError("Ein Tracking-Treffer enthält ungültige Geometrie.")
            box = detection["box"]
            if any(isinstance(v, bool) or not isinstance(v, (int, float))
                   or not math.isfinite(v) for v in box):
                raise ValueError("Eine Tracking-Box enthält ungültige Koordinaten.")
            if not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1):
                raise ValueError("Eine Tracking-Box liegt außerhalb des Bildes.")
            for track_index, track in enumerate(active):
                gap = timestamp - track["last_timestamp"]
                if gap < 0 or gap > max_gap:
                    continue
                across_cut = scene_number != track["scene_number"]
                score = _track_score(track, detection, across_cut=across_cut)
                threshold = CUT_MATCH_SCORE if across_cut else TRACK_MATCH_SCORE
                if score is not None and score >= threshold:
                    candidates.append((score, detection_index, track_index))

        # Reject near-ties for either side instead of guessing an identity.
        ranked_by_detection: dict[int, list[tuple[float, int]]] = {}
        ranked_by_track: dict[int, list[tuple[float, int]]] = {}
        for score, detection_index, track_index in candidates:
            ranked_by_detection.setdefault(detection_index, []).append((score, track_index))
            ranked_by_track.setdefault(track_index, []).append((score, detection_index))
        safe_pairs: list[tuple[float, int, int]] = []
        for score, detection_index, track_index in candidates:
            det_rank = sorted(ranked_by_detection[detection_index], reverse=True)
            track_rank = sorted(ranked_by_track[track_index], reverse=True)
            det_clear = len(det_rank) == 1 or det_rank[0][0] - det_rank[1][0] >= 0.08
            track_clear = len(track_rank) == 1 or track_rank[0][0] - track_rank[1][0] >= 0.08
            if det_clear and track_clear:
                safe_pairs.append((score, detection_index, track_index))
        used_detections: set[int] = set()
        used_tracks: set[int] = set()
        assignments: dict[int, int] = {}
        for _score, detection_index, track_index in sorted(safe_pairs, reverse=True):
            if detection_index not in used_detections and track_index not in used_tracks:
                assignments[detection_index] = track_index
                used_detections.add(detection_index)
                used_tracks.add(track_index)

        tracked_detections: list[dict[str, Any]] = []
        for detection_index, detection in enumerate(detections):
            item = dict(detection)
            if detection_index in assignments:
                track = active[assignments[detection_index]]
                item["track_id"] = track["track_id"]
                track.update(box=list(detection["box"]), last_timestamp=timestamp,
                             scene_number=scene_number,
                             observations=track["observations"] + 1)
            elif len(active) < MAX_TRACKS:
                track_id = f"obj-{next_id:03d}"
                next_id += 1
                item["track_id"] = track_id
                active.append({
                    "track_id": track_id, "label": detection["label"],
                    "box": list(detection["box"]), "last_timestamp": timestamp,
                    "scene_number": scene_number, "observations": 1,
                })
            else:
                item["track_id"] = None
            tracked_detections.append(item)
        output.append({**sample, "detections": tracked_detections})
    return output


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
                  input_name: str, output_name: str,
                  scene_changes: list[float] | None = None) -> list[dict[str, Any]]:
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
    return _track_detections(samples, scene_changes)


async def analyze_local_objects(
    input_path: str | Path, duration: float,
    scene_changes: list[float] | None = None,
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
        scene_changes,
    )
    tracked_ids = {detection["track_id"] for sample in samples
                   for detection in sample["detections"]
                   if isinstance(detection.get("track_id"), str)}
    return {"status": "onnx_yolov8_coco", "samples": samples,
            "tracking": "conservative_iou", "track_count": len(tracked_ids)}
