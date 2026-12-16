from __future__ import annotations

import asyncio
import math
import os
import stat
import unicodedata
from pathlib import Path
from typing import Any

from engines.ffmpeg_resources import ffmpeg_process_slot
from engines.video_engine import _terminate_subprocess

MODEL_INPUT = 320
MAX_FRAMES = 8
MAX_MODEL_BYTES = 512 * 1024 * 1024
FRAME_BYTES = MODEL_INPUT * MODEL_INPUT * 3
MAX_DETECTIONS = 20
MAX_RAW_CANDIDATES = 10_000
MAX_SCENE_SEGMENTS = 10_000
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
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        raise ValueError("Die Detektions-Konfidenz muss endlich zwischen 0 und 1 liegen.")
    try:
        confidence = float(confidence)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError("Die Detektions-Konfidenz muss endlich zwischen 0 und 1 liegen.") from exc
    if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
        raise ValueError("Die Detektions-Konfidenz muss endlich zwischen 0 und 1 liegen.")
    try:
        raw_shape = tuple(output.shape)
        if len(raw_shape) != 3 or len(raw_shape) > 3:
            raise ValueError("unexpected tensor rank")
        shape_values = []
        for value in raw_shape:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("invalid tensor dimension type")
            numeric = float(value)
            if not math.isfinite(numeric) or not numeric.is_integer() or numeric <= 0:
                raise ValueError("invalid tensor dimension")
            shape_values.append(int(numeric))
        shape = tuple(shape_values)
    except (AttributeError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            "Das lokale Modell lieferte keinen gültigen Tensor mit YOLOv8-COCO-80-Dimensionen."
        ) from exc
    if len(shape) == 3 and shape[0] == 1 and shape[1] == 84:
        sample = output[0]
        expected_candidates = shape[2]
        # NumPy/ONNX matrices expose .T, but light-weight adapters and test
        # doubles may already provide an N×84 view. Prefer the transpose only
        # when its reported shape satisfies the decoder contract.
        try:
            transposed = sample.T
            transposed_shape = tuple(transposed.shape)
        except (AttributeError, TypeError, ValueError):
            transposed, transposed_shape = None, ()
        if transposed is not None and transposed_shape == (expected_candidates, 84):
            matrix = transposed
        elif tuple(getattr(sample, "shape", ())) == (expected_candidates, 84):
            matrix = sample
        else:
            raise ValueError("Die YOLO-Ausgabe kann nicht sicher in N×84 dekodiert werden.")
    elif len(shape) == 3 and shape[0] == 1 and shape[2] == 84:
        matrix = output[0]
    else:
        raise ValueError("Erwartet wird ein YOLOv8-COCO-80-Modell mit 84 Ausgabewerten.")
    try:
        matrix_shape = tuple(matrix.shape)
        if (len(matrix_shape) != 2 or matrix_shape[1] != 84
                or isinstance(matrix_shape[0], bool)
                or not isinstance(matrix_shape[0], int)
                or matrix_shape[0] != (shape[2] if shape[1] == 84 else shape[1])):
            raise ValueError("inconsistent decoded matrix shape")
    except (AttributeError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Die dekodierte YOLO-Matrix muss konsistent N×84 sein.") from exc
    if matrix_shape[0] > 10000:
        raise ValueError("Die Modellausgabe überschreitet das Kandidatenlimit.")

    candidates: list[dict[str, Any]] = []
    for row in matrix:
        # Python bool is numeric for float(), but a boolean-valued tensor
        # adapter is malformed data, not a legitimate 0/1 model confidence.
        try:
            raw_values = list(row)
        except (TypeError, ValueError):
            continue
        if len(raw_values) != 84 or any(isinstance(value, bool) for value in raw_values):
            continue
        try:
            values = [float(value) for value in raw_values]
        except (OverflowError, TypeError, ValueError) as exc:
            raise ValueError("Die Modellausgabe enthält nicht konvertierbare Zahlenwerte.") from exc
        if not all(math.isfinite(value) for value in values):
            continue
        # Treat out-of-range class probabilities as invalid individually; a corrupt
        # high score must not mask another valid class in the same candidate row.
        class_scores = values[4:]
        valid_classes = [index for index, score in enumerate(class_scores)
                         if 0.0 <= score <= 1.0]
        if not valid_classes:
            continue
        class_id = max(valid_classes, key=class_scores.__getitem__)
        score = class_scores[class_id]
        if score < confidence:
            continue
        center_x, center_y, width, height = values[:4]
        # Guard against finite-but-corrupt model outputs (e.g. enormous boxes)
        # before clipping: clamping such values would otherwise turn them into
        # convincing full-frame detections and distort downstream scene scoring.
        if (width <= 0 or height <= 0
            or width > MODEL_INPUT or height > MODEL_INPUT
            or not 0.0 <= center_x <= MODEL_INPUT
            or not 0.0 <= center_y <= MODEL_INPUT):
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
            "confidence": score,  # preserve raw score until NMS
            "box": [round(left, 4), round(top, 4), round(right, 4), round(bottom, 4)],
            "composition_score": round(composition, 3),
        })
    decoded = _nms(candidates)[:MAX_DETECTIONS]
    # Confidence rounding is presentation-only; suppression used raw scores.
    for item in decoded:
        item["confidence"] = round(item["confidence"], 3)
    return decoded


def _iou(first: dict[str, Any], second: dict[str, Any]) -> float:
    a, b = first["box"], second["box"]
    # Disjoint axis-aligned boxes cannot overlap; avoid intersection/union
    # arithmetic (and its allocation) for the common separated-box case.
    if a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]:
        return 0.0
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    intersection = width * height
    union = ((a[2] - a[0]) * (a[3] - a[1])
             + (b[2] - b[0]) * (b[3] - b[1]) - intersection)
    return intersection / union if union > 0 else 0.0


def _nms(candidates: list[dict[str, Any]], threshold: float = 0.45) -> list[dict[str, Any]]:
    """Stable confidence-first class-aware NMS with defensive input validation."""
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise ValueError("Der NMS-IoU-Schwellwert muss endlich zwischen 0 und 1 liegen.")
    try:
        threshold = float(threshold)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError("Der NMS-IoU-Schwellwert muss endlich zwischen 0 und 1 liegen.") from exc
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("Der NMS-IoU-Schwellwert muss endlich zwischen 0 und 1 liegen.")

    if not isinstance(candidates, list):
        raise ValueError("NMS-Kandidaten müssen eine Liste sein.")
    if len(candidates) > MAX_RAW_CANDIDATES:
        raise ValueError("NMS überschreitet das Limit von 10.000 Rohkandidaten.")
    validated: list[tuple[int, dict[str, Any]]] = []
    for index, candidate in enumerate(candidates):
        if (not isinstance(candidate, dict) or not isinstance(candidate.get("label"), str)
                or not candidate["label"].strip() or len(candidate["label"]) > 64
                or any(unicodedata.category(char) in {"Cc", "Cf"} for char in candidate["label"])):
            continue
        box = candidate.get("box")
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            continue
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in box):
            continue
        raw_score = candidate.get("confidence")
        if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
            continue
        try:
            coordinates = tuple(float(value) for value in box)
            score = float(raw_score)
        except (OverflowError, TypeError, ValueError):
            continue
        if not all(math.isfinite(value) for value in coordinates) or not math.isfinite(score):
            continue
        left, top, right, bottom = coordinates
        if not (0.0 <= left < right <= 1.0 and 0.0 <= top < bottom <= 1.0
                and 0.0 <= score <= 1.0):
            continue
        normalized = dict(candidate)
        # NFC unifies composed/decomposed spellings for class identity.
        normalized["label"] = unicodedata.normalize("NFKC", candidate["label"]).strip()
        normalized["box"] = list(coordinates)
        normalized["confidence"] = score
        validated.append((index, normalized))

    # Canonical class/geometry/quality tie-break makes NMS invariant to
    # candidate row permutation, including exact-box duplicates. Confidence
    # remains unrounded here so quantized display scores cannot change winners.
    def tie_quality(candidate: dict[str, Any]) -> tuple[str, float]:
        category = candidate.get("category", "")
        if not isinstance(category, str):
            category = ""
        raw_composition = candidate.get("composition_score", 0.0)
        if isinstance(raw_composition, bool) or not isinstance(raw_composition, (int, float)):
            composition = 0.0
        else:
            try:
                composition = float(raw_composition)
            except (OverflowError, TypeError, ValueError):
                composition = 0.0
            if not math.isfinite(composition):
                composition = 0.0
        return category.casefold(), -composition

    validated.sort(key=lambda pair: (
        -pair[1]["confidence"], pair[1]["label"].casefold(),
        tuple(pair[1]["box"]), tie_quality(pair[1]),
    ))
    # Compare only against retained boxes of the same class. The former global
    # kept-list scan was quadratic across unrelated labels; bucketing preserves
    # the exact confidence/source ordering and class-aware suppression semantics.
    kept: list[dict[str, Any]] = []
    kept_by_label: dict[str, list[dict[str, Any]]] = {}
    for _, candidate in validated:
        same_class = kept_by_label.setdefault(unicodedata.normalize("NFKC", candidate["label"]).casefold(), [])
        if all(_iou(candidate, prior) <= threshold for prior in same_class):
            kept.append(candidate)
            same_class.append(candidate)
            if len(kept) >= MAX_DETECTIONS:
                break
    return kept

def _scene_vision_scores(
    segments: list[dict[str, float | int]],
    samples: list[dict[str, Any]],
) -> dict[int, dict[str, Any]]:
    """Aggregate measured composition, motion and association reliability per scene."""
    result: dict[int, dict[str, Any]] = {}
    if not isinstance(samples, list) or len(samples) > MAX_FRAMES:
        raise ValueError(f"Vision-Samples müssen eine Liste mit höchstens {MAX_FRAMES} Frames sein.")
    if not isinstance(segments, list) or len(segments) > MAX_SCENE_SEGMENTS:
        raise ValueError("Vision-Szenen überschreiten das Limit von 10.000 Segmenten.")
    validated_samples: list[dict[str, Any]] = []
    seen_sample_times: set[float] = set()
    for sample in samples:
        if not isinstance(sample, dict):
            raise ValueError("Vision-Samples müssen Objekte sein.")
        raw_time, raw_score = sample.get("timestamp_seconds"), sample.get("composition_score")
        if (isinstance(raw_time, bool) or not isinstance(raw_time, (int, float))
                or isinstance(raw_score, bool) or not isinstance(raw_score, (int, float))):
            raise ValueError("Vision-Sample-Zeit und Score müssen numerisch sein.")
        try:
            sample_time, score = float(raw_time), float(raw_score)
        except (OverflowError, TypeError, ValueError) as exc:
            raise ValueError("Vision-Sample-Zeit und Score müssen endlich sein.") from exc
        if (not math.isfinite(sample_time) or sample_time < 0
                or not math.isfinite(score) or not 0.0 <= score <= 1.0):
            raise ValueError("Vision-Sample-Zeit und Score liegen außerhalb des gültigen Bereichs.")
        if sample_time in seen_sample_times:
            raise ValueError("Vision-Sample-Zeitstempel müssen eindeutig sein.")
        detections = sample.get("detections")
        if not isinstance(detections, list):
            raise ValueError("Vision-Sample-Detections müssen eine Liste sein.")
        # Bound untrusted in-memory aggregation inputs before nested iteration.
        if len(detections) > MAX_DETECTIONS:
            raise ValueError("Vision-Sample überschreitet das Detektionslimit.")
        for detection in detections:
            if not isinstance(detection, dict):
                raise ValueError("Vision-Detektion muss ein Objekt sein.")
            category, label = detection.get("category"), detection.get("label")
            if category not in ("person", "vehicle", "object"):
                raise ValueError("Vision-Detektion enthält eine ungültige Kategorie.")
            if not isinstance(label, str) or not label.strip():
                raise ValueError("Vision-Detektion enthält kein gültiges Label.")
        seen_sample_times.add(sample_time)
        validated_samples.append(sample)
    samples = validated_samples
    seen_scene_indices: set[int] = set()
    previous_scene_end = -1.0
    for segment in segments:
        if not isinstance(segment, dict):
            raise ValueError("Vision-Szenen müssen Objekte sein.")
        scene_index = segment.get("index")
        raw_start, raw_end = segment.get("start_seconds"), segment.get("end_seconds")
        if (isinstance(scene_index, bool) or not isinstance(scene_index, int)
                or scene_index < 0 or scene_index in seen_scene_indices):
            raise ValueError("Vision-Szenenindizes müssen eindeutig und nichtnegativ sein.")
        seen_scene_indices.add(scene_index)
        if (isinstance(raw_start, bool) or not isinstance(raw_start, (int, float))
                or isinstance(raw_end, bool) or not isinstance(raw_end, (int, float))):
            raise ValueError("Vision-Szenengrenzen müssen numerisch sein.")
        try:
            start, end = float(raw_start), float(raw_end)
        except (OverflowError, TypeError, ValueError) as exc:
            raise ValueError("Vision-Szenengrenzen müssen endlich sein.") from exc
        if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start:
            raise ValueError("Vision-Szenengrenzen müssen endlich und aufsteigend sein.")
        if start < previous_scene_end:
            raise ValueError("Vision-Szenen dürfen zeitlich nicht überlappen oder unsortiert sein.")
        previous_scene_end = end
        matching = [sample for sample in samples
                    if start <= sample["timestamp_seconds"] < end]
        if not matching:
            continue
        scores = [float(sample["composition_score"]) for sample in matching]
        categories = {"person": 0, "vehicle": 0, "object": 0}
        labels: set[str] = set()
        tracks: dict[tuple[str, str, str], dict[str, Any]] = {}
        detection_count = uncertain_count = matched_count = 0
        confidence_values: list[float] = []

        def finite_numeric(value: Any) -> float | None:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return None
            try:
                numeric = float(value)
            except (OverflowError, TypeError, ValueError):
                return None
            return numeric if math.isfinite(numeric) else None

        for sample in matching:
            for detection in sample["detections"]:
                detection_count += 1
                category = detection["category"]
                categories[category] += 1
                labels.add(detection["label"])
                track_id = detection.get("track_id")
                status = detection.get(
                    "tracking_status", "matched" if isinstance(track_id, str) else "ambiguous"
                )
                confidence = detection.get("confidence", 0.0)
                confidence_number = finite_numeric(confidence)
                confidence_valid = (
                    confidence_number is not None
                    and 0.0 <= confidence_number <= 1.0
                )
                if confidence_valid:
                    confidence_values.append(confidence_number)
                track_id_valid = (
                    isinstance(track_id, str) and 1 <= len(track_id) <= 64
                    and track_id.strip() == track_id
                    and not any(unicodedata.category(char) in {"Cc", "Cf"} for char in track_id)
                )
                # Only statuses emitted by the tracker are evidence. Unknown
                # provider/adaptor values must not silently count as a confirmed
                # trajectory or contribute motion vectors.
                status_valid = status in ("new", "matched")
                uncertain = (
                    not status_valid
                    or not track_id_valid
                    or confidence_number is None
                    or confidence_number < 0.55
                    or confidence_number > 1.0
                )
                if uncertain:
                    uncertain_count += 1
                if status == "matched" and track_id_valid and not uncertain:
                    matched_count += 1
                # A nominal match with malformed status/ID or low confidence is
                # not evidence: exclude it from reliability and motion aggregates.
                if uncertain or not track_id_valid or not status_valid:
                    continue
                track_key = (track_id, category, detection["label"])
                item = tracks.setdefault(track_key, {
                    "track_id": track_id, "label": detection["label"],
                    "category": detection["category"], "sample_count": 0,
                    "speed_total": 0.0, "speed_sample_count": 0, "speed_samples": [],
                })
                item["sample_count"] += 1
                speed_number = finite_numeric(detection.get("speed", 0.0))
                if speed_number is not None and speed_number >= 0:
                    measured_speed = min(speed_number, MAX_TRACK_SPEED * math.sqrt(2))
                    item["speed_total"] += measured_speed
                    item["speed_sample_count"] += 1
                    item["speed_samples"].append((float(sample["timestamp_seconds"]), measured_speed))
        for item in tracks.values():
            item["average_speed"] = round(
                item["speed_total"] / item["speed_sample_count"], 4
            ) if item["speed_sample_count"] else 0.0
            trace = [value for _timestamp, value in sorted(item["speed_samples"])]
            delta = trace[-1] - trace[0] if len(trace) > 1 else 0.0
            changes = [right - left for left, right in zip(trace, trace[1:])]
            reversals = sum(1 for left, right in zip(changes, changes[1:])
                            if left * right < -0.0004)
            if reversals:
                pattern = "wechselhaft"
            elif delta >= 0.04:
                pattern = "beschleunigend"
            elif delta <= -0.04:
                pattern = "abbremsend"
            else:
                pattern = "konstant"
            item["speed_trace"] = [round(value, 4) for value in trace[:MAX_FRAMES]]
            item["motion_delta"] = round(delta, 4)
            item["motion_pattern"] = pattern
            item["speed_trend_score"] = round(max(-1.0, min(1.0, delta / 0.15)), 3)
            del item["speed_total"], item["speed_samples"]
        track_items = sorted(tracks.values(), key=lambda item: (item["track_id"], item["category"], item["label"]))[:MAX_DETECTIONS]
        speeds = [float(item.get("average_speed", 0.0)) for item in track_items]
        persistence = min(1.0, sum(item["sample_count"] for item in track_items)
                          / max(1, len(matching)))
        motion_score = min(1.0, (sum(speeds) / len(speeds)) / 0.35) if speeds else 0.0
        trend_values = [float(item["speed_trend_score"]) for item in track_items]
        motion_trend_score = (sum(trend_values) / len(trend_values)) if trend_values else 0.0
        pattern_counts = {name: sum(item["motion_pattern"] == name for item in track_items)
                          for name in ("beschleunigend", "abbremsend", "konstant", "wechselhaft")}
        motion_pattern = max(pattern_counts, key=pattern_counts.get) if track_items else "keine Messwerte"
        reliability = matched_count / max(1, detection_count)
        uncertainty_rate = uncertain_count / max(1, detection_count)
        tracking_score = max(0.0, 0.7 * persistence + 0.3 * motion_score
                             - 0.15 * uncertainty_rate)
        result[int(segment["index"])] = {
            "score": round(sum(scores) / len(scores), 3),
            "categories": categories,
            "labels": sorted(labels)[:12],
            "sample_count": len(matching),
            "tracks": track_items,
            "tracking_score": round(tracking_score, 3),
            "motion_score": round(motion_score, 3),
            "motion_trend_score": round(motion_trend_score, 3),
            "motion_pattern": motion_pattern,
            "tracking_reliability": round(reliability, 3),
            "uncertain_detections": uncertain_count,
            "confidence_sample_count": len(confidence_values),
            "mean_detection_confidence": round(sum(confidence_values) / len(confidence_values), 3) if confidence_values else None,
            "high_confidence_detections": sum(value >= 0.8 for value in confidence_values),
            "average_track_speed": round(sum(speeds) / len(speeds), 4) if speeds else 0.0,
        }
    return result


def _tracking_preview(
    samples: list[dict[str, Any]], scene_changes: list[float] | None = None,
) -> dict[str, Any]:
    """Build a bounded trajectory preview with explicit hard-cut boundaries."""
    if not isinstance(samples, list) or len(samples) > MAX_FRAMES:
        raise ValueError("Die Tracking-Vorschau überschreitet das Frame-Limit.")
    cuts = [] if scene_changes is None else scene_changes
    if not isinstance(cuts, list) or len(cuts) > 100:
        raise ValueError("Die Tracking-Szenenwechsel sind ungültig.")
    checked_cuts = []
    previous_cut = -1.0
    for cut in cuts:
        if isinstance(cut, bool) or not isinstance(cut, (int, float)):
            raise ValueError("Tracking-Szenenwechsel müssen endlich und aufsteigend sein.")
        try:
            numeric_cut = float(cut)
        except (OverflowError, TypeError, ValueError) as exc:
            raise ValueError("Tracking-Szenenwechsel müssen endlich und aufsteigend sein.") from exc
        if not math.isfinite(numeric_cut) or numeric_cut < 0 or numeric_cut <= previous_cut:
            raise ValueError("Tracking-Szenenwechsel müssen endlich und aufsteigend sein.")
        checked_cuts.append(numeric_cut)
        previous_cut = numeric_cut
    checked_samples = []
    seen_timestamps = set()
    for sample in samples:
        if not isinstance(sample, dict):
            raise ValueError("Tracking-Samples müssen Objekte sein.")
        raw_timestamp = sample.get("timestamp_seconds")
        if isinstance(raw_timestamp, bool) or not isinstance(raw_timestamp, (int, float)):
            raise ValueError("Tracking-Zeitstempel müssen endlich und nichtnegativ sein.")
        try:
            timestamp = float(raw_timestamp)
        except (OverflowError, TypeError, ValueError) as exc:
            raise ValueError("Tracking-Zeitstempel müssen endlich und nichtnegativ sein.") from exc
        if not math.isfinite(timestamp) or timestamp < 0:
            raise ValueError("Tracking-Zeitstempel müssen endlich und nichtnegativ sein.")
        if timestamp in seen_timestamps:
            raise ValueError("Tracking-Zeitstempel dürfen nicht doppelt vorkommen.")
        seen_timestamps.add(timestamp)
        checked_samples.append((timestamp, sample))
    if checked_cuts and checked_samples:
        sample_times = [item[0] for item in checked_samples]
        if checked_cuts[0] < min(sample_times):
            raise ValueError("Ein Tracking-Szenenwechsel liegt vor den Bildzeitstempeln.")
        if checked_cuts[-1] > max(sample_times):
            raise ValueError("Ein Tracking-Szenenwechsel liegt außerhalb der Bildzeitstempel.")
    frames, tracks = [], {}
    previous_timestamp = -1.0
    for timestamp, sample in sorted(checked_samples, key=lambda item: item[0]):
        detections = sample.get("detections", [])
        if not isinstance(detections, list) or len(detections) > MAX_DETECTIONS:
            raise ValueError("Die Tracking-Vorschau enthält zu viele Treffer.")
        frame_items = []
        frame_track_ids: set[str] = set()
        for detection in detections:
            if not isinstance(detection, dict):
                raise ValueError("Tracking-Detections müssen Objekte sein.")
            track_id, box = detection.get("track_id"), detection.get("box")
            if (not isinstance(track_id, str) or not track_id.strip()
                    or len(track_id) > 64
                    or any(ord(character) < 32 or ord(character) == 127 for character in track_id)
                    or not isinstance(box, list) or len(box) != 4):
                continue
            if track_id in frame_track_ids:
                raise ValueError("Eine temporäre Track-ID darf pro Frame nur einmal vorkommen.")
            frame_track_ids.add(track_id)
            if any(isinstance(value, bool) or not isinstance(value, (int, float))
                   for value in box):
                raise ValueError("Tracking-Box muss aus endlichen Zahlen bestehen.")
            try:
                numeric_box = [float(value) for value in box]
            except (OverflowError, TypeError, ValueError) as exc:
                raise ValueError("Tracking-Box muss aus endlichen Zahlen bestehen.") from exc
            if not all(math.isfinite(value) for value in numeric_box):
                raise ValueError("Tracking-Box muss aus endlichen Zahlen bestehen.")
            box = numeric_box
            if not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1):
                raise ValueError("Tracking-Box muss gültig im normalisierten Bild liegen.")
            velocity = detection.get("velocity", [0.0, 0.0])
            raw_speed = detection.get("speed", 0.0)
            if (not isinstance(velocity, list) or len(velocity) != 2
                    or any(isinstance(value, bool) or not isinstance(value, (int, float))
                           for value in velocity)
                    or isinstance(raw_speed, bool) or not isinstance(raw_speed, (int, float))):
                raise ValueError("Tracking-Bewegungswerte müssen endlich und gültig sein.")
            try:
                velocity_values = [float(value) for value in velocity]
                speed = float(raw_speed)
            except (OverflowError, TypeError, ValueError) as exc:
                raise ValueError("Tracking-Bewegungswerte müssen endlich und gültig sein.") from exc
            if not all(math.isfinite(value) for value in velocity_values) or not math.isfinite(speed) or speed < 0:
                raise ValueError("Tracking-Bewegungswerte müssen endlich und gültig sein.")
            raw_confidence = detection.get("confidence", 0.0)
            if isinstance(raw_confidence, bool) or not isinstance(raw_confidence, (int, float)):
                raise ValueError("Tracking-Konfidenz muss zwischen 0 und 1 liegen.")
            try:
                confidence = float(raw_confidence)
            except (OverflowError, TypeError, ValueError) as exc:
                raise ValueError("Tracking-Konfidenz muss zwischen 0 und 1 liegen.") from exc
            if not math.isfinite(confidence) or not 0 <= confidence <= 1:
                raise ValueError("Tracking-Konfidenz muss zwischen 0 und 1 liegen.")
            center = [(float(box[0]) + float(box[2])) / 2,
                      (float(box[1]) + float(box[3])) / 2]
            point = {"timestamp_seconds": round(timestamp, 3),
                     "box": [round(float(x), 4) for x in box],
                     "center": [round(x, 4) for x in center],
                     "velocity": [round(x, 4) for x in velocity_values],
                     "speed": round(speed, 4),
                     "tracking_status": detection.get("tracking_status", "unknown")}
            frame_items.append({"track_id": track_id,
                                "label": str(detection.get("label", "object"))[:32],
                                "box": point["box"],
                                "confidence": round(confidence, 3),
                                "velocity": point["velocity"],
                                "speed": point["speed"],
                                "tracking_status": point["tracking_status"]})
            # Tracker IDs can be reused after class/label changes. Keep
            # distinct semantic tracks in the preview rather than silently
            # attributing mixed trajectories to whichever detection arrived first.
            raw_label, raw_category = detection.get("label", "object"), detection.get("category", "object")
            label = str(raw_label)[:32]
            category = str(raw_category)[:32]
            scene_index = 1 + sum(cut <= timestamp for cut in checked_cuts)
            track_key = (scene_index, track_id, category, label)
            item = tracks.setdefault(track_key, {
                "scene_index": scene_index, "track_id": track_id,
                "label": label, "category": category,
                "observations": 0, "trajectory": [], "average_speed": 0.0})
            item["observations"] += 1
            item["trajectory"].append(point)
        cut_before = any(previous_timestamp < cut <= timestamp for cut in checked_cuts)
        scene_index = 1 + sum(cut <= timestamp for cut in checked_cuts)
        frames.append({
            "timestamp_seconds": round(timestamp, 3), "detections": frame_items,
            "scene_index": scene_index, "cut_before": cut_before,
        })
        previous_timestamp = timestamp
    for item in tracks.values():
        points = sorted(item["trajectory"], key=lambda point: point["timestamp_seconds"])
        item["average_speed"] = round(sum(p["speed"] for p in points) / len(points), 4)
        centers = [point["center"] for point in points]
        steps = [math.hypot(right[0]-left[0], right[1]-left[1]) for left, right in zip(centers, centers[1:])]
        path_length = sum(steps)
        displacement = math.hypot(centers[-1][0]-centers[0][0], centers[-1][1]-centers[0][1]) if len(centers)>1 else 0.0
        straightness = min(1.0, displacement/path_length) if path_length > 1e-9 else 1.0
        item["path_length"] = round(path_length, 4)
        item["net_displacement"] = round(displacement, 4)
        item["trajectory_straightness"] = round(straightness, 3)
        item["trajectory_pattern"] = "stationary" if path_length < 0.01 else ("linear" if straightness >= 0.85 else "curving")
    visible_tracks = sorted(
        tracks.values(),
        key=lambda x: (x["scene_index"], x["track_id"], x["category"], x["label"]),
    )[:MAX_TRACKS]
    return {"scope": "temporary_within_scene_only",
            "identity_warning": "Temporäre geometrische Track-IDs; keine bestätigte Objekt- oder Personenidentität.",
            "frame_count": len(frames), "track_count": len(tracks),
            "returned_track_count": len(visible_tracks),
            "tracks_truncated": len(tracks) > len(visible_tracks),
            "frames": frames, "tracks": visible_tracks}


# Tracking is deliberately conservative: IDs are temporary within one scene/video.
MAX_TRACKS = 40
MAX_PREDICTION_SECONDS = 2.0
# Never preserve an identity longer than the constant-velocity model can
# reasonably extrapolate. Sparse sampling must prefer a fresh ID over a
# visually plausible but unverified reacquisition after a long blind interval.
MAX_TRACK_GAP_SECONDS = MAX_PREDICTION_SECONDS
MAX_TRACK_SPEED = 0.75  # normalized image widths/heights per second
TRACK_MATCH_SCORE = 0.52
MAX_TRACKING_COMPARISONS = MAX_FRAMES * MAX_DETECTIONS * MAX_TRACKS


def _box_geometry(box: list[float]) -> tuple[float, float, float, float, float]:
    width = max(0.0, box[2] - box[0])
    height = max(0.0, box[3] - box[1])
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2,
            width, height, width * height)


def _predicted_box(track: dict[str, Any], timestamp: float) -> list[float]:
    """Constant-velocity center prediction with a strict horizon and displacement cap."""
    elapsed = min(MAX_PREDICTION_SECONDS,
                  max(0.0, timestamp - track["last_timestamp"]))
    center_x, center_y, width, height, _area = _box_geometry(track["box"])
    velocity_x, velocity_y = track.get("velocity", (0.0, 0.0))
    shift_x = max(-0.25, min(0.25, velocity_x * elapsed))
    shift_y = max(-0.25, min(0.25, velocity_y * elapsed))
    center_x = max(width / 2, min(1.0 - width / 2, center_x + shift_x))
    center_y = max(height / 2, min(1.0 - height / 2, center_y + shift_y))
    return [center_x - width / 2, center_y - height / 2,
            center_x + width / 2, center_y + height / 2]


def _canonical_track_label(label: str) -> str:
    """Compare detector classes independent of Unicode composition/case."""
    return unicodedata.normalize("NFKC", label).strip().casefold()


def _track_score(previous: dict[str, Any], detection: dict[str, Any]) -> float | None:
    if _canonical_track_label(previous["label"]) != _canonical_track_label(detection["label"]):
        return None
    old_box, new_box = previous["box"], detection["box"]
    overlap = _iou({"box": old_box}, {"box": new_box})
    old_x, old_y, _old_w, _old_h, old_area = _box_geometry(old_box)
    new_x, new_y, _new_w, _new_h, new_area = _box_geometry(new_box)
    if old_area <= 0 or new_area <= 0:
        return None
    center_distance = math.hypot(old_x - new_x, old_y - new_y)
    area_ratio = min(old_area, new_area) / max(old_area, new_area)
    if overlap < 0.10 and (center_distance > 0.08 or area_ratio < 0.50):
        return None
    return (0.65 * overlap
            + 0.25 * max(0.0, 1.0 - center_distance / 0.16)
            + 0.10 * area_ratio)


def _scene_transition_candidates(samples: list[dict[str, Any]], scene_changes: list[float] | None = None) -> list[dict[str, Any]]:
    """Return visual reappearance candidates, never identity links."""
    cuts=[] if scene_changes is None else scene_changes
    if not isinstance(samples,list) or len(samples)>MAX_FRAMES or not isinstance(cuts,list) or len(cuts)>100: raise ValueError('Szenenübergangsanalyse überschreitet das Limit.')
    previous=-1.0
    checked_cuts=[]
    for cut in cuts:
        if isinstance(cut,bool) or not isinstance(cut,(int,float)):
            raise ValueError('Szenenwechsel müssen endlich und aufsteigend sein.')
        try:
            numeric_cut=float(cut)
        except (OverflowError,TypeError,ValueError) as exc:
            raise ValueError('Szenenwechsel müssen endlich und aufsteigend sein.') from exc
        if not math.isfinite(numeric_cut) or numeric_cut<0 or numeric_cut<=previous:
            raise ValueError('Szenenwechsel müssen endlich und aufsteigend sein.')
        checked_cuts.append(numeric_cut)
        previous=numeric_cut
    if any(not isinstance(sample,dict) for sample in samples):
        raise ValueError('Szenen-Samples müssen Objekte sein.')
    times=[]
    for sample in samples:
        raw=sample.get("timestamp_seconds")
        if isinstance(raw,bool) or not isinstance(raw,(int,float)):
            raise ValueError('Szenen-Samplezeiten müssen endlich und eindeutig sein.')
        try:
            timestamp=float(raw)
        except (OverflowError,TypeError,ValueError) as exc:
            raise ValueError('Szenen-Samplezeiten müssen endlich und eindeutig sein.') from exc
        if not math.isfinite(timestamp) or timestamp<0:
            raise ValueError('Szenen-Samplezeiten müssen endlich und eindeutig sein.')
        times.append(timestamp)
    ordered=sorted(zip(times,samples),key=lambda pair:pair[0])
    times=[timestamp for timestamp,_sample in ordered]
    ordered=[sample for _timestamp,sample in ordered]
    if any(y<=x for x,y in zip(times,times[1:])):
        raise ValueError('Szenen-Samplezeiten müssen endlich und eindeutig sein.')
    if checked_cuts and times:
        if checked_cuts[0] <= times[0] or checked_cuts[-1] > times[-1]:
            raise ValueError('Szenenwechsel müssen innerhalb der abgedeckten Bildzeitstempel liegen.')
    reports=[]
    for cut in checked_cuts:
        ls=[sample for sample_time,sample in zip(times,ordered) if sample_time<cut]
        rs=[sample for sample_time,sample in zip(times,ordered) if sample_time>=cut]
        suggestions=[]
        if ls and rs:
            raw_left=ls[-1].get("detections",[])
            raw_right=rs[0].get("detections",[])
            # Malformed detector payloads are treated as no evidence, not
            # allowed to crash the whole scene-transition report.
            # Filter malformed rows before applying the cap: otherwise an
            # adversarial/buggy detector can crowd valid detections out of the
            # bounded window simply by placing junk first.
            def usable_detection(item: Any) -> bool:
                if not isinstance(item, dict):
                    return False
                label, track_id, box = item.get("label"), item.get("track_id"), item.get("box")
                if (not isinstance(label, str) or not label.strip()
                        or not isinstance(track_id, str) or not track_id.strip()
                        or not isinstance(box, list) or len(box) != 4):
                    return False
                values = []
                for value in box:
                    if isinstance(value, bool) or not isinstance(value, (int, float)):
                        return False
                    try:
                        value = float(value)
                    except (OverflowError, TypeError, ValueError):
                        return False
                    if not math.isfinite(value):
                        return False
                    values.append(value)
                return 0 <= values[0] < values[2] <= 1 and 0 <= values[1] < values[3] <= 1

            left=[item for item in raw_left if usable_detection(item)] if isinstance(raw_left,list) else []
            right=[item for item in raw_right if usable_detection(item)] if isinstance(raw_right,list) else []
            left=left[:MAX_DETECTIONS]
            right=right[:MAX_DETECTIONS]
            pairs=[]
            for i,old in enumerate(left):
                for j,new in enumerate(right):
                    if (not isinstance(old.get("label"), str) or not isinstance(new.get("label"), str)
                            or _canonical_track_label(old["label"]) != _canonical_track_label(new["label"])
                            or not isinstance(old.get("track_id"), str) or not isinstance(new.get("track_id"), str)): continue
                    ab,bb=old.get("box"),new.get("box")
                    if not isinstance(ab,list) or not isinstance(bb,list) or len(ab)!=4 or len(bb)!=4: continue
                    # Normalize numeric inputs first: math.isfinite on enormous
                    # Python integers may overflow during float conversion.
                    boxes=[]
                    malformed=False
                    for raw_box in (ab,bb):
                        normalized=[]
                        for value in raw_box:
                            if isinstance(value,bool) or not isinstance(value,(int,float)):
                                malformed=True
                                break
                            try:
                                value=float(value)
                            except (OverflowError,TypeError,ValueError):
                                malformed=True
                                break
                            if not math.isfinite(value):
                                malformed=True
                                break
                            normalized.append(value)
                        if malformed:
                            break
                        if not (0<=normalized[0]<normalized[2]<=1 and 0<=normalized[1]<normalized[3]<=1):
                            malformed=True
                            break
                        boxes.append(normalized)
                    if malformed: continue
                    ab,bb=boxes
                    ax,ay,aw,ah,aa=_box_geometry(ab); bx,by,bw,bh,ba=_box_geometry(bb)
                    dist=math.hypot(ax-bx,ay-by); ratio=min(aa,ba)/max(aa,ba) if aa>0 and ba>0 else 0
                    score=0.45*_iou({"box":ab},{"box":bb})+0.35*max(0,1-dist/math.sqrt(2))+0.20*ratio
                    if dist<=0.22 and ratio>=0.35 and score>=0.55: pairs.append((score,i,j,old,new))
            pairs.sort(key=lambda p:p[0],reverse=True)
            # Precompute each endpoint's top-two alternatives once. Re-scanning
            # every candidate pair for every edge made ambiguity checks cubic
            # in dense scenes and repeated for every cut.
            scores_by_left: dict[int, list[float]] = {}
            scores_by_right: dict[int, list[float]] = {}
            for score,i,j,_old,_new in pairs:
                scores_by_left.setdefault(i,[]).append(score)
                scores_by_right.setdefault(j,[]).append(score)
            for values in (*scores_by_left.values(), *scores_by_right.values()):
                values.sort(reverse=True)
            used_i=set(); used_j=set()
            for score,i,j,old,new in pairs:
                si=scores_by_left[i]; sj=scores_by_right[j]
                if i in used_i or j in used_j or (len(si)>1 and si[0]-si[1]<0.08) or (len(sj)>1 and sj[0]-sj[1]<0.08): continue
                used_i.add(i); used_j.add(j)
                suggestions.append({"previous_track_id":old["track_id"],"next_track_id":new["track_id"],"label":str(old["label"])[:32],"visual_similarity":round(score,3),"decision":"candidate_only_not_identity"})
        reports.append({"cut_seconds":round(float(cut),3),"candidate_count":len(suggestions),"candidates":suggestions[:MAX_DETECTIONS],"warning":"Visuelle Ähnlichkeit beweist keine Identität."})
    return reports

def _finite_box_values(box: Any) -> tuple[float, float, float, float] | None:
    """Convert box coordinates safely; huge Python integers must not leak OverflowError."""
    if not isinstance(box, list) or len(box) != 4:
        return None
    values: list[float] = []
    for value in box:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        try:
            numeric = float(value)
        except (OverflowError, TypeError, ValueError):
            return None
        if not math.isfinite(numeric):
            return None
        values.append(numeric)
    return tuple(values)


def _track_detections(
    samples: list[dict[str, Any]],
    scene_changes: list[float] | None = None,
) -> list[dict[str, Any]]:
    """Attach bounded per-video IDs; reset at cuts and reject ambiguous assignments."""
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
        try:
            value = float(value)
        except (OverflowError, TypeError, ValueError) as exc:
            raise ValueError("Tracking-Szenenwechsel müssen endlich und aufsteigend sein.") from exc
        if not math.isfinite(value) or value < 0 or value <= previous_cut:
            raise ValueError("Tracking-Szenenwechsel müssen endlich und aufsteigend sein.")
        checked_cuts.append(value)
        previous_cut = value

    validated_samples: list[tuple[float, dict[str, Any]]] = []
    for sample in samples:
        if not isinstance(sample, dict):
            raise ValueError("Ein Tracking-Sample muss ein Objekt sein.")
        raw_timestamp = sample.get("timestamp_seconds")
        if isinstance(raw_timestamp, bool) or not isinstance(raw_timestamp, (int, float)):
            raise ValueError("Ein Tracking-Zeitstempel muss endlich und nichtnegativ sein.")
        try:
            timestamp_value = float(raw_timestamp)
        except (OverflowError, TypeError, ValueError) as exc:
            raise ValueError("Ein Tracking-Zeitstempel muss endlich und nichtnegativ sein.") from exc
        if not math.isfinite(timestamp_value) or timestamp_value < 0:
            raise ValueError("Ein Tracking-Zeitstempel muss endlich und nichtnegativ sein.")
        detections = sample.get("detections", [])
        if not isinstance(detections, list) or len(detections) > MAX_DETECTIONS:
            raise ValueError("Die Tracking-Trefferliste ist ungültig.")
        validated_samples.append((timestamp_value, sample))
    validated_samples.sort(key=lambda item: item[0])
    timestamps = [item[0] for item in validated_samples]
    if any(right <= left for left, right in zip(timestamps, timestamps[1:])):
        raise ValueError("Tracking-Zeitstempel müssen eindeutig sein.")
    ordered = [item[1] for item in validated_samples]
    if checked_cuts and timestamps and checked_cuts[-1] > timestamps[-1]:
        raise ValueError("Ein Tracking-Szenenwechsel liegt außerhalb der Bildzeitstempel.")
    max_gap = MAX_TRACK_GAP_SECONDS

    active: list[dict[str, Any]] = []
    next_id = 1
    output: list[dict[str, Any]] = []
    previous_scene = 0
    comparisons = 0
    for sample in ordered:
        timestamp = float(sample["timestamp_seconds"])
        scene_number = sum(1 for cut in checked_cuts if cut <= timestamp)
        if scene_number != previous_scene:
            # Hard cuts invalidate motion vectors and camera-space geometry.
            active.clear()
            previous_scene = scene_number
        else:
            # Expired tracks cannot be matched and must not occupy the fixed
            # identity budget forever. Otherwise 40 early objects permanently
            # force every later, unrelated object into the "capacity" state.
            active = [
                track for track in active
                if 0 <= timestamp - track["last_timestamp"] <= max_gap
            ]
        detections = sample.get("detections", [])
        if not isinstance(detections, list) or len(detections) > MAX_DETECTIONS:
            raise ValueError("Die Tracking-Trefferliste ist ungültig.")
        # Same-class near-identical boxes in one frame are duplicate detector
        # outputs, not evidence for two physical objects. Keep visible but untracked.
        duplicate_indices: set[int] = set()
        for first_index, first in enumerate(detections):
            if (not isinstance(first, dict) or not isinstance(first.get("label"), str)
                    or not first["label"] or len(first["label"]) > 64
                    or not isinstance(first.get("box"), list) or len(first["box"]) != 4):
                raise ValueError("Ein Tracking-Treffer enthält ungültige Geometrie.")
            first_box = first["box"]
            first_confidence = first.get("confidence")
            if first_confidence is not None:
                if (isinstance(first_confidence, bool)
                        or not isinstance(first_confidence, (int, float))):
                    raise ValueError("Tracking-Konfidenz muss endlich zwischen 0 und 1 liegen.")
                try:
                    first_confidence = float(first_confidence)
                except (OverflowError, TypeError, ValueError) as exc:
                    raise ValueError("Tracking-Konfidenz muss endlich zwischen 0 und 1 liegen.") from exc
                if (not math.isfinite(first_confidence)
                        or not 0.0 <= first_confidence <= 1.0):
                    raise ValueError("Tracking-Konfidenz muss endlich zwischen 0 und 1 liegen.")
            first_values = _finite_box_values(first_box)
            first_valid = (first_values is not None
                           and 0 <= first_values[0] < first_values[2] <= 1
                           and 0 <= first_values[1] < first_values[3] <= 1)
            for second_index in range(first_index + 1, len(detections)):
                second = detections[second_index]
                second_label = second.get("label") if isinstance(second, dict) else None
                if (not first_valid or not isinstance(second, dict)
                        or not isinstance(second_label, str) or not second_label
                        or len(second_label) > 64
                        or _canonical_track_label(first["label"]) != _canonical_track_label(second_label)
                        or not isinstance(second.get("box"), list) or len(second.get("box")) != 4):
                    # Let the authoritative per-detection validation below
                    # report malformed later rows without crashing label normalization.
                    continue
                second_box = second["box"]
                second_values = _finite_box_values(second_box)
                second_valid = (second_values is not None
                                and 0 <= second_values[0] < second_values[2] <= 1
                                and 0 <= second_values[1] < second_values[3] <= 1)
                if second_valid and _iou({"box": first_box}, {"box": second_box}) >= 0.92:
                    first_conf = first.get("confidence", 0.0)
                    second_conf = second.get("confidence", 0.0)
                    def valid_duplicate_confidence(value: Any) -> float:
                        if isinstance(value, bool) or not isinstance(value, (int, float)):
                            return 0.0
                        try:
                            numeric = float(value)
                        except (OverflowError, TypeError, ValueError):
                            return 0.0
                        return numeric if math.isfinite(numeric) and 0.0 <= numeric <= 1.0 else 0.0

                    first_conf = valid_duplicate_confidence(first_conf)
                    second_conf = valid_duplicate_confidence(second_conf)
                    # Retain strongest candidate; stable first-index tie break.
                    loser = second_index if first_conf >= second_conf else first_index
                    duplicate_indices.add(loser)
        active = [track for track in active
                  if timestamp - track["last_timestamp"] <= max_gap]
        candidates: list[tuple[float, int, int]] = []
        potential_matches: dict[int, set[int]] = {}
        for detection_index, detection in enumerate(detections):
            if (not isinstance(detection, dict)
                    or not isinstance(detection.get("label"), str)
                    or not detection["label"] or len(detection["label"]) > 64
                    or not isinstance(detection.get("box"), list)
                    or len(detection["box"]) != 4):
                raise ValueError("Ein Tracking-Treffer enthält ungültige Geometrie.")
            confidence_value = detection.get("confidence")
            if confidence_value is not None:
                if (isinstance(confidence_value, bool)
                        or not isinstance(confidence_value, (int, float))):
                    raise ValueError("Tracking-Konfidenz muss endlich zwischen 0 und 1 liegen.")
                try:
                    confidence_value = float(confidence_value)
                except (OverflowError, TypeError, ValueError) as exc:
                    raise ValueError("Tracking-Konfidenz muss endlich zwischen 0 und 1 liegen.") from exc
                if (not math.isfinite(confidence_value)
                        or not 0.0 <= confidence_value <= 1.0):
                    raise ValueError("Tracking-Konfidenz muss endlich zwischen 0 und 1 liegen.")
            box = detection["box"]
            box_values = _finite_box_values(box)
            if box_values is None:
                raise ValueError("Eine Tracking-Box enthält ungültige Koordinaten.")
            box = list(box_values)
            if not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1):
                raise ValueError("Eine Tracking-Box liegt außerhalb des Bildes.")
            if detection_index in duplicate_indices:
                continue
            for track_index, track in enumerate(active):
                comparisons += 1
                if comparisons > MAX_TRACKING_COMPARISONS:
                    raise RuntimeError("Das Tracking-Vergleichslimit wurde überschritten.")
                gap = timestamp - track["last_timestamp"]
                if gap < 0 or gap > max_gap:
                    continue
                predicted = {
                    "label": track["label"],
                    "box": _predicted_box(track, timestamp),
                }
                score = _track_score(predicted, detection)
                if score is not None and score >= 0.35:
                    potential_matches.setdefault(detection_index, set()).add(track_index)
                if score is not None and score >= TRACK_MATCH_SCORE:
                    candidates.append((score, detection_index, track_index))

        # Require a clear winner for both sides; overlaps/occlusions remain unassigned.
        ranked_by_detection: dict[int, list[tuple[float, int]]] = {}
        ranked_by_track: dict[int, list[tuple[float, int]]] = {}
        for score, detection_index, track_index in candidates:
            ranked_by_detection.setdefault(detection_index, []).append((score, track_index))
            ranked_by_track.setdefault(track_index, []).append((score, detection_index))
        # Sort each endpoint's candidate list once. Re-sorting both lists
        # for every edge inflated dense-frame association work from roughly
        # O(E log E) to O(E^2 log E), needlessly heating mobile CPUs.
        def top_two_by_endpoint(
            ranked: dict[int, list[tuple[float, int]]],
        ) -> dict[int, tuple[float, float | None]]:
            result: dict[int, tuple[float, float | None]] = {}
            for endpoint, values in ranked.items():
                values.sort(reverse=True)
                result[endpoint] = (
                    values[0][0],
                    values[1][0] if len(values) > 1 else None,
                )
            return result

        detection_top = top_two_by_endpoint(ranked_by_detection)
        track_top = top_two_by_endpoint(ranked_by_track)
        safe_pairs: list[tuple[float, int, int]] = []
        for score, detection_index, track_index in candidates:
            det_best, det_second = detection_top[detection_index]
            track_best, track_second = track_top[track_index]
            det_clear = det_second is None or det_best - det_second >= 0.08
            track_clear = track_second is None or track_best - track_second >= 0.08
            if det_clear and track_clear:
                safe_pairs.append((score, detection_index, track_index))
        used_detections: set[int] = set()
        used_tracks: set[int] = set()
        assignments: dict[int, int] = {}
        assignment_scores: dict[int, float] = {}
        for pair_score, detection_index, track_index in sorted(safe_pairs, reverse=True):
            if detection_index not in used_detections and track_index not in used_tracks:
                assignments[detection_index] = track_index
                assignment_scores[detection_index] = pair_score
                used_detections.add(detection_index)
                used_tracks.add(track_index)

        tracked_detections: list[dict[str, Any]] = []
        for detection_index, detection in enumerate(detections):
            item = dict(detection)
            if detection_index in duplicate_indices:
                item["track_id"] = None
                item["velocity"] = [0.0, 0.0]
                item["speed"] = 0.0
                item["tracking_status"] = "duplicate_suppressed"
                item["association_score"] = None
            elif detection_index in assignments:
                track = active[assignments[detection_index]]
                old_x, old_y, _w, _h, _area = _box_geometry(track["box"])
                new_x, new_y, _w, _h, _area = _box_geometry(detection["box"])
                elapsed = timestamp - track["last_timestamp"]
                if elapsed > 0:
                    measured_x = max(-MAX_TRACK_SPEED, min(
                        MAX_TRACK_SPEED, (new_x - old_x) / elapsed))
                    measured_y = max(-MAX_TRACK_SPEED, min(
                        MAX_TRACK_SPEED, (new_y - old_y) / elapsed))
                    old_vx, old_vy = track.get("velocity", (0.0, 0.0))
                    track["velocity"] = (
                        max(-MAX_TRACK_SPEED, min(MAX_TRACK_SPEED,
                            0.5 * old_vx + 0.5 * measured_x)),
                        max(-MAX_TRACK_SPEED, min(MAX_TRACK_SPEED,
                            0.5 * old_vy + 0.5 * measured_y)),
                    )
                velocity = track.get("velocity", (0.0, 0.0))
                item["track_id"] = track["track_id"]
                item["velocity"] = [round(velocity[0], 4), round(velocity[1], 4)]
                item["speed"] = round(math.hypot(*velocity), 4)
                item["tracking_status"] = "matched"
                item["association_score"] = round(assignment_scores[detection_index], 3)
                track.update(box=list(detection["box"]), last_timestamp=timestamp,
                             observations=track["observations"] + 1)
            elif (detection_index in ranked_by_detection
                  or detection_index in potential_matches):
                # Multiple plausible contenders or a rejected match must remain unassigned.
                item["track_id"] = None
                item["velocity"] = [0.0, 0.0]
                item["speed"] = 0.0
                item["tracking_status"] = "ambiguous"
                item["association_score"] = None
            elif len(active) < MAX_TRACKS:
                track_id = f"obj-{next_id:03d}"
                next_id += 1
                item["track_id"] = track_id
                item["velocity"] = [0.0, 0.0]
                item["speed"] = 0.0
                item["tracking_status"] = "new"
                item["association_score"] = None
                active.append({
                    "track_id": track_id, "label": detection["label"],
                    "box": list(detection["box"]), "last_timestamp": timestamp,
                    "velocity": (0.0, 0.0), "observations": 1,
                })
            else:
                item["track_id"] = None
                item["velocity"] = [0.0, 0.0]
                item["speed"] = 0.0
                item["tracking_status"] = "capacity"
                item["association_score"] = None
            tracked_detections.append(item)
        output.append({**sample, "detections": tracked_detections})
    return output


async def _extract_frames_unlocked(input_path: Path, duration: float, timeout: float) -> bytes:
    """Extract at most eight 320x320 RGB frames; raw output is capped below 2.5 MiB."""
    try:
        timeout_value = float(timeout)
        duration_value = float(duration)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError("Ungültige numerische Vision-Extraktionsparameter.") from exc
    if (isinstance(timeout, bool) or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout_value) or not 0 < timeout_value <= 180):
        raise ValueError("Vision-Extraktionszeitlimit muss endlich zwischen 0 und 180 Sekunden liegen.")
    if (isinstance(duration, bool) or not isinstance(duration, (int, float))
            or not math.isfinite(duration_value) or not 0 < duration_value <= 600):
        raise ValueError("Ungültige Videodauer für Frame-Extraktion.")
    timeout, duration = timeout_value, duration_value
    rate = MAX_FRAMES / duration
    command = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-threads", "1",
        "-filter_threads", "1", "-i", str(input_path),
        "-vf", f"fps={rate:.10f},scale={MODEL_INPUT}:{MODEL_INPUT}:force_original_aspect_ratio=decrease,"
               f"pad={MODEL_INPUT}:{MODEL_INPUT}:(ow-iw)/2:(oh-ih)/2,format=rgb24",
        "-an", "-sn", "-dn", "-frames:v", str(MAX_FRAMES),
        "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ]
    process = await asyncio.create_subprocess_exec(
        *command,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        # terminate_process_tree signals the dedicated process group on POSIX.
        # Without a new session, killpg(pid, ...) can target a nonexistent group
        # and leave a timed-out/cancelled FFmpeg child running indefinitely.
        start_new_session=(os.name == "posix"),
    )
    stdout_reader = getattr(process, "stdout", None)
    stderr_reader = getattr(process, "stderr", None)
    if stdout_reader is None or stderr_reader is None:
        # Compatibility for lightweight process adapters used by tests.
        try:
            stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=timeout)
        except asyncio.TimeoutError:
            await _terminate_subprocess(process)
            raise RuntimeError("Zeitlimit für lokale Objekterkennung überschritten.")
        except asyncio.CancelledError:
            await _terminate_subprocess(process)
            raise
        except BaseException:
            await _terminate_subprocess(process)
            raise
        stdout = b"" if stdout is None else stdout
        stderr = b"" if stderr is None else stderr
        if not isinstance(stdout, bytes) or not isinstance(stderr, bytes):
            raise RuntimeError("FFmpeg lieferte ungültige Vision-Prozessausgabe.")
        if len(stdout) > FRAME_BYTES * MAX_FRAMES:
            raise RuntimeError("FFmpeg lieferte eine ungültige oder zu große Bildmenge.")
        if len(stderr) > 1024 * 1024:
            raise RuntimeError("FFmpeg-Vision-Fehlerausgabe überschreitet das 1-MiB-Limit.")
    else:
        async def read_bounded(reader, limit: int, label: str) -> bytes:
            chunks: list[bytes] = []
            total = 0
            while True:
                chunk = await reader.read(min(64 * 1024, limit - total + 1))
                if not chunk:
                    return b"".join(chunks)
                total += len(chunk)
                if total > limit:
                    raise RuntimeError(
                        f"FFmpeg-Vision {label} überschreitet das "
                        f"{limit // (1024 * 1024)}-MiB-Ausgabelimit."
                    )
                chunks.append(chunk)

        readers = [
            asyncio.create_task(read_bounded(stdout_reader, FRAME_BYTES * MAX_FRAMES, "stdout")),
            asyncio.create_task(read_bounded(stderr_reader, 1024 * 1024, "stderr")),
        ]
        deadline = asyncio.get_running_loop().time() + timeout
        try:
            stdout, stderr = await asyncio.wait_for(
                asyncio.gather(*readers), timeout=timeout
            )
            # Frame draining and child reaping share one deadline. Giving
            # process.wait() a fresh full timeout could double the advertised
            # Vision extraction budget when FFmpeg closes its pipes but hangs.
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                raise asyncio.TimeoutError
            await asyncio.wait_for(process.wait(), timeout=remaining)
        except asyncio.TimeoutError:
            await _terminate_subprocess(process)
            for task in readers:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*readers, return_exceptions=True)
            raise RuntimeError("Zeitlimit für lokale Objekterkennung überschritten.")
        except asyncio.CancelledError:
            await _terminate_subprocess(process)
            for task in readers:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*readers, return_exceptions=True)
            raise
        except BaseException:
            # Output-limit and pipe failures must stop the producer before
            # cancelling readers; otherwise FFmpeg could block on a full pipe.
            await _terminate_subprocess(process)
            for task in readers:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*readers, return_exceptions=True)
            raise
    if process.returncode != 0:
        detail = stderr.decode("utf-8", errors="replace")[-1000:] if stderr else ""
        raise RuntimeError(detail or "FFmpeg konnte keine Analysebilder extrahieren.")
    if len(stdout) % FRAME_BYTES:
        raise RuntimeError("FFmpeg lieferte eine ungültige oder zu große Bildmenge.")
    if not stdout:
        raise RuntimeError("Für die lokale Objekterkennung wurden keine Bilder extrahiert.")
    return stdout


async def _extract_frames(input_path: Path, duration: float, timeout: float) -> bytes:
    """Extract frames while sharing the device-wide native media admission slot."""
    async with ffmpeg_process_slot():
        return await _extract_frames_unlocked(input_path, duration, timeout)


def _vision_inference_lock() -> asyncio.Lock:
    """Allow only one large ONNX session/inference per event loop on mobile."""
    loop = asyncio.get_running_loop()
    lock = getattr(loop, "_monster_vision_inference_lock", None)
    if lock is None:
        lock = asyncio.Lock()
        setattr(loop, "_monster_vision_inference_lock", lock)
    return lock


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
    # Validate raw-frame invariants before importing the optional runtime or allocating tensors.
    if not isinstance(raw_frames, bytes):
        raise ValueError("Vision-Frames müssen rohe Bytes sein.")
    if not raw_frames or len(raw_frames) > FRAME_BYTES * MAX_FRAMES:
        raise ValueError("Vision-Framepuffer ist leer oder überschreitet das Speicherlimit.")
    if len(raw_frames) % FRAME_BYTES:
        raise ValueError("Vision-Framepuffer enthält einen unvollständigen RGB-Frame.")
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
        # FFmpeg samples at fps=MAX_FRAMES/duration; preserve that fixed
        # interval even if a truncated input yields fewer frames than the cap.
        timestamp = index * duration / MAX_FRAMES
        samples.append({
            # Keep full precision internally: rounding to milliseconds aliases
            # distinct samples for valid sub-8ms clips and breaks tracker ordering.
            "timestamp_seconds": timestamp,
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
    if isinstance(duration, bool) or not isinstance(duration, (int, float)):
        raise ValueError("Die Videodauer für die lokale Objekterkennung ist ungültig.")
    try:
        duration_value = float(duration)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError("Die Videodauer für die lokale Objekterkennung ist ungültig.") from exc
    if not math.isfinite(duration_value) or not 0 < duration_value <= 600:
        raise ValueError("Die Videodauer für die lokale Objekterkennung ist ungültig.")
    # A model may occupy hundreds of MiB. Keep model creation and inference
    # inside one per-loop slot so parallel jobs cannot multiply that footprint.
    async with _vision_inference_lock():
        frames = await _extract_frames(Path(input_path), duration_value, timeout=120.0)
        session, input_name, output_name = _load_session(model, int(raw_threads))
        inference = asyncio.create_task(asyncio.to_thread(
            _infer_frames, frames, duration_value, session, input_name, output_name,
            scene_changes,
        ))
        try:
            try:
                samples = await asyncio.shield(inference)
            except asyncio.CancelledError:
                # Cancelling asyncio.to_thread does not stop its native worker
                # thread. Drain it before releasing the model slot, otherwise
                # a replacement job can start a second ONNX session in parallel.
                try:
                    await inference
                finally:
                    raise
        finally:
            # Drop the raw frame buffer and ONNX session before building reports.
            del session, frames, inference
    tracked_ids = {detection["track_id"] for sample in samples
                   for detection in sample["detections"]
                   if isinstance(detection.get("track_id"), str)}
    preview = _tracking_preview(samples, scene_changes)
    return {"status": "onnx_yolov8_coco", "samples": samples,
            "tracking": "conservative_iou", "track_count": len(tracked_ids),
            "tracking_preview": preview,
            "scene_transition_candidates": _scene_transition_candidates(samples, scene_changes),
            "track_switch_diagnostics": _track_switch_diagnostics(samples, scene_changes)}

def _track_switch_diagnostics(
    samples: list[dict[str, Any]],
    scene_changes: list[float] | None = None,
) -> dict[str, Any]:
    """Flag suspicious within-scene track continuity; never assert real identity."""
    if not isinstance(samples, list) or len(samples) > MAX_FRAMES:
        raise ValueError("Die Switch-Diagnose überschreitet das Frame-Limit.")
    cuts = [] if scene_changes is None else scene_changes
    if not isinstance(cuts, list) or len(cuts) > 100:
        raise ValueError("Die Switch-Szenenwechsel sind ungültig.")
    def finite_number(value: Any) -> float | None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        try:
            number = float(value)
        except (OverflowError, TypeError, ValueError):
            return None
        return number if math.isfinite(number) else None

    checked_cuts: list[float] = []
    previous_cut = -1.0
    for cut in cuts:
        numeric_cut = finite_number(cut)
        if numeric_cut is None or numeric_cut < 0 or numeric_cut <= previous_cut:
            raise ValueError("Switch-Szenenwechsel müssen endlich und aufsteigend sein.")
        checked_cuts.append(numeric_cut)
        previous_cut = numeric_cut
    ordered: list[tuple[float, dict[str, Any]]] = []
    for sample in samples:
        if not isinstance(sample, dict):
            raise ValueError("Switch-Samples müssen Objekte sein.")
        timestamp = sample.get("timestamp_seconds")
        detections = sample.get("detections", [])
        numeric_timestamp = finite_number(timestamp)
        if numeric_timestamp is None or numeric_timestamp < 0:
            raise ValueError("Switch-Zeitstempel müssen endlich und nichtnegativ sein.")
        if not isinstance(detections, list) or len(detections) > MAX_DETECTIONS:
            raise ValueError("Switch-Detections sind ungültig.")
        ordered.append((numeric_timestamp, sample))
    ordered.sort(key=lambda pair: pair[0])
    times = [pair[0] for pair in ordered]
    if any(right <= left for left, right in zip(times, times[1:])):
        raise ValueError("Switch-Zeitstempel müssen eindeutig sein.")
    if checked_cuts and times and checked_cuts[-1] > times[-1]:
        raise ValueError("Ein Switch-Szenenwechsel liegt außerhalb der Bildzeitstempel.")
    if checked_cuts and times and checked_cuts[0] <= times[0]:
        # A cut at/before the first sampled instant cannot be verified as a
        # transition within this sampled timeline; caller should pass only cuts
        # represented by a subsequent sample boundary.
        raise ValueError("Ein Switch-Szenenwechsel muss nach dem ersten Bildzeitstempel liegen.")
    events: list[dict[str, Any]] = []
    history: dict[str, tuple[float, str, list[float], int]] = {}
    for timestamp, sample in ordered:
        scene = sum(cut <= timestamp for cut in checked_cuts)
        frame_track_ids: set[str] = set()
        for detection in sample.get("detections", []):
            if not isinstance(detection, dict):
                raise ValueError("Switch-Detection muss ein Objekt sein.")
            track_id = detection.get("track_id")
            if not isinstance(track_id, str) or not track_id or len(track_id) > 64:
                continue
            if track_id in frame_track_ids:
                raise ValueError("Eine Switch-Track-ID darf pro Frame nur einmal vorkommen.")
            frame_track_ids.add(track_id)
            label = detection.get("label", "object")
            if not isinstance(label, str) or not label or len(label) > 64:
                raise ValueError("Switch-Label ist ungültig.")
            box = detection.get("box")
            if not isinstance(box, list) or len(box) != 4:
                raise ValueError("Switch-Box muss gültig und normalisiert sein.")
            numeric_box = [finite_number(value) for value in box]
            if (any(value is None for value in numeric_box)
                    or not (0 <= numeric_box[0] < numeric_box[2] <= 1
                            and 0 <= numeric_box[1] < numeric_box[3] <= 1)):
                raise ValueError("Switch-Box muss gültig und normalisiert sein.")
            prior = history.get(track_id)
            if prior:
                old_time, old_label, old_box, old_scene = prior
                elapsed = timestamp - old_time
                if old_scene != scene:
                    events.append({"track_id": track_id, "timestamp_seconds": round(timestamp, 3),
                                  "reason": "track_id_reused_across_scene_cut",
                                  "severity": "high"})
                elif label != old_label:
                    events.append({"track_id": track_id, "timestamp_seconds": round(timestamp, 3),
                                  "reason": "label_changed_without_new_track_id",
                                  "severity": "high"})
                else:
                    old_cx, old_cy, *_ = _box_geometry(old_box)
                    cx, cy, *_ = _box_geometry(box)
                    distance = math.hypot(cx-old_cx, cy-old_cy)
                    # Allow box-size variation and modest detector jitter; report only
                    # gross teleport-like jumps inconsistent with bounded motion.
                    limit = min(0.45, 0.15 + MAX_TRACK_SPEED * math.sqrt(2) * elapsed)
                    if distance > limit:
                        events.append({"track_id": track_id, "timestamp_seconds": round(timestamp, 3),
                                      "reason": "implausible_same_scene_displacement",
                                      "distance": round(distance, 4), "allowed": round(limit, 4),
                                      "severity": "high"})
            history[track_id] = (timestamp, label, [float(v) for v in numeric_box], scene)
    return {"scope": "heuristic_suspicion_only",
            "identity_warning": "Verdachtsmarker sind keine bestätigte Identitäts- oder Track-Switch-Erkennung.",
            "suspected_switch_count": len(events), "events": events[:MAX_FRAMES * MAX_DETECTIONS]}

