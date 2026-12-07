import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from engines import vision_analysis


class _Rows:
    def __init__(self, rows):
        self.rows = rows
        self.shape = (len(rows), len(rows[0]) if rows else 84)

    def __iter__(self):
        return iter(self.rows)


class _Plane:
    def __init__(self, rows):
        self.rows = rows
        self.shape = (84, len(rows))

    @property
    def T(self):
        return _Rows([[row[column] for row in self.rows] for column in range(84)])


class _FakeTensor:
    def __init__(self, rows, feature_count=84):
        self.rows = rows
        self.shape = (1, feature_count, len(rows))

    def __getitem__(self, index):
        if index != 0:
            raise IndexError(index)
        return _Plane(self.rows)


class VisionDecoderTests(unittest.TestCase):
    def _output(self, rows):
        values = []
        for class_id, confidence, x, y, width, height in rows:
            row = [x, y, width, height] + [0.0] * 80
            row[4 + class_id] = confidence
            values.append(row)
        return _FakeTensor(values)

    def test_decodes_people_vehicles_and_other_objects(self):
        output = self._output([
            (0, 0.91, 160, 160, 100, 200),
            (2, 0.88, 100, 150, 120, 80),
            (63, 0.79, 220, 220, 40, 40),
        ])
        result = vision_analysis._decode_yolov8(output)
        self.assertEqual([item["category"] for item in result],
                         ["person", "vehicle", "object"])
        self.assertEqual(result[0]["label"], "person")
        self.assertEqual(result[1]["label"], "car")
        self.assertTrue(all(0 <= item["composition_score"] <= 1 for item in result))

    def test_rejects_unsupported_model_output_shape(self):
        with self.assertRaisesRegex(ValueError, "YOLOv8-COCO-80"):
            vision_analysis._decode_yolov8(_FakeTensor([], feature_count=85))

    def test_suppresses_duplicate_overlapping_boxes(self):
        result = vision_analysis._decode_yolov8(self._output([
            (2, 0.95, 160, 160, 100, 100),
            (2, 0.90, 161, 160, 100, 100),
        ]))
        self.assertEqual(len(result), 1)

    def test_caps_detections_and_ignores_invalid_confidence(self):
        rows = [(0, 0.9, 160, 160, 20, 20) for _ in range(25)]
        rows.append((1, float("nan"), 100, 100, 30, 30))
        result = vision_analysis._decode_yolov8(self._output(rows))
        self.assertLessEqual(len(result), vision_analysis.MAX_DETECTIONS)


class VisionResourceLimitTests(unittest.IsolatedAsyncioTestCase):
    async def test_no_model_uses_offline_disabled_fallback(self):
        with patch.dict("os.environ", {}, clear=True):
            result = await vision_analysis.analyze_local_objects("unused.mp4", 10.0)
        self.assertEqual(result, {"status": "disabled", "samples": [], "scene_scores": {}})

    async def test_rejects_model_symlink_before_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "model.onnx"
            model.write_bytes(b"fixture")
            link = root / "linked.onnx"
            link.symlink_to(model)
            with patch.dict("os.environ", {"MONSTER_VISION_MODEL": str(link)}):
                with self.assertRaisesRegex(ValueError, "symbolischer Link"):
                    await vision_analysis.analyze_local_objects("unused.mp4", 10.0)

    async def test_rejects_cpu_thread_count_above_two(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "model.onnx"
            model.write_bytes(b"fixture")
            with patch.dict("os.environ", {
                "MONSTER_VISION_MODEL": str(model),
                "MONSTER_VISION_CPU_THREADS": "3",
            }):
                with self.assertRaisesRegex(ValueError, "nur 1 oder 2"):
                    await vision_analysis.analyze_local_objects("unused.mp4", 10.0)

    async def test_model_load_failure_is_handled_by_caller_as_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "model.onnx"
            model.write_bytes(b"fixture")
            with patch.dict("os.environ", {"MONSTER_VISION_MODEL": str(model)}), \
                 patch.object(vision_analysis, "_extract_frames", new=AsyncMock(return_value=b"x" * vision_analysis.FRAME_BYTES)), \
                 patch.object(vision_analysis, "_load_session", side_effect=RuntimeError("optional runtime missing")):
                with self.assertRaisesRegex(RuntimeError, "runtime missing"):
                    await vision_analysis.analyze_local_objects("unused.mp4", 10.0)


class VisionSceneAggregationTests(unittest.TestCase):
    def test_aggregates_object_categories_and_composition_per_scene(self):
        segments = [
            {"index": 1, "start_seconds": 0.0, "end_seconds": 5.0},
            {"index": 2, "start_seconds": 5.0, "end_seconds": 10.0},
        ]
        samples = [
            {"timestamp_seconds": 1.0, "composition_score": 0.8,
             "detections": [{"category": "person", "label": "person"}]},
            {"timestamp_seconds": 6.0, "composition_score": 0.2,
             "detections": [{"category": "vehicle", "label": "car"}]},
        ]
        result = vision_analysis._scene_vision_scores(segments, samples)
        self.assertEqual(result[1]["categories"]["person"], 1)
        self.assertEqual(result[2]["labels"], ["car"])
        self.assertEqual(result[1]["score"], 0.8)
