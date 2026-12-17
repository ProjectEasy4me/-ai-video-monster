import asyncio
import importlib.util
import os
import shutil
import subprocess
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
        return _Rows(self.rows)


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

    def test_rejects_nonfinite_and_non_numeric_tensor_dimensions(self):
        for dimension in (float("nan"), float("inf"), "84", True, 84.5):
            with self.subTest(dimension=dimension):
                with self.assertRaisesRegex(ValueError, "gültigen Tensor"):
                    vision_analysis._decode_yolov8(_FakeTensor([], feature_count=dimension))

    def test_rejects_fractional_tensor_dimensions_instead_of_truncating(self):
        with self.assertRaisesRegex(ValueError, "gültigen Tensor"):
            vision_analysis._decode_yolov8(_FakeTensor([], feature_count=84.5))

    def test_rejects_unsupported_model_output_shape(self):
        with self.assertRaisesRegex(ValueError, "YOLOv8-COCO-80"):
            vision_analysis._decode_yolov8(_FakeTensor([], feature_count=85))

    def test_decoder_rejects_overflowing_tensor_values_as_value_error(self):
        row = [160, 160, 40, 40] + [0.0] * 80
        row[4] = 10 ** 1000
        with self.assertRaisesRegex(ValueError, "nicht konvertierbare"):
            vision_analysis._decode_yolov8(_FakeTensor([row]))

    def test_invalid_high_class_score_does_not_hide_valid_class(self):
        row = [160, 160, 40, 40] + [0.0] * 80
        row[4] = 0.82
        row[5] = 1.7
        result = vision_analysis._decode_yolov8(_FakeTensor([row]))
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["label"], "person")
        self.assertEqual(result[0]["confidence"], 0.82)

    def test_boolean_model_row_is_skipped_without_masking_valid_detection(self):
        malformed = [160, 160, 40, 40] + [0.0] * 80
        malformed[4] = True  # bool converts to 1.0, but isn't a model score
        valid = [160, 160, 40, 40] + [0.0] * 80
        valid[4 + 2] = 0.88
        result = vision_analysis._decode_yolov8(_FakeTensor([malformed, valid]))
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["label"], "car")
        self.assertEqual(result[0]["confidence"], 0.88)

    def test_decoder_rejects_raw_boxes_outside_model_canvas(self):
        result = vision_analysis._decode_yolov8(self._output([
            (2, 0.97, 160, 160, 321, 100),  # oversized width
            (0, 0.95, 321, 160, 40, 40),    # off-canvas center
            (2, 0.88, 20, 160, 100, 100),   # valid edge-clipped box
        ]))
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["label"], "car")
        self.assertEqual(result[0]["box"], [0.0, 0.3438, 0.2188, 0.6562])

    def test_suppresses_duplicate_overlapping_boxes(self):
        result = vision_analysis._decode_yolov8(self._output([
            (2, 0.95, 160, 160, 100, 100),
            (2, 0.90, 161, 160, 100, 100),
        ]))
        self.assertEqual(len(result), 1)

    def test_decoder_rejects_invalid_confidence_threshold(self):
        for threshold in (True, -0.01, 1.01, float("nan"), float("inf"), "0.5", None, 10 ** 1000):
            with self.subTest(threshold=threshold), self.assertRaisesRegex(ValueError, "Konfidenz"):
                vision_analysis._decode_yolov8(self._output([]), confidence=threshold)

    def test_caps_detections_and_ignores_invalid_confidence(self):
        rows = [(0, 0.9, 160, 160, 20, 20) for _ in range(25)]
        rows.append((1, float("nan"), 100, 100, 30, 30))
        result = vision_analysis._decode_yolov8(self._output(rows))
        self.assertLessEqual(len(result), vision_analysis.MAX_DETECTIONS)


class VisionFFmpegStdinIsolationTests(unittest.IsolatedAsyncioTestCase):
    async def test_frame_extraction_disables_inherited_terminal_input(self):
        class Reader:
            def __init__(self, payload):
                self.payload = payload
                self.read_once = False
            async def read(self, _size):
                if self.read_once:
                    return b""
                self.read_once = True
                return self.payload

        class Child:
            returncode = 0
            def __init__(self):
                self.stdout = Reader(bytes(vision_analysis.FRAME_BYTES))
                self.stderr = Reader(b"")
            async def wait(self):
                return 0

        child = Child()
        with patch(
            "engines.vision_analysis.asyncio.create_subprocess_exec",
            new=AsyncMock(return_value=child),
        ) as spawn:
            result = await vision_analysis._extract_frames_unlocked(
                Path("clip.mp4"), 8.0, 2.0
            )
        self.assertEqual(len(result), vision_analysis.FRAME_BYTES)
        command = spawn.await_args.args
        self.assertIn("-nostdin", command)
        self.assertEqual(
            spawn.await_args.kwargs.get("start_new_session"),
            os.name == "posix",
        )


class VisionResourceLimitTests(unittest.IsolatedAsyncioTestCase):
    async def test_frame_extraction_uses_one_deadline_for_pipe_drain_and_reap(self):
        import time

        class DelayedEOFReader:
            async def read(self, _size):
                await asyncio.sleep(0.07)
                return b""

        class HangingChild:
            def __init__(self):
                self.stdout = DelayedEOFReader()
                self.stderr = DelayedEOFReader()
                self.returncode = None
                self.stopped = asyncio.Event()

            async def wait(self):
                await self.stopped.wait()
                return self.returncode

            def terminate(self):
                self.returncode = -15
                self.stopped.set()

            def kill(self):
                self.returncode = -9
                self.stopped.set()

        child = HangingChild()
        with patch(
            "engines.vision_analysis.asyncio.create_subprocess_exec",
            new=AsyncMock(return_value=child),
        ):
            started = time.monotonic()
            with self.assertRaisesRegex(RuntimeError, "Zeitlimit"):
                await vision_analysis._extract_frames(Path("unused.mp4"), 10, 0.08)
            elapsed = time.monotonic() - started

        self.assertLess(elapsed, 0.14, "pipe drain and process reap must not each consume a full timeout")
        self.assertIsNotNone(child.returncode)

    async def test_frame_extractor_rejects_bad_limits_before_child_spawn(self):
        for duration, timeout in ((10, 0), (10, float("nan")), (10, 181),
                                  (10 ** 1000, 10), (10, True), (0, 10)):
            with self.subTest(duration=duration, timeout=timeout), patch(
                "engines.vision_analysis.asyncio.create_subprocess_exec",
                new=AsyncMock(),
            ) as spawn:
                with self.assertRaises(ValueError):
                    await vision_analysis._extract_frames(Path("unused.mp4"), duration, timeout)
                spawn.assert_not_awaited()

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


    async def test_duration_overflow_is_rejected_without_ffmpeg_spawn(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "model.onnx"
            model.write_bytes(b"fixture")
            with patch.dict("os.environ", {"MONSTER_VISION_MODEL": str(model)}), \
                 patch.object(vision_analysis, "_extract_frames", new=AsyncMock()) as extract:
                for duration in (True, "10", 10 ** 1000, float("inf"), float("nan"), 0, 601):
                    with self.subTest(duration=duration), self.assertRaisesRegex(ValueError, "Videodauer"):
                        await vision_analysis.analyze_local_objects("unused.mp4", duration)
                extract.assert_not_awaited()

class VisionTrackingTests(unittest.TestCase):
    def _detection(self, label="car", box=None):
        return {"label": label, "category": "vehicle" if label == "car" else "object",
                "confidence": 0.9, "box": box or [0.2, 0.2, 0.4, 0.5],
                "composition_score": 0.8}

    def test_same_frame_duplicate_boxes_are_marked_ambiguous_not_fabricated_tracks(self):
        duplicate = self._detection(box=[0.2, 0.2, 0.5, 0.5])
        near_duplicate = self._detection(box=[0.201, 0.2, 0.501, 0.5])
        result = vision_analysis._track_detections([
            {"timestamp_seconds": 0.0, "detections": [duplicate, near_duplicate]},
            {"timestamp_seconds": 1.0, "detections": [self._detection(box=[0.22, 0.2, 0.52, 0.5])]},
        ])
        first = result[0]["detections"]
        self.assertEqual(first[0]["tracking_status"], "new")
        self.assertEqual(first[0]["track_id"], "obj-001")
        self.assertEqual(first[1]["tracking_status"], "duplicate_suppressed")
        self.assertIsNone(first[1]["track_id"])
        # The strongest representative preserves continuity into the next frame.
        next_detection = result[1]["detections"][0]
        self.assertEqual(next_detection["tracking_status"], "matched")
        self.assertEqual(next_detection["track_id"], "obj-001")

    def test_tracker_rejects_overflowing_box_coordinates_without_overflow_error(self):
        huge = 10 ** 10000
        for index, box in enumerate(([0.1, 0.1, huge, 0.3], [0.1, 0.1, 0.3, -huge])):
            with self.subTest(box_case=index):
                sample = {"timestamp_seconds": 0.0, "detections": [
                    {"label": "car", "box": box, "confidence": 0.9}
                ]}
                with self.assertRaisesRegex(ValueError, "Koordinaten"):
                    vision_analysis._track_detections([sample])

    def test_tracker_rejects_overflowing_confidence(self):
        malformed = self._detection(box=[0.201, 0.2, 0.501, 0.5])
        malformed["confidence"] = 10 ** 1000
        with self.assertRaisesRegex(ValueError, "Konfidenz"):
            vision_analysis._track_detections([
                {"timestamp_seconds": 0.0, "detections": [malformed]},
            ])

    def test_keeps_temporary_id_for_same_object_between_samples(self):
        samples = [
            {"timestamp_seconds": 0.0, "detections": [self._detection()]},
            {"timestamp_seconds": 1.0, "detections": [
                self._detection(box=[0.21, 0.2, 0.41, 0.5])]},
        ]
        result = vision_analysis._track_detections(samples)
        self.assertEqual(result[0]["detections"][0]["track_id"],
                         result[1]["detections"][0]["track_id"])
        self.assertEqual(result[0]["detections"][0]["track_id"], "obj-001")

    def test_tracker_rejects_empty_or_oversized_labels(self):
        for label in ("", "x" * 65):
            with self.subTest(label_length=len(label)), self.assertRaisesRegex(ValueError, "ungültige Geometrie"):
                vision_analysis._track_detections([
                    {"timestamp_seconds": 0.0, "detections": [self._detection(label)]},
                ])

    def test_tracker_rejects_invalid_optional_confidence(self):
        for value in (True, float("nan"), float("inf"), -0.01, 1.01, "0.8"):
            with self.subTest(value=value):
                sample = {"timestamp_seconds": 0.0, "detections": [
                    {"label": "car", "box": [0.1, 0.1, 0.3, 0.3], "confidence": value}
                ]}
                with self.assertRaisesRegex(ValueError, "Konfidenz"):
                    vision_analysis._track_detections([sample])

        huge = 10 ** 10000
        sample = {"timestamp_seconds": 0.0, "detections": [
            {"label": "car", "box": [0.1, 0.1, 0.3, 0.3], "confidence": huge}
        ]}
        with self.assertRaisesRegex(ValueError, "Konfidenz"):
            vision_analysis._track_detections([sample])

    def test_tracker_rejects_malformed_sample_and_timestamp_types(self):
        invalid_samples = [
            None, [], {"detections": []},
            {"timestamp_seconds": True, "detections": []},
            {"timestamp_seconds": "0", "detections": []},
            {"timestamp_seconds": float("nan"), "detections": []},
            {"timestamp_seconds": float("inf"), "detections": []},
            {"timestamp_seconds": -1, "detections": []},
            {"timestamp_seconds": 0, "detections": {}},
        ]
        for sample in invalid_samples:
            with self.subTest(sample=sample), self.assertRaises(ValueError):
                vision_analysis._track_detections([sample])

    def test_tracker_rejects_overflowing_scene_cut_timestamp(self):
        samples = [{"timestamp_seconds": 0.0, "detections": []}]
        with self.assertRaisesRegex(ValueError, "Szenenwechsel"):
            vision_analysis._track_detections(samples, [10 ** 1000])

    def test_tracker_rejects_duplicate_timestamps_without_type_errors(self):
        samples = [{"timestamp_seconds": 1, "detections": []},
                   {"timestamp_seconds": 1.0, "detections": []}]
        with self.assertRaisesRegex(ValueError, "eindeutig"):
            vision_analysis._track_detections(samples)

    def test_does_not_merge_different_classes_or_separated_objects(self):
        samples = [
            {"timestamp_seconds": 0.0, "detections": [self._detection()]},
            {"timestamp_seconds": 1.0, "detections": [
                self._detection("truck", [0.2, 0.2, 0.4, 0.5])]},
        ]
        result = vision_analysis._track_detections(samples)
        self.assertNotEqual(result[0]["detections"][0]["track_id"],
                            result[1]["detections"][0]["track_id"])

    def test_hard_scene_cut_always_starts_fresh_track_ids(self):
        samples = [
            {"timestamp_seconds": 0.0, "detections": [self._detection()]},
            {"timestamp_seconds": 1.0, "detections": [
                self._detection(box=[0.205, 0.2, 0.405, 0.5])]},
        ]
        result = vision_analysis._track_detections(samples, [0.5])
        self.assertEqual(result[0]["detections"][0]["track_id"], "obj-001")
        self.assertEqual(result[1]["detections"][0]["track_id"], "obj-002")

    def test_single_low_confidence_candidate_is_ambiguous_not_falsely_new(self):
        # This geometry yields a plausible score (~0.41): above the broad
        # candidate floor (0.35), but below TRACK_MATCH_SCORE (0.52).
        # It must not be relabelled as a brand-new physical object.
        samples = [
            {"timestamp_seconds": 0.0, "detections": [
                self._detection(box=[0.2, 0.2, 0.4, 0.5])]},
            {"timestamp_seconds": 1.0, "detections": [
                self._detection(box=[0.3, 0.2, 0.5, 0.5])]},
        ]
        result = vision_analysis._track_detections(samples)
        first = result[0]["detections"][0]
        second = result[1]["detections"][0]
        self.assertEqual(first["tracking_status"], "new")
        self.assertEqual(second["tracking_status"], "ambiguous")
        self.assertIsNone(second["track_id"])
        self.assertNotEqual(first["track_id"], second["track_id"])

    def test_track_identity_survives_short_occlusion_without_scene_cut(self):
        samples = [
            {"timestamp_seconds": 0.0, "detections": [self._detection()]},
            {"timestamp_seconds": 1.0, "detections": []},
            {"timestamp_seconds": 2.0, "detections": [
                self._detection(box=[0.205, 0.2, 0.405, 0.5])]},
        ]
        result = vision_analysis._track_detections(samples)
        self.assertEqual(result[0]["detections"][0]["track_id"], "obj-001")
        self.assertEqual(result[2]["detections"][0]["track_id"], "obj-001")
        self.assertEqual(result[2]["detections"][0]["tracking_status"], "matched")

    def test_track_identity_is_not_carried_across_scene_cut_after_occlusion(self):
        samples = [
            {"timestamp_seconds": 0.0, "detections": [self._detection()]},
            {"timestamp_seconds": 1.0, "detections": []},
            {"timestamp_seconds": 2.0, "detections": [
                self._detection(box=[0.205, 0.2, 0.405, 0.5])]},
        ]
        result = vision_analysis._track_detections(samples, [1.5])
        self.assertEqual(result[0]["detections"][0]["track_id"], "obj-001")
        self.assertEqual(result[2]["detections"][0]["track_id"], "obj-002")
        self.assertEqual(result[2]["detections"][0]["tracking_status"], "new")

    def test_motion_prediction_preserves_id_for_fast_linear_motion(self):
        boxes = [
            [0.10, 0.2, 0.20, 0.3],
            [0.14, 0.2, 0.24, 0.3],
            [0.20, 0.2, 0.30, 0.3],
        ]
        samples = [{"timestamp_seconds": float(index),
                    "detections": [self._detection(box=box)]}
                   for index, box in enumerate(boxes)]
        result = vision_analysis._track_detections(samples)
        ids = [sample["detections"][0]["track_id"] for sample in result]
        self.assertEqual(ids, ["obj-001", "obj-001", "obj-001"])
        self.assertEqual(result[1]["detections"][0]["tracking_status"], "matched")
        self.assertGreater(result[1]["detections"][0]["speed"], 0)
        self.assertIsNotNone(result[1]["detections"][0]["association_score"])

    def test_ambiguous_overlapping_objects_are_not_swapped(self):
        samples = [
            {"timestamp_seconds": 0.0, "detections": [
                self._detection(box=[0.10, 0.2, 0.30, 0.5]),
                self._detection(box=[0.70, 0.2, 0.90, 0.5])]},
            {"timestamp_seconds": 1.0, "detections": [
                self._detection(box=[0.30, 0.2, 0.50, 0.5]),
                self._detection(box=[0.50, 0.2, 0.70, 0.5])]},
            {"timestamp_seconds": 2.0, "detections": [
                self._detection(box=[0.40, 0.2, 0.60, 0.5])]},
        ]
        result = vision_analysis._track_detections(samples)
        first_ids = {d["track_id"] for d in result[0]["detections"]}
        self.assertEqual(len(first_ids), 2)
        # One merged/occluded detection must not be assigned to either contender.
        self.assertIsNone(result[2]["detections"][0]["track_id"])
        self.assertEqual(result[2]["detections"][0]["tracking_status"], "ambiguous")
        self.assertNotIn(result[2]["detections"][0]["track_id"], first_ids)

    def test_crossing_objects_are_not_misidentified_after_ambiguous_occlusion(self):
        samples = [
            {"timestamp_seconds": 0.0, "detections": [
                self._detection(box=[0.20, 0.2, 0.50, 0.5]),
                self._detection(box=[0.50, 0.2, 0.80, 0.5]),
            ]},
            {"timestamp_seconds": 0.1, "detections": [
                self._detection(box=[0.24, 0.2, 0.54, 0.5]),
                self._detection(box=[0.46, 0.2, 0.76, 0.5]),
            ]},
            {"timestamp_seconds": 0.3, "detections": [
                self._detection(box=[0.35, 0.2, 0.65, 0.5]),
            ]},
            {"timestamp_seconds": 0.5, "detections": [
                self._detection(box=[0.50, 0.2, 0.80, 0.5]),
                self._detection(box=[0.20, 0.2, 0.50, 0.5]),
            ]},
        ]
        result = vision_analysis._track_detections(samples)
        first = result[0]["detections"]
        crossing = result[2]["detections"][0]
        after = result[3]["detections"]
        self.assertEqual({item["track_id"] for item in first}, {"obj-001", "obj-002"})
        self.assertIsNone(crossing["track_id"])
        self.assertEqual(crossing["tracking_status"], "ambiguous")
        # When both objects reappear at each other's previous locations,
        # geometry alone cannot prove which identity crossed. Fail closed
        # rather than silently swapping IDs between the two objects.
        self.assertEqual({item["track_id"] for item in after}, {None})
        self.assertTrue(all(item["tracking_status"] == "ambiguous" for item in after))
        self.assertTrue(
            {item["track_id"] for item in first}.isdisjoint(
                {item["track_id"] for item in after}
            )
        )

    def test_expires_tracks_after_long_gaps_and_caps_active_tracks(self):
        first = {"timestamp_seconds": 0.0,
                 "detections": [self._detection()]}
        later = {"timestamp_seconds": 200.0,
                 "detections": [self._detection()]}
        result = vision_analysis._track_detections([first, later])
        self.assertNotEqual(result[0]["detections"][0]["track_id"],
                            result[1]["detections"][0]["track_id"])
        many = {"timestamp_seconds": 0.0, "detections": [
            self._detection(box=[i / 100, 0.2, i / 100 + 0.005, 0.21])
            for i in range(20)
        ]}
        capped = vision_analysis._track_detections([many, {
            "timestamp_seconds": 1.0,
            "detections": [self._detection(box=[0.8, 0.8, 0.9, 0.9]) for _ in range(20)]
        }, {
            "timestamp_seconds": 2.0,
            "detections": [self._detection(box=[0.8, 0.8, 0.9, 0.9]) for _ in range(20)]
        }])
        ids = [d["track_id"] for d in capped[1]["detections"]]
        self.assertLessEqual(len([value for value in ids if value]), vision_analysis.MAX_TRACKS)
        self.assertEqual(sum(d["track_id"] is not None for d in capped[2]["detections"]), 1)
        self.assertEqual(sum(d["tracking_status"] == "duplicate_suppressed"
                            for d in capped[2]["detections"]), 19)

    def test_tracking_preview_contains_boxes_trajectory_and_motion(self):
        samples = [
            {"timestamp_seconds": 0.0, "detections": [self._detection(box=[0.1, 0.2, 0.2, 0.3])]},
            {"timestamp_seconds": 1.0, "detections": [self._detection(box=[0.12, 0.2, 0.22, 0.3])]},
        ]
        preview = vision_analysis._tracking_preview(vision_analysis._track_detections(samples))
        self.assertEqual(preview["scope"], "temporary_within_scene_only")
        self.assertIn("keine bestätigte", preview["identity_warning"])
        self.assertEqual(preview["frame_count"], 2)
        self.assertEqual(preview["track_count"], 1)
        self.assertEqual(len(preview["tracks"][0]["trajectory"]), 2)
        self.assertGreater(preview["tracks"][0]["trajectory"][1]["speed"], 0)
        self.assertEqual(preview["frames"][1]["detections"][0]["box"], [0.12, 0.2, 0.22, 0.3])
        self.assertEqual(preview["frames"][1]["detections"][0]["velocity"],
                         preview["tracks"][0]["trajectory"][1]["velocity"])
        self.assertEqual(preview["frames"][1]["detections"][0]["speed"],
                         preview["tracks"][0]["trajectory"][1]["speed"])

    def test_tracking_preview_reports_path_metrics_and_shape(self):
        def detection(box):
            return {"track_id":"track-a","label":"car","box":box,"velocity":[0.0,0.0],"speed":0.1,"confidence":0.9}
        samples=[{"timestamp_seconds":0.0,"detections":[detection([0.0,0.0,0.1,0.1])]}, {"timestamp_seconds":1.0,"detections":[detection([0.2,0.0,0.3,0.1])]}, {"timestamp_seconds":2.0,"detections":[detection([0.4,0.0,0.5,0.1])]}]
        track=vision_analysis._tracking_preview(samples)["tracks"][0]
        self.assertAlmostEqual(track["path_length"],0.4,places=4)
        self.assertAlmostEqual(track["net_displacement"],0.4,places=4)
        self.assertEqual(track["trajectory_straightness"],1.0)
        self.assertEqual(track["trajectory_pattern"],"linear")

    def test_tracking_preview_rejects_duplicate_track_id_in_same_frame(self):
        duplicate = {"track_id": "obj-001", "label": "car",
                     "box": [0.1, 0.1, 0.2, 0.2], "velocity": [0.0, 0.0],
                     "speed": 0.0, "confidence": 0.9}
        sample = {"timestamp_seconds": 0.0,
                  "detections": [dict(duplicate), dict(duplicate, box=[0.3, 0.3, 0.4, 0.4])]}
        with self.assertRaisesRegex(ValueError, "pro Frame nur einmal"):
            vision_analysis._tracking_preview([sample])

    def test_tracking_rejects_overflowing_integer_timestamps_without_overflow_error(self):
        sample = {"timestamp_seconds": 10 ** 1000, "detections": []}
        with self.assertRaisesRegex(ValueError, "Zeitstempel"):
            vision_analysis._track_detections([sample])
        with self.assertRaisesRegex(ValueError, "Zeitstempel"):
            vision_analysis._tracking_preview([sample])

    def test_tracking_preview_rejects_invalid_timestamps_and_duplicates(self):
        for timestamp in (True, -0.1, float("nan"), float("inf"), "1"):
            with self.subTest(timestamp=timestamp), self.assertRaisesRegex(ValueError, "Zeitstempel"):
                vision_analysis._tracking_preview([{"timestamp_seconds": timestamp, "detections": []}])
        samples = [{"timestamp_seconds": 1.0, "detections": []},
                   {"timestamp_seconds": 1.0, "detections": []}]
        with self.assertRaisesRegex(ValueError, "doppelt"):
            vision_analysis._tracking_preview(samples)

    def test_tracking_preview_rejects_out_of_frame_and_nonfinite_boxes(self):
        for box in ([0.2, 0.2, 1.1, 0.5], [0.4, 0.2, 0.3, 0.5],
                    [0.2, 0.2, float("nan"), 0.5]):
            with self.subTest(box=box), self.assertRaisesRegex(ValueError, "Tracking-Box"):
                preview_sample = [{"timestamp_seconds": 0.0, "detections": [{
                    "track_id": "obj-001", "box": box, "velocity": [0.0, 0.0], "speed": 0.0,
                    "confidence": 0.9}]}]
                vision_analysis._tracking_preview(preview_sample)

    def test_tracking_preview_rejects_invalid_motion_and_confidence(self):
        base = {"track_id": "obj-001", "box": [0.1, 0.1, 0.2, 0.2],
                "velocity": [0.0, 0.0], "speed": 0.0, "confidence": 0.9}
        for field, value, message in (("speed", float("inf"), "Bewegungswerte"),
                                      ("velocity", [True, 0.0], "Bewegungswerte"),
                                      ("confidence", float("nan"), "Konfidenz"),
                                      ("confidence", 1.1, "Konfidenz")):
            detection = dict(base, **{field: value})
            with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, message):
                vision_analysis._tracking_preview([{"timestamp_seconds": 0.0,
                                                   "detections": [detection]}])

    def test_tracking_preview_ignores_empty_oversized_and_controlled_track_ids(self):
        valid = self._detection()
        valid["track_id"] = "obj-001"
        invalid_ids = ["", "   ", "x" * 65, "track\x00bad", "track\x7fbad"]
        detections = [dict(self._detection(), track_id=value) for value in invalid_ids]
        detections.append(valid)
        preview = vision_analysis._tracking_preview([
            {"timestamp_seconds": 0.0, "detections": detections},
        ])
        self.assertEqual(preview["track_count"], 1)
        self.assertEqual(preview["frames"][0]["detections"][0]["track_id"], "obj-001")
        self.assertEqual(preview["tracks"][0]["track_id"], "obj-001")

    def test_tracking_preview_marks_scene_cut_and_starts_a_new_temporary_id(self):
        samples = [
            {"timestamp_seconds": 0.0, "detections": [self._detection()]},
            {"timestamp_seconds": 1.0, "detections": [self._detection()]},
        ]
        tracked = vision_analysis._track_detections(samples, [0.5])
        preview = vision_analysis._tracking_preview(tracked, [0.5])
        self.assertNotEqual(tracked[0]["detections"][0]["track_id"],
                            tracked[1]["detections"][0]["track_id"])
        self.assertFalse(preview["frames"][0]["cut_before"])
        self.assertTrue(preview["frames"][1]["cut_before"])
        self.assertEqual(preview["frames"][1]["scene_index"], 2)

    def test_rejects_negative_scene_cuts_in_tracker_and_preview(self):
        with self.assertRaisesRegex(ValueError, "aufsteigend"):
            vision_analysis._track_detections(
                [{"timestamp_seconds": 0.0, "detections": []}], [-0.25])
        with self.assertRaisesRegex(ValueError, "aufsteigend"):
            vision_analysis._tracking_preview(
                [{"timestamp_seconds": 0.0, "detections": []}], [-0.25])

    def test_rejects_non_monotonic_scene_cuts(self):
        with self.assertRaisesRegex(ValueError, "aufsteigend"):
            vision_analysis._track_detections([], [2.0, 1.0])



    def test_scene_transition_rejects_overflowing_integer_cut_and_timestamp(self):
        with self.assertRaisesRegex(ValueError, "Szenenwechsel"):
            vision_analysis._scene_transition_candidates([], [10 ** 1000])
        with self.assertRaisesRegex(ValueError, "Samplezeiten"):
            vision_analysis._scene_transition_candidates(
                [{"timestamp_seconds": 10 ** 1000, "detections": []}], [])
        with self.assertRaisesRegex(ValueError, "Samplezeiten"):
            vision_analysis._scene_transition_candidates(
                [{"timestamp_seconds": 0.0, "detections": []},
                 {"timestamp_seconds": 10 ** 1000, "detections": []}], [])

    def test_scene_transition_ignores_malformed_detection_containers(self):
        for malformed in ("not-a-list", None, 42):
            with self.subTest(malformed=malformed):
                reports = vision_analysis._scene_transition_candidates([
                    {"timestamp_seconds": 1.0, "detections": malformed},
                    {"timestamp_seconds": 2.0, "detections": [{"track_id":"t2","label":"car","box":[0.1,0.1,0.2,0.2]}]},
                ], [1.5])
                self.assertEqual(reports[0]["candidate_count"], 0)
        reports = vision_analysis._scene_transition_candidates([
            {"timestamp_seconds": 1.0, "detections": ["bad-item", {"track_id":"t1","label":"car","box":[0.1,0.1,0.2,0.2]}]},
            {"timestamp_seconds": 2.0, "detections": [{"track_id":"t2","label":"car","box":[0.1,0.1,0.2,0.2]}]},
        ], [1.5])
        self.assertEqual(reports[0]["candidate_count"], 1)

    def test_scene_transition_skips_overflowing_box_coordinates(self):
        reports = vision_analysis._scene_transition_candidates([
            {"timestamp_seconds": 1.0, "detections": [
                {"track_id":"old","label":"car","box":[10 ** 1000,0,1,1]},
                {"track_id":"old-valid","label":"car","box":[0.1,0.1,0.3,0.3]}]},
            {"timestamp_seconds": 2.0, "detections": [
                {"track_id":"new","label":"car","box":[0.1,0.1,0.3,0.3]}]},
        ], [1.5])
        self.assertEqual(reports[0]["candidate_count"], 1)
        self.assertEqual(reports[0]["candidates"][0]["previous_track_id"], "old-valid")

    def test_scene_transition_visual_candidate_does_not_link_identity(self):
        samples=[{"timestamp_seconds":1.5,"detections":[{"track_id":"obj-001","label":"car","box":[0.10,0.2,0.25,0.4]}]},{"timestamp_seconds":2.0,"detections":[{"track_id":"obj-002","label":"car","box":[0.11,0.2,0.26,0.4]}]}]
        report=vision_analysis._scene_transition_candidates(samples,[2.0])[0]
        self.assertEqual(report["candidate_count"],1)
        self.assertEqual(report["candidates"][0]["decision"],"candidate_only_not_identity")

    def test_scene_transition_matches_unicode_canonical_class_labels(self):
        samples = [
            {"timestamp_seconds": 1.0, "detections": [{"track_id":"old", "label":"Café", "box":[0.1,0.2,0.3,0.4]}]},
            {"timestamp_seconds": 2.0, "detections": [{"track_id":"new", "label":"Cafe" + "\u0301", "box":[0.11,0.2,0.31,0.4]}]},
        ]
        report = vision_analysis._scene_transition_candidates(samples, [2.0])[0]
        self.assertEqual(report["candidate_count"], 1)
        self.assertEqual(report["candidates"][0]["previous_track_id"], "old")

    def test_scene_transition_filters_malformed_entries_before_detection_cap(self):
        left = [{"bad": True} for _ in range(vision_analysis.MAX_DETECTIONS)]
        left.append({"track_id": "old", "label": "car", "box": [0.1, 0.2, 0.3, 0.4]})
        right = [{"track_id": "new", "label": "car", "box": [0.11, 0.2, 0.31, 0.4]}]
        samples = [{"timestamp_seconds": 1.0, "detections": left},
                   {"timestamp_seconds": 2.0, "detections": right}]
        report = vision_analysis._scene_transition_candidates(samples, [2.0])[0]
        self.assertEqual(report["candidate_count"], 1)
        self.assertEqual(report["candidates"][0]["previous_track_id"], "old")

    def test_scene_transition_ambiguous_multiple_objects_is_not_linked(self):
        left=[{"track_id":"old-a","label":"car","box":[0.1,0.1,0.3,0.3]},{"track_id":"old-b","label":"car","box":[0.1,0.1,0.3,0.3]}]
        right=[{"track_id":"new-a","label":"car","box":[0.1,0.1,0.3,0.3]}]
        report=vision_analysis._scene_transition_candidates([{"timestamp_seconds":1.0,"detections":left},{"timestamp_seconds":2.0,"detections":right}],[2.0])[0]
        self.assertEqual(report["candidate_count"],0)

    def test_scene_transition_rejects_duplicate_timestamps(self):
        with self.assertRaisesRegex(ValueError,"eindeutig"):
            vision_analysis._scene_transition_candidates([{"timestamp_seconds":1.0,"detections":[]},{"timestamp_seconds":1.0,"detections":[]}],[0.5])


class VisionSyntheticFFmpegTests(unittest.IsolatedAsyncioTestCase):
    async def test_ffmpeg_synthetic_cut_keeps_ids_separate_and_reports_candidate(self):
        if not shutil.which('ffmpeg'): self.skipTest('FFmpeg is not installed')
        with tempfile.TemporaryDirectory() as directory:
            video=Path(directory)/'two-scenes.mp4'
            cmd=['ffmpeg','-hide_banner','-loglevel','error','-y','-f','lavfi','-i','color=c=black:s=320x320:r=4:d=2','-f','lavfi','-i','color=c=black:s=320x320:r=4:d=2','-filter_complex','[0:v]drawbox=x=20:y=120:w=36:h=36:color=white:t=fill[a];[1:v]drawbox=x=24:y=120:w=36:h=36:color=white:t=fill[b];[a][b]concat=n=2:v=1:a=0,format=yuv420p[v]','-map','[v]','-an','-c:v','libx264','-pix_fmt','yuv420p',str(video)]
            subprocess.run(cmd,check=True,capture_output=True,timeout=30)
            raw=await vision_analysis._extract_frames(video,4.0,30.0); samples=[]
            for idx in range(vision_analysis.MAX_FRAMES):
                frame=raw[idx*vision_analysis.FRAME_BYTES:(idx+1)*vision_analysis.FRAME_BYTES]; xs=[]; ys=[]
                for pixel in range(vision_analysis.MODEL_INPUT**2):
                    off=pixel*3
                    if frame[off]>160 and frame[off+1]>160 and frame[off+2]>160: xs.append(pixel%320); ys.append(pixel//320)
                self.assertTrue(xs)
                box=[min(xs)/320,min(ys)/320,(max(xs)+1)/320,(max(ys)+1)/320]
                samples.append({'timestamp_seconds':idx*0.5,'detections':[{'label':'car','category':'vehicle','box':box,'confidence':0.99}]})
            tracked=vision_analysis._track_detections(samples,[2.0])
            self.assertNotEqual(tracked[3]['detections'][0]['track_id'],tracked[4]['detections'][0]['track_id'])
            report=vision_analysis._scene_transition_candidates(tracked,[2.0])[0]
            self.assertEqual(report['candidate_count'],1)
            self.assertEqual(report['candidates'][0]['decision'],'candidate_only_not_identity')

    async def test_real_ffmpeg_synthetic_box_frames_keep_one_track(self):
        if not shutil.which("ffmpeg"):
            self.skipTest("FFmpeg is not installed")
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "moving-box.mp4"
            command = [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-f", "lavfi", "-i", "color=c=black:s=320x320:r=8:d=4",
                "-vf", "drawbox=x=20:y=120:w=32:h=32:color=white:t=fill",
                "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(video),
            ]
            subprocess.run(command, check=True, capture_output=True, timeout=30)
            raw = await vision_analysis._extract_frames(video, 4.0, 30.0)
            self.assertEqual(len(raw), vision_analysis.FRAME_BYTES * vision_analysis.MAX_FRAMES)
            samples = []
            for frame_index in range(vision_analysis.MAX_FRAMES):
                frame = raw[frame_index * vision_analysis.FRAME_BYTES:
                            (frame_index + 1) * vision_analysis.FRAME_BYTES]
                xs, ys = [], []
                for pixel in range(vision_analysis.MODEL_INPUT ** 2):
                    offset = pixel * 3
                    if frame[offset] > 160 and frame[offset + 1] > 160 and frame[offset + 2] > 160:
                        ys.append(pixel // vision_analysis.MODEL_INPUT)
                        xs.append(pixel % vision_analysis.MODEL_INPUT)
                self.assertTrue(xs, f"Kein synthetisches Objekt in Frame {frame_index}")
                box = [min(xs) / 320, min(ys) / 320,
                       (max(xs) + 1) / 320, (max(ys) + 1) / 320]
                samples.append({
                    "timestamp_seconds": frame_index * 0.5,
                    "detections": [{
                        "label": "car", "category": "vehicle", "box": box,
                        "confidence": 0.99, "composition_score": 0.9,
                    }],
                })
            tracked = vision_analysis._track_detections(samples)
            ids = [sample["detections"][0]["track_id"] for sample in tracked]
            self.assertEqual(len(set(ids)), 1, ids)


class VisionSceneAggregationTests(unittest.TestCase):
    def test_rejects_overlapping_or_unsorted_scene_intervals(self):
        cases = [
            [{"index": 1, "start_seconds": 0.0, "end_seconds": 3.0},
             {"index": 2, "start_seconds": 2.0, "end_seconds": 4.0}],
            [{"index": 1, "start_seconds": 3.0, "end_seconds": 4.0},
             {"index": 2, "start_seconds": 0.0, "end_seconds": 2.0}],
        ]
        for segments in cases:
            with self.subTest(segments=segments), self.assertRaisesRegex(ValueError, "überlappen"):
                vision_analysis._scene_vision_scores(segments, [])

    def test_rejects_sample_detection_list_over_configured_limit(self):
        sample = {"timestamp_seconds": 1.0, "composition_score": 0.7,
                  "detections": [None] * (vision_analysis.MAX_DETECTIONS + 1)}
        segments = [{"index": 1, "start_seconds": 0.0, "end_seconds": 3.0}]
        with self.assertRaisesRegex(ValueError, "Detektionslimit"):
            vision_analysis._scene_vision_scores(segments, [sample])

    def test_rejects_malformed_detection_records_before_aggregation(self):
        segments = [{"index": 1, "start_seconds": 0.0, "end_seconds": 3.0}]
        for detection, message in ((None, "muss ein Objekt"),
                                  ({"category": "alien", "label": "x"}, "ungültige Kategorie"),
                                  ({"category": "person", "label": " "}, "gültiges Label")):
            sample = {"timestamp_seconds": 1.0, "composition_score": 0.7,
                      "detections": [detection]}
            with self.subTest(detection=detection), self.assertRaisesRegex(ValueError, message):
                vision_analysis._scene_vision_scores(segments, [sample])

    def test_rejects_duplicate_sample_timestamps_and_nonfinite_composition(self):
        base = {"timestamp_seconds": 1.0, "composition_score": 0.7, "detections": []}
        segments = [{"index": 1, "start_seconds": 0.0, "end_seconds": 3.0}]
        with self.assertRaisesRegex(ValueError, "Zeitstempel müssen eindeutig"):
            vision_analysis._scene_vision_scores(segments, [base, dict(base)])
        invalid = dict(base, composition_score=float("nan"))
        with self.assertRaisesRegex(ValueError, "gültigen Bereich"):
            vision_analysis._scene_vision_scores(segments, [invalid])

    def test_rejects_duplicate_scene_indices_instead_of_overwriting_aggregate(self):
        segments = [
            {"index": 4, "start_seconds": 0.0, "end_seconds": 2.0},
            {"index": 4, "start_seconds": 2.0, "end_seconds": 4.0},
        ]
        with self.assertRaisesRegex(ValueError, "eindeutig"):
            vision_analysis._scene_vision_scores(segments, [])

    def test_rejects_nonfinite_or_reversed_scene_boundaries(self):
        for start, end in ((float("nan"), 2.0), (0.0, float("inf")), (2.0, 1.0), (-1.0, 2.0)):
            with self.subTest(start=start, end=end), self.assertRaisesRegex(ValueError, "Szenengrenzen"):
                vision_analysis._scene_vision_scores([
                    {"index": 1, "start_seconds": start, "end_seconds": end},
                ], [])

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
        measured = vision_analysis._scene_vision_scores(segments[:1], [{
            "timestamp_seconds": 1.0, "composition_score": 0.8,
            "detections": [
                {"category": "vehicle", "label": "car", "track_id": "obj-001",
                 "tracking_status": "matched", "confidence": 0.9, "speed": 0.2},
                {"category": "vehicle", "label": "car", "track_id": None,
                 "tracking_status": "ambiguous", "confidence": 0.4, "speed": 0.0},
            ],
        }])[1]
        self.assertEqual(measured["uncertain_detections"], 1)
        self.assertEqual(measured["tracking_reliability"], 0.5)
        self.assertGreater(measured["average_track_speed"], 0)

    
    def test_unknown_tracking_status_and_malformed_ids_do_not_inflate_motion(self):
        segments = [{"index": 1, "start_seconds": 0.0, "end_seconds": 5.0}]
        detections = [
            {"category": "vehicle", "label": "car", "track_id": "obj-001",
             "tracking_status": "confirmed-ish", "confidence": 0.95, "speed": 0.9},
            {"category": "vehicle", "label": "car", "track_id": "",
             "tracking_status": "matched", "confidence": 0.95, "speed": 0.9},
            {"category": "vehicle", "label": "car", "track_id": "x" * 65,
             "tracking_status": "matched", "confidence": 0.95, "speed": 0.9},
        ]
        result = vision_analysis._scene_vision_scores(segments, [{
            "timestamp_seconds": 1.0, "composition_score": 0.8,
            "detections": detections,
        }])[1]
        self.assertEqual(result["uncertain_detections"], 3)
        self.assertEqual(result["tracking_reliability"], 0.0)
        self.assertEqual(result["average_track_speed"], 0.0)
        self.assertEqual(result["tracks"], [])


    def test_out_of_range_confidence_is_uncertain_and_excluded_from_reliability_and_motion(self):
        segments = [{"index": 1, "start_seconds": 0.0, "end_seconds": 5.0}]
        samples = [{
            "timestamp_seconds": 1.0, "composition_score": 0.8,
            "detections": [{
                "category": "vehicle", "label": "car", "track_id": "obj-001",
                "tracking_status": "matched", "confidence": 1.2, "speed": 0.9,
            }],
        }]
        result = vision_analysis._scene_vision_scores(segments, samples)[1]
        self.assertEqual(result["uncertain_detections"], 1)
        self.assertEqual(result["tracking_reliability"], 0.0)
        self.assertEqual(result["tracking_score"], 0.0)
        self.assertEqual(result["average_track_speed"], 0.0)
        self.assertEqual(result["tracks"], [])


    def test_scene_confidence_summary_excludes_invalid_values_and_counts_high_confidence(self):
        segments = [{"index": 7, "start_seconds": 0.0, "end_seconds": 4.0}]
        detections = []
        for idx, confidence in enumerate((0.9, 0.65, 1.2, -0.1, float("nan"), True)):
            detections.append({"category": "vehicle", "label": "car",
                              "track_id": f"track-{idx}", "tracking_status": "matched",
                              "confidence": confidence, "speed": 0.1})
        result = vision_analysis._scene_vision_scores(segments, [{
            "timestamp_seconds": 1.0, "composition_score": 0.7, "detections": detections,
        }])[7]
        self.assertEqual(result["confidence_sample_count"], 2)
        self.assertEqual(result["mean_detection_confidence"], 0.775)
        self.assertEqual(result["high_confidence_detections"], 1)
        self.assertEqual(result["uncertain_detections"], 4)

    def test_scene_aggregation_handles_overflowing_confidence_and_speed(self):
        segments = [{"index": 9, "start_seconds": 0.0, "end_seconds": 3.0}]
        huge = 10 ** 1000
        confidence_result = vision_analysis._scene_vision_scores(segments, [{
            "timestamp_seconds": 1.0, "composition_score": 0.5,
            "detections": [{
                "category": "vehicle", "label": "car", "track_id": "obj-001",
                "tracking_status": "matched", "confidence": huge, "speed": 0.2,
            }],
        }])[9]
        self.assertEqual(confidence_result["uncertain_detections"], 1)
        self.assertEqual(confidence_result["confidence_sample_count"], 0)
        self.assertEqual(confidence_result["tracking_reliability"], 0.0)
        self.assertEqual(confidence_result["tracks"], [])

        speed_result = vision_analysis._scene_vision_scores(segments, [{
            "timestamp_seconds": 1.0, "composition_score": 0.5,
            "detections": [{
                "category": "vehicle", "label": "car", "track_id": "obj-002",
                "tracking_status": "matched", "confidence": 0.9, "speed": huge,
            }],
        }])[9]
        self.assertEqual(speed_result["uncertain_detections"], 0)
        self.assertEqual(speed_result["confidence_sample_count"], 1)
        self.assertEqual(speed_result["average_track_speed"], 0.0)
        self.assertEqual(speed_result["tracks"][0]["average_speed"], 0.0)


    def test_track_speed_average_uses_only_valid_speed_measurements(self):
        segments = [{"index": 3, "start_seconds": 0.0, "end_seconds": 4.0}]
        samples = [
            {"timestamp_seconds": 1.0, "composition_score": 0.7,
             "detections": [{"category": "vehicle", "label": "car",
                 "track_id": "obj-001", "tracking_status": "matched",
                 "confidence": 0.9, "speed": 0.2}]},
            {"timestamp_seconds": 2.0, "composition_score": 0.7,
             "detections": [{"category": "vehicle", "label": "car",
                 "track_id": "obj-001", "tracking_status": "matched",
                 "confidence": 0.9, "speed": -5.0}]},
        ]
        track = vision_analysis._scene_vision_scores(segments, samples)[3]["tracks"][0]
        self.assertEqual(track["sample_count"], 2)
        self.assertEqual(track["speed_sample_count"], 1)
        self.assertEqual(track["average_speed"], 0.2)
        self.assertEqual(track["speed_trace"], [0.2])


class VisionTrackSwitchDiagnosticTests(unittest.TestCase):
    def _sample(self, timestamp, box, track_id="track-a", label="car"):
        return {"timestamp_seconds": timestamp, "detections": [
            {"track_id": track_id, "label": label, "box": box}]}

    def test_flags_impossible_same_scene_jump_but_not_smooth_motion(self):
        smooth = [self._sample(0, [0.1, 0.2, 0.2, 0.3]),
                  self._sample(1, [0.2, 0.2, 0.3, 0.3])]
        self.assertEqual(vision_analysis._track_switch_diagnostics(smooth)["events"], [])
        jumped = [self._sample(0, [0.1, 0.2, 0.2, 0.3]),
                  self._sample(0.25, [0.8, 0.2, 0.9, 0.3])]
        report = vision_analysis._track_switch_diagnostics(jumped)
        self.assertEqual(report["suspected_switch_count"], 1)
        self.assertEqual(report["events"][0]["reason"],
                         "implausible_same_scene_displacement")
        self.assertEqual(report["scope"], "heuristic_suspicion_only")

    def test_flags_label_mutation_and_scene_cut_track_reuse(self):
        label_change = [self._sample(0, [0.1, 0.1, 0.2, 0.2]),
                        self._sample(1, [0.1, 0.1, 0.2, 0.2], label="person")]
        self.assertEqual(vision_analysis._track_switch_diagnostics(label_change)["events"][0]["reason"],
                         "label_changed_without_new_track_id")
        reuse = [self._sample(1, [0.1, 0.1, 0.2, 0.2]),
                 self._sample(2, [0.1, 0.1, 0.2, 0.2])]
        report = vision_analysis._track_switch_diagnostics(reuse, [1.5])
        self.assertEqual(report["events"][0]["reason"], "track_id_reused_across_scene_cut")

    def test_rejects_scene_cut_at_or_before_first_sample(self):
        samples = [self._sample(1.0, [0.1, 0.1, 0.2, 0.2]),
                   self._sample(2.0, [0.1, 0.1, 0.2, 0.2])]
        for cut in (0.0, 1.0):
            with self.subTest(cut=cut), self.assertRaisesRegex(ValueError, "nach dem ersten"):
                vision_analysis._track_switch_diagnostics(samples, [cut])

    def test_rejects_scene_cut_after_last_sample(self):
        with self.assertRaisesRegex(ValueError, "außerhalb"):
            vision_analysis._track_switch_diagnostics(
                [self._sample(0.0, [0.1, 0.1, 0.2, 0.2]),
                 self._sample(1.0, [0.1, 0.1, 0.2, 0.2])], [1.01])

    def test_rejects_duplicate_track_ids_within_one_frame(self):
        duplicate = [self._sample(1.0, [0.1, 0.1, 0.2, 0.2]),
                    self._sample(1.0, [0.3, 0.1, 0.4, 0.2])]
        # Same frame: duplicate IDs are malformed input, not a second observation.
        duplicate = [{"timestamp_seconds": 1.0, "detections": [
            {"track_id": "same", "label": "car", "box": [0.1, 0.1, 0.2, 0.2]},
            {"track_id": "same", "label": "car", "box": [0.3, 0.1, 0.4, 0.2]},
        ]}]
        with self.assertRaisesRegex(ValueError, "pro Frame nur einmal"):
            vision_analysis._track_switch_diagnostics(duplicate)

    def test_rejects_duplicate_timestamps_and_malformed_boxes(self):
        with self.assertRaisesRegex(ValueError, "eindeutig"):
            vision_analysis._track_switch_diagnostics([
                self._sample(1, [0.1, 0.1, 0.2, 0.2]),
                self._sample(1, [0.1, 0.1, 0.2, 0.2])])
        with self.assertRaisesRegex(ValueError, "Switch-Box"):
            vision_analysis._track_switch_diagnostics([
                self._sample(0, [0.3, 0.1, 0.2, 0.2])])

    def test_ffmpeg_synthetic_teleport_regression(self):
        if not shutil.which("ffmpeg"):
            self.skipTest("FFmpeg is not installed")
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "within-scene-teleport.mp4"
            cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                   "-f", "lavfi", "-i", "color=c=black:s=320x320:r=4:d=2",
                   "-vf", "drawbox=x=20:y=120:w=36:h=36:color=white:t=fill:enable='lt(t,1)',"
                         "drawbox=x=260:y=120:w=36:h=36:color=white:t=fill:enable='gte(t,1)'",
                   "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(video)]
            subprocess.run(cmd, check=True, capture_output=True, timeout=30)
            raw = asyncio.run(vision_analysis._extract_frames(video, 2.0, 30.0))
            samples = []
            for frame_index in range(vision_analysis.MAX_FRAMES):
                frame = raw[frame_index * vision_analysis.FRAME_BYTES:
                            (frame_index + 1) * vision_analysis.FRAME_BYTES]
                xs, ys = [], []
                for pixel in range(vision_analysis.MODEL_INPUT ** 2):
                    off = pixel * 3
                    if frame[off] > 160 and frame[off+1] > 160 and frame[off+2] > 160:
                        xs.append(pixel % vision_analysis.MODEL_INPUT)
                        ys.append(pixel // vision_analysis.MODEL_INPUT)
                self.assertTrue(xs, f"synthetic object missing in frame {frame_index}")
                box = [min(xs)/320, min(ys)/320, (max(xs)+1)/320, (max(ys)+1)/320]
                samples.append(self._sample(frame_index * 0.25, box))
            report = vision_analysis._track_switch_diagnostics(samples)
            self.assertGreaterEqual(report["suspected_switch_count"], 1)
            self.assertTrue(all(event["reason"] == "implausible_same_scene_displacement"
                               for event in report["events"]))



    def test_long_sampling_gap_keeps_teleport_threshold_below_geometric_maximum(self):
        # Sparse samples used to raise the threshold above sqrt(2), making
        # teleport detection impossible after about 1.3 seconds.
        samples = [self._sample(0.0, [0.05, 0.2, 0.15, 0.3]),
                   self._sample(20.0, [0.8, 0.2, 0.9, 0.3])]
        report = vision_analysis._track_switch_diagnostics(samples)
        self.assertEqual(report["suspected_switch_count"], 1)
        event = report["events"][0]
        self.assertEqual(event["reason"], "implausible_same_scene_displacement")
        self.assertAlmostEqual(event["allowed"], 0.45)


class VisionNmsHardeningTests(unittest.TestCase):
    def test_nms_discards_nonfinite_degenerate_and_out_of_bounds_boxes(self):
        valid = {"label": "car", "confidence": 0.9, "box": [0.1, 0.1, 0.4, 0.4]}
        malformed = [
            {"label": "car", "confidence": 0.8, "box": [0.1, 0.1, float("nan"), 0.4]},
            {"label": "car", "confidence": 0.8, "box": [0.3, 0.3, 0.2, 0.4]},
            {"label": "car", "confidence": 0.8, "box": [-0.1, 0.1, 0.2, 0.4]},
            {"label": "car", "confidence": float("inf"), "box": [0.1, 0.1, 0.2, 0.2]},
            {"label": "car", "confidence": True, "box": [0.1, 0.1, 0.2, 0.2]},
            {"label": "car", "confidence": 0.8, "box": [0.1, 0.1, 0.2]},
            {"label": "car", "confidence": 0.8, "box": [0.1, 0.1, 10 ** 1000, 0.4]},
            {"label": "car", "confidence": 10 ** 1000, "box": [0.1, 0.1, 0.2, 0.2]},
        ]
        self.assertEqual(vision_analysis._nms(malformed + [valid]), [valid])

    def test_nms_rejects_invalid_iou_threshold(self):
        for threshold in (True, -0.1, 1.1, float("nan"), float("inf"), 10 ** 1000):
            with self.subTest(threshold=threshold), self.assertRaisesRegex(ValueError, "IoU"):
                vision_analysis._nms([], threshold)


class VisionNmsOrderingTests(unittest.TestCase):
    def test_nms_prefers_highest_confidence_even_when_input_is_unsorted(self):
        low = {"label": "car", "confidence": 0.55, "box": [0.1, 0.1, 0.5, 0.5]}
        high = {"label": "car", "confidence": 0.96, "box": [0.11, 0.1, 0.51, 0.5]}
        other_class = {"label": "person", "confidence": 0.6, "box": [0.1, 0.1, 0.5, 0.5]}
        self.assertEqual(vision_analysis._nms([low, other_class, high]), [high, other_class])

    def test_nms_exact_box_ties_are_permutation_invariant_and_prefer_composition(self):
        lower = {
            "label": "car", "category": "vehicle", "confidence": 0.9004,
            "box": [0.1, 0.1, 0.5, 0.5], "composition_score": 0.2,
        }
        higher = {
            "label": "car", "category": "vehicle", "confidence": 0.9004,
            "box": [0.1, 0.1, 0.5, 0.5], "composition_score": 0.9,
        }
        self.assertEqual(vision_analysis._nms([lower, higher]), [higher])
        self.assertEqual(vision_analysis._nms([higher, lower]), [higher])

    def test_nms_keeps_raw_confidence_order_when_display_scores_quantize_equal(self):
        lower = {"label": "car", "confidence": 0.9003,
                 "box": [0.1, 0.1, 0.5, 0.5]}
        higher = {"label": "car", "confidence": 0.9004,
                  "box": [0.11, 0.1, 0.51, 0.51]}
        self.assertEqual(round(lower["confidence"], 3), round(higher["confidence"], 3))
        self.assertEqual(vision_analysis._nms([lower, higher]), [higher])
        self.assertEqual(vision_analysis._nms([higher, lower]), [higher])

    def test_nms_equal_confidence_uses_input_order_deterministically(self):
        first = {"label": "bus", "confidence": 0.8, "box": [0.1, 0.1, 0.5, 0.5]}
        second = {"label": "bus", "confidence": 0.8, "box": [0.11, 0.1, 0.51, 0.5]}
        self.assertEqual(vision_analysis._nms([first, second]), [first])


class VisionDiagnosticOverflowRegressionTests(unittest.TestCase):
    def test_switch_diagnostics_reject_huge_integer_inputs_without_overflow(self):
        huge = 10 ** 1000
        with self.assertRaisesRegex(ValueError, "Zeitstempel"):
            vision_analysis._track_switch_diagnostics([
                {"timestamp_seconds": huge, "detections": []}])
        with self.assertRaisesRegex(ValueError, "Szenenwechsel"):
            vision_analysis._track_switch_diagnostics([], [huge])
        with self.assertRaisesRegex(ValueError, "Switch-Box"):
            vision_analysis._track_switch_diagnostics([{
                "timestamp_seconds": 0.0, "detections": [{
                    "track_id": "obj-001", "label": "car",
                    "box": [0.1, 0.1, huge, 0.4]}]}])


class VisionPreviewSemanticIdentityTests(unittest.TestCase):
    def test_preview_splits_reused_track_id_when_category_or_label_changes(self):
        samples = [
            {"timestamp_seconds": 0.0, "detections": [{
                "track_id": "reused", "label": "car", "category": "vehicle",
                "box": [0.1, 0.1, 0.3, 0.3], "confidence": 0.9,
                "velocity": [0.0, 0.0], "speed": 0.0}]},
            {"timestamp_seconds": 1.0, "detections": [{
                "track_id": "reused", "label": "person", "category": "person",
                "box": [0.6, 0.1, 0.8, 0.3], "confidence": 0.9,
                "velocity": [0.0, 0.0], "speed": 0.0}]},
        ]
        preview = vision_analysis._tracking_preview(samples)
        self.assertEqual(preview["track_count"], 2)
        self.assertEqual({(track["category"], track["label"]) for track in preview["tracks"]},
                         {("vehicle", "car"), ("person", "person")})
        self.assertEqual([track["observations"] for track in preview["tracks"]], [1, 1])


class VisionPreviewSceneCutIsolationTests(unittest.TestCase):
    def test_same_track_id_is_not_joined_across_hard_scene_cut(self):
        samples = [
            {"timestamp_seconds": 1.0, "detections": [{
                "track_id": "id-7", "label": "car", "category": "vehicle",
                "box": [0.1, 0.1, 0.3, 0.3], "confidence": 0.9,
                "velocity": [0.0, 0.0], "speed": 0.0}]},
            {"timestamp_seconds": 2.0, "detections": [{
                "track_id": "id-7", "label": "car", "category": "vehicle",
                "box": [0.7, 0.1, 0.9, 0.3], "confidence": 0.9,
                "velocity": [0.0, 0.0], "speed": 0.0}]},
        ]
        preview = vision_analysis._tracking_preview(samples, scene_changes=[1.5])
        self.assertEqual(preview["track_count"], 2)
        self.assertEqual({track["scene_index"] for track in preview["tracks"]}, {1, 2})
        self.assertEqual([track["observations"] for track in preview["tracks"]], [1, 1])


class VisionTrackIdentityAggregationTests(unittest.TestCase):
    def test_scene_aggregation_does_not_merge_reused_track_id_across_classes(self):
        samples = [{
            "timestamp_seconds": 0.1, "composition_score": 0.8,
            "detections": [{"track_id": "trk-1", "tracking_status": "matched",
                "category": "vehicle", "label": "car", "confidence": 0.95, "speed": 0.1}],
        }, {
            "timestamp_seconds": 0.2, "composition_score": 0.8,
            "detections": [{"track_id": "trk-1", "tracking_status": "matched",
                "category": "person", "label": "person", "confidence": 0.95, "speed": 0.2}],
        }]
        scores = vision_analysis._scene_vision_scores(
            [{"index": 0, "start_seconds": 0.0, "end_seconds": 1.0}], samples
        )[0]
        self.assertEqual(len(scores["tracks"]), 2)
        self.assertEqual({(track["category"], track["label"]) for track in scores["tracks"]},
                         {("vehicle", "car"), ("person", "person")})
        self.assertEqual([track["sample_count"] for track in scores["tracks"]], [1, 1])


class VisionResourceBoundRegressionTests(unittest.TestCase):
    def test_nms_rejects_non_list_and_excessive_raw_candidate_count(self):
        with self.assertRaisesRegex(ValueError, "Liste"):
            vision_analysis._nms(())
        with self.assertRaisesRegex(ValueError, "10.000 Rohkandidaten"):
            vision_analysis._nms([{}] * (vision_analysis.MAX_RAW_CANDIDATES + 1))

    def test_scene_aggregation_bounds_samples_before_nested_work(self):
        with self.assertRaisesRegex(ValueError, "höchstens 8 Frames"):
            vision_analysis._scene_vision_scores([], [{}] * (vision_analysis.MAX_FRAMES + 1))

    def test_scene_aggregation_bounds_segment_count_before_matching(self):
        with self.assertRaisesRegex(ValueError, "10.000 Segmenten"):
            vision_analysis._scene_vision_scores(
                [{}] * (vision_analysis.MAX_SCENE_SEGMENTS + 1), [])


class VisionPipeFailureReapingTests(unittest.IsolatedAsyncioTestCase):
    async def test_unexpected_communicate_oserror_terminates_and_reaps_ffmpeg(self):
        class BrokenChild:
            returncode = None
            def __init__(self):
                self.terminated = False
                self.reaped = False
            async def communicate(self):
                raise OSError("vision pipe transport broke")
            def terminate(self):
                self.terminated = True
                self.returncode = -15
            def kill(self):
                self.returncode = -9
            async def wait(self):
                self.reaped = True
                return self.returncode
        child = BrokenChild()
        with patch("engines.vision_analysis.asyncio.create_subprocess_exec",
                   new=AsyncMock(return_value=child)):
            with self.assertRaisesRegex(OSError, "vision pipe transport broke"):
                await vision_analysis._extract_frames(Path("unused.mp4"), 4.0, 5.0)
        self.assertTrue(child.terminated)
        self.assertTrue(child.reaped)


class VisionRawFrameBufferValidationTests(unittest.IsolatedAsyncioTestCase):
    async def test_inference_rejects_empty_partial_and_oversized_buffers_before_numpy(self):
        invalid = (b"", b"x", b"x" * (vision_analysis.FRAME_BYTES + 1),
                  b"x" * (vision_analysis.FRAME_BYTES * (vision_analysis.MAX_FRAMES + 1)))
        with patch.dict("sys.modules", {"numpy": None}):
            for raw in invalid:
                with self.subTest(length=len(raw)), self.assertRaises(ValueError):
                    vision_analysis._infer_frames(raw, 10.0, object(), "in", "out")

    async def test_inference_rejects_non_bytes_buffer_before_numpy(self):
        with patch.dict("sys.modules", {"numpy": None}):
            with self.assertRaisesRegex(ValueError, "rohe Bytes"):
                vision_analysis._infer_frames(bytearray(vision_analysis.FRAME_BYTES),
                                             10.0, object(), "in", "out")


class VisionPreviewTimelineValidationTests(unittest.TestCase):
    def test_preview_rejects_scene_cut_after_last_sample(self):
        samples = [{"timestamp_seconds": 1.0, "detections": []},
                   {"timestamp_seconds": 2.0, "detections": []}]
        with self.assertRaisesRegex(ValueError, "außerhalb der Bildzeitstempel"):
            vision_analysis._tracking_preview(samples, scene_changes=[2.5])

    def test_preview_accepts_cut_at_last_sample_boundary(self):
        samples = [{"timestamp_seconds": 1.0, "detections": []},
                   {"timestamp_seconds": 2.0, "detections": []}]
        preview = vision_analysis._tracking_preview(samples, scene_changes=[2.0])
        self.assertEqual(preview["frame_count"], 2)


@unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy optional dependency is not installed")
class VisionTimestampSamplingTests(unittest.TestCase):
    def test_timestamps_preserve_ffmpeg_fixed_fps_sampling_interval(self):
        raw = bytes(vision_analysis.FRAME_BYTES * 3)
        session = type("Session", (), {"run": lambda self, names, feed: [object()]})()
        with patch.object(vision_analysis, "_decode_yolov8", return_value=[]), \
             patch.object(vision_analysis, "_track_detections", side_effect=lambda samples, cuts: samples):
            samples = vision_analysis._infer_frames(raw, 12.0, session, "input", "output")
        self.assertEqual([sample["timestamp_seconds"] for sample in samples], [0.0, 1.5, 3.0])

    def test_submillisecond_clip_keeps_distinct_sample_times_through_tracker(self):
        raw = bytes(vision_analysis.FRAME_BYTES * vision_analysis.MAX_FRAMES)
        session = type("Session", (), {"run": lambda self, names, feed: [object()]})()
        with patch.object(vision_analysis, "_decode_yolov8", return_value=[]):
            samples = vision_analysis._infer_frames(
                raw, 0.004, session, "input", "output"
            )
        times = [sample["timestamp_seconds"] for sample in samples]
        self.assertEqual(len(times), vision_analysis.MAX_FRAMES)
        self.assertEqual(len(set(times)), vision_analysis.MAX_FRAMES)
        self.assertAlmostEqual(times[-1], 0.0035)

    def test_single_sample_is_timestamped_at_zero(self):
        raw = bytes(vision_analysis.FRAME_BYTES)
        session = type("Session", (), {"run": lambda self, names, feed: [object()]})()
        with patch.object(vision_analysis, "_decode_yolov8", return_value=[]), \
             patch.object(vision_analysis, "_track_detections", side_effect=lambda samples, cuts: samples):
            samples = vision_analysis._infer_frames(raw, 12.0, session, "input", "output")
        self.assertEqual(samples[0]["timestamp_seconds"], 0.0)


class VisionPreviewCutLowerBoundaryRegressionTests(unittest.TestCase):
    def test_rejects_cut_marker_before_first_observed_frame(self):
        samples = [{"timestamp_seconds": 2.0, "detections": []},
                   {"timestamp_seconds": 3.0, "detections": []}]
        with self.assertRaisesRegex(ValueError, "vor den Bildzeitstempeln"):
            vision_analysis._tracking_preview(samples, scene_changes=[1.5])

    def test_accepts_cut_marker_equal_to_first_observed_frame(self):
        samples = [{"timestamp_seconds": 2.0, "detections": []},
                   {"timestamp_seconds": 3.0, "detections": []}]
        preview = vision_analysis._tracking_preview(samples, scene_changes=[2.0])
        self.assertEqual(preview["frames"][0]["scene_index"], 2)
        self.assertTrue(preview["frames"][0]["cut_before"])


class VisionIoUDisjointFastPathTests(unittest.TestCase):
    def test_disjoint_horizontal_vertical_and_touching_boxes_have_zero_iou(self):
        def box(coords):
            return {"label": "person", "confidence": 0.9, "box": coords}
        base = box([0.1, 0.1, 0.3, 0.3])
        for other in ([0.4, 0.1, 0.6, 0.3], [0.1, 0.4, 0.3, 0.6],
                      [0.3, 0.1, 0.5, 0.3], [0.1, 0.3, 0.3, 0.5]):
            with self.subTest(other=other):
                self.assertEqual(vision_analysis._iou(base, box(other)), 0.0)

    def test_overlapping_box_iou_remains_exact(self):
        a = {"label": "person", "confidence": 0.9, "box": [0.0, 0.0, 0.5, 0.5]}
        b = {"label": "person", "confidence": 0.8, "box": [0.25, 0.25, 0.75, 0.75]}
        self.assertAlmostEqual(vision_analysis._iou(a, b), 1.0 / 7.0)


class VisionNmsLabelBucketRegressionTests(unittest.TestCase):
    def test_class_bucketing_preserves_global_order_and_class_aware_suppression(self):
        def box(label, confidence, coords):
            return {"label": label, "confidence": confidence, "box": coords}
        candidates = [
            box("person", 0.95, [0.1, 0.1, 0.5, 0.5]),
            box("car", 0.90, [0.1, 0.1, 0.5, 0.5]),
            box("person", 0.85, [0.11, 0.11, 0.51, 0.51]),
            box("person", 0.80, [0.6, 0.6, 0.8, 0.8]),
            box("car", 0.80, [0.6, 0.6, 0.8, 0.8]),
        ]
        result = vision_analysis._nms(candidates, threshold=0.45)
        self.assertEqual([item["label"] for item in result], ["person", "car", "car", "person"])
        self.assertEqual([item["confidence"] for item in result], [0.95, 0.90, 0.80, 0.80])


class VisionDecodedMatrixShapeContractTests(unittest.TestCase):
    def test_rejects_inconsistent_matrix_shape_even_if_rows_look_valid(self):
        class MisreportedMatrix:
            shape = (1, 83)
            def __iter__(self):
                return iter([[160.0, 160.0, 20.0, 20.0] + [0.0] * 80])
        class Tensor:
            shape = (1, 84, 1)
            def __getitem__(self, index):
                return MisreportedMatrix()
        with self.assertRaisesRegex(ValueError, "N×84"):
            vision_analysis._decode_yolov8(Tensor())

    def test_accepts_adapter_matrix_when_transpose_is_unavailable(self):
        row = [160.0, 160.0, 40.0, 40.0] + [0.0] * 80
        class Matrix:
            shape = (1, 84)
            def __iter__(self):
                return iter([row])
        class Tensor:
            shape = (1, 84, 1)
            def __getitem__(self, index):
                return Matrix()
        # Some inference adapters return an already-oriented matrix without
        # NumPy's .T attribute; decode it by validated shape, not duck-typed T.
        self.assertEqual(len(vision_analysis._decode_yolov8(Tensor())), 0)

    def test_rejects_adapter_matrix_with_ambiguous_shape_controlled(self):
        class Matrix:
            shape = (2, 83)
            def __iter__(self):
                return iter([])
        class Tensor:
            shape = (1, 84, 2)
            def __getitem__(self, index):
                return Matrix()
        with self.assertRaisesRegex(ValueError, "N×84"):
            vision_analysis._decode_yolov8(Tensor())

    def test_accepts_consistent_transposed_and_channel_last_shapes(self):
        row = [160.0, 160.0, 40.0, 40.0] + [0.0] * 80
        class Matrix:
            shape = (1, 84)
            def __iter__(self):
                return iter([row])
        class Tensor:
            shape = (1, 84, 1)
            def __getitem__(self, index):
                return Matrix()
        self.assertEqual(len(vision_analysis._decode_yolov8(Tensor())), 0)


class VisionNMSLabelBoundaryTests(unittest.TestCase):
    def test_nms_discards_empty_and_oversized_labels(self):
        valid = {"label":"car","confidence":0.9,"box":[0.1,0.1,0.3,0.3]}
        empty = {"label":"","confidence":0.99,"box":[0.1,0.1,0.3,0.3]}
        oversized = {"label":"x"*65,"confidence":0.98,"box":[0.1,0.1,0.3,0.3]}
        self.assertEqual(vision_analysis._nms([empty, oversized, valid]), [valid])

    def test_nms_accepts_maximum_supported_label_length(self):
        candidate = {"label":"x"*64,"confidence":0.8,"box":[0.1,0.1,0.3,0.3]}
        self.assertEqual(len(vision_analysis._nms([candidate])), 1)


class VisionNMSLabelNormalizationTests(unittest.TestCase):
    def test_whitespace_labels_are_rejected_and_valid_labels_trimmed(self):
        blank = {"label":" \t","confidence":0.99,"box":[0.1,0.1,0.3,0.3]}
        padded = {"label":"  car  ","confidence":0.8,"box":[0.1,0.1,0.3,0.3]}
        result = vision_analysis._nms([blank, padded])
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["label"], "car")

    def test_ascii_and_unicode_control_character_labels_are_rejected(self):
        for label in ("car\ntruck", "car\u0085truck", "car\x7ftruck", "car\u200btruck", "car\u202etruck"):
            malformed = {"label":label,"confidence":0.9,"box":[0.1,0.1,0.3,0.3]}
            with self.subTest(label=label):
                self.assertEqual(vision_analysis._nms([malformed]), [])


class VisionUnicodeClassCanonicalizationTests(unittest.TestCase):
    def test_nms_suppresses_unicode_canonical_and_case_equivalent_class_labels(self):
        composed = {"label":"Café","confidence":0.91,"box":[0.1,0.1,0.5,0.5]}
        decomposed = {"label":"Cafe\u0301","confidence":0.82,"box":[0.11,0.1,0.51,0.5]}
        lower = {"label":"café","confidence":0.75,"box":[0.12,0.1,0.52,0.5]}
        result = vision_analysis._nms([decomposed, lower, composed])
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["label"], "Café")


class VisionUnicodeCompatibilityCanonicalizationTests(unittest.TestCase):
    def test_nfkc_equivalent_class_labels_share_nms_identity(self):
        fullwidth = {"label":"ＣＡＲ","confidence":0.93,"box":[0.1,0.1,0.5,0.5]}
        ascii_label = {"label":"CAR","confidence":0.81,"box":[0.11,0.1,0.51,0.5]}
        result = vision_analysis._nms([ascii_label, fullwidth])
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["label"], "CAR")


class VisionUnicodeTrackingIdentityTests(unittest.TestCase):
    def test_composed_and_decomposed_casefolded_labels_keep_track_identity(self):
        samples = [
            {"timestamp_seconds": 0.0, "detections": [{"label":"Café","confidence":0.9,"box":[0.10,0.2,0.3,0.5]}]},
            {"timestamp_seconds": 1.0, "detections": [{"label":"Cafe\u0301","confidence":0.9,"box":[0.11,0.2,0.31,0.5]}]},
        ]
        tracked = vision_analysis._track_detections(samples)
        self.assertEqual(tracked[0]["detections"][0]["track_id"], tracked[1]["detections"][0]["track_id"])
        self.assertEqual(tracked[1]["detections"][0]["tracking_status"], "matched")

    def test_unicode_equivalent_same_frame_duplicates_are_suppressed(self):
        samples = [{"timestamp_seconds": 0.0, "detections": [
            {"label":"Café","confidence":0.9,"box":[0.1,0.2,0.4,0.5]},
            {"label":"Cafe\u0301","confidence":0.8,"box":[0.105,0.2,0.405,0.5]},
        ]}]
        tracked = vision_analysis._track_detections(samples)[0]["detections"]
        self.assertEqual(tracked[0]["tracking_status"], "new")
        self.assertEqual(tracked[1]["tracking_status"], "duplicate_suppressed")


class VisionPreviewNumericOverflowTests(unittest.TestCase):
    def test_preview_rejects_overflowing_velocity_speed_and_confidence_as_value_error(self):
        huge = 10 ** 10000
        base = {"track_id": "trk-1", "label": "car", "category": "vehicle",
                "box": [0.1, 0.1, 0.3, 0.3], "confidence": 0.9,
                "velocity": [0.0, 0.0], "speed": 0.0}
        for field, value in (("velocity", [huge, 0.0]), ("speed", huge),
                             ("confidence", huge)):
            detection = dict(base, **{field: value})
            with self.subTest(field=field), self.assertRaises(ValueError):
                vision_analysis._tracking_preview([
                    {"timestamp_seconds": 0.0, "detections": [detection]}])


class VisionTrackingPreviewTruncationMetadataTests(unittest.TestCase):
    def test_preview_reports_total_visible_and_truncated_track_counts(self):
        samples = []
        for frame in range(8):
            detections = []
            for index in range(20):
                detections.append({
                    "track_id": f"track-{frame:02d}-{index:02d}",
                    "label": "car", "category": "vehicle",
                    "box": [0.1, 0.1, 0.2, 0.2],
                    "velocity": [0.0, 0.0], "speed": 0.0,
                    "confidence": 0.9,
                })
            samples.append({"timestamp_seconds": float(frame), "detections": detections})
        preview = vision_analysis._tracking_preview(samples)
        self.assertEqual(preview["track_count"], 160)
        self.assertEqual(preview["returned_track_count"], vision_analysis.MAX_TRACKS)
        self.assertTrue(preview["tracks_truncated"])
        self.assertEqual(len(preview["tracks"]), preview["returned_track_count"])

    def test_preview_marks_untruncated_track_list_explicitly(self):
        preview = vision_analysis._tracking_preview([{
            "timestamp_seconds": 0.0,
            "detections": [{
                "track_id": "single", "label": "car", "category": "vehicle",
                "box": [0.1, 0.1, 0.2, 0.2],
                "velocity": [0.0, 0.0], "speed": 0.0, "confidence": 0.9,
            }],
        }])
        self.assertEqual(preview["returned_track_count"], 1)
        self.assertFalse(preview["tracks_truncated"])


    def test_malformed_later_label_raises_validation_error_not_unicode_typeerror(self):
        valid = {"label": "car", "box": [0.2, 0.2, 0.5, 0.5], "confidence": 0.9}
        malformed = {"label": 17, "box": [0.201, 0.2, 0.501, 0.5], "confidence": 0.8}
        with self.assertRaisesRegex(ValueError, "ungültige Geometrie"):
            vision_analysis._track_detections([
                {"timestamp_seconds": 0.0, "detections": [valid, malformed]},
            ])



class VisionRawScoreAndPermutationRegressionTests(unittest.TestCase):
    def test_decoder_uses_unrounded_raw_score_before_nms(self):
        rows = []
        for confidence, center_x in ((0.9001, 160), (0.9004, 161)):
            row = [center_x, 160, 100, 100] + [0.0] * 80
            row[6] = confidence
            rows.append(row)
        result = vision_analysis._decode_yolov8(_FakeTensor(rows))
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["box"], [0.3469, 0.3438, 0.6594, 0.6562])
        self.assertEqual(result[0]["confidence"], 0.9)

    def test_equal_score_nms_selection_is_permutation_invariant(self):
        left = {"label": "bus", "confidence": 0.8, "box": [0.1, 0.1, 0.5, 0.5]}
        right = {"label": "bus", "confidence": 0.8, "box": [0.11, 0.1, 0.51, 0.5]}
        self.assertEqual(vision_analysis._nms([left, right]),
                         vision_analysis._nms([right, left]))
        self.assertEqual(vision_analysis._nms([left, right]), [left])


class VisionBoundedPipeRegressionTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_pipe_output_is_bounded_before_full_buffer_accumulation(self):
        class Reader:
            def __init__(self, payload):
                self.payload, self.offset = payload, 0
            async def read(self, size):
                chunk = self.payload[self.offset:self.offset + size]
                self.offset += len(chunk)
                return chunk
        class Child:
            returncode = None
            def __init__(self, out, err):
                self.stdout, self.stderr = Reader(out), Reader(err)
                self.reaped = False
            def terminate(self):
                self.returncode = -15
            def kill(self):
                self.returncode = -9
            async def wait(self):
                self.reaped = True
                return self.returncode
        child = Child(b"x" * (vision_analysis.FRAME_BYTES * vision_analysis.MAX_FRAMES + 1), b"")
        with patch("engines.vision_analysis.asyncio.create_subprocess_exec",
                   new=AsyncMock(return_value=child)):
            with self.assertRaisesRegex(RuntimeError, "stdout.*Ausgabelimit"):
                await vision_analysis._extract_frames(Path("unused.mp4"), 4.0, 5.0)
        self.assertTrue(child.reaped)

    async def test_vision_stderr_is_bounded_and_child_is_reaped(self):
        class Reader:
            def __init__(self, payload):
                self.payload, self.offset = payload, 0
            async def read(self, size):
                chunk = self.payload[self.offset:self.offset + size]
                self.offset += len(chunk)
                return chunk
        class Child:
            returncode = None
            def __init__(self):
                self.stdout, self.stderr = Reader(b""), Reader(b"x" * (1024 * 1024 + 1))
                self.reaped = False
            def terminate(self):
                self.returncode = -15
            def kill(self):
                self.returncode = -9
            async def wait(self):
                self.reaped = True
                return self.returncode
        child = Child()
        with patch("engines.vision_analysis.asyncio.create_subprocess_exec",
                   new=AsyncMock(return_value=child)):
            with self.assertRaisesRegex(RuntimeError, "stderr.*Ausgabelimit"):
                await vision_analysis._extract_frames(Path("unused.mp4"), 4.0, 5.0)
        self.assertTrue(child.reaped)


class VisionStaleTrackCapacityRegressionTests(unittest.TestCase):
    def test_expired_tracks_release_capacity_for_later_objects(self):
        def detection(index):
            column, row = index % 8, index // 8
            left, top = column * 0.12, row * 0.18
            return {
                "label": "car",
                "confidence": 0.9,
                "box": [left, top, left + 0.04, top + 0.08],
            }

        later_object = {
            "label": "car",
            "confidence": 0.95,
            "box": [0.72, 0.72, 0.82, 0.88],
        }
        tracked = vision_analysis._track_detections([
            {"timestamp_seconds": 0.0, "detections": [detection(i) for i in range(20)]},
            {"timestamp_seconds": 1.0, "detections": [detection(i) for i in range(20, 40)]},
            {"timestamp_seconds": 2.0, "detections": []},
            {"timestamp_seconds": 12.0, "detections": [later_object]},
        ])
        result = tracked[-1]["detections"][0]
        self.assertEqual(result["tracking_status"], "new")
        self.assertEqual(result["track_id"], "obj-041")


class VisionSceneTransitionCoverageAndScaleTests(unittest.TestCase):
    def test_scene_transition_rejects_cuts_outside_sampled_timeline(self):
        samples = [
            {"timestamp_seconds": 1.0, "detections": []},
            {"timestamp_seconds": 2.0, "detections": []},
        ]
        for cut in (0.5, 2.01):
            with self.subTest(cut=cut), self.assertRaisesRegex(ValueError, "Bildzeitstempel"):
                vision_analysis._scene_transition_candidates(samples, [cut])

    def test_scene_transition_accepts_boundary_at_last_sample(self):
        samples = [
            {"timestamp_seconds": 1.0, "detections": [{"track_id": "old", "label": "car", "box": [0.1, 0.1, 0.3, 0.3]}]},
            {"timestamp_seconds": 2.0, "detections": [{"track_id": "new", "label": "car", "box": [0.1, 0.1, 0.3, 0.3]}]},
        ]
        report = vision_analysis._scene_transition_candidates(samples, [2.0])
        self.assertEqual(report[0]["candidate_count"], 1)

    def test_dense_scene_transition_candidates_keep_ambiguity_conservative(self):
        left = [{"track_id": f"old-{i}", "label": "car",
                 "box": [0.02 + i * 0.02, 0.1, 0.12 + i * 0.02, 0.3]}
                for i in range(vision_analysis.MAX_DETECTIONS)]
        right = [{"track_id": f"new-{i}", "label": "car",
                  "box": [0.02 + i * 0.02, 0.1, 0.12 + i * 0.02, 0.3]}
                 for i in range(vision_analysis.MAX_DETECTIONS)]
        report = vision_analysis._scene_transition_candidates([
            {"timestamp_seconds": 1.0, "detections": left},
            {"timestamp_seconds": 2.0, "detections": right},
        ], [2.0])
        self.assertEqual(report[0]["candidate_count"], vision_analysis.MAX_DETECTIONS)
        self.assertTrue(all(item["decision"] == "candidate_only_not_identity"
                            for item in report[0]["candidates"]))


class VisionDenseTrackerRankingRegressionTests(unittest.TestCase):
    def test_many_clear_track_pairs_keep_ids_without_resorting_each_candidate(self):
        from unittest.mock import patch
        samples = []
        for timestamp, shift in ((0.0, 0.0), (1.0, 0.01)):
            detections = []
            for index in range(7):
                left = 0.02 + index * 0.14 + shift
                detections.append({
                    "label": "car", "confidence": 0.95,
                    "box": [left, 0.2, left + 0.05, 0.35],
                })
            samples.append({"timestamp_seconds": timestamp, "detections": detections})
        with patch("builtins.sorted", wraps=sorted) as sort_spy:
            tracked = vision_analysis._track_detections(samples)
        first_ids = [item["track_id"] for item in tracked[0]["detections"]]
        second_ids = [item["track_id"] for item in tracked[1]["detections"]]
        self.assertEqual(second_ids, first_ids)
        self.assertTrue(all(item["tracking_status"] == "matched"
                            for item in tracked[1]["detections"]))
        # One sort for sample ordering and one for final assignment ordering;
        # the unused sample-gap sort was removed with the fixed prediction horizon.
        self.assertEqual(sort_spy.call_count, 2)


class VisionInferenceMemoryAdmissionTests(unittest.IsolatedAsyncioTestCase):
    async def test_parallel_jobs_never_hold_multiple_onnx_sessions(self):
        import threading
        import time

        active = 0
        peak = 0
        guard = threading.Lock()

        def fake_inference(*_args):
            nonlocal active, peak
            with guard:
                active += 1
                peak = max(peak, active)
            try:
                time.sleep(0.04)
                return []
            finally:
                with guard:
                    active -= 1

        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "model.onnx"
            model.write_bytes(b"fixture")
            with patch.dict(os.environ, {"MONSTER_VISION_MODEL": str(model)}), patch(
                "engines.vision_analysis._extract_frames", new=AsyncMock(return_value=b"frames")
            ), patch(
                "engines.vision_analysis._load_session",
                return_value=(object(), "input", "output"),
            ), patch(
                "engines.vision_analysis._infer_frames", side_effect=fake_inference
            ):
                results = await asyncio.gather(*[
                    vision_analysis.analyze_local_objects("unused.mp4", 4.0)
                    for _ in range(3)
                ])
        self.assertEqual(peak, 1)
        self.assertEqual([item["status"] for item in results],
                         ["onnx_yolov8_coco"] * 3)

    async def test_cancellation_drains_native_inference_before_releasing_slot(self):
        import threading
        import time

        finished = threading.Event()

        def slow_inference(*_args):
            time.sleep(0.08)
            finished.set()
            return []

        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "model.onnx"
            model.write_bytes(b"fixture")
            with patch.dict(os.environ, {"MONSTER_VISION_MODEL": str(model)}), patch(
                "engines.vision_analysis._extract_frames", new=AsyncMock(return_value=b"frames")
            ), patch(
                "engines.vision_analysis._load_session",
                return_value=(object(), "input", "output"),
            ), patch(
                "engines.vision_analysis._infer_frames", side_effect=slow_inference
            ):
                task = asyncio.create_task(
                    vision_analysis.analyze_local_objects("unused.mp4", 4.0)
                )
                await asyncio.sleep(0.01)
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
        self.assertTrue(finished.is_set())


    async def test_inference_exception_releases_session_slot_for_next_job(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "model.onnx"
            model.write_bytes(b"fixture")
            calls = 0
            def inference(*_args):
                nonlocal calls
                calls += 1
                if calls == 1:
                    raise RuntimeError("synthetic ONNX kernel failure")
                return []
            with patch.dict(os.environ, {"MONSTER_VISION_MODEL": str(model)}), patch(
                "engines.vision_analysis._extract_frames", new=AsyncMock(return_value=b"frames")
            ), patch(
                "engines.vision_analysis._load_session",
                side_effect=[(object(), "input", "output"), (object(), "input", "output")],
            ), patch("engines.vision_analysis._infer_frames", side_effect=inference):
                with self.assertRaisesRegex(RuntimeError, "synthetic ONNX kernel failure"):
                    await vision_analysis.analyze_local_objects("unused.mp4", 4.0)
                result = await asyncio.wait_for(
                    vision_analysis.analyze_local_objects("unused.mp4", 4.0), timeout=2
                )
            self.assertEqual(calls, 2)
            self.assertEqual(result["status"], "onnx_yolov8_coco")


class VisionSparseSamplingIdentityGuardTests(unittest.TestCase):
    def test_tracker_does_not_reuse_identity_after_prediction_horizon(self):
        first = {"label": "car", "confidence": 0.9,
                 "box": [0.2, 0.2, 0.4, 0.4]}
        later_same_position = {"label": "car", "confidence": 0.9,
                               "box": [0.2, 0.2, 0.4, 0.4]}
        tracked = vision_analysis._track_detections([
            {"timestamp_seconds": 0.0, "detections": [first]},
            {"timestamp_seconds": 2.01, "detections": [later_same_position]},
        ])
        self.assertEqual(tracked[0]["detections"][0]["track_id"], "obj-001")
        self.assertEqual(tracked[1]["detections"][0]["track_id"], "obj-002")
        self.assertEqual(tracked[1]["detections"][0]["tracking_status"], "new")
