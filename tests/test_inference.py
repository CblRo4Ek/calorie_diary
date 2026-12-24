"""Контракт детектора без загрузки нейросети."""

import csv
import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from app import inference


def image_bytes(fmt: str = "PNG", orientation: int = 1) -> bytes:
    buffer = BytesIO()
    exif = Image.Exif()
    exif[274] = orientation
    Image.new("L", (1280, 720)).save(buffer, fmt, exif=exif)
    return buffer.getvalue()


class InferenceTests(unittest.TestCase):
    def setUp(self) -> None:
        yolo = patch("ultralytics.YOLO")
        self.constructor = yolo.start()
        self.addCleanup(yolo.stop)
        self.model = self.constructor.return_value
        self.model.task = "detect"
        self.model.names = {i: str(i) for i in range(417)}
        self.model.names[16] = "bread"
        self.result = SimpleNamespace(
            orig_shape=(720, 1280), names=self.model.names, boxes=None
        )
        self.model.predict.return_value = [self.result]
        self.detector = inference.FoodDetector()

    def test_original_pixels_and_repeated_classes(self) -> None:
        self.result.boxes = SimpleNamespace(
            cls=np.array([16, 16, 16, 16]),
            conf=np.array([0.9, 0.8, 0.7, 0.6]),
            xyxy=np.array(
                [
                    [710.5, 92, 1120.1, 508.5],
                    [-3, 2, 1320, 751],
                    [10.1, 20, 10.1, 30],
                    [1300, 100, 1350, 240],
                ]
            ),
        )
        result = self.detector.predict(image_bytes())
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["image_width"], 1280)
        self.assertEqual(result["image_height"], 720)
        self.assertEqual(
            result["detections"],
            [
                {
                    "class_id": 16,
                    "label": "bread",
                    "confidence": 0.9,
                    "bbox": {"x_min": 710, "y_min": 92, "x_max": 1121, "y_max": 509},
                },
                {
                    "class_id": 16,
                    "label": "bread",
                    "confidence": 0.8,
                    "bbox": {"x_min": 0, "y_min": 2, "x_max": 1280, "y_max": 720},
                },
            ],
        )

    def test_exif_orientation_and_rgb(self) -> None:
        self.result.orig_shape = (1280, 720)
        result = self.detector.predict(image_bytes("JPEG", orientation=6))
        self.assertEqual((result["image_width"], result["image_height"]), (720, 1280))
        self.assertEqual(self.model.predict.call_args.args[0].mode, "RGB")
        self.assertEqual(result["detections"], [])

    def test_invalid_images_do_not_reach_yolo(self) -> None:
        for data in (b"", b"invalid", image_bytes("JPEG")[:100], image_bytes("GIF")):
            with (
                self.subTest(size=len(data)),
                self.assertRaises(inference.InvalidImageError),
            ):
                self.detector.predict(data)
        self.model.predict.assert_not_called()

    def test_inference_error_is_not_an_empty_result(self) -> None:
        self.model.predict.side_effect = RuntimeError("predict failed")
        with self.assertRaisesRegex(RuntimeError, "predict failed"):
            self.detector.predict(image_bytes())

    def test_single_cpu_model_for_concurrent_requests(self) -> None:
        self.constructor.reset_mock()
        with patch.object(inference, "_detector", None), ThreadPoolExecutor(4) as pool:
            detectors = list(pool.map(lambda _: inference.get_detector(), range(4)))
            self.assertTrue(all(d is detectors[0] for d in detectors))
            list(pool.map(detectors[0].predict, [image_bytes()] * 4))
        self.constructor.assert_called_once()
        self.model.to.assert_called_once_with("cpu")
        self.assertEqual(self.model.predict.call_count, 4)
        for call in self.model.predict.call_args_list:
            self.assertEqual(call.kwargs["device"], "cpu")

    def test_missing_or_unknown_weights_are_rejected_before_loading(self) -> None:
        self.constructor.reset_mock()
        with TemporaryDirectory() as folder:
            path = Path(folder) / "best.pt"
            with self.assertRaises(FileNotFoundError):
                inference.FoodDetector(path)
            path.write_bytes(b"incorrect weights")
            with self.assertRaisesRegex(RuntimeError, "SHA-256"):
                inference.FoodDetector(path)
        self.constructor.assert_not_called()

    def test_coco_model_rejected(self) -> None:
        self.model.names = dict.fromkeys(range(80))
        with self.assertRaisesRegex(RuntimeError, "417"):
            inference.FoodDetector()

    def test_target_version_matches_experiment(self) -> None:
        metrics = (
            inference.WEIGHTS_PATH.parents[1] / "yolo11n_vs_linear/test_metrics.csv"
        )
        with metrics.open(encoding="utf-8", newline="") as stream:
            row = next(
                r
                for r in csv.DictReader(stream)
                if r["model"] == "yolo11n_5e" and r["seed"] == "73"
            )
        self.assertEqual(row["best_epoch"], "5")
        self.assertEqual(inference.WEIGHTS_SHA256, row["weights_sha256"])
        self.assertEqual(inference.MODEL_VERSION, "yolo11n-5e-s73")
