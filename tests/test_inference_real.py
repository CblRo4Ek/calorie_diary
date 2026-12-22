"""Два сценария с настоящими весами из чистого клона."""

import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image

from app.inference import get_detector, main


class RealInferenceTests(unittest.TestCase):
    def test_cli_saves_preview_without_overwriting_previous_result(self) -> None:
        photo = Path(__file__).parent / "fixtures" / "apple.jpg"
        with TemporaryDirectory() as folder:
            output = Path(folder) / "inference_check"
            with (
                patch("app.inference.PREVIEW_DIR", output),
                patch("sys.argv", ["app.inference", str(photo)]),
                redirect_stderr(StringIO()),
                redirect_stdout(StringIO()) as stdout,
            ):
                main()
                result = json.loads(stdout.getvalue())
                main()
            self.assertTrue((output / "apple_result_2.png").is_file())
            with Image.open(output / "apple_result.png") as preview:
                self.assertEqual(
                    preview.size, (result["image_width"], result["image_height"])
                )
                box = result["detections"][0]["bbox"]
                edge = (box["x_max"] - 1, box["y_max"] - 1)
                self.assertEqual(preview.getpixel(edge), (255, 53, 70))

    def test_apple_in_original_pixels(self) -> None:
        photo = Path(__file__).parent / "fixtures" / "apple.jpg"
        detector = get_detector()
        result = detector.predict(photo.read_bytes())
        self.assertEqual(result["model_version"], "yolo11n-5e-s73")
        self.assertEqual((result["image_width"], result["image_height"]), (1024, 1024))
        apples = [d for d in result["detections"] if d["label"] == "apple"]
        self.assertTrue(apples, result)
        apple = max(apples, key=lambda d: d["confidence"])
        self.assertEqual(apple["class_id"], 176)
        self.assertTrue(0 < apple["confidence"] <= 1)
        box = apple["bbox"]
        # Центр яблока по разметке MyFoodRepo. Нижняя граница выходит за 640.
        self.assertTrue(0 <= box["x_min"] < 469 < box["x_max"] <= 1024)
        self.assertTrue(0 <= box["y_min"] < 575 < 640 < box["y_max"] <= 1024)

    def test_blank_image(self) -> None:
        buffer = BytesIO()
        Image.new("RGB", (1280, 720), "white").save(buffer, "PNG")
        detector = get_detector()
        with TemporaryDirectory() as folder:
            path = Path(folder) / "blank_result.png"
            result = detector.predict(buffer.getvalue(), preview_path=path)
            with Image.open(path) as preview:
                self.assertEqual(preview.size, (1280, 720))
                self.assertEqual(preview.getextrema(), ((255, 255),) * 3)
        self.assertEqual(
            result,
            {
                "model_version": detector.model_version,
                "image_width": 1280,
                "image_height": 720,
                "detections": [],
            },
        )
