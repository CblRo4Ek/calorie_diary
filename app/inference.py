"""Детекция продуктов на CPU в формате POST /forward."""

import argparse
import hashlib
import json
import math
import os
import sys
from contextlib import redirect_stdout
from io import BytesIO
from pathlib import Path
from threading import Lock
from typing import TypedDict

from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_PATH = ROOT / "models" / "yolo11n_food_5e_seed73" / "best.pt"
PREVIEW_DIR = ROOT / "data" / "inference_check"
MODEL_VERSION = "yolo11n-5e-s73"
WEIGHTS_SHA256 = "38a24a33e4b6a8baafba90a15b77d70032b55f5cc2f36cdd4297dde0bcddddb0"


class BoundingBox(TypedDict):
    x_min: int
    y_min: int
    x_max: int
    y_max: int


class Detection(TypedDict):
    class_id: int
    label: str
    confidence: float
    bbox: BoundingBox


class Prediction(TypedDict):
    model_version: str
    image_width: int
    image_height: int
    detections: list[Detection]


class InvalidImageError(ValueError):
    """Содержимое файла нельзя обработать как JPEG или PNG."""


def _decode_image(data: bytes) -> Image.Image:
    try:
        with Image.open(BytesIO(data), formats=("JPEG", "PNG")) as image:
            if (
                Image.MAX_IMAGE_PIXELS
                and image.width * image.height > Image.MAX_IMAGE_PIXELS
            ):
                raise InvalidImageError("Слишком большое изображение.")
            return ImageOps.exif_transpose(image).convert("RGB")
    except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise InvalidImageError(
            "Ожидается корректная фотография JPEG или PNG."
        ) from exc


def _pixel_box(xyxy: list[float], width: int, height: int) -> BoundingBox | None:
    """Округлить границы наружу, сохранив полуоткрытые интервалы контракта."""
    x1, y1, x2, y2 = xyxy
    if not all(map(math.isfinite, xyxy)):
        raise RuntimeError("Модель вернула некорректные координаты.")
    if x1 >= x2 or y1 >= y2:
        return None
    left, top = max(0, math.floor(x1)), max(0, math.floor(y1))
    right, bottom = min(width, math.ceil(x2)), min(height, math.ceil(y2))
    if left >= right or top >= bottom:
        return None
    return {"x_min": left, "y_min": top, "x_max": right, "y_max": bottom}


def _save_preview(image: Image.Image, detections: list[Detection], path: Path) -> None:
    """Нанести на снимок те же границы, классы и оценки, что и в JSON."""
    draw = ImageDraw.Draw(image)
    scale = min(image.size)
    stroke = max(2, scale // 250)
    font = ImageFont.load_default(size=max(14, scale // 40))
    for detection in detections:
        box = detection["bbox"]
        x, y = box["x_min"], box["y_min"]
        # Pillow включает последнюю строку и столбец прямоугольника.
        draw.rectangle(
            (x, y, box["x_max"] - 1, box["y_max"] - 1),
            outline="#ff3546",
            width=stroke,
        )
        label = f"{detection['label']}  {detection['confidence']:.1%}"
        left, top, right, bottom = draw.textbbox((0, 0), label, font=font)
        width = math.ceil(right - left) + 2 * stroke
        height = math.ceil(bottom - top) + 2 * stroke
        x = max(0, min(x, image.width - width))
        y = y - height if y >= height else y
        draw.rectangle((x, y, x + width, y + height - 1), fill="#95172b")
        draw.text((x + stroke - left, y + stroke - top), label, font=font, fill="white")

    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="PNG")


class FoodDetector:
    """Обученная YOLO11n с одним общим предиктором для запросов сервиса."""

    def __init__(self, weights_path: Path = WEIGHTS_PATH) -> None:
        digest = hashlib.sha256(weights_path.read_bytes()).hexdigest()
        if digest != WEIGHTS_SHA256:
            raise RuntimeError(f"Неизвестные веса {weights_path} (SHA-256 {digest}).")
        self.model_version = MODEL_VERSION

        os.environ.setdefault("YOLO_OFFLINE", "true")
        from ultralytics import YOLO

        self._model = YOLO(str(weights_path))
        self._model.to("cpu")
        if self._model.task != "detect" or set(self._model.names) != set(range(417)):
            raise RuntimeError("Ожидается детектор продуктов с 417 классами.")
        self._lock = Lock()

    def predict(
        self, image_bytes: bytes, *, preview_path: Path | None = None
    ) -> Prediction:
        """Вернуть рамки в пикселях фотографии с учётом её EXIF-ориентации."""
        image = _decode_image(image_bytes)
        width, height = image.size
        # YOLO повторно использует изменяемое состояние предиктора.
        with self._lock:
            (result,) = self._model.predict(
                image,
                device="cpu",
                imgsz=640,
                conf=0.25,
                iou=0.70,
                half=False,
                save=False,
                verbose=False,
            )

        if result.orig_shape != (height, width):
            raise RuntimeError("Размер результата не совпадает с размером фото.")
        detections: list[Detection] = []
        boxes = result.boxes
        if boxes is not None:
            # Ultralytics уже привёл xyxy к размеру исходной фотографии.
            for cls, score, xyxy in zip(
                boxes.cls.tolist(),
                boxes.conf.tolist(),
                boxes.xyxy.tolist(),
                strict=True,
            ):
                class_id = int(cls)
                if class_id not in result.names or not 0 <= score <= 1:
                    raise RuntimeError("Модель вернула неверный класс или уверенность.")
                bbox = _pixel_box(xyxy, width, height)
                if bbox is not None:
                    detections.append(
                        {
                            "class_id": class_id,
                            "label": result.names[class_id],
                            "confidence": score,
                            "bbox": bbox,
                        }
                    )
        if preview_path is not None:
            _save_preview(image, detections, preview_path)
        return {
            "model_version": self.model_version,
            "image_width": width,
            "image_height": height,
            "detections": detections,
        }


_detector: FoodDetector | None = None
_init_lock = Lock()


def get_detector() -> FoodDetector:
    """Вызвать при старте приложения. Все запросы процесса получат один объект."""
    global _detector
    with _init_lock:
        if _detector is None:
            _detector = FoodDetector()
        return _detector


def main() -> None:
    parser = argparse.ArgumentParser(description="Распознать продукты на фотографии.")
    parser.add_argument("image", type=Path, help="Путь к файлу JPEG или PNG")
    args = parser.parse_args()
    preview = PREVIEW_DIR / f"{args.image.stem}_result.png"
    number = 2
    while preview.exists():
        preview = PREVIEW_DIR / f"{args.image.stem}_result_{number}.png"
        number += 1
    try:
        # При первом запуске Ultralytics может печатать настройки в stdout.
        with redirect_stdout(sys.stderr):
            prediction = get_detector().predict(
                args.image.read_bytes(), preview_path=preview
            )
    except (OSError, InvalidImageError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(prediction, ensure_ascii=False, indent=2))
    print(f"Результат сохранён в {preview}", file=sys.stderr)


if __name__ == "__main__":
    main()
