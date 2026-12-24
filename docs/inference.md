# Инференс YOLO11n на CPU

## Запуск

Понадобятся `uv` и файлы репозитория. Выполняйте команды из корня проекта. Версия Python 3.12 указана в `.python-version`. Полный датасет, Jupyter, PostgreSQL и видеокарта для этой проверки не нужны.

```powershell
uv sync --locked
uv run --locked python -m app.inference tests/fixtures/apple.jpg
```

Для своей фотографии укажите путь к JPEG или PNG. Путь с пробелами заключите в кавычки.

```powershell
uv run --locked python -m app.inference "C:\Photos\Мой обед.jpg"
```

Результат на тестовом фото с оригинальными весами YOLO11n (`seed=73`, 5 эпох). Уверенность округлена для показа.

```json
{
  "model_version": "yolo11n-5e-s73",
  "image_width": 1024,
  "image_height": 1024,
  "detections": [
    {
      "class_id": 176,
      "label": "apple",
      "confidence": 0.9128,
      "bbox": {"x_min": 175, "y_min": 281, "x_max": 754, "y_max": 862}
    }
  ]
}
```

Каждая запись соответствует одному объекту. Название берётся из карты классов модели. Для корректного снимка без обнаружений возвращаются размеры и `"detections": []`. Нечитаемый файл или неверные веса завершают команду с ошибкой.

Размеры относятся к снимку после применения ориентации EXIF. Для наложения рамок откройте фото в той же ориентации. Левая и верхняя границы входят в рамку, правая и нижняя исключены. Детектор округляет минимумы вниз, максимумы вверх и ограничивает их краями изображения. Параметры YOLO — `imgsz=640`, `conf=0.25`, `iou=0.70`. Повторно масштабировать координаты не нужно.

## Проверка весов

Оригинальный файл размещён в **`models/yolo11n_food_5e_seed73/best.pt`**. Сверьте SHA-256 с [таблицей весов](../models/README.md#инференс-на-cpu) и убедитесь, что при инференсе `model_version` равна **`yolo11n-5e-s73`**. При несовпадении контрольной суммы загрузка завершается ошибкой.

```powershell
Get-FileHash -Algorithm SHA256 -LiteralPath models/yolo11n_food_5e_seed73/best.pt
uv run --locked python -m unittest discover -s tests -p "test_inference*.py" -v
```

В `test_inference_real.py` реальная модель обрабатывает фотографию яблока и белый PNG размером 1280 × 720 при одинаковом пороге. Обе проверки обязательны. Запуск без файла весов завершится ошибкой.

## Использование в приложении

```python
from pathlib import Path

from app.inference import get_detector

detector = get_detector()
result = detector.predict(Path("tests/fixtures/apple.jpg").read_bytes())
print(result["detections"])
```

В FastAPI вызовите `get_detector()` при старте в `lifespan` и сохраните объект в `app.state`. Повторные вызовы в процессе возвращают тот же экземпляр. Каждый worker загружает свою копию. Для асинхронного обработчика выполняйте синхронный `predict` в пуле потоков. Доступ к общему предиктору сериализован.

По [контракту POST /forward](forward_api.md) API передаёт байты поля `file`, измеряет время декодирования и инференса, сохраняет результат и добавляет `prediction_id`. Даже при пустом списке сервис создаёт запись и отвечает `201 Created`. Ошибку `InvalidImageError` следует преобразовать в HTTP 422. Ошибки модели обрабатываются отдельно.

Для контейнера включите в образ каталог `app/` и файл весов по тому же относительному пути. Пользователю процесса нужны права на чтение весов и запись в каталог настроек Ultralytics. При необходимости укажите существующий доступный каталог через `YOLO_CONFIG_DIR`.

## Источник тестового снимка

[`tests/fixtures/apple.jpg`](../tests/fixtures/apple.jpg) — MyFoodRepo, [Food Recognition Benchmark 2022](https://www.aicrowd.com/challenges/food-recognition-benchmark-2022), v2.1, validation, `162966.jpg`. Файл скопирован без изменений содержимого. [Условия публикации](https://www.aicrowd.com/challenges/food-recognition-benchmark-2022/challenge_rules) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Визуальная проверка

При запуске из терминала команда автоматически создаёт каталог `data/inference_check/` в корне проекта и сохраняет PNG исходного размера. На каждой рамке указаны класс и уверенность. Если обнаружений нет, сохраняется снимок без разметки.

```powershell
uv run --locked python -m app.inference tests/fixtures/apple.jpg
```

Первый результат — `data/inference_check/apple_result.png`. При повторном запуске добавляется номер, например `apple_result_2.png`. Путь выводится в stderr, а в stdout остаётся JSON. Каталог `data/` исключён из Git.

При вызове из Python сохранение включается явно. Без аргумента `preview_path` метод `predict` обрабатывает фото в памяти.

```python
from pathlib import Path

from app.inference import PREVIEW_DIR, get_detector

photo = Path("tests/fixtures/apple.jpg")
result = get_detector().predict(photo.read_bytes(), preview_path=PREVIEW_DIR / "check.png")
```
