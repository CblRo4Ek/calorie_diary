"""POST /forward с настоящей моделью и изолированным хранилищем."""

from io import BytesIO
from pathlib import Path
from unittest.mock import Mock
from uuid import UUID

import jwt
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy.exc import OperationalError

from app.dependencies import get_model
from app.routers.forward import MAX_FILE_BYTES

APPLE = (Path(__file__).parent / "fixtures" / "apple.jpg").read_bytes()


def test_apple(
    api_client: TestClient,
    api_headers: dict[str, str],
    api_user_id: UUID,
    api_save: Mock,
    api_db: Mock,
) -> None:
    response = api_client.post(
        "/forward",
        headers=api_headers,
        files={"file": ("apple.jpg", APPLE, "image/jpeg")},
    )
    assert response.status_code == 201
    result = response.json()
    assert result.pop("prediction_id") == str(api_save.return_value)
    assert result["model_version"] == "yolo11n-5e-s73"
    assert (result["image_width"], result["image_height"]) == (1024, 1024)
    apple = next(d for d in result["detections"] if d["label"] == "apple")
    assert apple["class_id"] == 176
    assert 0 < apple["confidence"] <= 1
    box = apple["bbox"]
    assert 0 <= box["x_min"] < 469 < box["x_max"] <= 1024
    assert 0 <= box["y_min"] < 575 < box["y_max"] <= 1024
    api_save.assert_called_once()
    saved = api_save.call_args.kwargs
    assert saved["user_id"] == api_user_id
    assert saved["db"] is api_db
    assert saved["prediction"] == result
    assert saved["duration_ms"] > 0


def test_empty_prediction_is_saved(
    api_client: TestClient, api_headers: dict[str, str], api_save: Mock
) -> None:
    image = BytesIO()
    Image.new("RGB", (1280, 720), "white").save(image, "PNG")
    response = api_client.post(
        "/forward", headers=api_headers, files={"file": ("blank.png", image.getvalue())}
    )
    assert response.status_code == 201
    assert response.json()["detections"] == []
    assert api_save.call_args.kwargs["prediction"]["detections"] == []


@pytest.mark.parametrize("data", [None, b"", b"invalid", APPLE[:100]])
def test_bad_upload(
    api_client: TestClient,
    api_headers: dict[str, str],
    api_save: Mock,
    data: bytes | None,
) -> None:
    files = {"file": ("bad.jpg", data, "image/jpeg")} if data is not None else None
    response = api_client.post("/forward", headers=api_headers, files=files)
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "file"]
    api_save.assert_not_called()


def test_reject_multiple_files(
    api_client: TestClient, api_headers: dict[str, str], api_save: Mock
) -> None:
    response = api_client.post(
        "/forward",
        headers=api_headers,
        files=[("file", ("a.jpg", APPLE)), ("file", ("b.jpg", APPLE))],
    )
    assert response.status_code == 400
    api_save.assert_not_called()


def test_file_limit(
    api_client: TestClient, api_headers: dict[str, str], api_save: Mock
) -> None:
    response = api_client.post(
        "/forward",
        headers=api_headers,
        files={"file": ("large.jpg", bytes(MAX_FILE_BYTES + 1))},
    )
    assert response.status_code == 413
    api_save.assert_not_called()


@pytest.mark.parametrize("error", ["missing", "invalid", "expired"])
def test_unauthorized(
    api_client: TestClient,
    api_secret: str,
    api_user_id: UUID,
    api_save: Mock,
    error: str,
) -> None:
    headers = {}
    if error == "invalid":
        headers = {"Authorization": "Bearer invalid"}
    if error == "expired":
        token = jwt.encode(
            {"sub": str(api_user_id), "iat": 1, "exp": 2}, api_secret, algorithm="HS256"
        )
        headers = {"Authorization": f"Bearer {token}"}
    response = api_client.post(
        "/forward", headers=headers, files={"file": ("a.jpg", APPLE)}
    )
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    api_save.assert_not_called()


def test_inference_failure(
    api_app: FastAPI,
    api_client: TestClient,
    api_headers: dict[str, str],
    api_save: Mock,
) -> None:
    detector = Mock()
    detector.predict.side_effect = RuntimeError("internal")
    api_app.dependency_overrides[get_model] = lambda: detector
    response = api_client.post(
        "/forward", headers=api_headers, files={"file": ("a.jpg", APPLE)}
    )
    assert response.status_code == 500
    assert "internal" not in response.text
    api_save.assert_not_called()


@pytest.mark.parametrize("x_max", [0, 1025])
def test_bad_box_is_not_saved(
    api_app: FastAPI,
    api_client: TestClient,
    api_headers: dict[str, str],
    api_save: Mock,
    x_max: int,
) -> None:
    detector = Mock()
    detector.predict.return_value = {
        "model_version": "test",
        "image_width": 1024,
        "image_height": 1024,
        "detections": [
            {
                "class_id": 176,
                "label": "apple",
                "confidence": 0.9,
                "bbox": {"x_min": 0, "y_min": 0, "x_max": x_max, "y_max": 400},
            }
        ],
    }
    api_app.dependency_overrides[get_model] = lambda: detector
    response = api_client.post(
        "/forward", headers=api_headers, files={"file": ("a.jpg", APPLE)}
    )
    assert response.status_code == 500
    api_save.assert_not_called()


def test_database_failure(
    api_client: TestClient, api_headers: dict[str, str], api_save: Mock
) -> None:
    api_save.side_effect = OperationalError("INSERT", {}, Exception("internal"))
    response = api_client.post(
        "/forward", headers=api_headers, files={"file": ("a.jpg", APPLE)}
    )
    assert response.status_code == 503
    assert "internal" not in response.text
