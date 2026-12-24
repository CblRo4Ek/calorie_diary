"""Служебные маршруты и расчёт статистики PostgreSQL."""

import os
from pathlib import Path
from unittest.mock import Mock
from uuid import UUID, uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from app.dependencies import get_db, get_writer
from app.inference import MODEL_VERSION, Prediction
from app.main import create_app


def test_info_and_health(api_client: TestClient) -> None:
    info = api_client.get("/info")
    assert info.status_code == 200
    assert info.json() == {
        "service": "calorie-diary",
        "version": "0.1.0",
        "model_version": MODEL_VERSION,
        "device": "cpu",
        "num_classes": 417,
        "supported_formats": ["JPEG", "PNG"],
    }
    health = api_client.get("/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok", "model": "ok", "database": "ok"}


def test_database_unavailable(api_client: TestClient, api_db: Mock) -> None:
    api_db.scalar.side_effect = OperationalError("SELECT 1", {}, Exception("internal"))
    health = api_client.get("/health")
    assert health.status_code == 503
    assert health.json() == {
        "status": "unavailable",
        "model": "ok",
        "database": "unavailable",
    }


def test_model_unavailable(api_app: FastAPI, monkeypatch: pytest.MonkeyPatch) -> None:
    loader = Mock(side_effect=FileNotFoundError("best.pt"))
    monkeypatch.setattr("app.main.get_detector", loader)
    with TestClient(api_app) as client:
        response = client.get("/health")
        assert response.status_code == 503
        assert response.json() == {
            "status": "unavailable",
            "model": "unavailable",
            "database": "ok",
        }
        assert client.get("/info").status_code == 503
    loader.assert_called_once_with()


def test_openapi(api_client: TestClient) -> None:
    assert api_client.get("/docs").status_code == 200
    schema = api_client.get("/openapi.json").json()
    paths = schema["paths"]
    forward = paths["/forward"]["post"]
    assert "multipart/form-data" in forward["requestBody"]["content"]
    assert {"201", "401", "422", "413", "500", "503"} <= forward["responses"].keys()
    assert forward["security"] == paths["/stats"]["get"]["security"]
    assert "security" not in paths["/info"]["get"]
    assert "security" not in paths["/health"]["get"]
    assert schema["components"]["securitySchemes"]["HTTPBearer"]["scheme"] == "bearer"


def test_auth_required_without_overrides() -> None:
    with TestClient(create_app()) as client:
        assert client.get("/stats").status_code == 401
        assert (
            client.post("/forward", files={"file": ("a.jpg", b"")}).status_code == 401
        )


@pytest.mark.parametrize("count,p50,p95", [(0, None, None), (5, 30.0, 48.0)])
def test_stats(
    api_client: TestClient,
    api_headers: dict[str, str],
    api_db: Mock,
    count: int,
    p50: float | None,
    p95: float | None,
) -> None:
    expected = {"requests_count": count, "p50_ms": p50, "p95_ms": p95}
    api_db.execute.return_value.mappings.return_value.one.return_value = expected
    response = api_client.get("/stats", headers=api_headers)
    assert response.status_code == 200
    assert response.json() == expected


def test_stats_postgresql(
    api_app: FastAPI, api_headers: dict[str, str], api_user_id: UUID
) -> None:
    url = os.getenv("TEST_DATABASE_URL")
    if not url:
        pytest.skip("Для проверки percentile_cont задай TEST_DATABASE_URL")

    def record_duration(
        db: Session, user_id: UUID, prediction: Prediction, duration_ms: float
    ) -> UUID:
        assert user_id == api_user_id
        assert prediction["detections"]
        db.execute(
            text("INSERT INTO pg_temp.predictions VALUES (:ms)"), {"ms": duration_ms}
        )
        return uuid4()

    engine = create_engine(url)
    try:
        with Session(engine) as session:
            # Временная таблица перекрывает одноимённую таблицу лишь в этой сессии.
            session.execute(
                text("CREATE TEMP TABLE predictions (duration_ms double precision)")
            )
            api_app.dependency_overrides[get_db] = lambda: session
            api_app.dependency_overrides[get_writer] = lambda: record_duration
            with TestClient(api_app) as client:
                assert client.get("/health").status_code == 200
                assert client.get("/stats", headers=api_headers).json() == {
                    "requests_count": 0,
                    "p50_ms": None,
                    "p95_ms": None,
                }
                session.execute(
                    text(
                        "INSERT INTO pg_temp.predictions VALUES (50), (20), (10), (40), (30)"
                    )
                )
                assert client.get("/stats", headers=api_headers).json() == {
                    "requests_count": 5,
                    "p50_ms": 30.0,
                    "p95_ms": 48.0,
                }
                session.execute(text("TRUNCATE pg_temp.predictions"))
                photo = Path(__file__).parent / "fixtures" / "apple.jpg"
                response = client.post(
                    "/forward",
                    headers=api_headers,
                    files={"file": (photo.name, photo.read_bytes(), "image/jpeg")},
                )
                assert response.status_code == 201
                stats = client.get("/stats", headers=api_headers).json()
                assert stats["requests_count"] == 1
                assert stats["p50_ms"] == stats["p95_ms"] > 0
    finally:
        engine.dispose()
