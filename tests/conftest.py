"""Зависимости только для тестов HTTP API."""

import os
from collections.abc import Iterator
from pathlib import Path
from secrets import token_hex
from time import time
from typing import Annotated
from unittest.mock import Mock
from uuid import UUID, uuid4

import jwt
import pytest
from alembic import command
from alembic.config import Config
from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.orm import Session
from sqlalchemy.schema import CreateSchema

# Приложение загружает настройки при импорте. Не подключаемся к БД из .env.
os.environ["DATABASE_URL"] = (
    os.getenv("TEST_DATABASE_URL")
    or "postgresql+psycopg://localhost:1/test_unconfigured"
)
os.environ["JWT_SECRET_KEY"] = token_hex(32)

from app.database import engine
from app.dependencies import get_current_user, get_db, get_writer
from app.inference import Prediction as InferencePrediction
from app.main import create_app
from app.models import User


@pytest.fixture
def api_user_id() -> UUID:
    return uuid4()


@pytest.fixture
def api_secret() -> str:
    return uuid4().hex


@pytest.fixture
def api_headers(api_user_id: UUID, api_secret: str) -> dict[str, str]:
    now = int(time())
    token = jwt.encode(
        {"sub": str(api_user_id), "iat": now, "exp": now + 300},
        api_secret,
        algorithm="HS256",
    )
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def api_db() -> Mock:
    session = Mock(spec=Session)
    session.scalar.return_value = 1
    return session


@pytest.fixture
def api_save() -> Mock:
    return Mock(return_value=uuid4())


@pytest.fixture
def api_app(
    api_db: Mock, api_save: Mock, api_secret: str, api_user_id: UUID
) -> FastAPI:
    # До интеграции с app.auth проверяем передачу подписанного JWT через Depends.
    def test_user(
        credentials: Annotated[
            HTTPAuthorizationCredentials | None, Depends(HTTPBearer(auto_error=False))
        ],
    ) -> Mock:
        denied = HTTPException(
            401, "Требуется JWT", headers={"WWW-Authenticate": "Bearer"}
        )
        if credentials is None:
            raise denied
        try:
            payload = jwt.decode(
                credentials.credentials,
                api_secret,
                algorithms=["HS256"],
                options={"require": ["sub", "iat", "exp"]},
            )
        except jwt.InvalidTokenError as exc:
            raise denied from exc
        if payload["sub"] != str(api_user_id):
            raise denied
        return Mock(id=api_user_id)

    app = create_app()
    app.dependency_overrides[get_current_user] = test_user
    app.dependency_overrides[get_db] = lambda: api_db
    app.dependency_overrides[get_writer] = lambda: api_save
    return app


@pytest.fixture
def api_client(api_app: FastAPI) -> Iterator[TestClient]:
    with TestClient(api_app) as client:
        yield client


@pytest.fixture
def db() -> Iterator[Session]:
    """Миграции и данные каждого теста живут во временной схеме PostgreSQL."""
    if not os.getenv("TEST_DATABASE_URL"):
        pytest.skip("Для интеграционных тестов задай TEST_DATABASE_URL")
    with engine.connect() as connection:
        transaction = connection.begin()
        try:
            schema = f"test_{uuid4().hex}"
            connection.execute(CreateSchema(schema))
            connection.execute(text(f"SET LOCAL search_path TO {schema}"))
            config = Config(str(Path(__file__).parents[1] / "alembic.ini"))
            config.attributes["connection"] = connection
            command.upgrade(config, "head")
            with Session(
                connection, join_transaction_mode="create_savepoint"
            ) as session:
                yield session
        finally:
            transaction.rollback()


@pytest.fixture
def client(db: Session) -> Iterator[TestClient]:
    app = create_app()
    app.dependency_overrides[get_db] = lambda: db
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def owner(db: Session) -> User:
    user = User(username="owner", hashed_password="unused")
    db.add(user)
    db.commit()
    return user


@pytest.fixture
def prediction() -> InferencePrediction:
    return {
        "model_version": "test-version",
        "image_width": 1024,
        "image_height": 768,
        "detections": [
            {
                "class_id": 176,
                "label": "apple",
                "confidence": 0.9112,
                "bbox": {"x_min": 175, "y_min": 281, "x_max": 754, "y_max": 762},
            },
            {
                "class_id": 42,
                "label": "pear",
                "confidence": 0.8,
                "bbox": {"x_min": 0, "y_min": 1, "x_max": 152, "y_max": 80},
            },
        ],
    }
