"""Зависимости только для тестов HTTP API."""

from collections.abc import Iterator
from time import time
from typing import Annotated
from unittest.mock import Mock
from uuid import UUID, uuid4

import jwt
import pytest
from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.dependencies import get_current_user, get_db, get_writer
from app.main import create_app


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
