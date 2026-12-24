"""Регистрация, вход и проверка JWT без подмены авторизации."""

from time import time
from uuid import UUID, uuid4

import jwt
import pytest
from fastapi.testclient import TestClient
from pwdlib import PasswordHash
from sqlalchemy.orm import Session

from app.auth import create_access_token
from app.config import settings
from app.main import create_app
from app.models import User


def test_registration_and_login(client: TestClient, db: Session) -> None:
    data = {"username": "test_user", "password": "example_password"}
    registered = client.post("/auth/register", json=data)
    assert registered.status_code == 201
    user_id = UUID(registered.json()["id"])
    assert registered.json() == {"username": "test_user", "id": str(user_id)}
    user = db.get(User, user_id)
    assert user is not None
    assert user.hashed_password.startswith("$argon2")
    assert PasswordHash.recommended().verify(data["password"], user.hashed_password)

    duplicate = client.post("/auth/register", json={**data, "password": "other"})
    assert duplicate.status_code == 409
    wrong = client.post("/auth/login", json={**data, "password": "other"})
    assert wrong.status_code == 401
    unknown = client.post("/auth/login", json={**data, "username": "unknown"})
    assert unknown.status_code == 401
    assert wrong.json() == unknown.json()

    login = client.post("/auth/login", json=data)
    assert login.status_code == 200
    token = login.json()["access_token"]
    assert login.json() == {"token_type": "bearer", "access_token": token}
    payload = jwt.decode(token, settings.jwt_secret_key, algorithms=["HS256"])
    assert payload["sub"] == str(user_id)
    assert payload["exp"] - payload["iat"] == settings.access_token_expire_minutes * 60
    assert (
        client.get("/history", headers={"Authorization": f"Bearer {token}"}).status_code
        == 200
    )


def test_invalid_tokens(client: TestClient, owner: User) -> None:
    now = int(time())
    claims = {"sub": str(owner.id), "iat": now, "exp": now + 60}
    tokens = [
        None,
        "malformed.token",
        create_access_token(uuid4()),
        jwt.encode(claims, uuid4().hex),
        jwt.encode(
            {**claims, "iat": now - 60, "exp": now - 1}, settings.jwt_secret_key
        ),
        jwt.encode({**claims, "sub": "not-a-uuid"}, settings.jwt_secret_key),
        jwt.encode({**claims, "exp": []}, settings.jwt_secret_key),
        jwt.encode(claims, settings.jwt_secret_key, algorithm="HS512"),
    ]
    for claim in claims:
        tokens.append(
            jwt.encode(
                {k: v for k, v in claims.items() if k != claim}, settings.jwt_secret_key
            )
        )
    for token in tokens:
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        for method in ("GET", "DELETE"):
            response = client.request(method, "/history", headers=headers)
            assert response.status_code == 401
            assert response.headers["WWW-Authenticate"] == "Bearer"


@pytest.mark.parametrize(
    "username,password",
    [(" ", "valid"), ("name", ""), ("a\x00b", "valid"), ("name", "private" * 150)],
)
def test_bad_credentials(username: str, password: str) -> None:
    client = TestClient(create_app())
    data = {"username": username, "password": password}
    for path in ("/auth/register", "/auth/login"):
        response = client.post(path, json=data)
        assert response.status_code == 422
        assert all("input" not in error for error in response.json()["detail"])
        assert "private" not in response.text
