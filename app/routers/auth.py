"""Регистрация и вход с паролем Argon2."""

from collections.abc import Callable, Coroutine
from secrets import token_hex
from typing import Any

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from pwdlib import PasswordHash
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert

from app.auth import create_access_token
from app.dependencies import Database
from app.models import User
from app.schemas import ErrorResponse
from app.schemas_auth import AccessToken, Credentials, RegisteredUser


class AuthRoute(APIRoute):
    """При ошибке валидации FastAPI может вернуть пароль в поле input."""

    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        handler = super().get_route_handler()

        async def handle(request: Request) -> Response:
            try:
                return await handler(request)
            except RequestValidationError as exc:
                errors = [
                    {key: error[key] for key in ("loc", "type", "msg")}
                    for error in exc.errors()
                ]
                raise RequestValidationError(errors) from None

        return handle


router = APIRouter(prefix="/auth", tags=["Auth"], route_class=AuthRoute)
password_hash = PasswordHash.recommended()
# Даже для отсутствующего пользователя выполняем одну проверку Argon2.
_dummy_hash = password_hash.hash(token_hex(32))


@router.post(
    "/register",
    status_code=201,
    summary="Зарегистрироваться",
    responses={409: {"model": ErrorResponse}},
)
def register(credentials: Credentials, db: Database) -> RegisteredUser:
    statement = (
        insert(User)
        .values(
            username=credentials.username,
            hashed_password=password_hash.hash(credentials.password.get_secret_value()),
        )
        .on_conflict_do_nothing(index_elements=[User.username])
        .returning(User.id)
    )
    user_id = db.scalar(statement)
    if user_id is None:
        db.rollback()
        raise HTTPException(409, "Имя пользователя уже занято")
    db.commit()
    return RegisteredUser(id=user_id, username=credentials.username)


@router.post(
    "/login", summary="Получить токен", responses={401: {"model": ErrorResponse}}
)
def login(credentials: Credentials, db: Database) -> AccessToken:
    user = db.scalar(select(User).where(User.username == credentials.username))
    hashed = user.hashed_password if user is not None else _dummy_hash
    valid = password_hash.verify(credentials.password.get_secret_value(), hashed)
    if user is None or not valid:
        raise HTTPException(
            401, "Неверное имя или пароль", headers={"WWW-Authenticate": "Bearer"}
        )
    return AccessToken(access_token=create_access_token(user.id))
