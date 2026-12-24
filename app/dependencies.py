"""Зависимости маршрутов и подключение общего бэкенда."""

from importlib import import_module
from importlib.util import find_spec
from typing import Annotated, Protocol
from uuid import UUID

from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from app.inference import FoodDetector, Prediction


class CurrentUser(Protocol):
    id: UUID


class PredictionWriter(Protocol):
    def __call__(
        self, *, db: Session, user_id: UUID, prediction: Prediction, duration_ms: float
    ) -> UUID: ...


def get_writer() -> PredictionWriter:
    if find_spec("app.repository") is None:
        raise HTTPException(503, "Сохранение предсказаний недоступно")
    writer: PredictionWriter = import_module("app.repository").save_prediction
    return writer


def get_model(request: Request) -> FoodDetector:
    model: FoodDetector | None = request.app.state.detector
    if model is None:
        raise HTTPException(503, "Модель недоступна")
    return model


# Пока модули БД и авторизации разрабатываются отдельно, допускаем только
# публичные запросы. Ошибки импорта внутри установленных модулей не скрываем.
if find_spec("app.database") is not None:
    get_db = import_module("app.database").get_db
else:

    def get_db() -> None:
        return None


if find_spec("app.auth") is not None:
    get_current_user = import_module("app.auth").get_current_user
else:

    def get_current_user(
        credentials: Annotated[
            HTTPAuthorizationCredentials | None, Depends(HTTPBearer(auto_error=False))
        ],
    ) -> CurrentUser:
        if credentials is None:
            raise HTTPException(
                401, "Требуется JWT", headers={"WWW-Authenticate": "Bearer"}
            )
        raise HTTPException(503, "Модуль авторизации недоступен")


def require_db(db: Annotated[Session | None, Depends(get_db)]) -> Session:
    if db is None:
        raise HTTPException(503, "База данных недоступна")
    return db


Database = Annotated[Session, Depends(require_db)]
User = Annotated[CurrentUser, Depends(get_current_user)]
Detector = Annotated[FoodDetector, Depends(get_model)]
Writer = Annotated[PredictionWriter, Depends(get_writer)]
