"""Описание сервиса, готовность и статистика успешных распознаваний."""

from typing import Annotated

from fastapi import APIRouter, Depends, Request, Response
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.dependencies import Database, Detector, User, get_db
from app.schemas import ErrorResponse, HealthResponse, InfoResponse, StatsResponse

router = APIRouter(tags=["Сервис"])


@router.get(
    "/info",
    summary="Получить сведения о сервисе и модели",
    responses={503: {"model": ErrorResponse, "description": "Модель недоступна"}},
)
def info(request: Request, detector: Detector) -> InfoResponse:
    return InfoResponse(
        service="calorie-diary",
        version=request.app.version,
        model_version=detector.model_version,
        device="cpu",
        num_classes=417,
        supported_formats=["JPEG", "PNG"],
    )


@router.get(
    "/health",
    summary="Проверить готовность модели и БД",
    responses={503: {"model": HealthResponse, "description": "Сервис не готов"}},
)
def health(
    request: Request, response: Response, db: Annotated[Session | None, Depends(get_db)]
) -> HealthResponse:
    model_ok = request.app.state.detector is not None
    try:
        database_ok = db is not None and db.scalar(text("SELECT 1")) == 1
    except SQLAlchemyError:
        database_ok = False

    ready = model_ok and database_ok
    if not ready:
        response.status_code = 503
    return HealthResponse(
        status="ok" if ready else "unavailable",
        database="ok" if database_ok else "unavailable",
        model="ok" if model_ok else "unavailable",
    )


@router.get(
    "/stats",
    summary="Получить статистику распознаваний",
    responses={
        401: {"model": ErrorResponse, "description": "Требуется действующий JWT"},
        503: {"model": ErrorResponse, "description": "Компонент сервиса недоступен"},
    },
)
def stats(current_user: User, db: Database) -> StatsResponse:
    """Статистика по всем сохранённым запросам /forward, включая фото без
    обнаружений. Время включает декодирование и инференс. Если история пуста,
    оба перцентиля равны null.
    """
    row = (
        db.execute(
            text("""
            SELECT count(*) AS requests_count,
                   percentile_cont(0.50) WITHIN GROUP (ORDER BY duration_ms) AS p50_ms,
                   percentile_cont(0.95) WITHIN GROUP (ORDER BY duration_ms) AS p95_ms
            FROM predictions
        """)
        )
        .mappings()
        .one()
    )
    return StatsResponse.model_validate(row)
