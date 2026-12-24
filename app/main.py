"""Точка входа Uvicorn и жизненный цикл модели."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from importlib import import_module
from importlib.util import find_spec

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError

from app.inference import get_detector
from app.routers import forward, service

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    try:
        app.state.detector = get_detector()
    except (OSError, RuntimeError):
        logger.exception("Не удалось загрузить детектор")
        app.state.detector = None
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="Дневник калорий",
        version="0.1.0",
        description="Распознавание продуктов на фото с помощью YOLO11n.",
        lifespan=lifespan,
    )
    app.state.detector = None
    app.include_router(forward.router)
    app.include_router(service.router)
    for module in ("app.routers.auth", "app.routers.history"):
        if find_spec(module) is not None:
            app.include_router(import_module(module).router)

    @app.exception_handler(SQLAlchemyError)
    async def database_error(request: Request, exc: SQLAlchemyError) -> JSONResponse:
        logger.error("Ошибка БД на %s", request.url.path, exc_info=exc)
        return JSONResponse({"detail": "Ошибка базы данных"}, status_code=503)

    return app


app = create_app()
