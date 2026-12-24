"""Распознавание одной фотографии с сохранением результата."""

import logging
from inspect import signature
from time import perf_counter
from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from starlette.datastructures import UploadFile as FormFile

from app.dependencies import Database, Detector, User, Writer
from app.inference import InvalidImageError
from app.schemas import ErrorResponse, ForwardResponse, PredictionResult

logger = logging.getLogger(__name__)
MAX_FILE_BYTES = 10 * 1024 * 1024


async def check_file_count(request: Request) -> None:
    form = await request.form()
    if sum(isinstance(value, FormFile) for _, value in form.multi_items()) > 1:
        raise HTTPException(400, "Ожидается один файл")


# В версии FastAPI из uv.lock для Python 3.10 ещё нет лимитов на уровне роутера.
if "form_limits" in signature(APIRouter).parameters:
    router = APIRouter(
        tags=["Распознавание"],
        max_body_size=MAX_FILE_BYTES + 1024 * 1024,
        form_limits={"max_files": 1},
    )
else:
    router = APIRouter(tags=["Распознавание"], dependencies=[Depends(check_file_count)])


@router.post(
    "/forward",
    status_code=201,
    summary="Распознать продукты и сохранить результат",
    responses={
        400: {"description": "Некорректная форма или несколько файлов"},
        401: {"model": ErrorResponse, "description": "Требуется действующий JWT"},
        413: {"model": ErrorResponse, "description": "Превышен лимит загрузки"},
        500: {"model": ErrorResponse, "description": "Ошибка распознавания"},
        503: {"model": ErrorResponse, "description": "Компонент сервиса недоступен"},
    },
)
def forward(
    file: Annotated[UploadFile, File(description="Одно фото JPEG или PNG до 10 МиБ")],
    current_user: User,
    db: Database,
    detector: Detector,
    save_prediction: Writer,
) -> ForwardResponse:
    """Координаты относятся к фото после поворота по EXIF.
    Если продуктов нет, в историю сохраняется результат с пустым detections.
    """
    image = file.file.read(MAX_FILE_BYTES + 1)
    if len(image) > MAX_FILE_BYTES:
        raise HTTPException(413, "Размер файла превышает 10 МиБ")

    try:
        start = perf_counter()
        prediction = detector.predict(image)
        duration_ms = (perf_counter() - start) * 1000
        result = PredictionResult.model_validate(prediction, strict=True)
    except InvalidImageError as exc:
        raise RequestValidationError(
            [{"type": "value_error", "loc": ("body", "file"), "msg": str(exc)}]
        ) from exc
    except Exception as exc:
        logger.exception("Ошибка инференса")
        raise HTTPException(500, "Не удалось обработать фотографию") from exc

    prediction_id = save_prediction(
        db=db,
        user_id=current_user.id,
        prediction=prediction,
        duration_ms=duration_ms,
    )
    return ForwardResponse(prediction_id=prediction_id, **result.model_dump())
