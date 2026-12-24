"""Чтение и очистка истории пользователя из JWT."""

from datetime import datetime, time, timezone
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, Request, Response
from sqlalchemy import delete, func, select
from sqlalchemy.orm import selectinload

from app.dependencies import Database, User
from app.models import Detection, Prediction
from app.schemas import ErrorResponse
from app.schemas_history import HistoryItem, HistoryPage, HistoryQuery

router = APIRouter(
    prefix="/history", tags=["History"], responses={401: {"model": ErrorResponse}}
)


@router.get("", summary="Получить историю распознаваний")
def get_history(
    current_user: User, db: Database, filters: Annotated[HistoryQuery, Query()]
) -> HistoryPage:
    conditions = [Prediction.user_id == current_user.id]
    if filters.date_from:
        start = datetime.combine(filters.date_from, time.min, tzinfo=timezone.utc)
        conditions.append(Prediction.created_at >= start)
    if filters.date_to:
        end = datetime.combine(filters.date_to, time.max, tzinfo=timezone.utc)
        conditions.append(Prediction.created_at <= end)
    if filters.label is not None:
        # EXISTS выбирает фото один раз и сохраняет все его детекции в ответе.
        conditions.append(Prediction.detections.any(Detection.label == filters.label))

    total = db.scalar(select(func.count()).select_from(Prediction).where(*conditions))
    records = db.scalars(
        select(Prediction)
        .where(*conditions)
        .options(selectinload(Prediction.detections))
        .order_by(Prediction.created_at.desc(), Prediction.id.desc())
        .offset(filters.offset)
        .limit(filters.limit)
    )
    return HistoryPage(
        total=total or 0,
        limit=filters.limit,
        offset=filters.offset,
        items=[HistoryItem.from_record(record) for record in records],
    )


@router.delete("", status_code=204, summary="Очистить свою историю")
def delete_history(request: Request, current_user: User, db: Database) -> Response:
    if request.query_params:
        raise HTTPException(422, "Очистка истории не принимает параметры")
    db.execute(delete(Prediction).where(Prediction.user_id == current_user.id))
    db.commit()
    return Response(status_code=204)
