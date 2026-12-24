from datetime import date, datetime, timezone
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator
from typing_extensions import Self

from app.models import Prediction
from app.schemas import BoundingBox, Detection, PredictionResult


class HistoryQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")

    limit: int = Field(default=20, ge=1, le=100)
    offset: int = Field(default=0, ge=0)
    date_from: date | None = Field(default=None, description="С даты включительно, UTC")
    date_to: date | None = Field(default=None, description="По дату включительно, UTC")
    label: str | None = Field(default=None, min_length=1, pattern=r"^[^\x00]+$")

    @model_validator(mode="after")
    def check_range(self) -> Self:
        if self.date_from and self.date_to and self.date_from > self.date_to:
            raise ValueError("Начальная дата позже конечной")
        return self


class HistoryItem(PredictionResult):
    prediction_id: UUID
    created_at: datetime
    duration_ms: float = Field(ge=0, allow_inf_nan=False)

    @classmethod
    def from_record(cls, record: Prediction) -> Self:
        return cls(
            prediction_id=record.id,
            created_at=record.created_at.astimezone(timezone.utc),
            model_version=record.model_version,
            image_width=record.image_width,
            image_height=record.image_height,
            duration_ms=record.duration_ms,
            detections=[
                Detection(
                    class_id=d.class_id,
                    label=d.label,
                    confidence=d.confidence,
                    bbox=BoundingBox(
                        x_min=d.x_min, y_min=d.y_min, x_max=d.x_max, y_max=d.y_max
                    ),
                )
                for d in record.detections
            ],
        )


class HistoryPage(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[HistoryItem]
