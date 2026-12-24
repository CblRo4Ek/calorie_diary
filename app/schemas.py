"""Схемы ответов API и проверка координат перед сохранением."""

from typing import Literal
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveInt,
    model_validator,
)
from typing_extensions import Self


class BoundingBox(BaseModel):
    x_min: NonNegativeInt
    y_min: NonNegativeInt
    x_max: PositiveInt = Field(description="Правая граница в пикселях, не включается")
    y_max: PositiveInt = Field(description="Нижняя граница в пикселях, не включается")

    @model_validator(mode="after")
    def check_area(self) -> Self:
        if self.x_min >= self.x_max or self.y_min >= self.y_max:
            raise ValueError("Рамка должна иметь положительную площадь")
        return self


class Detection(BaseModel):
    class_id: NonNegativeInt
    label: str = Field(min_length=1)
    confidence: float = Field(ge=0, le=1)
    bbox: BoundingBox


class PredictionResult(BaseModel):
    model_version: str = Field(min_length=1, examples=["yolo11n-5e-s73"])
    image_width: PositiveInt
    image_height: PositiveInt
    detections: list[Detection] = Field(description="Пустой список, если продуктов нет")

    @model_validator(mode="after")
    def check_bounds(self) -> Self:
        for detection in self.detections:
            box = detection.bbox
            if box.x_max > self.image_width or box.y_max > self.image_height:
                raise ValueError("Рамка выходит за пределы фотографии")
        return self


class ForwardResponse(PredictionResult):
    prediction_id: UUID

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "prediction_id": "a94746b0-61b3-4cf5-a485-12fc42b9ab58",
                    "model_version": "yolo11n-5e-s73",
                    "image_width": 1024,
                    "image_height": 1024,
                    "detections": [
                        {
                            "class_id": 176,
                            "label": "apple",
                            "confidence": 0.9112,
                            "bbox": {
                                "x_min": 175,
                                "y_min": 281,
                                "x_max": 754,
                                "y_max": 862,
                            },
                        }
                    ],
                }
            ]
        }
    )


class InfoResponse(BaseModel):
    service: str
    version: str
    model_version: str
    device: Literal["cpu"]
    num_classes: PositiveInt
    supported_formats: list[str]


class HealthResponse(BaseModel):
    status: Literal["ok", "unavailable"]
    database: Literal["ok", "unavailable"]
    model: Literal["ok", "unavailable"]


class StatsResponse(BaseModel):
    requests_count: NonNegativeInt
    p50_ms: float | None = Field(ge=0, allow_inf_nan=False, description="Медиана, мс")
    p95_ms: float | None = Field(
        ge=0, allow_inf_nan=False, description="95-й перцентиль, мс"
    )


class ErrorResponse(BaseModel):
    detail: str
