"""Сохранение предсказаний на реальной схеме PostgreSQL."""

from uuid import UUID

import pytest
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.inference import Prediction as InferencePrediction
from app.models import Detection, Prediction, User
from app.repository import save_prediction


def test_save_prediction(
    db: Session, owner: User, prediction: InferencePrediction
) -> None:
    prediction_id = save_prediction(db, owner.id, prediction, 123.45)
    assert isinstance(prediction_id, UUID)
    assert not db.in_transaction()
    record = db.scalars(select(Prediction)).one()
    assert record.id == prediction_id
    assert record.user_id == owner.id
    assert record.model_version == prediction["model_version"]
    assert record.image_width == prediction["image_width"]
    assert record.image_height == prediction["image_height"]
    assert record.duration_ms == 123.45
    assert record.created_at.tzinfo is not None
    assert owner.predictions == [record]
    for stored, source in zip(record.detections, prediction["detections"], strict=True):
        assert stored.prediction_id == prediction_id
        assert stored.label == source["label"]
        assert stored.class_id == source["class_id"]
        assert stored.confidence == source["confidence"]
        assert (stored.x_min, stored.y_min, stored.x_max, stored.y_max) == (
            source["bbox"]["x_min"],
            source["bbox"]["y_min"],
            source["bbox"]["x_max"],
            source["bbox"]["y_max"],
        )


def test_save_empty(db: Session, owner: User, prediction: InferencePrediction) -> None:
    prediction["detections"] = []
    prediction_id = save_prediction(db, owner.id, prediction, 0)
    record = db.scalars(select(Prediction)).one()
    assert record.id == prediction_id
    assert record.detections == []
    assert db.scalar(select(func.count()).select_from(Detection)) == 0


def test_bad_detection_rolls_back(
    db: Session, owner: User, prediction: InferencePrediction
) -> None:
    prediction["detections"][1]["bbox"]["x_max"] = 0
    with pytest.raises(IntegrityError):
        save_prediction(db, owner.id, prediction, 10)
    assert not db.in_transaction()
    assert db.scalar(select(func.count()).select_from(Prediction)) == 0
    assert db.scalar(select(func.count()).select_from(Detection)) == 0
    # Та же сессия пригодна для следующей операции.
    prediction["detections"].pop()
    assert save_prediction(db, owner.id, prediction, 10)
