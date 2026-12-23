from __future__ import annotations

from datetime import datetime
from uuid import UUID, uuid4

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    Double,
    ForeignKey,
    Index,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base


class User(Base):
    __tablename__ = "users"

    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)
    username: Mapped[str] = mapped_column(unique=True)
    hashed_password: Mapped[str]
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    predictions: Mapped[list[Prediction]] = relationship(back_populates="user")


class Prediction(Base):
    __tablename__ = "predictions"
    __table_args__ = (
        CheckConstraint("image_width > 0", name="ck_predictions_width"),
        CheckConstraint("image_height > 0", name="ck_predictions_height"),
        CheckConstraint(
            "duration_ms >= 0 AND duration_ms < 'Infinity'::float8",
            name="ck_predictions_duration",
        ),
        Index("ix_predictions_user_created", "user_id", "created_at"),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)
    user_id: Mapped[UUID] = mapped_column(ForeignKey("users.id"))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    model_version: Mapped[str]
    image_width: Mapped[int]
    image_height: Mapped[int]
    duration_ms: Mapped[float] = mapped_column(Double)

    user: Mapped[User] = relationship(back_populates="predictions")
    detections: Mapped[list[Detection]] = relationship(
        back_populates="prediction",
        order_by="Detection.id",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class Detection(Base):
    __tablename__ = "detections"
    __table_args__ = (
        CheckConstraint("class_id >= 0", name="ck_detections_class"),
        CheckConstraint("confidence BETWEEN 0 AND 1", name="ck_detections_confidence"),
        CheckConstraint("x_min >= 0 AND x_max > x_min", name="ck_detections_x"),
        CheckConstraint("y_min >= 0 AND y_max > y_min", name="ck_detections_y"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    prediction_id: Mapped[UUID] = mapped_column(
        ForeignKey("predictions.id", ondelete="CASCADE"), index=True
    )
    class_id: Mapped[int]
    label: Mapped[str]
    confidence: Mapped[float] = mapped_column(Double)
    x_min: Mapped[int]
    y_min: Mapped[int]
    x_max: Mapped[int]
    y_max: Mapped[int]

    prediction: Mapped[Prediction] = relationship(back_populates="detections")
