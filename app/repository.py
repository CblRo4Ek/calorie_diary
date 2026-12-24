from uuid import UUID, uuid4

from sqlalchemy.orm import Session

from app.inference import Prediction as InferencePrediction
from app.models import Detection, Prediction


def save_prediction(
    db: Session,
    user_id: UUID,
    prediction: InferencePrediction,
    duration_ms: float,
) -> UUID:
    prediction_id = uuid4()
    try:
        record = Prediction(
            id=prediction_id,
            user_id=user_id,
            model_version=prediction["model_version"],
            image_width=prediction["image_width"],
            image_height=prediction["image_height"],
            duration_ms=duration_ms,
            detections=[
                Detection(
                    class_id=item["class_id"],
                    label=item["label"],
                    confidence=item["confidence"],
                    **item["bbox"],
                )
                for item in prediction["detections"]
            ],
        )
        db.add(record)
        db.commit()
    except Exception:
        db.rollback()
        raise
    return prediction_id
