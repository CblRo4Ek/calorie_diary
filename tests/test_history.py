"""История через JWT, настоящие миграции и PostgreSQL."""

from datetime import datetime
from pathlib import Path
from uuid import UUID

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select, update
from sqlalchemy.orm import Session

from app.auth import create_access_token
from app.inference import Prediction as InferencePrediction
from app.models import Detection, Prediction, User
from app.repository import save_prediction


def auth(user: User) -> dict[str, str]:
    return {"Authorization": f"Bearer {create_access_token(user.id)}"}


def test_history_filters_and_order(
    client: TestClient, db: Session, owner: User, prediction: InferencePrediction
) -> None:
    other = User(username="second", hashed_password="unused")
    db.add(other)
    db.commit()
    prediction["detections"].append(prediction["detections"][0].copy())

    def save_at(user: User, timestamp: str) -> UUID:
        record_id = save_prediction(db, user.id, prediction, 10.25)
        db.execute(
            update(Prediction)
            .where(Prediction.id == record_id)
            .values(created_at=datetime.fromisoformat(timestamp))
        )
        db.commit()
        return record_id

    save_at(owner, "2026-12-20T23:59:59.999999+00:00")
    first = save_at(owner, "2026-12-21T00:00:00+00:00")
    at_end = "2026-12-22T23:59:59.999999+00:00"
    tied = sorted([save_at(owner, at_end), save_at(owner, at_end)], reverse=True)
    save_at(other, at_end)
    save_at(owner, "2026-12-23T00:00:00+00:00")
    prediction["detections"] = [prediction["detections"][1]]
    save_at(owner, at_end)

    headers = auth(owner)
    params = {"date_from": "2026-12-21", "date_to": "2026-12-22", "label": "apple"}
    response = client.get("/history", headers=headers, params=params)
    assert response.status_code == 200
    page = response.json()
    assert page["total"] == 3
    assert (page["limit"], page["offset"]) == (20, 0)
    assert [item["prediction_id"] for item in page["items"]] == [
        str(tied[0]),
        str(tied[1]),
        str(first),
    ]
    assert [d["label"] for d in page["items"][0]["detections"]] == [
        "apple",
        "pear",
        "apple",
    ]
    assert page["items"][0]["created_at"] == "2026-12-22T23:59:59.999999Z"

    for offset in (1, 5):
        body = client.get(
            "/history", headers=headers, params={**params, "limit": 1, "offset": offset}
        ).json()
        assert body == {
            "total": 3,
            "limit": 1,
            "offset": offset,
            "items": page["items"][offset : offset + 1],
        }


def test_history_isolation_and_cascade(
    client: TestClient, db: Session, owner: User, prediction: InferencePrediction
) -> None:
    other = User(username="second", hashed_password="unused")
    db.add(other)
    db.commit()
    mine = save_prediction(db, owner.id, prediction, 11)
    theirs = save_prediction(db, other.id, prediction, 12)
    empty = save_prediction(db, owner.id, {**prediction, "detections": []}, 0)

    headers = auth(owner)
    page = client.get("/history", headers=headers).json()
    assert page["total"] == 2
    items = {item["prediction_id"]: item for item in page["items"]}
    assert items[str(empty)]["detections"] == []
    assert items[str(mine)]["detections"] == prediction["detections"]
    assert items[str(mine)]["duration_ms"] == 11
    before = client.get("/history", headers=auth(other)).json()
    assert before["total"] == 1
    assert before["items"][0]["prediction_id"] == str(theirs)
    assert (
        client.get(
            "/history", headers=headers, params={"user_id": str(other.id)}
        ).status_code
        == 422
    )

    rejected = client.delete(
        "/history", headers=headers, params={"user_id": str(other.id)}
    )
    assert rejected.status_code == 422
    assert client.get("/history", headers=headers).json() == page
    response = client.delete("/history", headers=headers)
    assert response.status_code == 204
    assert response.content == b""
    assert client.get("/history", headers=headers).json() == {
        "items": [],
        "total": 0,
        "limit": 20,
        "offset": 0,
    }
    assert client.get("/history", headers=auth(other)).json() == before
    assert db.scalars(select(Prediction.id)).all() == [theirs]
    assert db.scalars(select(Detection.prediction_id)).all() == [theirs, theirs]
    assert client.delete("/history", headers=headers).status_code == 204


@pytest.mark.parametrize(
    "query",
    ["limit=0", "limit=101", "offset=-1", "date_from=2026-12-23&date_to=2026-12-22"],
)
def test_invalid_filters(client: TestClient, owner: User, query: str) -> None:
    assert client.get(f"/history?{query}", headers=auth(owner)).status_code == 422


def test_forward_to_history(client: TestClient, owner: User) -> None:
    headers = auth(owner)
    photo = Path(__file__).parent / "fixtures" / "apple.jpg"
    result = client.post(
        "/forward",
        headers=headers,
        files={"file": (photo.name, photo.read_bytes(), "image/jpeg")},
    )
    assert result.status_code == 201
    page = client.get("/history", headers=headers).json()
    assert page["total"] == 1
    item = page["items"][0]
    assert item.pop("created_at").endswith("Z")
    duration = item.pop("duration_ms")
    assert duration > 0
    assert item == result.json()
    stats = client.get("/stats", headers=headers).json()
    assert stats == {"requests_count": 1, "p50_ms": duration, "p95_ms": duration}
