FROM python:3.12-slim-bookworm

COPY --from=ghcr.io/astral-sh/uv:0.11.1 /uv /usr/local/bin/uv
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/srv/.venv/bin:$PATH" \
    YOLO_CONFIG_DIR=/home/api/.config/Ultralytics

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 api \
    && install -d -o api -g api "$YOLO_CONFIG_DIR"

WORKDIR /srv
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project --link-mode=copy

COPY app/ app/
COPY alembic/ alembic/
COPY alembic.ini .
COPY models/yolo11n_food_5e_seed73/best.pt models/yolo11n_food_5e_seed73/best.pt
RUN chmod -R a+rX models

USER api
EXPOSE 8000
CMD ["sh", "-c", "alembic upgrade head && exec uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1"]
