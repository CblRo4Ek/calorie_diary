# Запуск и проверка HTTP API

## Запуск в Docker Compose

В корне проекта создайте локальный `.env` по шаблону `.env.example`. Следующая команда генерирует пароль PostgreSQL и ключ JWT, не выводит их на экран и не перезаписывает существующий файл.

```bash
python3 - <<'PY'
from pathlib import Path
from secrets import token_hex

template = Path(".env.example").read_text()
config = template.replace("change_me", token_hex(24))
config = config.replace("replace_with_random_secret", token_hex(32))
with Path(".env").open("x") as env:
    Path(".env").chmod(0o600)
    env.write(config)
PY
docker compose up -d --build --wait
```

При ручной настройке замените обе заглушки `change_me` одним паролем, а `JWT_SECRET_KEY` задайте случайной строкой длиной от 32 символов. Подпись токена использует HS256, срок действия по умолчанию составляет 60 минут. Храните `.env` локально.

Compose запускает PostgreSQL 16, ждёт готовности БД и применяет `alembic upgrade head`. Затем один процесс Uvicorn загружает YOLO11n на CPU. В основном окружении Linux для PyTorch используется индекс CPU. Для обучения на GPU предусмотрено [отдельное окружение CUDA](../environments/cuda/pyproject.toml).

По умолчанию сервисы доступны только на локальной машине. Порты можно изменить через `POSTGRES_PORT` и `API_PORT`. Команда `docker compose down` останавливает сервисы, сохраняя данные в томе `pgdata`.

## Запуск FastAPI вне Docker

Используйте Python 3.12. Для PostgreSQL в Compose оставьте в `.env` адрес `db:5432`, а для локального процесса замените его в `DATABASE_URL` на `localhost:5432` или `localhost:<POSTGRES_PORT>`. В Bash и Zsh это можно сделать так.

```bash
docker compose up -d --wait db
uv sync --locked
(
    source .env
    export DATABASE_URL="${DATABASE_URL/@db:5432/@localhost:${POSTGRES_PORT:-5432}}"
    uv run --locked alembic upgrade head &&
        uv run --locked uvicorn app.main:app --host 127.0.0.1 --port 8000
)
```

## Маршруты

Откройте [Swagger UI](http://127.0.0.1:8000/docs) или [схему OpenAPI](http://127.0.0.1:8000/openapi.json). Версию и параметры модели можно проверить через [GET /info](http://127.0.0.1:8000/info).

| Маршрут | Доступ | Результат |
|---|---|---|
| `GET /info` | Публичный | Версии приложения и модели, устройство, число классов и форматы фото |
| `GET /health` | Публичный | `200`, если модель загружена и БД отвечает на `SELECT 1`. Иначе `503` с состоянием компонентов |
| `POST /auth/register` | Публичный | Создаёт пользователя и возвращает `201` с его UUID и именем. Занятое имя даёт `409` |
| `POST /auth/login` | Публичный | Возвращает `access_token` и `token_type`. Неверные данные дают `401` |
| `POST /forward` | Bearer JWT | `201` после сохранения результата, включая фото без обнаружений |
| `GET /history` | Bearer JWT | История текущего пользователя, от новых записей к старым |
| `DELETE /history` | Bearer JWT | Удаляет все предсказания и детекции текущего пользователя, возвращает `204` без тела |
| `GET /stats` | Bearer JWT | Число сохранённых распознаваний, p50 и p95 в миллисекундах |

В Swagger выполните `POST /auth/register`, затем `POST /auth/login` с тем же JSON. Пример тела запроса — `{"username":"test_user","password":"example_password"}`. Вставьте значение `access_token` в **Authorize**. Для [POST /forward](forward_api.md) выберите один JPEG или PNG до 10 МиБ. В БД сохраняются результаты распознавания без исходного фото.

Для проверки через терминал задайте переменную `TOKEN` с полученным JWT.

```bash
curl -H "Authorization: Bearer $TOKEN" -F "file=@tests/fixtures/apple.jpg" http://127.0.0.1:8000/forward
curl -H "Authorization: Bearer $TOKEN" 'http://127.0.0.1:8000/history?label=apple&limit=20&offset=0'
curl -H "Authorization: Bearer $TOKEN" http://127.0.0.1:8000/stats
```

В `GET /history` параметры `date_from` и `date_to` задают даты в формате `YYYY-MM-DD` включительно по UTC. Фильтр `label` выбирает фотографии с указанным продуктом и возвращает все детекции каждого снимка. Поле `total` учитывает фильтры до пагинации. По умолчанию `limit=20`, максимум 100, `offset=0`. Удаление истории не принимает параметры.

Статистика агрегируется по всем оставшимся в БД записям `predictions`. Удаление истории меняет выборку. Время `duration_ms` включает декодирование и инференс, исключает передачу файла и запись в БД. При пустой истории ответ равен `{"requests_count":0,"p50_ms":null,"p95_ms":null}`.

## Проверка API

Для полного прогона создайте отдельную базу `calorie_test` в запущенной PostgreSQL. Команда `createdb` нужна только один раз. В примере используются переменные из созданного выше `.env`.

```bash
source .env
docker compose exec db createdb -U "$POSTGRES_USER" calorie_test
export TEST_DATABASE_URL="postgresql+psycopg://$POSTGRES_USER:$POSTGRES_PASSWORD@localhost:${POSTGRES_PORT:-5432}/calorie_test"
uv run --locked pytest -q
uv run --locked ruff check app alembic tests
uv run --locked ruff format --check app alembic tests/conftest.py tests/test_api_*.py tests/test_auth.py tests/test_history.py tests/test_repository.py
uv run --locked mypy app alembic tests/conftest.py tests/test_api_*.py tests/test_auth.py tests/test_history.py tests/test_repository.py
```

Тесты бэкенда применяют миграции в отдельной схеме PostgreSQL и откатывают тестовую транзакцию после каждой проверки. TestClient проверяет полный путь от загрузки фотографии до истории и статистики. Без `TEST_DATABASE_URL` тесты, требующие PostgreSQL, пропускаются.
