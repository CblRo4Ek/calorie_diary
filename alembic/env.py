from alembic import context
from sqlalchemy.engine import Connection

from app import models
from app.database import engine


def migrate(connection: Connection) -> None:
    context.configure(connection=connection, target_metadata=models.Base.metadata)
    with context.begin_transaction():
        context.run_migrations()


if context.is_offline_mode():
    context.configure(
        url=engine.url, target_metadata=models.Base.metadata, literal_binds=True
    )
    with context.begin_transaction():
        context.run_migrations()
elif connection := context.config.attributes.get("connection"):
    migrate(connection)
else:
    with engine.connect() as db_connection:
        migrate(db_connection)
