"""Alembic environment. URL from Settings (never from alembic.ini, never logged).

Callers may pass an open connection via `config.attributes["connection"]` (the test suite does,
to migrate TEST_DATABASE_URL), otherwise DATABASE_URL is used.
"""

from __future__ import annotations

from logging.config import fileConfig

from alembic import context
from sqlalchemy import Connection

import app.db.models  # noqa: F401  (register tables on Base.metadata)
from app.config import get_settings
from app.db.base import Base
from app.db.session import create_db_engine

config = context.config
if config.config_file_name is not None and config.attributes.get("configure_logging", True):
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def _run(connection: Connection) -> None:
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        compare_type=True,
        transaction_per_migration=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    connection = config.attributes.get("connection")
    if connection is not None:
        _run(connection)
        return
    settings = get_settings()
    engine = create_db_engine(
        settings.database_url, pool_size=1, max_overflow=0,
        connect_timeout=settings.db_connect_timeout_seconds,
    )  # fmt: skip
    try:
        with engine.connect() as conn:
            _run(conn)
    finally:
        engine.dispose()


if context.is_offline_mode():
    raise SystemExit("offline (--sql) migrations are not supported; run against a database")
run_migrations_online()
