"""The Alembic migrations produce exactly the schema the ORM models describe (no drift)."""

from __future__ import annotations

from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import Connection, text

import app.db.models  # noqa: F401
from app.db.base import Base
from app.db.schema import check_schema, expected_head


def test_models_match_migrations(db_conn: Connection) -> None:
    ctx = MigrationContext.configure(db_conn, opts={"compare_type": True})
    diff = compare_metadata(ctx, Base.metadata)
    assert diff == [], diff


def test_pgvector_and_hnsw_index_installed(db_conn: Connection) -> None:
    assert db_conn.execute(text("SELECT 1 FROM pg_extension WHERE extname = 'vector'")).scalar()
    indexdef = db_conn.execute(
        text(
            "SELECT indexdef FROM pg_indexes WHERE indexname = 'ix_agent_interests_embedding_hnsw'"
        )
    ).scalar()
    assert indexdef is not None and "hnsw" in indexdef and "vector_cosine_ops" in indexdef


def test_schema_check_accepts_head(session_factory) -> None:  # type: ignore[no-untyped-def]
    with session_factory() as s:
        assert check_schema(s) == expected_head()
