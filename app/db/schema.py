"""Startup check that the database schema is migrated (Alembic owns the schema; no create_all)."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy import text
from sqlalchemy.exc import ProgrammingError
from sqlalchemy.orm import Session

_ROOT = Path(__file__).resolve().parents[2]


class SchemaNotReadyError(RuntimeError):
    """The database is not at the migration head this code expects."""


@lru_cache
def expected_head() -> str:
    cfg = Config(str(_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(_ROOT / "migrations"))
    head = ScriptDirectory.from_config(cfg).get_current_head()
    assert head is not None
    return head


def check_schema(session: Session) -> str:
    """Return the current revision, or raise with a fix-it message (`make migrate`)."""
    head = expected_head()
    try:
        current = session.execute(text("SELECT version_num FROM alembic_version")).scalar()
    except ProgrammingError:  # no alembic_version table: never migrated
        session.rollback()
        current = None
    if current != head:
        raise SchemaNotReadyError(
            f"database schema is at revision {current or 'none'}, this code expects {head}. "
            "Run `make migrate`."
        )
    return str(current)


@dataclass(frozen=True)
class DbStatus:
    revision: str
    agents_with_vectors: int
    vectors: int
    jobs: dict[str, int]


_STATUS_SQL = text(
    """
    SELECT (SELECT version_num FROM alembic_version LIMIT 1) AS revision,
           (SELECT count(DISTINCT agent_id) FROM agent_interests) AS agents,
           (SELECT count(*) FROM agent_interests) AS vectors,
           (SELECT coalesce(json_object_agg(status, n), '{}'::json)
              FROM (SELECT status, count(*) AS n FROM jobs GROUP BY status) j) AS jobs
    """
)


def db_status(session: Session) -> DbStatus:
    """Schema check + vector and job counts in ONE round trip (startup log, /health).

    Raises SchemaNotReadyError with a fix-it message when the schema isn't at the head.
    """
    head = expected_head()
    try:
        row = session.execute(_STATUS_SQL).one()
    except ProgrammingError:  # a missing table: never migrated
        session.rollback()
        row = None
    current = row.revision if row is not None else None
    if row is None or current != head:
        raise SchemaNotReadyError(
            f"database schema is at revision {current or 'none'}, this code expects {head}. "
            "Run `make migrate`."
        )
    return DbStatus(str(current), int(row.agents), int(row.vectors), dict(row.jobs or {}))
