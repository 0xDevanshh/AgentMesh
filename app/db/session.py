"""Postgres engine and session factories (the only database; see DESIGN.md §3).

`DATABASE_URL` is a Neon *pooled* endpoint (PgBouncer, transaction mode) in dev, ~135 ms away, so
every round trip counts:
- No `pool_pre_ping` (one extra round trip per checkout). Instead: `pool_recycle=240` replaces
  connections before Neon/PgBouncer drop idle ones (~5 min), a zero-round-trip socket check at
  checkout discards connections the server already closed, and `RetryingSession` retries once
  when the first statement of a session transaction hits a dead connection.
- Two session factories share one pool: `transactional` (BEGIN ... COMMIT, for multi-statement
  writes) and `autocommit` (each statement is its own transaction: no BEGIN/COMMIT round trips;
  used for reads and for writes composed into a single statement).
- No transaction or checked-out connection may be held across an external call (LLM, webhook,
  rate-limit wait): jobs call `JobContext.release()` first. A transaction left idle across LLM
  calls was the cause of the "could not receive data from server: Operation timed out" failures
  on route_post's final write (DESIGN.md §10). TCP keepalives make a dead socket fail fast.
- `prepare_threshold=None`: no server-side prepared statements, which a transaction-mode pooler
  can route to a different backend. Session-level state (`SET`, `LISTEN`, advisory locks) is
  unreliable through the pooler; code uses `set_config(..., is_local => true)` in transactions.
"""

from __future__ import annotations

import logging
import re
import select as _select
from typing import Any
from urllib.parse import urlsplit

from pydantic import SecretStr
from sqlalchemy import Engine, create_engine, event, exc
from sqlalchemy.orm import Session, sessionmaker

log = logging.getLogger(__name__)

_SCHEMES = ("postgresql", "postgres", "postgresql+psycopg")
POOL_RECYCLE_SECONDS = 240


class DatabaseConfigError(RuntimeError):
    """DATABASE_URL missing or not Postgres. The message never contains the URL itself."""


def sqlalchemy_url(url: SecretStr | str | None, *, name: str = "DATABASE_URL") -> str:
    """Validate a Postgres URL and return it with the psycopg 3 driver selected."""
    raw = url.get_secret_value() if isinstance(url, SecretStr) else url
    if not raw:
        raise DatabaseConfigError(
            f"{name} is not set. Set it to a Postgres 15+ database with the pgvector extension "
            "(e.g. a Neon pooled connection string) in .env; see README."
        )
    scheme = urlsplit(raw).scheme
    if scheme not in _SCHEMES:
        raise DatabaseConfigError(
            f"{name} must be a postgresql:// URL (got scheme {scheme or 'none'!r}). "
            "SQLite is no longer supported."
        )
    return "postgresql+psycopg://" + raw.split("://", 1)[1]


def socket_looks_dead(dbapi_conn: Any) -> bool:
    """Zero-round-trip liveness check for an idle pooled psycopg connection.

    An idle connection has nothing to read. If its socket is readable, the server sent something
    unsolicited (almost always "terminating connection" or EOF after it closed the connection),
    so the connection is discarded. A false positive only costs a reconnect. Silent drops (no
    FIN) aren't detected here; `RetryingSession` covers those.
    """
    try:
        if dbapi_conn.closed or dbapi_conn.broken:
            return True
        fd = dbapi_conn.pgconn.socket
        readable, _, _ = _select.select([fd], [], [], 0)
        return bool(readable)
    except Exception:  # bad fd / finished pgconn: treat as dead
        return True


def create_db_engine(
    url: SecretStr | str | None,
    *,
    pool_size: int = 5,
    max_overflow: int = 5,
    connect_timeout: int = 10,
    name: str = "DATABASE_URL",
    liveness_check: bool = True,
) -> Engine:
    """Create the process-wide engine (one per process; sessions share its small pool)."""
    engine = create_engine(
        sqlalchemy_url(url, name=name),
        pool_pre_ping=False,
        pool_recycle=POOL_RECYCLE_SECONDS,
        pool_size=pool_size,
        max_overflow=max_overflow,
        pool_timeout=30,
        connect_args={
            "connect_timeout": connect_timeout,
            "prepare_threshold": None,
            "application_name": "agent-social-network",
            # Detect a dead connection in seconds instead of the OS default (minutes): TCP
            # keepalives on idle sockets, and a cap on unacknowledged writes where supported.
            "keepalives": 1,
            "keepalives_idle": 30,
            "keepalives_interval": 10,
            "keepalives_count": 3,
            "tcp_user_timeout": 30_000,
        },
        hide_parameters=True,  # bound values (post text, keys) stay out of error messages
    )
    if liveness_check:

        @event.listens_for(engine, "checkout")
        def _discard_dead(dbapi_conn: Any, _record: Any, _proxy: Any) -> None:
            if socket_looks_dead(dbapi_conn):
                log.info("discarding a pooled connection the server already closed")
                raise exc.DisconnectionError()  # the pool reconnects and retries the checkout

    return engine


_WRITE = re.compile(r"\b(INSERT|UPDATE|DELETE|MERGE|TRUNCATE|CREATE|ALTER|DROP)\b", re.I)


def is_read_only(statement: object) -> bool:
    """True only for statements that certainly write nothing (a SELECT with no data-modifying
    CTE). Compiles the statement, so call it on the error path only."""
    sql = str(statement)
    return sql.lstrip().upper().startswith(("SELECT", "WITH")) and not _WRITE.search(sql)


class RetryingSession(Session):
    """Session that retries once when the first statement of a transaction finds the pooled
    connection dead (dropped by the pooler, a network blip, a compute restart).

    Only the first statement is retried, and only with nothing pending in the unit of work. In a
    transactional session that is always safe: the transaction never committed. On an AUTOCOMMIT
    connection a write may have committed before the connection died (the result was lost in
    flight), so there only read-only statements are retried; a write raises and the caller's
    idempotency (keys, unique constraints, job retries) decides.
    """

    def _retryable(self) -> bool:
        return not self.in_transaction() and not (self.new or self.dirty or self.deleted)

    def _autocommit(self) -> bool:
        bind = self.get_bind()
        return bool(bind.get_execution_options().get("isolation_level") == "AUTOCOMMIT")

    def execute(self, *args: Any, **kwargs: Any) -> Any:
        if not self._retryable():
            return super().execute(*args, **kwargs)
        try:
            return super().execute(*args, **kwargs)
        except exc.DBAPIError as err:
            if not err.connection_invalidated:
                raise
            if self._autocommit() and not is_read_only(args[0] if args else ""):
                log.warning("database connection was dropped during an autocommit write; "
                            "not retrying (it may have committed)")  # fmt: skip
                raise
            log.warning("database connection was dropped; retrying once on a new connection")
            self.rollback()
            return super().execute(*args, **kwargs)

    def scalars(self, *args: Any, **kwargs: Any) -> Any:
        return self.execute(*args, **kwargs).scalars()

    def scalar(self, *args: Any, **kwargs: Any) -> Any:
        return self.execute(*args, **kwargs).scalar()


def create_session_factory(engine: Engine, *, autocommit: bool = False) -> sessionmaker[Session]:
    """`autocommit=True`: every statement commits on its own (no BEGIN/COMMIT round trips).

    Only use it for reads, or for writes that are a single statement (CTEs make one statement
    atomic): ORM flushes of several rows would commit piecemeal.
    """
    bind = engine.execution_options(isolation_level="AUTOCOMMIT") if autocommit else engine
    return sessionmaker(bind=bind, expire_on_commit=False, class_=RetryingSession)


def describe_url(url: SecretStr | str | None) -> str:
    """Safe label for logs/prompts: endpoint host prefix + database name, never credentials."""
    raw = url.get_secret_value() if isinstance(url, SecretStr) else (url or "")
    parts = urlsplit(raw)
    host = parts.hostname or "?"
    endpoint = host.split(".", 1)[0]
    region = next((p for p in host.split(".") if p.count("-") == 2 and p[:2].isalpha()), "")
    db = parts.path.lstrip("/") or "?"
    return f"{endpoint}{' (' + region + ')' if region else ''} / {db}"
