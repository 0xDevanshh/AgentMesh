"""Engine/session: zero-round-trip liveness check and the one-shot reconnect retry."""

from __future__ import annotations

import socket
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy import Engine, event, insert, select, text, update

from app.db.models import Post
from app.db.session import (
    create_db_engine,
    create_session_factory,
    is_read_only,
    socket_looks_dead,
)
from tests.helpers import get_test_database_url


@pytest.fixture
def sockpair() -> Iterator[tuple[socket.socket, socket.socket]]:
    a, b = socket.socketpair()
    yield a, b
    a.close()
    b.close()


def fake_conn(sock: socket.socket, **kw: Any) -> Any:
    return SimpleNamespace(closed=False, broken=False, pgconn=SimpleNamespace(socket=sock.fileno()),
                           **kw)  # fmt: skip


def test_idle_socket_is_alive(sockpair: tuple[socket.socket, socket.socket]) -> None:
    assert socket_looks_dead(fake_conn(sockpair[0])) is False


def test_unsolicited_data_or_eof_means_dead(sockpair: tuple[socket.socket, socket.socket]) -> None:
    ours, server = sockpair
    server.sendall(b"E")  # e.g. "terminating connection due to administrator command"
    assert socket_looks_dead(fake_conn(ours)) is True
    server.close()  # EOF is readable too
    assert socket_looks_dead(fake_conn(ours)) is True


def test_closed_broken_or_unusable_connections_are_dead() -> None:
    assert socket_looks_dead(SimpleNamespace(closed=True, broken=False)) is True
    assert socket_looks_dead(SimpleNamespace(closed=False, broken=True)) is True
    assert socket_looks_dead(object()) is True  # no attributes at all: treat as dead


@pytest.fixture
def one_conn_engine(pg_engine: Engine) -> Iterator[Engine]:
    # pg_engine: only to make sure the test DB is configured and migrated.
    engine = create_db_engine(
        get_test_database_url(), name="TEST_DATABASE_URL", pool_size=1, max_overflow=0,
        liveness_check=False,
    )  # fmt: skip
    yield engine
    engine.dispose()


def _kill_pooled_connection(engine: Engine) -> None:
    with engine.connect() as conn:
        raw: Any = conn.connection.dbapi_connection
        raw.pgconn.finish()  # the socket is gone, but the pool still holds the connection


def test_session_retries_once_on_a_dead_pooled_connection(one_conn_engine: Engine) -> None:
    connects: list[int] = []
    event.listen(one_conn_engine, "connect", lambda *_: connects.append(1))
    factory = create_session_factory(one_conn_engine, autocommit=True)
    with factory() as s:
        assert s.execute(text("select 1")).scalar() == 1
    _kill_pooled_connection(one_conn_engine)
    with factory() as s:
        assert s.execute(text("select 2")).scalar() == 2  # retried on a fresh connection
    assert len(connects) == 2


def test_no_retry_once_the_transaction_has_started(one_conn_engine: Engine) -> None:
    factory = create_session_factory(one_conn_engine)
    with factory() as s:
        s.execute(text("select 1"))
        raw: Any = s.connection().connection.dbapi_connection
        raw.pgconn.finish()
        with pytest.raises(Exception, match=r"(?i)connection|closed"):
            s.execute(text("select 2"))  # mid-transaction: retrying could lose earlier work


def test_only_pure_reads_count_as_read_only() -> None:
    """A dropped autocommit connection may have committed a write: only these are retried."""
    assert is_read_only(select(Post.id))
    assert is_read_only(text("SELECT 1"))
    assert not is_read_only(insert(Post).values(id="x"))
    assert not is_read_only(text("UPDATE posts SET body = 'x'"))
    # A SELECT wrapping a data-modifying CTE (the job completion statement) is a write.
    cte = update(Post).values(body="x").returning(Post.id).cte("w")
    assert not is_read_only(select(cte.c.id))
