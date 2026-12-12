"""Count and time the SQL statements a block of code sends (routing metrics, query-budget test)."""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import Connection, event


@dataclass
class QueryStats:
    statements: int = 0
    seconds: float = 0.0
    _started: list[float] = field(default_factory=list, repr=False)

    @property
    def ms(self) -> float:
        return self.seconds * 1000


@contextmanager
def track_queries(conn: Connection) -> Iterator[QueryStats]:
    """Listen on one Connection; DB time = wall time between cursor execute start and end."""
    stats = QueryStats()

    def before(*_args: Any) -> None:
        stats._started.append(time.perf_counter())

    def after(*_args: Any) -> None:
        stats.statements += 1
        stats.seconds += time.perf_counter() - stats._started.pop()

    event.listen(conn, "before_cursor_execute", before)
    event.listen(conn, "after_cursor_execute", after)
    try:
        yield stats
    finally:
        event.remove(conn, "before_cursor_execute", before)
        event.remove(conn, "after_cursor_execute", after)
