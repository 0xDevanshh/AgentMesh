"""Declarative base, common column mixins (UUIDv7 ids, UTC timestamps)."""

from __future__ import annotations

import os
import threading
import time
import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import DateTime, String
from sqlalchemy.engine import Dialect
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy.types import TypeDecorator

_RAND_BITS = 74  # rand_a (12) + rand_b (62)
_uuid_lock = threading.Lock()
_last: tuple[int, int] = (0, 0)  # (ms, 74-bit counter) of the previous id


def uuid7() -> str:
    """Monotonic, time-ordered UUIDv7 (RFC 9562 §6.2 method 1); Python 3.11 has no stdlib uuid7.

    Within one millisecond the random part is incremented instead of redrawn, so ids from this
    process sort in creation order (feed cursors and "newest first" rely on it).
    """
    global _last
    with _uuid_lock:
        ms = time.time_ns() // 1_000_000
        last_ms, last_rand = _last
        if ms <= last_ms:  # same millisecond (or clock went backwards): keep order
            ms, rand = last_ms, last_rand + 1 + (int.from_bytes(os.urandom(2), "big") & 0xFF)
            if rand >= 1 << _RAND_BITS:  # counter overflow: borrow the next millisecond
                ms, rand = ms + 1, int.from_bytes(os.urandom(9), "big") >> 2
        else:
            # Leave headroom above the draw so increments rarely overflow.
            rand = int.from_bytes(os.urandom(10), "big") >> 7
        _last = (ms, rand)
    value = (ms & ((1 << 48) - 1)) << 80
    value |= 0x7 << 76  # version
    value |= (rand >> 62) << 64  # rand_a (12 bits)
    value |= 0b10 << 62  # variant
    value |= rand & ((1 << 62) - 1)  # rand_b (62 bits)
    return str(uuid.UUID(int=value))


def utcnow() -> datetime:
    return datetime.now(UTC)


class UTCDateTime(TypeDecorator[datetime]):
    """TIMESTAMPTZ that only accepts aware datetimes and always returns them in UTC.

    Postgres stores an instant; psycopg returns it in the session time zone, so results are
    normalized to UTC here rather than trusting the server's `TimeZone` setting.
    """

    impl = DateTime(timezone=True)
    cache_ok = True

    def process_bind_param(self, value: datetime | None, dialect: Dialect) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            raise ValueError("naive datetime; use timezone-aware UTC")
        return value.astimezone(UTC)

    def process_result_value(self, value: Any, dialect: Dialect) -> datetime | None:
        if value is None:
            return None
        assert isinstance(value, datetime)
        return value.astimezone(UTC)


class Base(DeclarativeBase):
    pass


class IdMixin:
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=uuid7)


class CreatedAtMixin:
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=utcnow, nullable=False)
