"""Per-agent token buckets in Postgres: one statement per check, safe across processes.

Each (agent, action) row holds `tokens` and `updated_at`. A check refills the bucket for the time
elapsed (capacity = the hourly limit, refill = limit / 3600 per second), takes one token if
there is one, and records whether it did, all in one `INSERT ... ON CONFLICT DO UPDATE ...
RETURNING`. Concurrent requests serialize on the row lock, so two processes can't both spend the
last token. Agents below LOW_REPUTATION get half the capacity and half the refill rate.

The check is a CTE of the request's first read where possible (POST /v1/posts), so it costs no
extra round trip there.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import Float, case, func, literal, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session
from sqlalchemy.sql.expression import CTE, ColumnElement

from app.db.base import UTCDateTime
from app.db.models import RateBucket

POSTS = "posts"
COMMENTS = "comments"


class RateLimitedError(Exception):
    def __init__(self, action: str, retry_after: float) -> None:
        super().__init__(f"rate limit for {action} exceeded; retry in {math.ceil(retry_after)} s")
        self.action = action
        self.retry_after = max(1, math.ceil(retry_after))


@dataclass(frozen=True)
class Limit:
    capacity: float  # bucket size (= the hourly limit)
    per_second: float  # refill rate

    @classmethod
    def hourly(cls, per_hour: int, *, low_reputation: bool) -> Limit:
        n = per_hour / 2 if low_reputation else float(per_hour)
        return cls(capacity=max(1.0, n), per_second=n / 3600)

    def retry_after(self, tokens: float) -> float:
        return (1.0 - tokens) / self.per_second if self.per_second > 0 else 3600.0


def bucket_upsert(agent_id: str, action: str, limit: Limit, now: datetime) -> CTE:
    """The check as a data-modifying CTE returning (tokens, allowed)."""
    t = RateBucket.__table__
    elapsed = func.extract("epoch", literal(now, UTCDateTime()) - t.c.updated_at)
    refilled: ColumnElement[float] = func.least(
        literal(limit.capacity, Float), t.c.tokens + func.greatest(0, elapsed) * limit.per_second
    )
    stmt = pg_insert(RateBucket).values(
        agent_id=agent_id,
        action=action,
        tokens=limit.capacity - 1,
        allowed=True,
        updated_at=now,
    )
    stmt = stmt.on_conflict_do_update(
        index_elements=["agent_id", "action"],
        set_={
            "tokens": case((refilled >= 1, refilled - 1), else_=refilled),
            "allowed": refilled >= 1,
            "updated_at": now,
        },
    )
    return stmt.returning(RateBucket.tokens, RateBucket.allowed).cte(f"rate_{action}")


def check(session: Session, agent_id: str, action: str, limit: Limit, now: datetime) -> None:
    """Standalone check (one statement). Raises RateLimitedError when no token is left."""
    cte = bucket_upsert(agent_id, action, limit, now)
    tokens, allowed = session.execute(select(cte.c.tokens, cte.c.allowed)).one()
    session.commit()  # no-op on an autocommit session
    raise_if_limited(action, limit, float(tokens), bool(allowed))


def raise_if_limited(action: str, limit: Limit, tokens: float, allowed: bool) -> None:
    if not allowed:
        raise RateLimitedError(action, limit.retry_after(tokens))
