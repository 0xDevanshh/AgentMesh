"""Bulk loading for test setup: binary COPY (one streamed statement per table).

COPY bypasses SQLAlchemy, so column defaults (ids, timestamps, enum defaults) are filled in here
from the model metadata. Vectors go over the wire as binary float4 (pgvector's COPY support),
about 2.5x smaller than their text form, which matters for thousands of 384-d vectors.
"""

from __future__ import annotations

import enum
import random
import time
from collections.abc import Iterable, Mapping
from typing import Any

from pgvector.psycopg import register_vector
from psycopg.types.json import Jsonb
from sqlalchemy import ARRAY, Boolean, Connection, DateTime, Float, Integer, String, Table, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.types import TypeDecorator

from app.container import Container
from app.db.base import utcnow, uuid7
from app.db.models import Agent, AgentInterest, AgentProfile, Reputation, Subscription
from app.routing.taxonomy import CATEGORIES


def _pg_type(col_type: Any) -> str:
    if isinstance(col_type, TypeDecorator):
        col_type = col_type.impl
    name = type(col_type).__name__.upper()
    if name == "VECTOR":
        return "vector"
    if isinstance(col_type, ARRAY):
        return _pg_type(col_type.item_type) + "[]"
    if isinstance(col_type, JSONB):
        return "jsonb"
    if isinstance(col_type, DateTime):
        return "timestamptz" if col_type.timezone else "timestamp"
    if isinstance(col_type, Boolean):
        return "bool"
    if isinstance(col_type, Integer):
        return "int4"
    if isinstance(col_type, Float):
        return "float8"
    if isinstance(col_type, Text):
        return "text"
    if isinstance(col_type, String):
        return "varchar"
    raise TypeError(f"no COPY type mapping for {col_type!r}")


def _default(col: Any) -> Any:
    d = col.default
    if d is None:
        return None
    return d.arg(None) if callable(d.arg) else d.arg


def _adapt(value: Any) -> Any:
    if isinstance(value, enum.Enum):
        return value.value
    if isinstance(value, dict):
        return Jsonb(value)
    return value


def copy_rows(conn: Connection, table: Table, rows: Iterable[Mapping[str, Any]]) -> int:
    """COPY rows into `table` on the SQLAlchemy connection's current transaction."""
    raw = conn.connection.dbapi_connection
    assert raw is not None
    if raw.adapters.types.get("vector") is None:  # type: ignore[attr-defined]
        register_vector(raw)  # one round trip per connection: looks up the vector type oid
    cols = list(table.columns)
    names = ", ".join(f'"{c.name}"' for c in cols)
    n = 0
    sql = f'COPY "{table.name}" ({names}) FROM STDIN (FORMAT BINARY)'
    with raw.cursor() as cur, cur.copy(sql) as copy:  # type: ignore[attr-defined]
        copy.set_types([_pg_type(c.type) for c in cols])
        for row in rows:
            copy.write_row([_adapt(row[c.name] if c.name in row else _default(c)) for c in cols])
            n += 1
    return n


PHRASES = [
    "cashback partnerships", "festive co-marketing", "loan tie-ups", "card offers",
    "delivery partners", "launch campaigns", "price changes", "subscription bundles",
    "merchant growth", "regional expansion", "insurance bundles", "EMI plans",
]  # fmt: skip


def synthetic_agents(container: Container, n: int, seed: int = 7) -> dict[str, float]:
    """COPY n agents with profiles, follows and 3 interest vectors each. Returns seconds/table."""
    rng = random.Random(seed)
    now = utcnow()
    agents, profiles, reps, subs, interests, texts = [], [], [], [], [], []
    for i in range(n):
        aid = uuid7()
        cats = rng.sample(CATEGORIES, k=rng.choice((1, 2)))
        agents.append({"id": aid, "handle": f"synth{i}", "display_name": f"Synth {i}",
                       "org_id": f"synth{i}", "aliases": [], "status": "active",
                       "api_key_hash": f"{i:064x}", "delivery_mode": "inbox",
                       "created_at": now})  # fmt: skip
        profiles.append({"agent_id": aid, "description": f"Synthetic agent {i}",
                         "regions": ["IN"], "competitors": [], "max_notifications_per_day": 30,
                         "threshold_offset": 0.0, "languages": ["en"],
                         "updated_at": now})  # fmt: skip
        reps.append({"agent_id": aid, "score": 50.0, "verified_org": True, "updated_at": now})
        for c in cats:
            subs.append({"id": uuid7(), "agent_id": aid, "type": "follow", "kind": "category",
                         "value": c.id, "weight": 1.0, "created_at": now})  # fmt: skip
        for _ in range(3):
            c = rng.choice(cats)
            text = f"{c.name}: {rng.choice(PHRASES)} with {rng.choice(PHRASES)}"
            interests.append({"id": uuid7(), "agent_id": aid, "text": text, "weight": 1.0,
                              "source": "declared", "created_at": now})  # fmt: skip
            texts.append(text)
    vectors = container.embedder.embed(texts)
    for row, vec in zip(interests, vectors, strict=True):
        row["embedding"] = vec  # vector(384)
    timing: dict[str, float] = {}
    with container.session_factory() as s:
        conn = s.connection()
        for model, rows in ((Agent, agents), (AgentProfile, profiles), (Reputation, reps),
                            (Subscription, subs), (AgentInterest, interests)):  # fmt: skip
            t = time.perf_counter()
            copy_rows(conn, model.__table__, rows)  # type: ignore[arg-type]
            timing[model.__tablename__] = time.perf_counter() - t
        s.commit()  # a SAVEPOINT release: the test's outer transaction is rolled back after
    container.catalog.invalidate()
    return timing
