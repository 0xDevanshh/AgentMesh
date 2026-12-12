"""Bulk loading for test setup: binary COPY (one streamed statement per table).

COPY bypasses SQLAlchemy, so column defaults (ids, timestamps, enum defaults) are filled in here
from the model metadata. Vectors go over the wire as binary float4 (pgvector's COPY support),
about 2.5x smaller than their text form, which matters for thousands of 384-d vectors.
"""

from __future__ import annotations

import enum
from collections.abc import Iterable, Mapping
from typing import Any

from pgvector.psycopg import register_vector
from psycopg.types.json import Jsonb
from sqlalchemy import ARRAY, Boolean, Connection, DateTime, Float, Integer, String, Table, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.types import TypeDecorator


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
