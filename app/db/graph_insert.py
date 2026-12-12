"""Insert a parent row and its dependent rows in ONE statement (data-modifying CTEs).

Used where one round trip matters more than ORM convenience (agent registration): the parent
INSERT ... ON CONFLICT DO NOTHING RETURNING id is a CTE, and each dependent table is filled with
INSERT ... SELECT <values> FROM <parent CTE>, so dependents are written only if the parent was.
The statement is atomic on its own, so it needs no BEGIN/COMMIT; foreign keys are checked at the
end of the statement, after every CTE ran.

Python-side column defaults (ids, timestamps, enum defaults) don't run for transient ORM objects
that never reach a flush, so `fill_defaults` applies them first; the same objects can then be
returned to the caller as the created rows.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from sqlalchemy import CTE, Table, cast, inspect, literal, select, union_all
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.sql.expression import Select


def fill_defaults(obj: Any) -> dict[str, Any]:
    """Apply missing Python-side defaults to a transient ORM object; return its column values."""
    mapper = inspect(type(obj))
    values: dict[str, Any] = {}
    for attr in mapper.column_attrs:
        col = attr.columns[0]
        value = getattr(obj, attr.key)
        if value is None and col.default is not None:
            arg = col.default.arg
            value = arg(None) if callable(arg) else arg
            setattr(obj, attr.key, value)
        values[col.name] = value
    return values


def parent_cte(table: Table, values: dict[str, Any], conflict_cols: Sequence[str]) -> CTE:
    """INSERT the parent row unless it conflicts; RETURNING id (no row on conflict)."""
    return (
        pg_insert(table)
        .values(**values)
        .on_conflict_do_nothing(index_elements=list(conflict_cols))
        .returning(table.c.id)
        .cte(f"new_{table.name}")
    )


def dependent_cte(table: Table, rows: Sequence[dict[str, Any]], gate: CTE, name: str) -> CTE:
    """INSERT rows into `table`, one SELECT per row FROM the parent CTE (empty if it inserted
    nothing)."""
    cols = list(rows[0])
    # Explicit CASTs: Postgres types untyped parameters in a SELECT list as text, which a
    # vector / float / bool target column won't accept.
    selects: list[Select[Any]] = [
        select(
            *(cast(literal(row[c], table.c[c].type), table.c[c].type) for c in cols)
        ).select_from(gate)
        for row in rows
    ]
    source: Any = selects[0] if len(selects) == 1 else union_all(*selects)
    return table.insert().from_select(cols, source).cte(name)
