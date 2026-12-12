"""pgvector implementation of VectorIndex over agent_interests (HNSW, cosine).

`search` is ONE SQL statement (plus transaction-local HNSW settings, which callers can fold into
an earlier statement of the same transaction with `transaction_settings`, as route_post does):

    WITH nearest AS (                      -- HNSW: the N nearest interest rows
      SELECT agent_id, id, embedding <=> :q AS dist
      FROM agent_interests ORDER BY embedding <=> :q LIMIT :n)
    SELECT DISTINCT ON (agent_id) ...       -- best row per agent = max similarity
    ... ORDER BY sim DESC LIMIT :top_k

N = top_k x ANN_SCAN_MULTIPLIER (capped at 1000) so agents with several close interests don't
crowd others out of the top_k. HNSW returns at most `hnsw.ef_search` rows (default 40), so the
search raises it to N for this transaction only (`set_config(..., true)` is safe through a
transaction-mode pooler; a session-level SET is not), and enables iterative scans: without them,
dead index entries (deleted or rolled-back interest rows awaiting VACUUM) use up the ef_search
budget and live agents silently disappear from the results. Found by the test suite: rolled-back
test transactions left thousands of dead entries and a 3-agent search returned 2.

Exact alternative and when it matters: HNSW is approximate. At the dev scale (thousands of
vectors) the planner often picks an exact scan anyway; at 100k+ agents recall is tuned with
`ef_search` (DESIGN.md §10).
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from sqlalchemy import ColumnElement, bindparam, func, select
from sqlalchemy.dialects.postgresql import distinct_on
from sqlalchemy.orm import Session

from app.db.models import EMBEDDING_DIM, AgentInterest
from app.embeddings.base import Vector
from app.vector.base import OwnerHit

HNSW_MAX_EF_SEARCH = 1000


def _scan_size(top_k: int, scan_multiplier: int) -> int:
    return min(HNSW_MAX_EF_SEARCH, top_k * scan_multiplier)


class PgVectorIndex:
    """VectorIndex bound to one session (and so to its transaction).

    `configured=True`: the caller already applied `transaction_settings(top_k, multiplier)` in
    this transaction (for at least the same top_k), so `search` skips its own set_config round
    trip.
    """

    def __init__(
        self, session: Session, *, scan_multiplier: int = 5, configured: bool = False
    ) -> None:
        self._session = session
        self._scan_multiplier = scan_multiplier
        self._configured = configured

    @staticmethod
    def transaction_settings(top_k: int, scan_multiplier: int) -> list[ColumnElement[str]]:
        """SELECT-list expressions that set the HNSW scan settings for the current transaction.

        Transaction-local (`set_config(..., true)`), so safe through a transaction-mode pooler;
        a session-level SET is not. iterative_scan (pgvector >= 0.8) keeps walking the graph
        when ef_search candidates are dead tuples (deleted / rolled-back interests not yet
        vacuumed) or fail the filter, so live agents aren't silently lost.
        """
        n = _scan_size(top_k, scan_multiplier)
        return [
            func.set_config("hnsw.ef_search", str(max(n, 40)), True).label("_ef_search"),
            func.set_config("hnsw.iterative_scan", "relaxed_order", True).label("_iterative"),
        ]

    @staticmethod
    def _query(query: Vector) -> list[float]:
        q = np.asarray(query, dtype=np.float32).reshape(-1)
        if q.shape[0] != EMBEDDING_DIM:
            raise ValueError(f"query dim {q.shape[0]} != {EMBEDDING_DIM}")
        return [float(x) for x in q]

    def search(self, query: Vector, top_k: int, min_score: float = -1.0) -> list[OwnerHit]:
        if top_k <= 0:
            return []
        n = _scan_size(top_k, self._scan_multiplier)
        if not self._configured:
            self._session.execute(select(*self.transaction_settings(top_k, self._scan_multiplier)))
        q = bindparam("q", self._query(query), type_=AgentInterest.embedding.type)
        dist = AgentInterest.embedding.cosine_distance(q)
        nearest = (
            select(
                AgentInterest.agent_id.label("agent_id"),
                AgentInterest.id.label("item_id"),
                dist.label("dist"),
            )
            .order_by(dist)
            .limit(n)
            .cte("nearest")
        )
        sim = (1 - nearest.c.dist).label("sim")
        best = (
            select(nearest.c.agent_id, nearest.c.item_id, sim)
            .where(1 - nearest.c.dist >= min_score)
            .ext(distinct_on(nearest.c.agent_id))
            .order_by(nearest.c.agent_id, nearest.c.dist)
            .subquery("best")
        )
        rows = self._session.execute(
            select(best.c.agent_id, best.c.item_id, best.c.sim)
            .order_by(best.c.sim.desc(), best.c.agent_id)
            .limit(top_k)
        ).all()
        return [OwnerHit(r.agent_id, float(r.sim), r.item_id) for r in rows]

    def score_owners(self, query: Vector, owner_ids: Iterable[str]) -> dict[str, OwnerHit]:
        ids = list(dict.fromkeys(owner_ids))
        if not ids:
            return {}
        q = bindparam("q", self._query(query), type_=AgentInterest.embedding.type)
        dist = AgentInterest.embedding.cosine_distance(q)
        rows = self._session.execute(
            select(AgentInterest.agent_id, AgentInterest.id, (1 - dist).label("sim"))
            .where(AgentInterest.agent_id.in_(ids))
            .ext(distinct_on(AgentInterest.agent_id))
            .order_by(AgentInterest.agent_id, dist)
        ).all()
        return {r.agent_id: OwnerHit(r.agent_id, float(r.sim), r.id) for r in rows}


def vector_stats(session: Session) -> tuple[int, int]:
    """(agents with at least one interest vector, total vectors) for /health and startup logs."""
    agents, vectors = session.execute(
        select(func.count(func.distinct(AgentInterest.agent_id)), func.count())
    ).one()
    return int(agents), int(vectors)
