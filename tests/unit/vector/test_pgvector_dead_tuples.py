"""Regression: dead HNSW entries (deleted interests awaiting VACUUM) must not hide live agents."""

from __future__ import annotations

import numpy as np
from sqlalchemy import delete, insert, text
from sqlalchemy.orm import Session, sessionmaker

from app.db.models import EMBEDDING_DIM, Agent, AgentInterest, AgentProfile
from app.vector.pgvector_index import PgVectorIndex


def test_live_agents_found_despite_many_dead_index_entries(
    session_factory: sessionmaker[Session],
) -> None:
    s = session_factory()
    rng = np.random.default_rng(0)
    q = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    q[0] = 1.0
    # 300 near-duplicates of the query, then deleted: dead entries closest to the query.
    ghost = Agent(id="id-ghost", handle="ghost", display_name="g", api_key_hash="g")
    ghost.profile = AgentProfile(description="d")
    s.add(ghost)
    s.flush()
    noise = rng.normal(scale=0.01, size=(300, EMBEDDING_DIM)).astype(np.float32)
    vecs = q + noise
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    s.execute(
        insert(AgentInterest),
        [{"id": f"g{i}", "agent_id": "id-ghost", "text": "g", "embedding": v}
         for i, v in enumerate(vecs)],
    )  # fmt: skip
    s.execute(delete(AgentInterest).where(AgentInterest.agent_id == "id-ghost"))
    live = Agent(id="id-live", handle="live", display_name="l", api_key_hash="l")
    live.profile = AgentProfile(description="d")
    far = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    far[:2] = (0.6, 0.8)  # cosine 0.6 with the query: farther than every dead entry
    live.interests = [AgentInterest(id="l0", text="l", embedding=far)]
    s.add(live)
    s.commit()
    # Force the HNSW path (on a table this small the planner might pick an exact seq scan).
    s.execute(text("SET LOCAL enable_seqscan = off"))
    hits = PgVectorIndex(s).search(q, top_k=1)  # ef_search 40 < 300 dead entries in front
    assert [h.owner_id for h in hits] == ["id-live"]
