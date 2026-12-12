"""PgVectorIndex against real pgvector: max-over-interests per agent, top-k, min_score."""

from __future__ import annotations

import numpy as np
import pytest
from sqlalchemy.orm import Session, sessionmaker

from app.db.models import EMBEDDING_DIM, Agent, AgentInterest, AgentProfile
from app.vector.pgvector_index import PgVectorIndex, vector_stats


def unit(*xs: float) -> np.ndarray:
    v = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    v[: len(xs)] = xs
    return v / np.linalg.norm(v)


@pytest.fixture
def session(session_factory: sessionmaker[Session]) -> Session:
    s = session_factory()
    vectors = {
        "a": [unit(1, 0, 0), unit(0, 1, 0)],  # best for x and for y
        "b": [unit(1, 1, 0)],
        "c": [unit(0, 0, 1)],
    }
    for handle, vecs in vectors.items():
        agent = Agent(id=f"id-{handle}", handle=handle, display_name=handle, api_key_hash=handle)
        agent.profile = AgentProfile(description="d")
        agent.interests = [
            AgentInterest(id=f"{handle}-{i}", text=f"{handle} {i}", embedding=v)
            for i, v in enumerate(vecs)
        ]
        s.add(agent)
    s.commit()
    return s


def test_owner_score_is_max_over_its_vectors(session: Session) -> None:
    hits = PgVectorIndex(session).search(unit(0, 1, 0), top_k=3)
    assert [h.owner_id for h in hits] == ["id-a", "id-b", "id-c"]
    assert hits[0].item_id == "a-1" and hits[0].score == pytest.approx(1.0, abs=1e-5)
    assert hits[1].score == pytest.approx(np.sqrt(0.5), abs=1e-5)


def test_top_k_and_min_score(session: Session) -> None:
    index = PgVectorIndex(session)
    assert [h.owner_id for h in index.search(unit(1, 0, 0), top_k=1)] == ["id-a"]
    assert {h.owner_id for h in index.search(unit(1, 0, 0), top_k=5, min_score=0.5)} == {
        "id-a", "id-b",
    }  # fmt: skip
    assert index.search(unit(1, 0, 0), top_k=0) == []


def test_score_owners_is_exact_for_requested_agents(session: Session) -> None:
    got = PgVectorIndex(session).score_owners(unit(0, 0, 1), ["id-a", "id-c", "id-missing"])
    assert set(got) == {"id-a", "id-c"}
    assert got["id-c"].score == pytest.approx(1.0, abs=1e-5)
    assert got["id-a"].score == pytest.approx(0.0, abs=1e-5)
    assert PgVectorIndex(session).score_owners(unit(1), []) == {}


def test_wrong_dimension_rejected(session: Session) -> None:
    with pytest.raises(ValueError, match="dim"):
        PgVectorIndex(session).search(np.ones(8, dtype=np.float32), top_k=1)


def test_vector_stats(session: Session) -> None:
    assert vector_stats(session) == (3, 4)
