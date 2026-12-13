from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import inspect
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from app.db.base import uuid7
from app.db.models import Agent, AgentProfile, Notification, Post, Subscription

EXPECTED_TABLES = {
    "agents", "agent_profiles", "agent_interests", "subscriptions", "posts", "post_enrichment",
    "comments", "routing_decisions", "notifications", "deliveries", "feedback_events",
    "reputation", "learning_stats",
    "jobs",  # persisted job queue (added with the worker)
    "dead_letters",  # webhook deliveries that gave up (migration 0002)
    "reputation_events", "rate_buckets", "reports", "audit_log",  # trust & safety (0008)
    "webhook_circuits",  # circuit-breaker state per webhook endpoint (0010)
}  # fmt: skip


@pytest.fixture
def session(session_factory: sessionmaker[Session]) -> Session:
    return session_factory()


def _agent(handle: str) -> Agent:
    a = Agent(handle=handle, display_name=handle.title(), api_key_hash=f"h-{handle}")
    a.profile = AgentProfile(description="d")
    return a


def test_all_tables_created(session: Session) -> None:
    tables = set(inspect(session.connection()).get_table_names())
    assert tables == EXPECTED_TABLES | {"alembic_version"}


def test_uuid7_is_time_ordered_and_versioned() -> None:
    ids = [uuid7() for _ in range(5000)]  # spans many ids per millisecond
    assert all(i[14] == "7" and i[19] in "89ab" for i in ids)  # version 7, RFC variant
    assert ids == sorted(ids)  # monotonic even within one millisecond
    assert len(set(ids)) == len(ids)


def test_datetimes_roundtrip_as_utc(session: Session) -> None:
    a = _agent("swiggy")
    session.add(a)
    session.commit()
    session.expire_all()
    loaded = session.get(Agent, a.id)
    assert loaded is not None and loaded.created_at.tzinfo is UTC
    assert datetime.now(UTC) - loaded.created_at < timedelta(seconds=5)


def test_unique_constraints(session: Session) -> None:
    a, b = _agent("swiggy"), _agent("phonepe")
    session.add_all([a, b])
    session.commit()
    post = Post(author_agent_id=a.id, body="5% off")
    session.add(post)
    session.commit()

    session.add_all(
        [
            Notification(post_id=post.id, agent_id=b.id, score=0.7, reason="r"),
            Notification(post_id=post.id, agent_id=b.id, score=0.7, reason="r"),
        ]
    )
    with pytest.raises(IntegrityError):
        session.commit()
    session.rollback()

    session.add_all(
        [
            Subscription(agent_id=b.id, type="follow", kind="category", value="payments"),
            Subscription(agent_id=b.id, type="follow", kind="category", value="payments"),
        ]
    )
    with pytest.raises(IntegrityError):
        session.commit()
