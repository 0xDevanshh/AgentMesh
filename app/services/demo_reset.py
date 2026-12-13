"""Reset the public demo: remove all content and learning, restore the seeded agents.

Agents (including ones visitors registered), their profiles, interests and follows stay, and so
does the audit log. Everything that happened since is removed in one transaction: posts and
all that hangs off them (enrichment, routing decisions, notifications, deliveries, dead letters,
comments, feedback, reports), jobs, learned stats, reputation history, rate buckets and webhook
circuits. Every reputation goes back to its registration value; this is the one write to
`reputation.score` outside rep_apply(), and it is consistent with it because the history
(reputation_events) is emptied in the same statement batch: score = start + sum(no events).
Then the seeded agents are re-seeded (profiles converge, suspended ones are reactivated; their
API keys rotate, which the demo doesn't need: it posts as them by handle on the server).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import text, update
from sqlalchemy.orm import Session

from app.db.base import uuid7
from app.db.models import Agent, AuditLog, Reputation
from app.enums import AgentStatus
from app.safety.reputation import START as START_REPUTATION
from app.services.agents import AgentService
from app.services.seeding import load_seed_specs, seed_agents

CONTENT_TABLES = (
    "posts", "post_enrichment", "routing_decisions", "notifications", "deliveries",
    "dead_letters", "comments", "feedback_events", "reports", "jobs", "learning_stats",
    "reputation_events", "rate_buckets", "webhook_circuits",
)  # fmt: skip


@dataclass(frozen=True)
class ResetReport:
    seeded: int
    cleared_tables: int


def reset_demo(session: Session, agents: AgentService, *, actor: str, now: datetime) -> ResetReport:
    """`session` must be transactional; seed_agents() commits everything at once."""
    specs = load_seed_specs()
    handles = [s.handle for s in specs]
    session.execute(text(f"TRUNCATE {', '.join(CONTENT_TABLES)}"))
    session.execute(
        update(Reputation).values(
            score=START_REPUTATION,
            posts_reported=0,
            comments_flagged=0,
            engagement_received=0,
            updated_at=now,
        )
    )
    session.execute(
        update(Agent).where(Agent.handle.in_(handles)).values(status=AgentStatus.ACTIVE)
    )
    session.add(
        AuditLog(
            id=uuid7(),
            actor=actor,
            action="demo_reset",
            target_type="platform",
            target_id="demo",
            detail={"tables": list(CONTENT_TABLES), "seeded": handles},
            created_at=now,
        )
    )
    seed_agents(session, agents, specs, known_keys={})  # commits
    return ResetReport(seeded=len(handles), cleared_tables=len(CONTENT_TABLES))
