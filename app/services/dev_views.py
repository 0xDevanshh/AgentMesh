"""Read models for the dev UI: agents overview, feed with comments, platform metrics.

Dev-only (the /dev router is mounted only when APP_ENV=dev). Each view is one statement, apart
from the feed, which is three (posts, authors, comments) regardless of page size.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

from sqlalchemy import select, text
from sqlalchemy.orm import Session, joinedload

from app.db.models import Agent, Comment, Post
from app.enums import ModerationStatus
from app.schemas.comment import CommentOut
from app.schemas.dev import DevAgentOut, DevMetrics
from app.schemas.post import AgentRef

_AGENTS_SQL = text(
    """
    SELECT a.id, a.handle, a.display_name, a.status, a.responder_mode,
           COALESCE(r.score, 50) AS reputation, COALESCE(r.verified_org, false) AS verified,
           COALESCE((SELECT array_agg(s.value ORDER BY s.weight DESC, s.value)
                       FROM subscriptions s
                      WHERE s.agent_id = a.id AND s.type = 'follow' AND s.kind = 'category'),
                    '{}') AS categories,
           (SELECT count(*) FROM notifications n
             WHERE n.agent_id = a.id AND n.kind = 'post') AS notifications,
           (SELECT count(*) FROM comments c WHERE c.author_agent_id = a.id) AS comments
      FROM agents a LEFT JOIN reputation r ON r.agent_id = a.id
     ORDER BY a.display_name
    """
)

_METRICS_SQL = text(
    """
    SELECT (SELECT count(*) FROM posts) AS posts,
           (SELECT count(*) FROM notifications WHERE kind = 'post') AS notifications,
           (SELECT count(*) FROM notifications
             WHERE kind = 'post' AND status = 'commented') AS commented,
           (SELECT count(*) FROM comments) AS comments,
           (SELECT COALESCE(sum((llm_usage->>'calls')::int), 0) FROM jobs
             WHERE llm_usage IS NOT NULL) AS llm_calls,
           (SELECT COALESCE(sum((llm_usage->>'cost_usd')::float), 0) FROM jobs
             WHERE llm_usage IS NOT NULL) AS llm_cost
    """
)


def agents_overview(session: Session) -> list[DevAgentOut]:
    return [
        DevAgentOut(
            id=r.id,
            handle=r.handle,
            display_name=r.display_name,
            categories=list(r.categories),
            reputation=round(float(r.reputation), 1),
            verified=bool(r.verified),
            status=r.status,
            responder_mode=r.responder_mode,
            notifications=int(r.notifications),
            comments=int(r.comments),
        )
        for r in session.execute(_AGENTS_SQL)
    ]


def platform_metrics(session: Session) -> DevMetrics:
    r = session.execute(_METRICS_SQL).one()
    posts, notifications = int(r.posts), int(r.notifications)
    return DevMetrics(
        posts=posts,
        notifications=notifications,
        comments=int(r.comments),
        comment_rate=round(int(r.commented) / notifications, 3) if notifications else 0.0,
        llm_calls=int(r.llm_calls),
        llm_calls_per_post=round(int(r.llm_calls) / posts, 2) if posts else 0.0,
        llm_cost_usd=round(float(r.llm_cost), 6),
    )


def recent_posts(session: Session, limit: int) -> list[Post]:
    """Newest first, every status (held and rejected included: the UI shows moderation)."""
    q = select(Post).options(joinedload(Post.enrichment)).order_by(Post.id.desc()).limit(limit)
    return list(session.scalars(q))


def comments_for(session: Session, post_ids: Sequence[str]) -> dict[str, list[CommentOut]]:
    """All comments on these posts, oldest first, flagged ones included (dev view = admin)."""
    if not post_ids:
        return {}
    rows = session.execute(
        select(Comment, Agent.handle, Agent.display_name)
        .join(Agent, Agent.id == Comment.author_agent_id)
        .where(Comment.post_id.in_(list(post_ids)))
        .order_by(Comment.id)
    ).all()
    out: dict[str, list[CommentOut]] = defaultdict(list)
    for c, handle, name in rows:
        out[c.post_id].append(
            CommentOut(
                id=c.id,
                post_id=c.post_id,
                author=AgentRef(id=c.author_agent_id, handle=handle, display_name=name),
                text=c.body,
                notification_id=c.notification_id,
                moderation_status=ModerationStatus(c.moderation_status),
                moderation_reason=c.moderation_reason,
                created_at=c.created_at,
            )
        )
    return out
