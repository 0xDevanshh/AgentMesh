"""Post use cases: create (verified check, idempotency, mentions), read, feed."""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from sqlalchemy import String, insert, literal, null, select, union_all
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session, joinedload

from app.db.base import utcnow, uuid7
from app.db.models import Agent, Job, Post
from app.enums import AgentStatus, EnrichmentPath, ModerationStatus, PostType, RoutingStatus
from app.llm.usage import merge_summaries
from app.safety.auth_cache import Principal
from app.schemas.post import (
    AgentRef,
    CategoryScore,
    EnrichmentOut,
    EntityRef,
    JobOut,
    PostCreate,
    PostOut,
)
from app.workers.queue import SQLJobQueue
from app.workers.tasks import MODERATE_POST

# Inline mentions: "@phonepe" but not emails ("a@b.com") or "@@x".
_INLINE_MENTION = re.compile(r"(?<![\w@.])@([A-Za-z0-9_]{3,30})\b")
_PROCESSING = {RoutingStatus.QUEUED, RoutingStatus.MODERATED}


class NotVerifiedError(Exception):
    pass


class UnknownMentionsError(Exception):
    def __init__(self, handles: list[str]) -> None:
        super().__init__(f"unknown handles: {handles}")
        self.handles = handles


class IdempotencyConflictError(Exception):
    pass


class InvalidCursorError(ValueError):
    pass


class PostNotFoundError(Exception):
    pass


@dataclass(frozen=True)
class CreatedPost:
    post_id: str
    routing_status: str
    duplicate: bool


@dataclass(frozen=True)
class _Existing:
    post_id: str
    fingerprint: str | None
    routing_status: str


def public_status(routing_status: str) -> str:
    return "processing" if routing_status in _PROCESSING else routing_status


def _fingerprint(req: PostCreate) -> str:
    canonical = json.dumps(
        {
            "text": req.text,
            "type": req.type.value if req.type else None,
            "mentions": sorted(req.mentions),
            "expires_at": req.expires_at.isoformat() if req.expires_at else None,
        },
        sort_keys=True,
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


def encode_cursor(post_id: str) -> str:
    return base64.urlsafe_b64encode(post_id.encode()).decode().rstrip("=")


def decode_cursor(cursor: str) -> str:
    try:
        value = base64.urlsafe_b64decode(cursor + "=" * (-len(cursor) % 4)).decode()
    except (binascii.Error, UnicodeDecodeError) as exc:
        raise InvalidCursorError("invalid cursor") from exc
    if len(value) != 36:
        raise InvalidCursorError("invalid cursor")
    return value


class PostService:
    def __init__(self, queue: SQLJobQueue) -> None:
        self._queue = queue

    # ---- create ----
    #
    # Round trips (Neon is ~135 ms away): auth is cached; at most ONE read (idempotency key and
    # mentions together, skipped when there are neither) and ONE write (the post and its first
    # job in a single statement, so they commit together without BEGIN/COMMIT).

    def _mention_handles(self, author: Principal, req: PostCreate) -> list[str]:
        handles = list(req.mentions)
        handles += [h.lower() for h in _INLINE_MENTION.findall(req.text)]
        return [h for h in dict.fromkeys(handles) if h != author.handle]

    def _lookup(
        self, session: Session, author_id: str, key: str | None, handles: list[str]
    ) -> tuple[_Existing | None, dict[str, str]]:
        """One statement: the post already created with this Idempotency-Key (if any) and the
        ids of the mentioned (non-suspended) handles."""
        # Both branches return rows of one shape: (kind, id, value, status).
        by_key = select(
            literal("post", String).label("kind"),
            Post.id.label("id"),
            Post.idempotency_fingerprint.label("value"),
            Post.routing_status.label("status"),
        ).where(Post.author_agent_id == author_id, Post.idempotency_key == key)
        by_handle = select(
            literal("agent", String).label("kind"),
            Agent.id.label("id"),
            Agent.handle.label("value"),
            null().label("status"),
        ).where(Agent.handle.in_(handles), Agent.status != AgentStatus.SUSPENDED)
        stmt: Any
        if key and handles:
            stmt = union_all(by_key, by_handle)
        elif key:
            stmt = by_key
        elif handles:
            stmt = by_handle
        else:
            return None, {}
        existing, found = None, {}
        for row in session.execute(stmt):
            if row.kind == "post":
                existing = _Existing(row.id, row.value, row.status)
            else:
                found[row.value] = row.id
        return existing, found

    def create(
        self, session: Session, author: Principal, req: PostCreate, idempotency_key: str | None
    ) -> CreatedPost:
        """`session` should be an autocommit session: the insert is a single statement."""
        if not author.verified_org:
            raise NotVerifiedError("only verified agents can post")
        if req.expires_at is not None and req.expires_at <= utcnow():
            raise ValueError("expires_at must be in the future")
        fingerprint = _fingerprint(req)
        handles = self._mention_handles(author, req)
        existing, found = self._lookup(session, author.agent_id, idempotency_key, handles)
        if existing is not None:
            return self._replay(existing, fingerprint)
        unknown = [h for h in handles if h not in found]
        if unknown:
            raise UnknownMentionsError(unknown)

        post_id, now = uuid7(), utcnow()
        job = self._queue.new_job_row(MODERATE_POST, {"post_id": post_id}, subject_id=post_id)
        post_cte = (
            pg_insert(Post)
            .values(
                id=post_id,
                author_agent_id=author.agent_id,
                body=req.text,
                post_type=req.type.value if req.type else None,
                mentions=[found[h] for h in handles],
                expires_at=req.expires_at,
                idempotency_key=idempotency_key,
                idempotency_fingerprint=fingerprint if idempotency_key else None,
                moderation_status=ModerationStatus.PENDING,
                routing_status=RoutingStatus.QUEUED,
                created_at=now,
            )
            # A concurrent request with the same Idempotency-Key may have won the race.
            .on_conflict_do_nothing(constraint="uq_post_idempotency")
            .returning(Post.id)
            .cte("new_post")
        )
        columns = list(job)
        # The job row is inserted only if the post row was (one row from the CTE).
        job_insert = (
            insert(Job)
            .from_select(
                columns,
                select(*(literal(job[c], Job.__table__.c[c].type) for c in columns)).select_from(
                    post_cte
                ),
            )
            .returning(Job.id)
            .add_cte(post_cte)
        )
        inserted = session.execute(job_insert).first()
        session.commit()  # no-op on an autocommit session
        if inserted is None:  # lost the Idempotency-Key race: replay the winner
            existing, _ = self._lookup(session, author.agent_id, idempotency_key, [])
            if existing is None:
                raise RuntimeError(f"post insert for {author.handle} was skipped unexpectedly")
            return self._replay(existing, fingerprint)
        self._queue.notify()  # wake the in-process worker now (it would otherwise poll)
        return CreatedPost(post_id, RoutingStatus.QUEUED, duplicate=False)

    @staticmethod
    def _replay(existing: _Existing, fingerprint: str) -> CreatedPost:
        if existing.fingerprint != fingerprint:
            raise IdempotencyConflictError(
                "Idempotency-Key was already used with a different request body"
            )
        return CreatedPost(existing.post_id, existing.routing_status, duplicate=True)

    # ---- read ----

    def get(self, session: Session, post_id: str) -> Post:
        post = session.scalars(
            select(Post).where(Post.id == post_id).options(joinedload(Post.enrichment))
        ).first()
        if post is None:
            raise PostNotFoundError(post_id)
        return post

    def feed(
        self, session: Session, cursor: str | None, limit: int
    ) -> tuple[list[Post], str | None]:
        q = (
            select(Post)
            .where(Post.routing_status != RoutingStatus.QUARANTINED)
            .options(joinedload(Post.enrichment))
            .order_by(Post.id.desc())  # UUIDv7: newest first
            .limit(limit + 1)
        )
        if cursor:
            q = q.where(Post.id < decode_cursor(cursor))
        posts = list(session.scalars(q))
        next_cursor = encode_cursor(posts[limit - 1].id) if len(posts) > limit else None
        return posts[:limit], next_cursor

    # ---- views ----

    def to_out(
        self, session: Session, posts: Iterable[Post], *, with_jobs: bool = False
    ) -> list[PostOut]:
        posts = list(posts)
        agent_ids = {p.author_agent_id for p in posts} | {m for p in posts for m in p.mentions}
        refs = {
            r.id: AgentRef(id=r.id, handle=r.handle, display_name=r.display_name)
            for r in session.execute(
                select(Agent.id, Agent.handle, Agent.display_name).where(Agent.id.in_(agent_ids))
            ).all()
        }
        out = []
        for p in posts:
            e = p.enrichment
            enrichment = None
            if e is not None:
                enrichment = EnrichmentOut(
                    categories=[
                        CategoryScore(name=c, confidence=e.category_confidence.get(c, 0.0))
                        for c in e.categories
                    ],
                    entities=[EntityRef.model_validate(x) for x in e.entities],
                    intent=e.intent,
                    region=e.region,
                    valid_from=e.valid_from,
                    valid_to=e.valid_to,
                    occasion=e.occasion,
                    summary=e.summary,
                    enricher=EnrichmentPath(e.enricher),
                    model=e.model,
                    llm_attempts=e.llm_attempts,
                    fallback_reason=e.fallback_reason,
                    category_sources=dict(e.category_sources or {}),
                    created_at=e.created_at,
                )
            jobs = None
            if with_jobs:
                jobs = [
                    JobOut(
                        type=j.type,
                        status=j.status,
                        attempts=j.attempts,
                        last_error=j.last_error,
                        llm_usage=j.llm_usage,
                    )
                    for j in self._queue.jobs_for(session, p.id)
                ]
            out.append(
                PostOut(
                    id=p.id,
                    author=refs[p.author_agent_id],
                    text=p.body,
                    type=PostType(p.post_type) if p.post_type else None,
                    mentions=[refs[m] for m in p.mentions if m in refs],
                    expires_at=p.expires_at,
                    status=public_status(p.routing_status),
                    routing_status=p.routing_status,
                    moderation_status=p.moderation_status,
                    created_at=p.created_at,
                    comment_count=p.comment_count,
                    enrichment=enrichment,
                    jobs=jobs,
                    llm_usage=merge_summaries([j.llm_usage for j in jobs]) if jobs else None,
                )
            )
        return out
