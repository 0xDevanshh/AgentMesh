"""Post use cases: create (verified check, safety checks, idempotency, mentions), read, feed.

Safety at create time (app/services/post_checks.py): rule checks and impersonation (422), the
rate limit (429), near-duplicates of the author's own recent posts (409) and coordinated copies
across agents (flagged). Held and rejected posts are hidden from everyone but their author and
admins.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import case, func, insert, literal, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session, joinedload

from app.config import Settings
from app.db.base import utcnow, uuid7
from app.db.models import Agent, Job, Post
from app.embeddings.base import Embedder
from app.enums import (
    HIDDEN_ROUTING_STATUSES,
    EnrichmentPath,
    ModerationLabel,
    ModerationStatus,
    PostType,
    RoutingStatus,
)
from app.llm.usage import merge_summaries
from app.safety import dedupe
from app.safety.auth_cache import Principal
from app.safety.prompt_guard import DisabledPromptGuard, PromptGuard
from app.safety.rate_limit import POSTS, raise_if_limited
from app.schemas.post import (
    AgentRef,
    CategoryScore,
    EnrichmentOut,
    EntityRef,
    JobOut,
    PostCreate,
    PostOut,
)
from app.services import post_checks as checks
from app.services.catalog import CatalogCache
from app.workers.queue import SQLJobQueue
from app.workers.tasks import FIRST_POST_JOB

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


def public_status(routing_status: str) -> str:
    return "processing" if routing_status in _PROCESSING else routing_status


def _fingerprint(req: PostCreate) -> str:
    canonical = json.dumps(
        {
            "text": req.text,
            "title": req.title,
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


COORDINATED = "coordinated"  # moderation label for copies posted by several agents


def _coordinated_reason(flood: dict[str, str]) -> str:
    return (
        f"coordinated spam: near-identical text posted by {len(set(flood.values())) + 1} "
        "agents within the hour"
    )


def flag_coordinated(session: Session, post_ids: list[str], now: datetime) -> None:
    """Flag (hold, hide) the other agents' copies; the moderation trigger lowers their
    authors' reputation. One statement."""
    labels = Post.moderation_labels
    add = [ModerationLabel.SPAM.value, COORDINATED]
    session.execute(
        update(Post)
        .where(
            Post.id.in_(post_ids),
            Post.moderation_status.not_in([ModerationStatus.BLOCKED, ModerationStatus.REJECTED]),
        )
        .values(
            moderation_status=ModerationStatus.FLAGGED,
            routing_status=RoutingStatus.HELD,
            moderation_labels=case(
                (labels.contains(add), labels), else_=func.array_cat(labels, add)
            ),
            moderation_reason=func.coalesce(
                Post.moderation_reason, "coordinated spam: posted by several agents"
            ),
        )
    )
    session.commit()  # no-op on an autocommit session


def visible_to(post: Post, viewer_agent_id: str | None, is_admin: bool = False) -> bool:
    """Held / rejected posts: only their author and admins see them."""
    if post.routing_status not in HIDDEN_ROUTING_STATUSES:
        return True
    return is_admin or post.author_agent_id == viewer_agent_id


class PostService:
    def __init__(
        self,
        queue: SQLJobQueue,
        settings: Settings,
        embedder: Embedder,
        catalog: CatalogCache | None = None,
        guard: PromptGuard | None = None,
    ) -> None:
        self._queue = queue
        self._settings = settings
        self._embedder = embedder
        self._catalog = catalog
        self.guard = guard or DisabledPromptGuard()

    # ---- create ----
    #
    # Round trips (Neon is ~135 ms away): auth is cached; rule checks are in process; ONE read
    # (rate token as a CTE, idempotency key, mentions, near-duplicates, coordinated copies) and
    # ONE write (the post and its first job in a single statement). A rule rejection costs one
    # statement (rate token + reputation); a detected coordinated flood one more (flag the
    # other copies).

    def _mention_handles(self, author: Principal, req: PostCreate) -> list[str]:
        handles = list(req.mentions)
        handles += [h.lower() for h in _INLINE_MENTION.findall(req.text)]
        return [h for h in dict.fromkeys(handles) if h != author.handle]

    def create(
        self, session: Session, author: Principal, req: PostCreate, idempotency_key: str | None
    ) -> CreatedPost:
        """`session` should be an autocommit session: the insert is a single statement."""
        if not author.verified_org:
            raise NotVerifiedError("only verified agents can post (POST /v1/agents/me/verify)")
        if req.expires_at is not None and req.expires_at <= utcnow():
            raise ValueError("expires_at must be in the future")
        now, settings = utcnow(), self._settings
        catalog = self._catalog.get() if self._catalog is not None else None
        # Prompt Guard first (no DB connection is in use yet: nothing is held across the call)
        guard_hit = self.guard.check(req.text)
        hits = checks.rule_hits(settings, author, req.text, req.type, req.mentions, catalog)
        if guard_hit is not None:
            hits = [guard_hit, *hits]
        if blocked := checks.blocking(hits):
            tokens, allowed = checks.reject(session, settings, author, blocked, now)
            raise_if_limited(POSTS, checks.post_limit(settings, author), tokens, allowed)
            raise checks.ContentRejectedError(blocked)

        fingerprint = _fingerprint(req)
        handles = self._mention_handles(author, req)
        vector = [float(x) for x in self._embedder.embed([req.text])[0]]
        digest = dedupe.text_hash(req.text)
        found = checks.lookup(
            session,
            settings,
            author,
            key=idempotency_key,
            handles=handles,
            vector=vector,
            digest=digest,
            now=now,
        )
        session.commit()  # no-op on an autocommit session
        if found.existing is not None:
            return self._replay(found.existing, fingerprint)
        raise_if_limited(POSTS, checks.post_limit(settings, author), found.tokens, found.allowed)
        unknown = [h for h in handles if h not in found.found]
        if unknown:
            raise UnknownMentionsError(unknown)
        if found.duplicate_of is not None:
            raise checks.DuplicatePostError(found.duplicate_of)

        labels = list(dict.fromkeys(h.label.value for h in hits))  # FLAG hits: held by the job
        reasons = [h.detail for h in hits]
        coordinated = dedupe.is_coordinated(set(found.flood.values()), settings.flood_min_agents)
        if coordinated:
            labels = list(dict.fromkeys([*labels, ModerationLabel.SPAM.value, COORDINATED]))
            reasons.append(_coordinated_reason(found.flood))

        post_id = uuid7()
        job = self._queue.new_job_row(FIRST_POST_JOB, {"post_id": post_id}, subject_id=post_id)
        post_cte = (
            pg_insert(Post)
            .values(
                id=post_id,
                author_agent_id=author.agent_id,
                body=req.text,
                title=req.title,
                post_type=req.type.value if req.type else None,
                mentions=[found.found[h] for h in handles],
                expires_at=req.expires_at,
                idempotency_key=idempotency_key,
                idempotency_fingerprint=fingerprint if idempotency_key else None,
                moderation_status=ModerationStatus.PENDING,
                moderation_labels=labels,
                moderation_reason="; ".join(reasons)[:500] or None,
                routing_status=RoutingStatus.QUEUED,
                text_hash=digest,
                text_embedding=vector,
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
            again = checks.lookup(
                session, settings, author, key=idempotency_key, handles=[], vector=vector,
                digest=digest, now=now,
            )  # fmt: skip
            if again.existing is None:
                raise RuntimeError(f"post insert for {author.handle} was skipped unexpectedly")
            return self._replay(again.existing, fingerprint)
        if coordinated:
            flag_coordinated(session, list(found.flood), now)
        self._queue.notify()  # wake the in-process worker now (it would otherwise poll)
        return CreatedPost(post_id, RoutingStatus.QUEUED, duplicate=False)

    @staticmethod
    def _replay(existing: checks.Existing, fingerprint: str) -> CreatedPost:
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
            .where(Post.routing_status.not_in(list(HIDDEN_ROUTING_STATUSES)))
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
                    moderation_labels=list(p.moderation_labels or ()),
                    moderation_reason=p.moderation_reason,
                    created_at=p.created_at,
                    comment_count=p.comment_count,
                    enrichment=enrichment,
                    jobs=jobs,
                    llm_usage=merge_summaries([j.llm_usage for j in jobs]) if jobs else None,
                )
            )
        return out
