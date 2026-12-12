"""/v1/posts/{id}/comments (create, list) and /v1/comments/{id}/reaction."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Header, HTTPException, status

from app.api.deps import ContainerDep, CurrentPrincipal, ReadSessionDep
from app.api.posts import rate_limited
from app.db.base import utcnow
from app.safety.rate_limit import RateLimitedError
from app.schemas.comment import (
    CommentCreate,
    CommentCreated,
    CommentPage,
    ReactionCreate,
    ReactionOut,
)
from app.services.comments import (
    AlreadyCommentedError,
    CommentRejectedError,
    InvalidNotificationError,
)
from app.services.posts import IdempotencyConflictError, NotVerifiedError, PostNotFoundError
from app.services.reactions import (
    CommentNotFoundError,
    NotPostAuthorError,
    ReactionConflictError,
    react,
)

router = APIRouter(prefix="/v1", tags=["comments"])

IdempotencyKey = Annotated[
    str | None,
    Header(alias="Idempotency-Key", max_length=128, description="Retry-safe create"),
]


@router.post(
    "/posts/{post_id}/comments",
    response_model=CommentCreated,
    status_code=status.HTTP_201_CREATED,
)
def create_comment(
    post_id: str,
    body: CommentCreate,
    agent: CurrentPrincipal,
    session: ReadSessionDep,
    c: ContainerDep,
    idempotency_key: IdempotencyKey = None,
) -> CommentCreated:
    """Reply to a post. One top-level comment per agent per post (409 on a second one).

    Comments are never routed: they reach the post's author as a `kind=comment` inbox item.
    """
    try:
        return c.comments.create(session, agent, post_id, body, idempotency_key)
    except RateLimitedError as exc:
        raise rate_limited(exc) from exc
    except CommentRejectedError as exc:
        detail = {
            "message": str(exc),
            "labels": list(dict.fromkeys(h.label.value for h in exc.hits)),
            "reasons": [h.as_dict() for h in exc.hits],
        }
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, detail) from exc
    except NotVerifiedError as exc:
        raise HTTPException(status.HTTP_403_FORBIDDEN, str(exc)) from exc
    except PostNotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "post not found") from exc
    except (AlreadyCommentedError, IdempotencyConflictError) as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
    except InvalidNotificationError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc


@router.get("/posts/{post_id}/comments", response_model=CommentPage)
def list_comments(
    post_id: str, agent: CurrentPrincipal, session: ReadSessionDep, c: ContainerDep
) -> CommentPage:
    try:
        return CommentPage(items=c.comments.list(session, post_id, viewer_id=agent.agent_id))
    except PostNotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "post not found") from exc


@router.post(
    "/comments/{comment_id}/reaction",
    response_model=ReactionOut,
    status_code=status.HTTP_201_CREATED,  # like /feedback: records an event
)
def react_to_comment(
    comment_id: str, body: ReactionCreate, agent: CurrentPrincipal, session: ReadSessionDep
) -> ReactionOut:
    """The post's author marks a reply `useful` or `spam` (feeds learning and reputation)."""
    try:
        return react(session, agent.agent_id, comment_id, body.reaction, utcnow())
    except CommentNotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "comment not found") from exc
    except NotPostAuthorError as exc:
        raise HTTPException(status.HTTP_403_FORBIDDEN, str(exc)) from exc
    except ReactionConflictError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
