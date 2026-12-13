"""Shared dependencies: container, DB sessions, authenticated principal / agent.

Two session kinds (app/db/session.py): `SessionDep` is a real transaction (multi-statement
writes: registration, profile changes); `ReadSessionDep` is autocommit (reads and single-statement
writes, no BEGIN/COMMIT round trips). Authentication is served from a 60 s in-memory cache, so an
authenticated request usually costs no database round trip for auth.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, Header, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from app.container import Container
from app.db.models import Agent
from app.enums import AgentStatus
from app.safety.admin_key import admin_key_matches
from app.safety.auth import hash_api_key
from app.safety.auth_cache import Principal
from app.services.agents import load_agent, principal_by_key_hash

bearer = HTTPBearer(auto_error=False)
_bearer = bearer


def get_container(request: Request) -> Container:
    container: Container = request.app.state.container
    return container


def get_session(container: Annotated[Container, Depends(get_container)]) -> Iterator[Session]:
    session = container.session_factory()
    try:
        yield session
    finally:
        session.close()


def get_read_session(
    container: Annotated[Container, Depends(get_container)],
) -> Iterator[Session]:
    session = container.autocommit_session_factory()
    try:
        yield session
    finally:
        session.close()


ContainerDep = Annotated[Container, Depends(get_container)]
SessionDep = Annotated[Session, Depends(get_session)]
ReadSessionDep = Annotated[Session, Depends(get_read_session)]


def _unauthorized(detail: str) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=detail,
        headers={"WWW-Authenticate": "Bearer"},
    )


def get_principal(
    container: ContainerDep,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
) -> Principal:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise _unauthorized("missing bearer API key")
    key_hash = hash_api_key(credentials.credentials)
    principal = container.auth_cache.get(key_hash)
    if principal is None:
        with container.autocommit_session_factory() as session:
            principal = principal_by_key_hash(session, key_hash)
        if principal is None:
            raise _unauthorized("invalid API key")  # misses aren't cached: keys rotate in
        container.auth_cache.put(key_hash, principal)
    if principal.status == AgentStatus.SUSPENDED:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="agent suspended")
    return principal


CurrentPrincipal = Annotated[Principal, Depends(get_principal)]


def get_current_agent(principal: CurrentPrincipal, session: SessionDep) -> Agent:
    """The full agent (profile, interests, subscriptions) for /v1/agents/me endpoints."""
    return load_agent(session, principal.agent_id)


CurrentAgent = Annotated[Agent, Depends(get_current_agent)]


@dataclass(frozen=True)
class Viewer:
    """Either an authenticated agent or an admin (X-Admin-Key), for author/admin-only views."""

    principal: Principal | None
    is_admin: bool


def get_viewer(
    container: ContainerDep,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
    admin_key: Annotated[str | None, Header(alias="X-Admin-Key")] = None,
) -> Viewer:
    if admin_key is not None:
        if not admin_key_matches(container.settings, admin_key):
            raise _unauthorized("invalid admin key")
        return Viewer(principal=None, is_admin=True)
    return Viewer(principal=get_principal(container, credentials), is_admin=False)


ViewerDep = Annotated[Viewer, Depends(get_viewer)]
