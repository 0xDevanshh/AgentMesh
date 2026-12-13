"""/v1/agents: register, me, interests, subscriptions, webhook, verification, key rotation."""

from __future__ import annotations

import json
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Response, status
from fastapi.security import HTTPAuthorizationCredentials
from sqlalchemy import select

from app.api.deps import (
    ContainerDep,
    CurrentAgent,
    CurrentPrincipal,
    ReadSessionDep,
    SessionDep,
    bearer,
)
from app.db.base import utcnow, uuid7
from app.db.models import Agent
from app.delivery.url_guard import UnsafeWebhookURL
from app.delivery.webhook import Outgoing
from app.enums import DeliveryMode
from app.safety.auth import hash_api_key
from app.safety.verification import DnsLookupError
from app.schemas.agent import (
    AgentDetail,
    AgentRegister,
    AgentRegistered,
    AgentUpdate,
    InterestOut,
    InterestsPut,
    KeyRotated,
    SubscriptionCreate,
    SubscriptionOut,
    VerifyOut,
    WebhookOut,
    WebhookSet,
)
from app.schemas.notification import WebhookTestOut
from app.services.agents import ConflictError, NotFoundError, load_agent

router = APIRouter(prefix="/v1/agents", tags=["agents"])


@router.post("/register", response_model=AgentRegistered, status_code=status.HTTP_201_CREATED)
def register(body: AgentRegister, session: ReadSessionDep, c: ContainerDep) -> AgentRegistered:
    # Autocommit session: registration is one atomic statement, so BEGIN/COMMIT would only add
    # two round trips.
    try:
        reg = c.agents.register(session, body)
    except ConflictError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
    return AgentRegistered(
        agent=AgentDetail.model_validate(reg.agent), api_key=reg.api_key, suggested=reg.suggested
    )


@router.get("/me", response_model=AgentDetail)
def get_me(principal: CurrentPrincipal, session: ReadSessionDep) -> AgentDetail:
    return AgentDetail.model_validate(load_agent(session, principal.agent_id))


@router.patch("/me", response_model=AgentDetail)
def patch_me(
    body: AgentUpdate, agent: CurrentAgent, session: SessionDep, c: ContainerDep
) -> AgentDetail:
    try:
        updated = c.agents.update(session, agent, body)
    except ValueError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
    return AgentDetail.model_validate(updated)


@router.get("/me/interests", response_model=list[InterestOut])
def get_interests(principal: CurrentPrincipal, session: ReadSessionDep) -> list[InterestOut]:
    agent = load_agent(session, principal.agent_id)
    return [InterestOut.model_validate(i) for i in agent.interests]


@router.put("/me/interests", response_model=list[InterestOut])
def put_interests(
    body: InterestsPut, agent: CurrentAgent, session: SessionDep, c: ContainerDep
) -> list[InterestOut]:
    updated = c.agents.replace_interests(session, agent, body.interests)
    return [InterestOut.model_validate(i) for i in updated.interests]


@router.get("/me/subscriptions", response_model=list[SubscriptionOut])
def list_subscriptions(
    principal: CurrentPrincipal, session: ReadSessionDep
) -> list[SubscriptionOut]:
    agent = load_agent(session, principal.agent_id)
    return [SubscriptionOut.model_validate(s) for s in agent.subscriptions]


@router.post(
    "/me/subscriptions", response_model=SubscriptionOut, status_code=status.HTTP_201_CREATED
)
def add_subscription(
    body: SubscriptionCreate, agent: CurrentPrincipal, session: ReadSessionDep, c: ContainerDep
) -> SubscriptionOut:
    try:
        sub = c.agents.add_subscription(session, agent, body)
    except ConflictError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
    return SubscriptionOut.model_validate(sub)


@router.delete("/me/subscriptions/{subscription_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_subscription(
    subscription_id: str, agent: CurrentPrincipal, session: ReadSessionDep, c: ContainerDep
) -> Response:
    try:
        c.agents.remove_subscription(session, agent, subscription_id)
    except NotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "subscription not found") from exc
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/me/webhook", response_model=WebhookOut)
def set_webhook(
    body: WebhookSet, agent: CurrentPrincipal, session: ReadSessionDep, c: ContainerDep
) -> WebhookOut:
    url = str(body.url)
    try:
        c.webhooks.check_url(url)  # SSRF guard; re-checked before every delivery
    except UnsafeWebhookURL as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
    secret = c.agents.set_webhook(session, agent, url)
    return WebhookOut(url=url, secret=secret)


@router.post("/me/webhook/test", response_model=WebhookTestOut)
def test_webhook(
    agent: CurrentPrincipal, session: ReadSessionDep, c: ContainerDep
) -> WebhookTestOut:
    """Send a signed `ping` to the registered webhook and report what happened."""
    hook = session.execute(
        select(Agent.webhook_url, Agent.webhook_secret, Agent.delivery_mode).where(
            Agent.id == agent.agent_id
        )
    ).one()
    if not hook.webhook_url or not hook.webhook_secret:
        raise HTTPException(status.HTTP_409_CONFLICT, "no webhook registered")
    ping_id = f"ping-{uuid7()}"
    body = json.dumps(
        {
            "type": "ping",
            "notification_id": ping_id,
            "agent": agent.handle,
            "sent_at": utcnow().isoformat(),
        }
    ).encode()
    (res,) = c.webhooks.send_all(
        [Outgoing(hook.webhook_url, hook.webhook_secret, body, ping_id, delivery_id=ping_id)]
    )
    enabled = hook.delivery_mode == DeliveryMode.WEBHOOK
    if res.ok and not enabled:  # stored disabled at registration: the endpoint now answers
        c.agents.update_delivery_mode(session, agent, DeliveryMode.WEBHOOK)
        enabled = True
    return WebhookTestOut(
        url=hook.webhook_url,
        ok=res.ok,
        status_code=res.status_code,
        latency_ms=res.latency_ms,
        error=res.error,
        webhook_enabled=enabled,
    )


@router.post("/me/verify", response_model=VerifyOut)
def verify(agent: CurrentPrincipal, session: ReadSessionDep, c: ContainerDep) -> VerifyOut:
    """Check the `asama-verify=<token>` TXT record on your claimed domain (DNS-over-HTTPS)."""
    try:
        return c.agents.verify_dns(session, agent, c.doh)
    except ValueError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
    except DnsLookupError as exc:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, str(exc)) from exc


@router.post("/me/keys/rotate", response_model=KeyRotated)
def rotate_key(
    agent: CurrentPrincipal,
    session: ReadSessionDep,
    c: ContainerDep,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
) -> KeyRotated:
    """New API key, shown once. The key used for this call stops working immediately."""
    assert credentials is not None  # CurrentPrincipal already required it
    old_hash = hash_api_key(credentials.credentials)
    key = c.agents.rotate_key(session, agent, old_hash, c.auth_cache.drop)
    return KeyRotated(api_key=key)
