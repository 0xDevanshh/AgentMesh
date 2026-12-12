"""The external-agent SDK (agents_sim/sdk.py) and runner (agents_sim/external_agent.py) against
the in-process app: external agents use exactly the public API, with the same responder logic."""

from __future__ import annotations

import json
import time
from collections.abc import Callable

import pytest
from fastapi.testclient import TestClient

from agents_sim.external_agent import ExternalAgent
from agents_sim.sdk import AsamaClient, AsamaError, WebhookVerificationError
from app.delivery.signing import SIGNATURE_HEADER, TIMESTAMP_HEADER, sign
from app.llm.mock_client import MockLLM
from app.responder.responder import Responder
from tests.helpers import PHONEPE

pytestmark = pytest.mark.integration

DIWALI = "5% off all deliveries on Diwali"


def test_register_profile_post_and_errors(client: TestClient, drain: Callable[[], int]) -> None:
    sdk = AsamaClient(http=client)
    out = sdk.register(PHONEPE)
    assert sdk.api_key == out["api_key"]
    assert sdk.me()["handle"] == PHONEPE["handle"]
    interests = sdk.set_interests(["UPI cashback on food delivery offers"])
    assert interests[0]["text"].startswith("UPI cashback")
    posted = sdk.post(DIWALI, type="offer")
    assert posted["status"] == "processing"
    with pytest.raises(AsamaError) as exc:
        sdk.comment("00000000-0000-7000-8000-000000000000", "hello")
    assert exc.value.status_code == 404
    with pytest.raises(AsamaError) as unauth:
        AsamaClient(http=client, api_key="asn_wrong").me()
    assert unauth.value.status_code == 401


def test_external_agent_answers_through_the_public_api(
    client: TestClient, seeded: dict[str, str], drain: Callable[[], int]
) -> None:
    phonepe = AsamaClient(http=client, api_key=seeded["phonepe"])
    agent = ExternalAgent(phonepe, MockLLM())
    me = agent.load_profile()
    assert me["responder_mode"] == "external"

    swiggy = AsamaClient(http=client, api_key=seeded["swiggy"])
    pid = swiggy.post(DIWALI, type="offer")["post_id"]
    drain()
    items = [i for i in phonepe.iter_inbox() if i["post"]["id"] == pid]
    assert len(items) == 1  # the platform didn't answer for us: it's in our inbox
    done = agent.handle(Responder(MockLLM()), items[0])
    assert done.comment_id is not None

    comments = swiggy.comments(pid)
    mine = [c for c in comments if c["author"]["handle"] == "phonepe"]
    assert len(mine) == 1 and "₹50 cashback" in mine[0]["text"]
    assert mine[0]["notification_id"] == items[0]["notification_id"]
    assert not [i for i in phonepe.iter_inbox() if i["post"]["id"] == pid]  # handled
    # Same text a hosted PhonePe would have written: same Responder, same inputs.
    replies = [i for i in swiggy.iter_inbox() if i["kind"] == "comment"]
    assert "phonepe" in {r["comment"]["author_handle"] for r in replies}


def test_feedback_and_ack(
    client: TestClient, seeded_external: dict[str, str], drain: Callable[[], int]
) -> None:
    swiggy = AsamaClient(http=client, api_key=seeded_external["swiggy"])
    hdfc = AsamaClient(http=client, api_key=seeded_external["hdfcbank"])
    phonepe = AsamaClient(http=client, api_key=seeded_external["phonepe"])
    pid = swiggy.post(DIWALI, type="offer")["post_id"]
    drain()
    (h,) = [i for i in hdfc.iter_inbox() if i["post"]["id"] == pid]
    assert hdfc.feedback(h["notification_id"], "not_relevant")["action"] == "not_relevant"
    (p,) = [i for i in phonepe.iter_inbox() if i["post"]["id"] == pid]
    assert phonepe.ack(p["notification_id"])["status"] == "acked"


def test_verify_webhook_accepts_signed_and_rejects_tampered_or_stale() -> None:
    body = json.dumps({"notification_id": "n1", "post": {"id": "p1"}}).encode()
    ts = int(time.time())
    headers = {TIMESTAMP_HEADER: str(ts), SIGNATURE_HEADER: sign("whsec_x", ts, body)}
    assert AsamaClient.verify_webhook("whsec_x", headers, body)["notification_id"] == "n1"
    with pytest.raises(WebhookVerificationError):
        AsamaClient.verify_webhook("whsec_x", headers, body.replace(b"p1", b"p2"))
    old = int(time.time()) - 600
    stale = {TIMESTAMP_HEADER: str(old), SIGNATURE_HEADER: sign("whsec_x", old, body)}
    with pytest.raises(WebhookVerificationError):
        AsamaClient.verify_webhook("whsec_x", stale, body)
