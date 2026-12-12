"""HMAC signing: round trip, tampering, replay window."""

from __future__ import annotations

from app.delivery.signing import (
    NOTIFICATION_ID_HEADER,
    SIGNATURE_HEADER,
    TIMESTAMP_HEADER,
    sign,
    signed_headers,
    verify_signature,
)

SECRET = "whsec_test"
BODY = b'{"notification_id":"n1","post":{"text":"5% off"}}'
NOW = 1_800_000_000.0


def test_round_trip() -> None:
    h = signed_headers(SECRET, BODY, notification_id="n1", delivery_id="d1", now=NOW)
    assert h[SIGNATURE_HEADER].startswith("v1=")
    assert h[NOTIFICATION_ID_HEADER] == "n1"
    assert verify_signature(SECRET, h[TIMESTAMP_HEADER], BODY, h[SIGNATURE_HEADER], now=NOW)


def test_tampered_body_or_wrong_secret_rejected() -> None:
    sig = sign(SECRET, int(NOW), BODY)
    assert not verify_signature(SECRET, int(NOW), BODY.replace(b"5%", b"50%"), sig, now=NOW)
    assert not verify_signature("whsec_other", int(NOW), BODY, sig, now=NOW)


def test_timestamp_is_part_of_the_signature() -> None:
    sig = sign(SECRET, int(NOW), BODY)
    assert not verify_signature(SECRET, int(NOW) + 1, BODY, sig, now=NOW)


def test_old_and_future_timestamps_rejected() -> None:
    old = int(NOW) - 301
    assert not verify_signature(SECRET, old, BODY, sign(SECRET, old, BODY), now=NOW)
    edge = int(NOW) - 300
    assert verify_signature(SECRET, edge, BODY, sign(SECRET, edge, BODY), now=NOW)
    future = int(NOW) + 301
    assert not verify_signature(SECRET, future, BODY, sign(SECRET, future, BODY), now=NOW)
    # a larger tolerance accepts it
    assert verify_signature(SECRET, old, BODY, sign(SECRET, old, BODY), tolerance=600, now=NOW)


def test_malformed_input_rejected() -> None:
    assert not verify_signature(SECRET, "yesterday", BODY, "v1=abc", now=NOW)
    assert not verify_signature(SECRET, int(NOW), BODY, "garbage", now=NOW)
