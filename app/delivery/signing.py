"""HMAC-SHA256 webhook signing and verification (timestamped, constant-time).

Signature: `X-Asama-Signature: v1=<hex HMAC-SHA256(secret, f"{timestamp}.{raw_body}")>`, with the
Unix timestamp (seconds) in `X-Asama-Timestamp`. Signing the timestamp together with the body
means an attacker can't replay an old body with a fresh timestamp; receivers reject timestamps
older than `tolerance` seconds. The `v1=` prefix leaves room for a future scheme.

`verify_signature` is what receivers (and the agent SDK) call.
"""

from __future__ import annotations

import hashlib
import hmac
import time

SCHEME = "v1"
SIGNATURE_HEADER = "X-Asama-Signature"
TIMESTAMP_HEADER = "X-Asama-Timestamp"
NOTIFICATION_ID_HEADER = "X-Asama-Notification-Id"
DELIVERY_ID_HEADER = "X-Asama-Delivery-Id"


def sign(secret: str, timestamp: int | str, body: bytes) -> str:
    """Return the header value `v1=<hex digest>` for this timestamp and raw body."""
    message = str(timestamp).encode() + b"." + body
    digest = hmac.new(secret.encode(), message, hashlib.sha256).hexdigest()
    return f"{SCHEME}={digest}"


def verify_signature(
    secret: str,
    timestamp: int | str,
    body: bytes,
    signature: str,
    tolerance: int = 300,
    *,
    now: float | None = None,
) -> bool:
    """True if `signature` matches and the timestamp is within `tolerance` seconds of now.

    Rejects malformed timestamps, timestamps too far in the past (replays) or the future, and
    any body/timestamp/secret mismatch. The digest comparison is constant-time.
    """
    try:
        ts = int(str(timestamp))
    except ValueError:
        return False
    current = time.time() if now is None else now
    if abs(current - ts) > tolerance:
        return False
    return hmac.compare_digest(sign(secret, ts, body), signature.strip())


def signed_headers(
    secret: str,
    body: bytes,
    *,
    notification_id: str,
    delivery_id: str,
    now: float | None = None,
) -> dict[str, str]:
    """All headers for one webhook POST (the body must be sent byte-for-byte as signed)."""
    ts = int(time.time() if now is None else now)
    return {
        "Content-Type": "application/json",
        TIMESTAMP_HEADER: str(ts),
        SIGNATURE_HEADER: sign(secret, ts, body),
        NOTIFICATION_ID_HEADER: notification_id,
        DELIVERY_ID_HEADER: delivery_id,
        "User-Agent": "asama-webhooks/1",
    }
