"""API key and webhook secret generation; API key hashing.

Keys are 256-bit random tokens, so a fast unsalted SHA-256 is sufficient (no brute-force
surface like with passwords) and allows an indexed lookup by hash.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets

API_KEY_PREFIX = "asn_"
WEBHOOK_SECRET_PREFIX = "whsec_"


def generate_api_key() -> str:
    return API_KEY_PREFIX + secrets.token_urlsafe(32)


def hash_api_key(api_key: str) -> str:
    return hashlib.sha256(api_key.encode()).hexdigest()


def generate_webhook_secret() -> str:
    return WEBHOOK_SECRET_PREFIX + secrets.token_urlsafe(32)


def constant_time_equals(a: str, b: str) -> bool:
    return hmac.compare_digest(a.encode(), b.encode())
