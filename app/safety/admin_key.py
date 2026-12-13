"""When the admin key may be used: outside APP_ENV=dev it must be set and long enough.

One check shared by the /v1/admin routes and admin viewing of routing traces, so a public
deployment that forgot ADMIN_API_KEY never accepts the documented default `change-me`.
"""

from __future__ import annotations

import hmac

from app.config import Settings

DEFAULT_ADMIN_KEY = "change-me"
MIN_ADMIN_KEY_LENGTH = 24


def admin_key_problem(settings: Settings) -> str | None:
    """Why admin access is disabled, or None when the configured key is usable."""
    if settings.app_env == "dev":
        return None
    key = settings.admin_api_key
    if key == DEFAULT_ADMIN_KEY:
        return "ADMIN_API_KEY is not set"
    if len(key) < MIN_ADMIN_KEY_LENGTH:
        return f"ADMIN_API_KEY is too short (at least {MIN_ADMIN_KEY_LENGTH} characters)"
    return None


def admin_key_matches(settings: Settings, presented: str) -> bool:
    """Constant-time comparison; always False while the configured key is unusable."""
    if admin_key_problem(settings) is not None:
        return False
    return hmac.compare_digest(presented, settings.admin_api_key)
