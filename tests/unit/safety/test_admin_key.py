from __future__ import annotations

from app.safety.admin_key import admin_key_matches, admin_key_problem
from tests.helpers import make_settings

STRONG = "k" * 32


def test_dev_accepts_the_default_key() -> None:
    s = make_settings(app_env="dev", admin_api_key="change-me")
    assert admin_key_problem(s) is None
    assert admin_key_matches(s, "change-me")


def test_outside_dev_the_default_or_a_short_key_disables_admin() -> None:
    for env in ("demo", "production"):
        default = make_settings(app_env=env, admin_api_key="change-me")
        assert admin_key_problem(default) == "ADMIN_API_KEY is not set"
        assert not admin_key_matches(default, "change-me")
        short = make_settings(app_env=env, admin_api_key="short-key")
        assert "too short" in (admin_key_problem(short) or "")
        assert not admin_key_matches(short, "short-key")


def test_strong_key_matches_exactly() -> None:
    s = make_settings(app_env="demo", admin_api_key=STRONG)
    assert admin_key_problem(s) is None
    assert admin_key_matches(s, STRONG)
    assert not admin_key_matches(s, STRONG[:-1] + "x")
