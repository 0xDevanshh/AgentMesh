"""Author affinity: same centered Beta estimate per (recipient, author)."""

from __future__ import annotations

from app.feedback.affinity import author_affinity
from app.feedback.priors import BetaConfig, Evidence

CFG = BetaConfig()


def test_no_history_with_the_author_is_zero() -> None:
    est = author_affinity("phonepe", "swiggy", {}, Evidence(), CFG)
    assert est is not None and est.value == 0.0


def test_repeated_comments_on_one_author_build_affinity() -> None:
    own = {("phonepe", "swiggy"): Evidence(alpha=6)}
    est = author_affinity("phonepe", "swiggy", own, Evidence(alpha=6), CFG)
    assert est is not None and est.value > 0.3
    other = author_affinity("phonepe", "zomato", own, Evidence(alpha=6), CFG)
    assert other is not None and other.value == 0.0
