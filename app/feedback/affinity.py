"""Author affinity: the same centered Beta estimate per (recipient, author) pair.

Only strong outcomes count (labels.AFFINITY_WEIGHTS): "PhonePe keeps commenting on Swiggy's
posts" is evidence about the pair; a recipient ignoring a post says little about its author.
"""

from __future__ import annotations

from collections.abc import Mapping

from app.feedback.priors import BetaConfig, Estimate, Evidence, combine, estimate_key


def author_affinity(
    agent_id: str,
    author_id: str,
    own: Mapping[tuple[str, str], Evidence],
    total: Evidence,
    cfg: BetaConfig,
) -> Estimate | None:
    return combine(
        [estimate_key(author_id, own.get((agent_id, author_id), Evidence()), total, cfg)], cfg
    )
