"""Outcome taxonomy: what each notification resolves to, and what it teaches.

Principle: we learn RELEVANCE ("is this post relevant to the agent?"), not engagement ("will
the agent comment?"). An agent that looked and passed has told us nothing against relevance.

| Outcome          | From                                                                   |
|------------------|------------------------------------------------------------------------|
| strong_positive  | commented; `useful` feedback; the post's author reacts `useful` to the  |
|                  | agent's comment                                                        |
| strong_negative  | `not_relevant` feedback; the agent mutes / blocks the author or a       |
|                  | category of the post within 7 days; the author reacts `spam`            |
| weak_negative    | ignored: no ack and no action within the TTL (24 h); non-awareness only |
| neutral          | acked without a comment (any intent); an awareness-type notification    |
|                  | (market / regulatory update, or the author is a competitor) left alone  |

Resolution rule: the first outcome wins, except that a weak_negative or neutral can still be
upgraded to a strong one (a late comment, a mute on day 3). Strong outcomes are final, except
the author's spam reaction, which overrides the commenter's own positive.

Learning weights (mirrored in SQL by `learn_w` in migration 0007; a test keeps them equal):
- engagement prior per (agent, category): strong_positive +1 alpha, strong_negative +2 beta;
  weak negatives are COUNTED separately (`wn`) and weighted in Python by
  LEARN_WEAK_NEGATIVE_WEIGHT (default 0.1), so the declared-interest floor can tell implicit
  from explicit evidence; neutral nothing;
- author affinity per (agent, author): strong outcomes only, same +1 / +2;
- edge acceptance: strong outcomes only, +1 positive / +1 negative.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.enums import Intent, Outcome

STRONG = frozenset({Outcome.STRONG_POSITIVE, Outcome.STRONG_NEGATIVE})
UPGRADABLE = frozenset({Outcome.WEAK_NEGATIVE, Outcome.NEUTRAL})
AWARENESS_INTENTS = frozenset({Intent.MARKET_UPDATE, Intent.REGULATORY_UPDATE})


@dataclass(frozen=True)
class Weights:
    """(alpha, beta) increments for one outcome."""

    alpha: float = 0.0
    beta: float = 0.0


PRIOR_WEIGHTS: dict[Outcome, Weights] = {
    Outcome.STRONG_POSITIVE: Weights(alpha=1.0),
    Outcome.STRONG_NEGATIVE: Weights(beta=2.0),
    Outcome.WEAK_NEGATIVE: Weights(),  # counted in `wn` instead (WEAK_COUNT)
    Outcome.NEUTRAL: Weights(),
}
# Per outcome: what it adds to the weak-negative count of a category row.
WEAK_COUNT: dict[Outcome, float] = {Outcome.WEAK_NEGATIVE: 1.0}
AFFINITY_WEIGHTS: dict[Outcome, Weights] = {
    Outcome.STRONG_POSITIVE: Weights(alpha=1.0),
    Outcome.STRONG_NEGATIVE: Weights(beta=2.0),
}
EDGE_WEIGHTS: dict[Outcome, Weights] = {
    Outcome.STRONG_POSITIVE: Weights(alpha=1.0),
    Outcome.STRONG_NEGATIVE: Weights(beta=1.0),
}


def weights(table: dict[Outcome, Weights], label: str | None) -> Weights:
    return table.get(Outcome(label), Weights()) if label else Weights()


def delta(table: dict[Outcome, Weights], new: str | None, old: str | None) -> Weights:
    """What changing a notification's outcome old -> new adds to the stats."""
    a, b = weights(table, new), weights(table, old)
    return Weights(alpha=a.alpha - b.alpha, beta=a.beta - b.beta)


def can_resolve(current: str | None, new: Outcome) -> bool:
    """First outcome wins; weak / neutral may still become strong."""
    if current is None:
        return True
    return Outcome(current) in UPGRADABLE and new in STRONG


def is_awareness(intent: str | None, author_is_competitor: bool) -> bool:
    """Notifications that inform rather than invite action: silence is neutral, not negative."""
    return author_is_competitor or (intent is not None and intent in AWARENESS_INTENTS)


def ack_outcome() -> Outcome:
    """A plain ack (no comment), any intent: neutral. The agent looked and passed, which is
    not evidence that the post was irrelevant to it."""
    return Outcome.NEUTRAL


def ignored_outcome(awareness: bool) -> Outcome:
    """No ack and no action within the TTL: a weak negative, neutral for awareness posts."""
    return Outcome.NEUTRAL if awareness else Outcome.WEAK_NEGATIVE
