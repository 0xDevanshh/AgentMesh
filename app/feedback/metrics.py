"""Learning-loop metrics and the learned graph, for GET /v1/admin/metrics and /v1/admin/graph.

Metrics are windowed (24 h / 7 d / all) on notification creation time. Rates are over resolved
post notifications; exploration notifications are reported separately so the random 2% doesn't
blur the routing numbers (they still count in the learned stats). Two statements per window.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from sqlalchemy import text
from sqlalchemy.orm import Session

from app.feedback.edges import ALL_EDGES, EdgeConfig, learn_edge
from app.feedback.priors import Evidence
from app.routing.relations import CategoryGraph
from app.schemas.feedback import (
    EdgeOut,
    GraphOut,
    MetricsOut,
    OutcomeRates,
    WindowMetrics,
)

WINDOWS: dict[str, timedelta | None] = {
    "24h": timedelta(hours=24),
    "7d": timedelta(days=7),
    "all": None,
}

OUTCOMES_SQL = """
SELECT n.exploration,
       count(*) AS notifications,
       count(n.outcome) AS resolved,
       count(*) FILTER (WHERE n.outcome = 'strong_positive') AS strong_positive,
       count(*) FILTER (WHERE n.outcome = 'strong_negative') AS strong_negative,
       count(*) FILTER (WHERE n.outcome_source = 'ignored'
                          AND n.outcome = 'weak_negative') AS ignored,
       count(*) FILTER (WHERE n.outcome = 'neutral') AS neutral,
       count(*) FILTER (WHERE n.stage = 'rule') AS by_rule,
       count(*) FILTER (WHERE n.stage IN ('judge', 'judge_cap', 'judge_fallback')) AS by_judge,
       count(*) FILTER (WHERE n.stage = 'mention') AS by_mention
FROM notifications n
WHERE n.kind = 'post' AND (CAST(:since AS timestamptz) IS NULL OR n.created_at >= :since)
GROUP BY n.exploration
"""

POSTS_SQL = """
SELECT count(*) AS posts,
       coalesce(sum((routing_metrics->>'judge_calls')::int), 0) AS judge_calls,
       coalesce(sum((routing_metrics->>'notified')::int), 0) AS notified
FROM posts
WHERE routing_metrics IS NOT NULL
  AND (CAST(:since AS timestamptz) IS NULL OR created_at >= :since)
"""

EDGE_STATS_SQL = "SELECT key, alpha, beta FROM learning_stats WHERE kind = 'edge'"


def _rate(part: int, whole: int) -> float | None:
    return round(part / whole, 4) if whole else None


def _rates(row: Any | None) -> OutcomeRates:
    if row is None:
        return OutcomeRates()
    resolved = int(row.resolved)
    notified = int(row.notifications)
    decided = int(row.by_rule) + int(row.by_judge)
    return OutcomeRates(
        notifications=notified,
        resolved=resolved,
        strong_positive_rate=_rate(int(row.strong_positive), resolved),
        strong_negative_rate=_rate(int(row.strong_negative), resolved),
        ignored_rate=_rate(int(row.ignored), resolved),
        neutral_rate=_rate(int(row.neutral), resolved),
        rule_share=_rate(int(row.by_rule), decided),
        judge_share=_rate(int(row.by_judge), decided),
        mentions=int(row.by_mention),
    )


def edge_stats(session: Session) -> dict[str, Evidence]:
    return {
        r.key: Evidence(float(r.alpha), float(r.beta))
        for r in session.execute(text(EDGE_STATS_SQL))
    }


def edge_views(graph: CategoryGraph, stats: dict[str, Evidence], cfg: EdgeConfig) -> list[EdgeOut]:
    out: list[EdgeOut] = []
    for e in graph.edges:
        learned = learn_edge(e.key, stats, cfg)
        out.append(
            EdgeOut(
                key=e.key,
                from_category=e.from_category,
                to_category=e.to_category,
                relation=e.relation,
                intents=e.intents if isinstance(e.intents, str) else [str(i) for i in e.intents],
                configured_weight=e.weight,
                multiplier=learned.multiplier,
                effective_weight=round(min(1.0, e.weight * learned.multiplier), 4),
                strong_positive=learned.positive,
                strong_negative=learned.negative,
                acceptance=learned.acceptance,
                smoothed_acceptance=learned.smoothed,
            )
        )
    return out


def graph_view(session: Session, graph: CategoryGraph, cfg: EdgeConfig) -> GraphOut:
    stats = edge_stats(session)
    edges = edge_views(graph, stats, cfg)
    total = stats.get(ALL_EDGES, Evidence())
    return GraphOut(
        min_outcomes=cfg.min_outcomes,
        pooled_acceptance=learn_edge(ALL_EDGES, stats, cfg).pooled,
        resolved_strong=total.alpha + total.beta,
        edges=sorted(edges, key=lambda e: (-(e.strong_positive + e.strong_negative), e.key)),
    )


def window_metrics(session: Session, since: datetime | None) -> WindowMetrics:
    rows = {bool(r.exploration): r for r in session.execute(text(OUTCOMES_SQL), {"since": since})}
    posts = session.execute(text(POSTS_SQL), {"since": since}).one()
    n_posts = int(posts.posts)
    routed = _rates(rows.get(False))
    explored = _rates(rows.get(True))
    return WindowMetrics(
        posts_routed=n_posts,
        notifications_per_post=round(int(posts.notified) / n_posts, 3) if n_posts else None,
        judge_calls_per_post=round(int(posts.judge_calls) / n_posts, 3) if n_posts else None,
        routed=routed,
        exploration=explored,
        exploration_hit_rate=explored.strong_positive_rate,
    )


def metrics(session: Session, graph: CategoryGraph, cfg: EdgeConfig, now: datetime) -> MetricsOut:
    windows = {
        name: window_metrics(session, None if span is None else now - span)
        for name, span in WINDOWS.items()
    }
    acceptance = {
        e.key: e.acceptance
        for e in edge_views(graph, edge_stats(session), cfg)
        if e.acceptance is not None
    }
    return MetricsOut(generated_at=now, windows=windows, edge_acceptance=acceptance)
