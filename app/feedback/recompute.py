"""Periodic feedback maintenance: TTL outcomes, batch recompute with decay, threshold offsets.

Live state: the `notifications_outcome` trigger adds each outcome change to `learning_stats` the
moment it happens (migration 0006). This module is the batch side, run every
`FEEDBACK_INTERVAL_SECONDS` by the scheduler and on demand by the admin API:

1. `resolve_ignored`: post notifications still unresolved after the TTL become weak negatives
   ("ignored"), or neutral when they were awareness-type. The trigger learns from them.
2. `recompute_stats`: rebuild `learning_stats` from the outcome log with exponential decay,
   weight 0.5 ** (age / half_life), times the notification's `learn_weight` (same-org 0,
   low-reputation recipient 0.5; fixed at routing time, as in the trigger). The outcome log's
   end state per notification (the last `outcome` event) is what `notifications.outcome` /
   `outcome_at` hold, so the rebuild reads those: the same `learn_w` weights as the trigger,
   summed per (kind, subject, key). With no decay the rebuild equals the live increments
   exactly (tests/unit/feedback/test_recompute.py).
3. `recompute_offsets`: per-agent threshold offsets from the last 30 days (calibration.py).

Each step is one to three statements, all in one transaction; an advisory lock keeps two
processes from rebuilding at once.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta

from sqlalchemy import Float as SAFloat
from sqlalchemy import String as SAString
from sqlalchemy import bindparam, column, text, update, values
from sqlalchemy.orm import Session

from app.config import Settings
from app.db.models import AgentProfile
from app.enums import Outcome, OutcomeSource
from app.feedback.calibration import OffsetConfig, threshold_offset
from app.feedback.events import resolve_ignored as resolve_ignored_stmt

log = logging.getLogger(__name__)

LOCK_KEY = 7_000_007  # pg_advisory_xact_lock id for the rebuild

# Every learning_stats row a resolved notification contributes to: mirrors the trigger.
REBUILD_SQL = """
WITH resolved AS (
  SELECT n.agent_id, n.categories, n.edge_key, p.author_agent_id AS author, n.outcome,
         n.learn_weight AS lw,
         CASE WHEN CAST(:half_life_days AS double precision) IS NULL THEN 1.0
              ELSE power(0.5, GREATEST(0, EXTRACT(EPOCH FROM (CAST(:now AS timestamptz)
                     - n.outcome_at))) / (CAST(:half_life_days AS double precision) * 86400))
         END AS f
  FROM notifications n JOIN posts p ON p.id = n.post_id
  WHERE n.outcome IS NOT NULL AND n.kind = 'post'
), parts AS (
  SELECT 'category' AS kind, r.agent_id AS subject, c AS key,
         learn_w('prior_a', r.outcome) * r.f * r.lw AS alpha,
         learn_w('prior_b', r.outcome) * r.f * r.lw AS beta,
         learn_w('prior_w', r.outcome) * r.f * r.lw AS wn, r.f AS n
    FROM resolved r, unnest(r.categories) AS c
  UNION ALL SELECT 'category', '', c, learn_w('prior_a', r.outcome) * r.f * r.lw,
         learn_w('prior_b', r.outcome) * r.f * r.lw, learn_w('prior_w', r.outcome) * r.f * r.lw, r.f
    FROM resolved r, unnest(r.categories) AS c
  UNION ALL SELECT 'author', r.agent_id, r.author, learn_w('strong_a', r.outcome) * r.f * r.lw,
         learn_w('strong_b', r.outcome) * r.f * r.lw, 0.0, r.f FROM resolved r
  UNION ALL SELECT 'author', '', '*', learn_w('strong_a', r.outcome) * r.f * r.lw,
         learn_w('strong_b', r.outcome) * r.f * r.lw, 0.0, r.f FROM resolved r
  UNION ALL SELECT 'edge', '', r.edge_key, learn_w('edge_a', r.outcome) * r.f * r.lw,
         learn_w('edge_b', r.outcome) * r.f * r.lw, 0.0, r.f
    FROM resolved r WHERE r.edge_key IS NOT NULL
  UNION ALL SELECT 'edge', '', '*', learn_w('edge_a', r.outcome) * r.f * r.lw,
         learn_w('edge_b', r.outcome) * r.f * r.lw, 0.0, r.f
    FROM resolved r WHERE r.edge_key IS NOT NULL
)
INSERT INTO learning_stats (kind, subject, key, alpha, beta, wn, n, updated_at)
SELECT kind, subject, key, sum(alpha), sum(beta), sum(wn), sum(n), CAST(:now AS timestamptz)
FROM parts
GROUP BY kind, subject, key
"""

OFFSET_COUNTS_SQL = """
SELECT ap.agent_id,
       count(n.id) AS resolved,
       count(n.id) FILTER (WHERE n.outcome = :neg) AS negative,
       count(n.id) FILTER (WHERE n.outcome_source = :commented) AS commented,
       ap.threshold_offset AS current
FROM agent_profiles ap
LEFT JOIN notifications n
  ON n.agent_id = ap.agent_id AND n.kind = 'post' AND n.outcome IS NOT NULL
 AND n.outcome_at >= :since
GROUP BY ap.agent_id, ap.threshold_offset
"""


@dataclass(frozen=True)
class MaintenanceReport:
    ignored: int
    stats_rows: int
    offsets_changed: int
    half_life_days: float | None


def resolve_ignored(session: Session, now: datetime, ttl: timedelta) -> int:
    """TTL step: one UPDATE (the trigger learns from each row it resolves)."""
    result = session.execute(resolve_ignored_stmt(now, ttl))
    return int(getattr(result, "rowcount", 0) or 0)


def recompute_stats(session: Session, now: datetime, half_life_days: float | None) -> int:
    """Rebuild learning_stats with decay (None = no decay). Returns the number of rows."""
    session.execute(text("SELECT pg_advisory_xact_lock(:k)"), {"k": LOCK_KEY})
    session.execute(text("DELETE FROM learning_stats"))
    session.execute(
        text(REBUILD_SQL).bindparams(bindparam("half_life_days", type_=SAFloat), bindparam("now")),
        {"half_life_days": half_life_days, "now": now},
    )
    count = session.execute(text("SELECT count(*) FROM learning_stats")).scalar_one()
    return int(count)  # 4 statements in one transaction; this runs every few minutes at most


def recompute_offsets(session: Session, now: datetime, cfg: OffsetConfig) -> int:
    """Per-agent threshold offsets from the last `cfg.window_days`. Returns how many changed."""
    rows = session.execute(
        text(OFFSET_COUNTS_SQL),
        {
            "neg": Outcome.STRONG_NEGATIVE.value,
            "commented": OutcomeSource.COMMENTED.value,
            "since": now - timedelta(days=cfg.window_days),
        },
    ).all()
    changed = [
        (r.agent_id, new)
        for r in rows
        if abs(
            (new := threshold_offset(int(r.resolved), int(r.negative), int(r.commented), cfg))
            - float(r.current or 0.0)
        )
        > 1e-9
    ]
    if changed:
        v = values(column("aid", SAString), column("off", SAFloat), name="offs").data(changed)
        session.execute(
            update(AgentProfile)
            .where(AgentProfile.agent_id == v.c.aid)
            .values(threshold_offset=v.c.off)
            .execution_options(synchronize_session=False)
        )
    return len(changed)


def offset_config(settings: Settings) -> OffsetConfig:
    return OffsetConfig(
        window_days=settings.offset_window_days, min_outcomes=settings.offset_min_outcomes
    )


class FeedbackMaintenance:
    """Runs the three steps in one transaction, then invalidates the routing catalog cache
    (threshold offsets live in agent profiles, which the catalog caches)."""

    def __init__(
        self,
        session_factory: Callable[[], Session],
        settings: Settings,
        on_change: Callable[[], None] | None = None,
    ) -> None:
        self._session_factory = session_factory
        self._settings = settings
        self._on_change = on_change

    def run(self, now: datetime, *, decay: bool = True) -> MaintenanceReport:
        half_life = self._settings.learn_half_life_days if decay else None
        with self._session_factory() as session:
            ignored = resolve_ignored(
                session, now, timedelta(hours=self._settings.outcome_ttl_hours)
            )
            stats_rows = recompute_stats(session, now, half_life)
            offsets = recompute_offsets(session, now, offset_config(self._settings))
            session.commit()
        if offsets and self._on_change is not None:
            self._on_change()
        log.info(
            "feedback maintenance: %d ignored, %d stats rows, %d offsets changed",
            ignored,
            stats_rows,
            offsets,
        )
        return MaintenanceReport(ignored, stats_rows, offsets, half_life)
