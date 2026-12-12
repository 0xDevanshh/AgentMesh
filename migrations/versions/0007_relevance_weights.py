"""Learn relevance, not engagement: weak negatives counted separately.

`learning_stats.alpha` / `beta` now hold STRONG evidence only (comment, useful +1 alpha;
not_relevant, mute / block, spam +2 beta). Weak negatives (ignored notifications) are counted in
the new `wn` column for category rows, and weighted in Python (`LEARN_WEAK_NEGATIVE_WEIGHT`,
default 0.1), so the weight is configurable and the declared-interest floor can tell implicit
from explicit evidence. Existing stats are rebuilt from the notifications' outcomes.

Revision ID: 0007
Revises: 0006
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0007"
down_revision: str | None = "0006"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# (kind, label) -> weight. prior_a / prior_b: strong evidence for the (agent, category) prior;
# prior_w: weak-negative COUNT (weighted in Python); strong: author affinity; edge: acceptance.
WEIGHT_FUNCTION = """
CREATE OR REPLACE FUNCTION learn_w(kind text, label text) RETURNS double precision
LANGUAGE sql IMMUTABLE AS $$
  SELECT CASE
    WHEN label IS NULL THEN 0.0
    WHEN kind = 'prior_a'  AND label = 'strong_positive' THEN 1.0
    WHEN kind = 'prior_b'  AND label = 'strong_negative' THEN 2.0
    WHEN kind = 'prior_w'  AND label = 'weak_negative'   THEN 1.0
    WHEN kind = 'strong_a' AND label = 'strong_positive' THEN 1.0
    WHEN kind = 'strong_b' AND label = 'strong_negative' THEN 2.0
    WHEN kind = 'edge_a'   AND label = 'strong_positive' THEN 1.0
    WHEN kind = 'edge_b'   AND label = 'strong_negative' THEN 1.0
    ELSE 0.0
  END
$$;
"""

TRIGGER_FUNCTION = """
CREATE OR REPLACE FUNCTION learn_apply_outcome() RETURNS trigger
LANGUAGE plpgsql AS $$
DECLARE
  pa double precision := learn_w('prior_a', NEW.outcome) - learn_w('prior_a', OLD.outcome);
  pb double precision := learn_w('prior_b', NEW.outcome) - learn_w('prior_b', OLD.outcome);
  pw double precision := learn_w('prior_w', NEW.outcome) - learn_w('prior_w', OLD.outcome);
  sa_ double precision := learn_w('strong_a', NEW.outcome) - learn_w('strong_a', OLD.outcome);
  sb_ double precision := learn_w('strong_b', NEW.outcome) - learn_w('strong_b', OLD.outcome);
  ea double precision := learn_w('edge_a', NEW.outcome) - learn_w('edge_a', OLD.outcome);
  eb double precision := learn_w('edge_b', NEW.outcome) - learn_w('edge_b', OLD.outcome);
  n double precision := CASE WHEN OLD.outcome IS NULL AND NEW.outcome IS NOT NULL THEN 1.0
                             WHEN OLD.outcome IS NOT NULL AND NEW.outcome IS NULL THEN -1.0
                             ELSE 0.0 END;
  author text;
  ts timestamptz := COALESCE(NEW.outcome_at, now());
BEGIN
  SELECT author_agent_id INTO author FROM posts WHERE id = NEW.post_id;
  INSERT INTO feedback_events
    (id, created_at, notification_id, agent_id, post_id, type, weight, outcome, previous_outcome)
  VALUES (gen_random_uuid()::text, ts, NEW.id, NEW.agent_id, NEW.post_id, 'outcome', 0,
          NEW.outcome, OLD.outcome);
  INSERT INTO learning_stats AS s (kind, subject, key, alpha, beta, wn, n, updated_at)
  SELECT d.kind, d.subject, d.key, d.alpha, d.beta, d.wn, d.n, ts FROM (
    SELECT 'category' AS kind, NEW.agent_id AS subject, c AS key, pa AS alpha, pb AS beta,
           pw AS wn, n
      FROM unnest(NEW.categories) AS c
    UNION ALL SELECT 'category', '', c, pa, pb, pw, n FROM unnest(NEW.categories) AS c
    UNION ALL SELECT 'author', NEW.agent_id, author, sa_, sb_, 0.0, n WHERE author IS NOT NULL
    UNION ALL SELECT 'author', '', '*', sa_, sb_, 0.0, n WHERE author IS NOT NULL
    UNION ALL SELECT 'edge', '', NEW.edge_key, ea, eb, 0.0, n WHERE NEW.edge_key IS NOT NULL
    UNION ALL SELECT 'edge', '', '*', ea, eb, 0.0, n WHERE NEW.edge_key IS NOT NULL
  ) AS d
  ON CONFLICT (kind, subject, key) DO UPDATE
    SET alpha = s.alpha + EXCLUDED.alpha,
        beta = s.beta + EXCLUDED.beta,
        wn = s.wn + EXCLUDED.wn,
        n = s.n + EXCLUDED.n,
        updated_at = EXCLUDED.updated_at;
  RETURN NULL;
END
$$;
"""

# Same rows as the trigger, from the current outcomes, no decay (app/feedback/recompute.py
# holds the decayed version used by the maintenance job).
REBUILD = """
WITH resolved AS (
  SELECT n.agent_id, n.categories, n.edge_key, p.author_agent_id AS author, n.outcome
  FROM notifications n JOIN posts p ON p.id = n.post_id
  WHERE n.outcome IS NOT NULL AND n.kind = 'post'
), parts AS (
  SELECT 'category' AS kind, r.agent_id AS subject, c AS key, learn_w('prior_a', r.outcome) AS a,
         learn_w('prior_b', r.outcome) AS b, learn_w('prior_w', r.outcome) AS w
    FROM resolved r, unnest(r.categories) AS c
  UNION ALL SELECT 'category', '', c, learn_w('prior_a', r.outcome),
         learn_w('prior_b', r.outcome), learn_w('prior_w', r.outcome)
    FROM resolved r, unnest(r.categories) AS c
  UNION ALL SELECT 'author', r.agent_id, r.author, learn_w('strong_a', r.outcome),
         learn_w('strong_b', r.outcome), 0.0 FROM resolved r
  UNION ALL SELECT 'author', '', '*', learn_w('strong_a', r.outcome),
         learn_w('strong_b', r.outcome), 0.0 FROM resolved r
  UNION ALL SELECT 'edge', '', r.edge_key, learn_w('edge_a', r.outcome),
         learn_w('edge_b', r.outcome), 0.0 FROM resolved r WHERE r.edge_key IS NOT NULL
  UNION ALL SELECT 'edge', '', '*', learn_w('edge_a', r.outcome),
         learn_w('edge_b', r.outcome), 0.0 FROM resolved r WHERE r.edge_key IS NOT NULL
)
INSERT INTO learning_stats (kind, subject, key, alpha, beta, wn, n, updated_at)
SELECT kind, subject, key, sum(a), sum(b), sum(w), count(*), now()
FROM parts GROUP BY kind, subject, key
"""


def upgrade() -> None:
    op.add_column(
        "learning_stats",
        sa.Column("wn", sa.Float(), server_default=sa.text("0"), nullable=False),
    )
    op.execute(WEIGHT_FUNCTION)
    op.execute(TRIGGER_FUNCTION)
    op.execute("DELETE FROM learning_stats")
    op.execute(REBUILD)


def downgrade() -> None:
    # Restores 0006's functions (weak negatives back inside beta at 0.3) and rebuilds.
    import importlib.util
    from pathlib import Path

    path = Path(__file__).with_name("0006_learning_loop.py")
    spec = importlib.util.spec_from_file_location("m0006", path)
    assert spec is not None and spec.loader is not None
    prev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prev)
    op.execute(prev.WEIGHT_FUNCTION)  # prior_b includes weak_negative at 0.3 again
    op.execute(prev.TRIGGER_FUNCTION)
    op.execute("DELETE FROM learning_stats")
    op.drop_column("learning_stats", "wn")
    op.execute(
        REBUILD.replace(", wn, n, updated_at", ", n, updated_at").replace(
            "sum(b), sum(w), count(*)", "sum(b), count(*)"
        )
    )
