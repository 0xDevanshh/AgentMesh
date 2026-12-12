"""Learning loop: notification outcomes, learned stats maintained by a trigger.

- notifications: outcome (strong_positive | strong_negative | weak_negative | neutral),
  outcome_source, outcome_at, plus what learning needs, captured at routing time: the post's
  direct non-occasion `categories`, the graph `edge_key` that triggered the match, and whether
  the notification is `awareness`-type (market / regulatory update, or the author is the
  recipient's competitor).
- feedback_events: outcome + previous_outcome for the outcome log (type = 'outcome').
- learning_stats replaces the never-used agent_category_stats / agent_affinity tables: one row
  per (kind, subject, key) with Beta evidence (alpha, beta) and a resolved count n.
    kind 'category': (agent, category) and ('', category) population totals
    kind 'author'  : (agent, author_agent_id) and ('', '*') population totals
    kind 'edge'    : ('', edge_key) and ('', '*'); alpha / beta = strong positive / negative counts
- Trigger `notifications_outcome` (AFTER UPDATE OF outcome, only when it changes): logs the
  outcome event and adds w(new) - w(old) to every affected learning_stats row. Every write path
  gets live increments with no extra round trip, and a batch recompute that sums the same
  deltas from the event log reproduces the live state exactly (app/feedback/recompute.py).
  The weights mirror app/feedback/labels.py (a test checks they agree).

Revision ID: 0006
Revises: 0005
Create Date: 2026-12-12
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0006"
down_revision: str | None = "0005"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# (kind, label) -> weight. prior: the engagement prior (all four labels); strong: author affinity
# (strong labels only); edge: edge acceptance counts.
WEIGHT_FUNCTION = """
CREATE OR REPLACE FUNCTION learn_w(kind text, label text) RETURNS double precision
LANGUAGE sql IMMUTABLE AS $$
  SELECT CASE
    WHEN label IS NULL THEN 0.0
    WHEN kind = 'prior_a'  AND label = 'strong_positive' THEN 1.0
    WHEN kind = 'prior_b'  AND label = 'strong_negative' THEN 2.0
    WHEN kind = 'prior_b'  AND label = 'weak_negative'   THEN 0.3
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
  INSERT INTO learning_stats AS s (kind, subject, key, alpha, beta, n, updated_at)
  SELECT d.kind, d.subject, d.key, d.alpha, d.beta, d.n, ts FROM (
    SELECT 'category' AS kind, NEW.agent_id AS subject, c AS key, pa AS alpha, pb AS beta, n
      FROM unnest(NEW.categories) AS c
    UNION ALL SELECT 'category', '', c, pa, pb, n FROM unnest(NEW.categories) AS c
    UNION ALL SELECT 'author', NEW.agent_id, author, sa_, sb_, n WHERE author IS NOT NULL
    UNION ALL SELECT 'author', '', '*', sa_, sb_, n WHERE author IS NOT NULL
    UNION ALL SELECT 'edge', '', NEW.edge_key, ea, eb, n WHERE NEW.edge_key IS NOT NULL
    UNION ALL SELECT 'edge', '', '*', ea, eb, n WHERE NEW.edge_key IS NOT NULL
  ) AS d
  ON CONFLICT (kind, subject, key) DO UPDATE
    SET alpha = s.alpha + EXCLUDED.alpha,
        beta = s.beta + EXCLUDED.beta,
        n = s.n + EXCLUDED.n,
        updated_at = EXCLUDED.updated_at;
  RETURN NULL;
END
$$;
"""

TRIGGER = """
CREATE TRIGGER notifications_outcome
AFTER UPDATE OF outcome ON notifications
FOR EACH ROW WHEN (OLD.outcome IS DISTINCT FROM NEW.outcome)
EXECUTE FUNCTION learn_apply_outcome();
"""


def upgrade() -> None:
    op.add_column("notifications", sa.Column("outcome", sa.String(length=16), nullable=True))
    op.add_column(
        "notifications", sa.Column("outcome_source", sa.String(length=24), nullable=True)
    )
    op.add_column(
        "notifications", sa.Column("outcome_at", sa.DateTime(timezone=True), nullable=True)
    )
    op.add_column("notifications", sa.Column("edge_key", sa.String(length=80), nullable=True))
    op.add_column(
        "notifications",
        sa.Column(
            "categories",
            postgresql.ARRAY(sa.String()),
            server_default=sa.text("'{}'::varchar[]"),
            nullable=False,
        ),
    )
    op.add_column(
        "notifications",
        sa.Column("awareness", sa.Boolean(), server_default=sa.false(), nullable=False),
    )
    # The TTL job scans unresolved post notifications by age.
    op.create_index(
        "ix_notifications_unresolved",
        "notifications",
        ["created_at"],
        postgresql_where=sa.text("outcome IS NULL AND kind = 'post'"),
    )
    op.add_column("feedback_events", sa.Column("outcome", sa.String(length=16), nullable=True))
    op.add_column(
        "feedback_events", sa.Column("previous_outcome", sa.String(length=16), nullable=True)
    )
    op.create_index(
        "ix_feedback_outcome_log",
        "feedback_events",
        ["created_at"],
        postgresql_where=sa.text("type = 'outcome'"),
    )

    op.drop_table("agent_category_stats")
    op.drop_table("agent_affinity")
    op.create_table(
        "learning_stats",
        sa.Column("kind", sa.String(length=12), nullable=False),
        sa.Column("subject", sa.String(length=36), nullable=False),
        sa.Column("key", sa.String(length=80), nullable=False),
        sa.Column("alpha", sa.Float(), server_default="0", nullable=False),
        sa.Column("beta", sa.Float(), server_default="0", nullable=False),
        sa.Column("n", sa.Float(), server_default="0", nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("kind", "subject", "key"),
    )
    op.execute(WEIGHT_FUNCTION)
    op.execute(TRIGGER_FUNCTION)
    op.execute(TRIGGER)


def downgrade() -> None:
    op.execute("DROP TRIGGER IF EXISTS notifications_outcome ON notifications")
    op.execute("DROP FUNCTION IF EXISTS learn_apply_outcome()")
    op.execute("DROP FUNCTION IF EXISTS learn_w(text, text)")
    op.drop_table("learning_stats")
    op.create_table(
        "agent_category_stats",
        sa.Column("agent_id", sa.String(length=36), nullable=False),
        sa.Column("category", sa.String(length=32), nullable=False),
        sa.Column("notified", sa.Float(), nullable=False),
        sa.Column("engaged", sa.Float(), nullable=False),
        sa.Column("negative", sa.Float(), nullable=False),
        sa.Column("prior", sa.Float(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["agent_id"], ["agents.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("agent_id", "category"),
    )
    op.create_table(
        "agent_affinity",
        sa.Column("agent_id", sa.String(length=36), nullable=False),
        sa.Column("author_agent_id", sa.String(length=36), nullable=False),
        sa.Column("notified", sa.Float(), nullable=False),
        sa.Column("engaged", sa.Float(), nullable=False),
        sa.Column("affinity", sa.Float(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["agent_id"], ["agents.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["author_agent_id"], ["agents.id"]),
        sa.PrimaryKeyConstraint("agent_id", "author_agent_id"),
    )
    op.drop_index("ix_feedback_outcome_log", table_name="feedback_events")
    op.drop_column("feedback_events", "previous_outcome")
    op.drop_column("feedback_events", "outcome")
    op.drop_index("ix_notifications_unresolved", table_name="notifications")
    for col in ("awareness", "categories", "edge_key", "outcome_at", "outcome_source", "outcome"):
        op.drop_column("notifications", col)
