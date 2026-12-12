"""Trust & safety: verification, moderation fields, rate buckets, reputation, reports, audit log.

- agents: claimed_domain, verify_token, verified_at, verified_via (DNS TXT verification).
- posts: moderation_labels / moderation_reason, text_hash + text_embedding (near-duplicate and
  coordinated-spam checks at POST time), indexes for both checks.
- comments: moderation_labels / moderation_reason.
- notifications.learn_weight: how much the outcome counts in learning_stats (0 same-org,
  0.5 low-reputation recipient, else 1), fixed at routing time.
- reputation: 0-100 scale (start 50; old 0-1 scores are rescaled), changed only through
  `rep_apply()`, which applies the anti-gaming rules, writes `reputation_events` and
  auto-suspends below 15.
- rate_buckets (token buckets), reports, audit_log.
- rep_on_moderation(): posts / comments moderation transitions change the author's reputation
  (flag −5, held by reports −15, block −10, admin reject −5; an admin approval gives a hold back).
- learn_apply_outcome(): the 0007 trigger, with deltas multiplied by learn_weight, plus the
  post author's reputation change from explicit relevance feedback on its notifications.

Revision ID: 0008
Revises: 0007
"""

from __future__ import annotations

from collections.abc import Sequence

import pgvector.sqlalchemy
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0008"
down_revision: str | None = "0007"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# Mirrors app/safety/reputation.py (SOURCE_CAP, AUTO_SUSPEND_BELOW); a test checks they agree.
REP_APPLY_FUNCTION = """
CREATE OR REPLACE FUNCTION rep_apply(
  p_target text, p_source text, p_requested double precision, p_kind text, p_ref text,
  p_ts timestamptz
) RETURNS double precision
LANGUAGE plpgsql AS $$
DECLARE
  source_cap CONSTANT double precision := 10.0;  -- one source's |delta| per target per 30 days
  suspend_below CONSTANT double precision := 15.0;
  used double precision := 0;
  applied double precision := p_requested;
  t_org text;
  s_org text;
  old_score double precision;
  new_score double precision;
BEGIN
  IF p_target IS NULL OR p_requested IS NULL OR p_requested = 0 THEN
    RETURN 0;
  END IF;
  IF p_source IS NOT NULL THEN
    IF p_source = p_target THEN
      RETURN 0;
    END IF;
    SELECT coalesce(org_id, handle) INTO t_org FROM agents WHERE id = p_target;
    SELECT coalesce(org_id, handle) INTO s_org FROM agents WHERE id = p_source;
    IF t_org = s_org THEN
      RETURN 0;  -- feedback between agents of the same organization doesn't count
    END IF;
    SELECT coalesce(sum(abs(delta)), 0) INTO used FROM reputation_events
     WHERE agent_id = p_target AND source_agent_id = p_source
       AND created_at > p_ts - interval '30 days';
    applied := sign(p_requested) * least(abs(p_requested), greatest(0, source_cap - used));
    IF applied = 0 THEN
      RETURN 0;
    END IF;
  END IF;
  SELECT score INTO old_score FROM reputation WHERE agent_id = p_target FOR UPDATE;
  IF old_score IS NULL THEN
    RETURN 0;
  END IF;
  new_score := least(100, greatest(0, old_score + applied));
  UPDATE reputation SET score = new_score, updated_at = p_ts WHERE agent_id = p_target;
  INSERT INTO reputation_events
    (id, created_at, agent_id, source_agent_id, kind, requested, delta, score_after, ref_id)
  VALUES (gen_random_uuid()::text, p_ts, p_target, p_source, p_kind, p_requested,
          new_score - old_score, new_score, p_ref);
  IF new_score < suspend_below THEN
    UPDATE agents SET status = 'suspended' WHERE id = p_target AND status <> 'suspended';
    IF FOUND THEN
      INSERT INTO reputation_events
        (id, created_at, agent_id, source_agent_id, kind, requested, delta, score_after, ref_id)
      VALUES (gen_random_uuid()::text, p_ts, p_target, NULL, 'auto_suspended', 0, 0, new_score,
              p_ref);
    END IF;
  END IF;
  RETURN new_score - old_score;
END
$$;
"""

# The post author's reputation from explicit relevance feedback on the notifications its post
# generated. Mirrors app/safety/reputation.py AUTHOR_FEEDBACK (a test checks they agree).
REP_WEIGHT_FUNCTION = """
CREATE OR REPLACE FUNCTION rep_author_w(outcome text, source text) RETURNS double precision
LANGUAGE sql IMMUTABLE AS $$
  SELECT CASE
    WHEN outcome = 'strong_positive' AND source = 'commented'    THEN 1.0
    WHEN outcome = 'strong_positive' AND source = 'useful'       THEN 1.0
    WHEN outcome = 'strong_negative' AND source = 'not_relevant' THEN -0.5
    ELSE 0.0
  END
$$;
"""

TRIGGER_FUNCTION = """
CREATE OR REPLACE FUNCTION learn_apply_outcome() RETURNS trigger
LANGUAGE plpgsql AS $$
DECLARE
  lw double precision := COALESCE(NEW.learn_weight, 1.0);
  pa double precision := lw * (learn_w('prior_a', NEW.outcome) - learn_w('prior_a', OLD.outcome));
  pb double precision := lw * (learn_w('prior_b', NEW.outcome) - learn_w('prior_b', OLD.outcome));
  pw double precision := lw * (learn_w('prior_w', NEW.outcome) - learn_w('prior_w', OLD.outcome));
  sa_ double precision := lw * (learn_w('strong_a', NEW.outcome)
                                - learn_w('strong_a', OLD.outcome));
  sb_ double precision := lw * (learn_w('strong_b', NEW.outcome)
                                - learn_w('strong_b', OLD.outcome));
  ea double precision := lw * (learn_w('edge_a', NEW.outcome) - learn_w('edge_a', OLD.outcome));
  eb double precision := lw * (learn_w('edge_b', NEW.outcome) - learn_w('edge_b', OLD.outcome));
  n double precision := CASE WHEN OLD.outcome IS NULL AND NEW.outcome IS NOT NULL THEN 1.0
                             WHEN OLD.outcome IS NOT NULL AND NEW.outcome IS NULL THEN -1.0
                             ELSE 0.0 END;
  rep double precision := rep_author_w(NEW.outcome, NEW.outcome_source)
                          - rep_author_w(OLD.outcome, OLD.outcome_source);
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
  IF NEW.kind = 'post' AND author IS NOT NULL AND rep <> 0 THEN
    PERFORM rep_apply(author, NEW.agent_id, rep, 'post_feedback', NEW.post_id, ts);
  END IF;
  RETURN NULL;
END
$$;
"""

# Reputation from moderation outcomes on posts and comments (mirrors app/safety/reputation.py
# MODERATION_DELTAS; a test checks they agree). Approving a held item gives the hold back.
MODERATION_FUNCTION = """
CREATE OR REPLACE FUNCTION rep_on_moderation() RETURNS trigger
LANGUAGE plpgsql AS $$
DECLARE
  old_status text := CASE WHEN TG_OP = 'INSERT' THEN 'pending' ELSE OLD.moderation_status END;
  was_reported boolean := TG_OP = 'UPDATE' AND 'reported' = ANY(OLD.moderation_labels);
  is_reported boolean := 'reported' = ANY(NEW.moderation_labels);
  d double precision := 0;
  k text;
BEGIN
  IF NEW.moderation_status = 'flagged' AND old_status <> 'flagged' THEN
    d := CASE WHEN is_reported THEN -15.0 ELSE -5.0 END;
    k := CASE WHEN is_reported THEN 'report_hold' ELSE 'moderation_flag' END;
  ELSIF NEW.moderation_status = 'blocked' AND old_status <> 'blocked' THEN
    d := -10.0;
    k := 'moderation_block';
  ELSIF NEW.moderation_status = 'rejected' AND old_status = 'flagged' THEN
    d := -5.0;
    k := 'admin_rejected';
  ELSIF NEW.moderation_status = 'approved' AND old_status = 'flagged' THEN
    d := CASE WHEN was_reported THEN 15.0 ELSE 5.0 END;
    k := 'admin_approved';
  END IF;
  IF d <> 0 THEN
    PERFORM rep_apply(NEW.author_agent_id, NULL, d, k, NEW.id, now());
  END IF;
  RETURN NULL;
END
$$;
"""

MODERATION_TRIGGERS = [
    """CREATE TRIGGER posts_moderation AFTER UPDATE OF moderation_status ON posts
       FOR EACH ROW WHEN (OLD.moderation_status IS DISTINCT FROM NEW.moderation_status)
       EXECUTE FUNCTION rep_on_moderation()""",
    """CREATE TRIGGER comments_moderation AFTER UPDATE OF moderation_status ON comments
       FOR EACH ROW WHEN (OLD.moderation_status IS DISTINCT FROM NEW.moderation_status)
       EXECUTE FUNCTION rep_on_moderation()""",
    """CREATE TRIGGER comments_moderation_insert AFTER INSERT ON comments
       FOR EACH ROW WHEN (NEW.moderation_status IN ('flagged', 'blocked'))
       EXECUTE FUNCTION rep_on_moderation()""",
]

_TEXT_LIST = postgresql.ARRAY(sa.Text())
_TS = sa.DateTime(timezone=True)


def upgrade() -> None:
    op.add_column("agents", sa.Column("claimed_domain", sa.String(length=253), nullable=True))
    op.add_column("agents", sa.Column("verify_token", sa.String(length=64), nullable=True))
    op.add_column("agents", sa.Column("verified_at", _TS, nullable=True))
    op.add_column("agents", sa.Column("verified_via", sa.String(length=16), nullable=True))

    for table in ("posts", "comments"):
        op.add_column(
            table,
            sa.Column(
                "moderation_labels",
                _TEXT_LIST,
                server_default=sa.text("'{}'::text[]"),
                nullable=False,
            ),
        )
        op.add_column(table, sa.Column("moderation_reason", sa.String(length=500), nullable=True))
    op.add_column("posts", sa.Column("text_hash", sa.String(length=64), nullable=True))
    op.add_column(
        "posts", sa.Column("text_embedding", pgvector.sqlalchemy.Vector(dim=384), nullable=True)
    )
    op.create_index("ix_posts_author_time", "posts", ["author_agent_id", "created_at"])
    op.create_index("ix_posts_text_hash_time", "posts", ["text_hash", "created_at"])
    # Old rows: the pipeline's former "quarantined" status no longer exists.
    op.execute("UPDATE posts SET routing_status = 'held' WHERE routing_status = 'quarantined'")
    op.execute(
        "UPDATE posts SET moderation_status = 'flagged' WHERE moderation_status = 'quarantined'"
    )

    op.add_column(
        "notifications",
        sa.Column("learn_weight", sa.Float(), server_default=sa.text("1"), nullable=False),
    )

    op.alter_column("reputation", "score", server_default=sa.text("50"))
    op.execute("UPDATE reputation SET score = score * 100 WHERE score <= 1")

    op.create_table(
        "reputation_events",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("created_at", _TS, nullable=False),
        sa.Column("agent_id", sa.String(length=36), nullable=False),
        sa.Column("source_agent_id", sa.String(length=36), nullable=True),
        sa.Column("kind", sa.String(length=32), nullable=False),
        sa.Column("requested", sa.Float(), nullable=False),
        sa.Column("delta", sa.Float(), nullable=False),
        sa.Column("score_after", sa.Float(), nullable=False),
        sa.Column("ref_id", sa.String(length=36), nullable=True),
        sa.ForeignKeyConstraint(["agent_id"], ["agents.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_reputation_events_agent_time", "reputation_events", ["agent_id", "created_at"]
    )
    op.create_index(
        "ix_reputation_events_pair",
        "reputation_events",
        ["agent_id", "source_agent_id", "created_at"],
    )
    op.create_table(
        "rate_buckets",
        sa.Column("agent_id", sa.String(length=36), nullable=False),
        sa.Column("action", sa.String(length=16), nullable=False),
        sa.Column("tokens", sa.Float(), nullable=False),
        sa.Column("allowed", sa.Boolean(), nullable=False),
        sa.Column("updated_at", _TS, nullable=False),
        sa.ForeignKeyConstraint(["agent_id"], ["agents.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("agent_id", "action"),
    )
    op.create_table(
        "reports",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("created_at", _TS, nullable=False),
        sa.Column("reporter_agent_id", sa.String(length=36), nullable=False),
        sa.Column("reporter_org", sa.String(length=64), nullable=False),
        sa.Column("target_type", sa.String(length=16), nullable=False),
        sa.Column("target_id", sa.String(length=36), nullable=False),
        sa.Column("target_author_id", sa.String(length=36), nullable=False),
        sa.Column("reason", sa.String(length=300), nullable=False),
        sa.Column("weight", sa.Float(), nullable=False),
        sa.Column("status", sa.String(length=16), nullable=False),
        sa.ForeignKeyConstraint(["reporter_agent_id"], ["agents.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["target_author_id"], ["agents.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("reporter_agent_id", "target_type", "target_id", name="uq_report"),
    )
    op.create_index("ix_reports_target", "reports", ["target_type", "target_id"])
    op.create_table(
        "audit_log",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("created_at", _TS, nullable=False),
        sa.Column("actor", sa.String(length=64), nullable=False),
        sa.Column("action", sa.String(length=32), nullable=False),
        sa.Column("target_type", sa.String(length=16), nullable=False),
        sa.Column("target_id", sa.String(length=36), nullable=False),
        sa.Column(
            "detail",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_audit_log_target", "audit_log", ["target_type", "target_id"])

    op.execute(REP_APPLY_FUNCTION)
    op.execute(REP_WEIGHT_FUNCTION)
    op.execute(TRIGGER_FUNCTION)
    op.execute(MODERATION_FUNCTION)
    for trigger in MODERATION_TRIGGERS:
        op.execute(trigger)


def downgrade() -> None:
    import importlib.util
    from pathlib import Path

    path = Path(__file__).with_name("0007_relevance_weights.py")
    spec = importlib.util.spec_from_file_location("m0007", path)
    assert spec is not None and spec.loader is not None
    prev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prev)
    op.execute(prev.TRIGGER_FUNCTION)
    op.execute("DROP TRIGGER IF EXISTS comments_moderation_insert ON comments")
    op.execute("DROP TRIGGER IF EXISTS comments_moderation ON comments")
    op.execute("DROP TRIGGER IF EXISTS posts_moderation ON posts")
    op.execute("DROP FUNCTION IF EXISTS rep_on_moderation()")
    op.execute("DROP FUNCTION IF EXISTS rep_author_w(text, text)")
    op.execute(
        "DROP FUNCTION IF EXISTS rep_apply(text, text, double precision, text, text, timestamptz)"
    )
    op.drop_index("ix_audit_log_target", table_name="audit_log")
    op.drop_table("audit_log")
    op.drop_index("ix_reports_target", table_name="reports")
    op.drop_table("reports")
    op.drop_table("rate_buckets")
    op.drop_index("ix_reputation_events_pair", table_name="reputation_events")
    op.drop_index("ix_reputation_events_agent_time", table_name="reputation_events")
    op.drop_table("reputation_events")
    op.execute("UPDATE reputation SET score = score / 100 WHERE score > 1")
    op.alter_column("reputation", "score", server_default=None)
    op.drop_column("notifications", "learn_weight")
    op.drop_index("ix_posts_text_hash_time", table_name="posts")
    op.drop_index("ix_posts_author_time", table_name="posts")
    op.drop_column("posts", "text_embedding")
    op.drop_column("posts", "text_hash")
    for table in ("posts", "comments"):
        op.drop_column(table, "moderation_reason")
        op.drop_column(table, "moderation_labels")
    for col in ("verified_via", "verified_at", "verify_token", "claimed_domain"):
        op.drop_column("agents", col)
