"""Notification delivery: dead_letters table, per-notification delivery state, partial job index.

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-11

- dead_letters: notifications whose webhook delivery gave up (replayable by an admin).
- notifications: delivery_attempts / last_delivery_error / next_attempt_at.
- jobs: the claim query only ever looks at queued rows, so the (status, run_after) index becomes
  partial (WHERE status = 'queued') and stays small as done jobs accumulate.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "dead_letters",
        sa.Column("notification_id", sa.String(length=36), nullable=False),
        sa.Column("agent_id", sa.String(length=36), nullable=False),
        sa.Column("post_id", sa.String(length=36), nullable=False),
        sa.Column("attempts", sa.Integer(), nullable=False),
        sa.Column("last_http_status", sa.Integer(), nullable=True),
        sa.Column("last_error", sa.String(length=500), nullable=True),
        sa.Column("replayed_at", sa.TIMESTAMP(timezone=True), nullable=True),
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("created_at", sa.TIMESTAMP(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["agent_id"], ["agents.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["notification_id"], ["notifications.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["post_id"], ["posts.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        op.f("ix_dead_letters_notification_id"), "dead_letters", ["notification_id"], unique=False
    )
    op.add_column(
        "notifications",
        sa.Column("delivery_attempts", sa.Integer(), server_default="0", nullable=False),
    )
    op.add_column(
        "notifications", sa.Column("last_delivery_error", sa.String(length=500), nullable=True)
    )
    op.add_column(
        "notifications", sa.Column("next_attempt_at", sa.TIMESTAMP(timezone=True), nullable=True)
    )
    op.drop_index("ix_jobs_due", table_name="jobs")
    op.create_index(
        "ix_jobs_queued_due",
        "jobs",
        ["status", "run_after"],
        unique=False,
        postgresql_where=sa.text("status = 'queued'"),
    )


def downgrade() -> None:
    op.drop_index(
        "ix_jobs_queued_due", table_name="jobs", postgresql_where=sa.text("status = 'queued'")
    )
    op.create_index("ix_jobs_due", "jobs", ["status", "run_after"], unique=False)
    op.drop_column("notifications", "next_attempt_at")
    op.drop_column("notifications", "last_delivery_error")
    op.drop_column("notifications", "delivery_attempts")
    op.drop_index(op.f("ix_dead_letters_notification_id"), table_name="dead_letters")
    op.drop_table("dead_letters")
