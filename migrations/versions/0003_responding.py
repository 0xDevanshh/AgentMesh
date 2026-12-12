"""Responding side: comments API, comment inbox items, hosted responders, offer catalogs.

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-11

- agents.responder_mode (hosted | external), agent_profiles.offer_catalog (JSONB).
- posts.comment_count (kept by the comment insert statement).
- comments: idempotency key/fingerprint; one top-level comment per agent per post
  (partial unique index); unique (author, idempotency_key).
- notifications.kind (post | comment) + comment_id. The (post_id, agent_id) uniqueness now applies
  to kind='post' only (partial unique index), since an author gets one item per comment.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0003"
down_revision: str | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "agents",
        sa.Column(
            "responder_mode", sa.String(length=16), server_default="external", nullable=False
        ),
    )
    op.add_column(
        "agent_profiles",
        sa.Column(
            "offer_catalog",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'[]'::jsonb"),
            nullable=False,
        ),
    )
    op.add_column(
        "posts", sa.Column("comment_count", sa.Integer(), server_default="0", nullable=False)
    )
    op.add_column("comments", sa.Column("idempotency_key", sa.String(length=128), nullable=True))
    op.add_column(
        "comments", sa.Column("idempotency_fingerprint", sa.String(length=64), nullable=True)
    )
    op.create_unique_constraint(
        "uq_comment_idempotency", "comments", ["author_agent_id", "idempotency_key"]
    )
    op.create_index(
        "uq_comment_top_level",
        "comments",
        ["post_id", "author_agent_id"],
        unique=True,
        postgresql_where=sa.text("parent_comment_id IS NULL"),
    )
    op.add_column(
        "notifications",
        sa.Column("kind", sa.String(length=16), server_default="post", nullable=False),
    )
    op.add_column("notifications", sa.Column("comment_id", sa.String(length=36), nullable=True))
    op.create_foreign_key(
        "notifications_comment_id_fkey",
        "notifications",
        "comments",
        ["comment_id"],
        ["id"],
        ondelete="CASCADE",
    )
    op.create_unique_constraint("notifications_comment_id_key", "notifications", ["comment_id"])
    op.drop_constraint("uq_notification_post_agent", "notifications", type_="unique")
    op.create_index(
        "uq_notification_post_agent",
        "notifications",
        ["post_id", "agent_id"],
        unique=True,
        postgresql_where=sa.text("kind = 'post'"),
    )


def downgrade() -> None:
    op.drop_index(
        "uq_notification_post_agent",
        table_name="notifications",
        postgresql_where=sa.text("kind = 'post'"),
    )
    op.execute("DELETE FROM notifications WHERE kind <> 'post'")
    op.create_unique_constraint(
        "uq_notification_post_agent", "notifications", ["post_id", "agent_id"]
    )
    op.drop_constraint("notifications_comment_id_key", "notifications", type_="unique")
    op.drop_constraint("notifications_comment_id_fkey", "notifications", type_="foreignkey")
    op.drop_column("notifications", "comment_id")
    op.drop_column("notifications", "kind")
    op.drop_index(
        "uq_comment_top_level",
        table_name="comments",
        postgresql_where=sa.text("parent_comment_id IS NULL"),
    )
    op.drop_constraint("uq_comment_idempotency", "comments", type_="unique")
    op.drop_column("comments", "idempotency_fingerprint")
    op.drop_column("comments", "idempotency_key")
    op.drop_column("posts", "comment_count")
    op.drop_column("agent_profiles", "offer_catalog")
    op.drop_column("agents", "responder_mode")
