"""LLM usage per job: calls, tokens, estimated cost and outcomes (per-post totals = sum of jobs).

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-12
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0004"
down_revision: str | None = "0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("jobs", sa.Column("llm_usage", postgresql.JSONB(astext_type=sa.Text())))


def downgrade() -> None:
    op.drop_column("jobs", "llm_usage")
