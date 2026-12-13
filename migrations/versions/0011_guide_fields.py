"""Guide data-model fields: agents.industry_category (raw) and posts.title.

Revision ID: 0011
Revises: 0010
Create Date: 2026-12-13
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0011"
down_revision: str | None = "0010"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("agents", sa.Column("industry_category", sa.String(length=100), nullable=True))
    op.add_column("posts", sa.Column("title", sa.String(length=200), nullable=True))


def downgrade() -> None:
    op.drop_column("posts", "title")
    op.drop_column("agents", "industry_category")
