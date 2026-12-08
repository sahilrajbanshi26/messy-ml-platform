"""Store delayed churn outcome labels for prediction monitoring.

Revision ID: 0002_customer_outcomes
Revises: 0001_customer_data
Create Date: 2026-12-09
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0002_customer_outcomes"
down_revision: str | None = "0001_customer_data"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "customer_outcome_labels",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("customer_id", sa.String(length=64), nullable=False),
        sa.Column("churned", sa.Integer(), nullable=False),
        sa.Column("labeled_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("source", sa.String(length=255), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.UniqueConstraint("customer_id", "labeled_at"),
        sa.CheckConstraint("churned IN (0, 1)", name="ck_customer_outcome_churned_binary"),
    )
    op.create_index(
        "ix_customer_outcome_labels_customer_id",
        "customer_outcome_labels",
        ["customer_id"],
    )


def downgrade() -> None:
    op.drop_index(
        "ix_customer_outcome_labels_customer_id",
        table_name="customer_outcome_labels",
    )
    op.drop_table("customer_outcome_labels")
