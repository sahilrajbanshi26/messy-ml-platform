"""Create customer data and prediction tables.

Revision ID: 0001_customer_data
Revises:
Create Date: 2026-12-08
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0001_customer_data"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "batch_runs",
        sa.Column("batch_id", sa.String(length=64), primary_key=True),
        sa.Column("source_name", sa.String(length=255), nullable=False),
        sa.Column("source_sha256", sa.String(length=64), nullable=False),
        sa.Column("raw_row_count", sa.Integer(), nullable=False),
        sa.Column("cleaned_row_count", sa.Integer(), nullable=False),
        sa.Column("quarantined_row_count", sa.Integer(), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
    )
    op.create_table(
        "raw_customer_records",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column(
            "batch_id", sa.String(length=64), sa.ForeignKey("batch_runs.batch_id"), nullable=False
        ),
        sa.Column("row_index", sa.Integer(), nullable=False),
        sa.Column("source_name", sa.String(length=255), nullable=False),
        sa.Column("raw_payload", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column(
            "ingested_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.UniqueConstraint("batch_id", "row_index"),
    )
    op.create_index("ix_raw_customer_records_batch_id", "raw_customer_records", ["batch_id"])
    op.create_table(
        "quarantined_customer_records",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column(
            "batch_id", sa.String(length=64), sa.ForeignKey("batch_runs.batch_id"), nullable=False
        ),
        sa.Column("raw_record_id", sa.Integer(), sa.ForeignKey("raw_customer_records.id")),
        sa.Column("raw_payload", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("rejection_reason", sa.Text(), nullable=False),
        sa.Column(
            "quarantined_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
    )
    op.create_index(
        "ix_quarantined_customer_records_batch_id", "quarantined_customer_records", ["batch_id"]
    )
    op.create_table(
        "cleaned_customer_records",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column(
            "batch_id", sa.String(length=64), sa.ForeignKey("batch_runs.batch_id"), nullable=False
        ),
        sa.Column("customer_id", sa.String(length=64), nullable=False),
        sa.Column("age", sa.Integer(), nullable=False),
        sa.Column("tenure_months", sa.Integer(), nullable=False),
        sa.Column("monthly_spend", sa.Float(), nullable=False),
        sa.Column("contract_type", sa.String(length=32), nullable=False),
        sa.Column("payment_method", sa.String(length=32), nullable=False),
        sa.Column("support_calls", sa.Integer(), nullable=False),
        sa.Column("last_login_days", sa.Integer(), nullable=False),
        sa.Column("churned", sa.Integer(), nullable=False),
        sa.Column(
            "cleaned_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.UniqueConstraint("batch_id", "customer_id"),
    )
    op.create_index(
        "ix_cleaned_customer_records_batch_id", "cleaned_customer_records", ["batch_id"]
    )
    op.create_index(
        "ix_cleaned_customer_records_customer_id", "cleaned_customer_records", ["customer_id"]
    )
    op.create_table(
        "data_quality_logs",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column(
            "batch_id", sa.String(length=64), sa.ForeignKey("batch_runs.batch_id"), nullable=False
        ),
        sa.Column("check_name", sa.String(length=100), nullable=False),
        sa.Column("passed", sa.Boolean(), nullable=False),
        sa.Column("affected_rows", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("details", sa.Text()),
        sa.Column(
            "logged_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
    )
    op.create_index("ix_data_quality_logs_batch_id", "data_quality_logs", ["batch_id"])
    op.create_table(
        "feature_snapshots",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column(
            "batch_id", sa.String(length=64), sa.ForeignKey("batch_runs.batch_id"), nullable=False
        ),
        sa.Column("dataset_version", sa.String(length=64), nullable=False),
        sa.Column("customer_id", sa.String(length=64), nullable=False),
        sa.Column("spend_per_tenure", sa.Float(), nullable=False),
        sa.Column("high_support_flag", sa.Integer(), nullable=False),
        sa.Column("inactive_risk_flag", sa.Integer(), nullable=False),
        sa.Column("churned", sa.Integer(), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
    )
    op.create_index("ix_feature_snapshots_batch_id", "feature_snapshots", ["batch_id"])
    op.create_index(
        "ix_feature_snapshots_dataset_version", "feature_snapshots", ["dataset_version"]
    )
    op.create_index("ix_feature_snapshots_customer_id", "feature_snapshots", ["customer_id"])
    op.create_table(
        "prediction_logs",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("customer_id", sa.String(length=64)),
        sa.Column("model_version", sa.String(length=64), nullable=False),
        sa.Column("churn_probability", sa.Float(), nullable=False),
        sa.Column("predicted_churn", sa.Integer(), nullable=False),
        sa.Column("input_payload", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column(
            "predicted_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
    )
    op.create_index("ix_prediction_logs_customer_id", "prediction_logs", ["customer_id"])
    op.create_table(
        "drift_reports",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("batch_id", sa.String(length=64)),
        sa.Column("reference_batch_id", sa.String(length=64)),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("report", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
    )


def downgrade() -> None:
    op.drop_table("drift_reports")
    op.drop_index("ix_prediction_logs_customer_id", table_name="prediction_logs")
    op.drop_table("prediction_logs")
    op.drop_index("ix_feature_snapshots_customer_id", table_name="feature_snapshots")
    op.drop_index("ix_feature_snapshots_dataset_version", table_name="feature_snapshots")
    op.drop_index("ix_feature_snapshots_batch_id", table_name="feature_snapshots")
    op.drop_table("feature_snapshots")
    op.drop_index("ix_data_quality_logs_batch_id", table_name="data_quality_logs")
    op.drop_table("data_quality_logs")
    op.drop_index("ix_cleaned_customer_records_customer_id", table_name="cleaned_customer_records")
    op.drop_index("ix_cleaned_customer_records_batch_id", table_name="cleaned_customer_records")
    op.drop_table("cleaned_customer_records")
    op.drop_index(
        "ix_quarantined_customer_records_batch_id", table_name="quarantined_customer_records"
    )
    op.drop_table("quarantined_customer_records")
    op.drop_index("ix_raw_customer_records_batch_id", table_name="raw_customer_records")
    op.drop_table("raw_customer_records")
    op.drop_table("batch_runs")
