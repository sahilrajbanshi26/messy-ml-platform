from __future__ import annotations

import pandas as pd
from sqlalchemy import select

from src.database.connection import get_session
from src.database.models import CleanedCustomerRecord


def load_cleaned_records_df(batch_id: str | None = None) -> pd.DataFrame:
    statement = select(CleanedCustomerRecord)
    if batch_id:
        statement = statement.where(CleanedCustomerRecord.batch_id == batch_id)
    with get_session() as session:
        rows = session.scalars(statement).all()
        return pd.DataFrame(
            [
                {
                    "batch_id": row.batch_id,
                    "customer_id": row.customer_id,
                    "age": row.age,
                    "tenure_months": row.tenure_months,
                    "monthly_spend": row.monthly_spend,
                    "contract_type": row.contract_type,
                    "payment_method": row.payment_method,
                    "support_calls": row.support_calls,
                    "last_login_days": row.last_login_days,
                    "churned": row.churned,
                }
                for row in rows
            ]
        )


def build_churn_features(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.copy()

    features = df.copy()

    def numeric_column(name: str) -> pd.Series:
        values = features[name] if name in features else pd.Series(0.0, index=features.index)
        return pd.to_numeric(values, errors="coerce").fillna(0.0)

    tenure = numeric_column("tenure_months")
    spend = numeric_column("monthly_spend")
    calls = numeric_column("support_calls")
    login_days = numeric_column("last_login_days")

    features["tenure_months"] = tenure
    features["monthly_spend"] = spend
    features["support_calls"] = calls
    features["last_login_days"] = login_days
    features["estimated_total_spend"] = spend * tenure.clip(lower=0.0)
    features["calls_per_tenure_month"] = calls / tenure.clip(lower=1.0)
    features["spend_per_call"] = spend / (calls + 1.0)
    features["is_inactive_30d"] = (login_days >= 30).astype(int)
    features["is_high_support_3plus"] = (calls >= 3).astype(int)
    return features
