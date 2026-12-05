from __future__ import annotations

import pandas as pd

from src.database.mongo import get_mongo_db


def load_cleaned_records_df(batch_id: str | None = None) -> pd.DataFrame:
    db = get_mongo_db()
    query: dict[str, str] = {}
    if batch_id:
        query["batch_id"] = batch_id
    docs = list(db["cleaned_records"].find(query, {"_id": 0}))
    return pd.DataFrame(docs)


def build_churn_features(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.copy()

    features = df.copy()
    tenure = pd.to_numeric(features.get("tenure_months", 0), errors="coerce").fillna(0.0)
    spend = pd.to_numeric(features.get("monthly_spend", 0), errors="coerce").fillna(0.0)
    calls = pd.to_numeric(features.get("support_calls", 0), errors="coerce").fillna(0.0)
    login_days = pd.to_numeric(
        features.get("last_login_days", 0), errors="coerce"
    ).fillna(0.0)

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
