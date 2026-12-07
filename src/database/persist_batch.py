from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pandas as pd

from src.database.mongo import get_mongo_db


def _df_to_records(df: pd.DataFrame, batch_id: str) -> list[dict[str, Any]]:
    if df.empty:
        return []
    clean_df = df.where(pd.notna(df), None)
    records = [
        {str(key): value for key, value in row.items()}
        for row in clean_df.to_dict(orient="records")
    ]
    now_utc = datetime.now(UTC)
    for row in records:
        row["batch_id"] = batch_id
        row["ingested_at"] = now_utc
    return records


def persist_churn_batch(
    batch_id: str,
    raw_df: pd.DataFrame,
    cleaned_df: pd.DataFrame,
    quarantine_df: pd.DataFrame,
    source_name: str = "unknown",
) -> dict[str, int]:
    db = get_mongo_db()
    now_utc = datetime.now(UTC)

    raw_records = _df_to_records(raw_df, batch_id)
    cleaned_records = _df_to_records(cleaned_df, batch_id)
    quarantine_records = _df_to_records(quarantine_df, batch_id)

    db["raw_batches"].insert_one(
        {
            "batch_id": batch_id,
            "source_name": source_name,
            "raw_row_count": len(raw_records),
            "created_at": now_utc,
        }
    )

    if quarantine_records:
        db["quarantine_records"].insert_many(quarantine_records)
    if cleaned_records:
        db["cleaned_records"].insert_many(cleaned_records)

    log_doc = {
        "batch_id": batch_id,
        "source_name": source_name,
        "raw_count": len(raw_records),
        "cleaned_count": len(cleaned_records),
        "quarantined_count": len(quarantine_records),
        "logged_at": now_utc,
    }
    db["data_quality_logs"].insert_one(log_doc)

    return {
        "raw_count": len(raw_records),
        "cleaned_count": len(cleaned_records),
        "quarantined_count": len(quarantine_records),
    }
