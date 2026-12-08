from __future__ import annotations

import hashlib
import json
from typing import Any

import pandas as pd

from src.database.connection import get_session
from src.database.models import (
    BatchRun,
    CleanedCustomerRecord,
    DataQualityLog,
    FeatureSnapshot,
    QuarantinedCustomerRecord,
    RawCustomerRecord,
)
from src.features.build_features import build_churn_features


def _records(df: pd.DataFrame) -> list[dict[str, Any]]:
    if df.empty:
        return []
    return json.loads(df.to_json(orient="records", date_format="iso"))


def persist_churn_batch(
    batch_id: str,
    raw_df: pd.DataFrame,
    cleaned_df: pd.DataFrame,
    quarantine_df: pd.DataFrame,
    source_name: str = "unknown",
) -> dict[str, int]:
    raw_records = _records(raw_df)
    cleaned_records = _records(cleaned_df)
    quarantine_records = _records(quarantine_df)
    raw_hash = hashlib.sha256(
        json.dumps(raw_records, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    counts = {
        "raw_count": len(raw_records),
        "cleaned_count": len(cleaned_records),
        "quarantined_count": len(quarantine_records),
    }

    with get_session() as session:
        existing = session.get(BatchRun, batch_id)
        if existing is not None:
            if existing.source_sha256 != raw_hash:
                raise ValueError(f"Batch ID {batch_id!r} already exists with different raw data.")
            return {
                "raw_count": existing.raw_row_count,
                "cleaned_count": existing.cleaned_row_count,
                "quarantined_count": existing.quarantined_row_count,
            }

        session.add(
            BatchRun(
                batch_id=batch_id,
                source_name=source_name,
                source_sha256=raw_hash,
                raw_row_count=counts["raw_count"],
                cleaned_row_count=counts["cleaned_count"],
                quarantined_row_count=counts["quarantined_count"],
            )
        )
        session.flush()

        session.add_all(
            RawCustomerRecord(
                batch_id=batch_id,
                row_index=index,
                source_name=source_name,
                raw_payload=payload,
            )
            for index, payload in enumerate(raw_records)
        )
        session.add_all(CleanedCustomerRecord(**row) for row in cleaned_records)
        featured_records = _records(build_churn_features(pd.DataFrame(cleaned_records)))
        session.add_all(
            FeatureSnapshot(
                batch_id=batch_id,
                dataset_version=raw_hash[:16],
                customer_id=row["customer_id"],
                spend_per_tenure=row["monthly_spend"] / max(row["tenure_months"], 1),
                high_support_flag=row["is_high_support_3plus"],
                inactive_risk_flag=row["is_inactive_30d"],
                churned=row["churned"],
            )
            for row in featured_records
        )
        session.add_all(
            QuarantinedCustomerRecord(
                batch_id=batch_id,
                raw_payload={key: value for key, value in row.items() if key != "rejection_reason"},
                rejection_reason=str(row.get("rejection_reason", "unspecified")),
            )
            for row in quarantine_records
        )
        session.add(
            DataQualityLog(
                batch_id=batch_id,
                check_name="batch_persistence",
                passed=not quarantine_records,
                affected_rows=len(quarantine_records),
                details=f"Persisted {counts['cleaned_count']} cleaned rows.",
            )
        )

    return counts
