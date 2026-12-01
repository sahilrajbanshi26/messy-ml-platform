from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
from sqlalchemy.orm import Session

from src.database.connection import get_session
from src.database.models import (
    CleanedCustomerRecord,
    DataQualityLog,
    QuarantinedCustomerRecord,
    RawCustomerRecord,
)
from src.preprocessing.clean_churn import CleaningResult
from src.validation.validate_churn import ValidationResult


@dataclass
class PersistenceSummary:
    batch_id: str
    raw_inserted: int
    quarantined_inserted: int
    cleaned_inserted: int
    quality_logs_inserted: int


def _row_to_json_payload(row: pd.Series) -> dict[str, Any]:
    return {str(k): (None if pd.isna(v) else v) for k, v in row.items()}


def persist_churn_batch(
    batch_id: str,
    source_name: str,
    raw_df: pd.DataFrame,
    validation_result: ValidationResult,
    cleaning_result: CleaningResult,
    session: Session | None = None,
) -> PersistenceSummary:
    """Persist raw rows, quarantined rows, cleaned rows, and quality logs for one batch."""

    def _write(db: Session) -> PersistenceSummary:
        raw_objects = [
            RawCustomerRecord(
                batch_id=batch_id,
                source_name=source_name,
                raw_payload=_row_to_json_payload(row),
            )
            for _, row in raw_df.iterrows()
        ]
        db.add_all(raw_objects)
        db.flush()

        raw_id_by_row: dict[int, int] = {
            idx: obj.id for idx, obj in zip(raw_df.index, raw_objects, strict=False)
        }

        quarantine_objects: list[QuarantinedCustomerRecord] = []
        for _, row in cleaning_result.quarantine_df.iterrows():
            raw_idx = row.name if isinstance(row.name, int) else None
            linked_raw_id = raw_id_by_row.get(raw_idx) if raw_idx is not None else None
            reason = str(row.get("rejection_reason", "validation_or_duplicate_failure"))
            payload = _row_to_json_payload(row.drop(labels=["rejection_reason"], errors="ignore"))
            quarantine_objects.append(
                QuarantinedCustomerRecord(
                    batch_id=batch_id,
                    raw_record_id=linked_raw_id,
                    raw_payload=payload,
                    rejection_reason=reason,
                )
            )
        if quarantine_objects:
            db.add_all(quarantine_objects)

        cleaned_objects = [
            CleanedCustomerRecord(
                batch_id=batch_id,
                customer_id=str(row["customer_id"]),
                age=int(row["age"]),
                tenure_months=int(row["tenure_months"]),
                monthly_spend=float(row["monthly_spend"]),
                contract_type=str(row["contract_type"]),
                payment_method=str(row["payment_method"]),
                support_calls=int(row["support_calls"]),
                last_login_days=int(row["last_login_days"]),
                churned=int(row["churned"]),
            )
            for _, row in cleaning_result.cleaned_df.iterrows()
        ]
        if cleaned_objects:
            db.add_all(cleaned_objects)

        val_details = (
            f"total={validation_result.total_rows}, "
            f"valid={validation_result.valid_count}, "
            f"invalid={validation_result.invalid_count}"
        )
        cln_details = (
            f"cleaned={cleaning_result.cleaned_count}, "
            f"quarantined={cleaning_result.quarantine_count}"
        )
        quality_logs = [
            DataQualityLog(
                batch_id=batch_id,
                check_name="churn_schema_and_range_validation",
                passed=validation_result.invalid_count == 0,
                affected_rows=validation_result.invalid_count,
                details=val_details,
            ),
            DataQualityLog(
                batch_id=batch_id,
                check_name="cleaning_and_deduplication",
                passed=cleaning_result.cleaned_count > 0,
                affected_rows=cleaning_result.quarantine_count,
                details=cln_details,
            ),
        ]
        db.add_all(quality_logs)

        return PersistenceSummary(
            batch_id=batch_id,
            raw_inserted=len(raw_objects),
            quarantined_inserted=len(quarantine_objects),
            cleaned_inserted=len(cleaned_objects),
            quality_logs_inserted=len(quality_logs),
        )

    if session is not None:
        return _write(session)

    with get_session() as db:
        return _write(db)