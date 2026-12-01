from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.validation.validate_churn import ValidationResult


@dataclass
class CleaningResult:
    cleaned_df: pd.DataFrame
    quarantine_df: pd.DataFrame
    batch_id: str

    @property
    def cleaned_count(self) -> int:
        return len(self.cleaned_df)

    @property
    def quarantine_count(self) -> int:
        return len(self.quarantine_df)


def clean_and_quarantine_churn(
    validation_result: ValidationResult,
    batch_id: str,
) -> CleaningResult:
    """Deduplicate valid rows, cast types for CleanedCustomerRecord, and quarantine bad/dup rows."""
    valid_df = validation_result.valid_df.copy()
    invalid_df = validation_result.invalid_df.copy()

    quarantine_parts: list[pd.DataFrame] = []
    if not invalid_df.empty:
        quarantine_parts.append(invalid_df)

    if valid_df.empty:
        empty_cleaned = pd.DataFrame(
            columns=[
                "batch_id",
                "customer_id",
                "age",
                "tenure_months",
                "monthly_spend",
                "contract_type",
                "payment_method",
                "support_calls",
                "last_login_days",
                "churned",
            ]
        )
        quarantine_df = (
            pd.concat(quarantine_parts, ignore_index=True)
            if quarantine_parts
            else pd.DataFrame()
        )
        return CleaningResult(
            cleaned_df=empty_cleaned,
            quarantine_df=quarantine_df,
            batch_id=batch_id,
        )

    # Standardize string fields and numeric types on valid rows
    valid_df["customer_id"] = valid_df["customer_id"].astype(str).str.strip()
    valid_df["contract_type"] = valid_df["contract_type"].astype(str).str.strip()
    valid_df["payment_method"] = valid_df["payment_method"].astype(str).str.strip()
    valid_df["age"] = pd.to_numeric(valid_df["age"], errors="raise").astype(int)
    valid_df["tenure_months"] = pd.to_numeric(valid_df["tenure_months"], errors="raise").astype(int)
    valid_df["monthly_spend"] = (
        pd.to_numeric(valid_df["monthly_spend"], errors="raise").round(2).astype(float)
    )
    valid_df["support_calls"] = pd.to_numeric(valid_df["support_calls"], errors="raise").astype(int)
    valid_df["last_login_days"] = pd.to_numeric(valid_df["last_login_days"], errors="raise").astype(
        int
    )
    valid_df["churned"] = pd.to_numeric(valid_df["churn"], errors="raise").astype(int)

    # Identify duplicate customer_id rows among valid records and send duplicates to quarantine
    dup_mask = valid_df.duplicated(subset=["customer_id"], keep="first")
    dup_rows = valid_df.loc[dup_mask].copy()
    if not dup_rows.empty:
        dup_rows["rejection_reason"] = "duplicate_customer_id"
        quarantine_parts.append(dup_rows)

    deduped_valid = valid_df.loc[~dup_mask].copy().reset_index(drop=True)
    deduped_valid["batch_id"] = batch_id

    cleaned_columns = [
        "batch_id",
        "customer_id",
        "age",
        "tenure_months",
        "monthly_spend",
        "contract_type",
        "payment_method",
        "support_calls",
        "last_login_days",
        "churned",
    ]
    cleaned_df = deduped_valid[cleaned_columns]

    quarantine_df = (
        pd.concat(quarantine_parts, ignore_index=True).reset_index(drop=True)
        if quarantine_parts
        else pd.DataFrame()
    )

    return CleaningResult(
        cleaned_df=cleaned_df,
        quarantine_df=quarantine_df,
        batch_id=batch_id,
    )