from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

EXPECTED_CANONICAL_COLUMNS = [
    "customer_id",
    "age",
    "tenure_months",
    "monthly_spend",
    "contract_type",
    "payment_method",
    "support_calls",
    "last_login_days",
    "signup_date",
    "churn",
]

ALLOWED_CONTRACTS = {"Month-to-Month", "One-Year", "Two-Year"}
ALLOWED_PAYMENTS = {"Credit Card", "Bank Transfer", "Electronic Check", "UPI"}


@dataclass
class ValidationResult:
    valid_df: pd.DataFrame
    invalid_df: pd.DataFrame
    total_rows: int

    @property
    def valid_count(self) -> int:
        return len(self.valid_df)

    @property
    def invalid_count(self) -> int:
        return len(self.invalid_df)


def normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize header names (trim spaces, lowercase, replace spaces/hyphens with '_')."""
    renamed = df.copy()
    renamed.columns = [
        str(col).strip().lower().replace(" ", "_").replace("-", "_") for col in renamed.columns
    ]
    alias_map = {
        "tenuremonths": "tenure_months",
        "paymentmethod": "payment_method",
    }
    return renamed.rename(columns=alias_map)


def validate_churn_dataframe(df: pd.DataFrame) -> ValidationResult:
    """Validate messy churn rows and split into valid and invalid DataFrames with reasons."""
    work = normalize_column_names(df).reset_index(drop=True)

    missing_cols = [col for col in EXPECTED_CANONICAL_COLUMNS if col not in work.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns after normalization: {missing_cols}")

    reasons_per_row: list[list[str]] = [[] for _ in range(len(work))]

    # 1. Customer ID check
    cust_ids = work["customer_id"].astype("string").str.strip()
    bad_cust = cust_ids.isna() | (cust_ids == "") | cust_ids.str.startswith("CORRUPT_")
    for idx in work.index[bad_cust]:
        reasons_per_row[idx].append("invalid_or_corrupt_customer_id")

    # 2. Age check (18 to 100)
    age_num = pd.to_numeric(work["age"], errors="coerce")
    bad_age = age_num.isna() | (age_num < 18) | (age_num > 100)
    for idx in work.index[bad_age]:
        reasons_per_row[idx].append("invalid_or_out_of_range_age")

    # 3. Tenure months check (0 to 120)
    tenure_num = pd.to_numeric(work["tenure_months"], errors="coerce")
    bad_tenure = tenure_num.isna() | (tenure_num < 0) | (tenure_num > 120)
    for idx in work.index[bad_tenure]:
        reasons_per_row[idx].append("invalid_or_out_of_range_tenure_months")

    # 4. Monthly spend check (> 0 and <= 5000)
    spend_num = pd.to_numeric(work["monthly_spend"], errors="coerce")
    bad_spend = spend_num.isna() | (spend_num <= 0) | (spend_num > 5000)
    for idx in work.index[bad_spend]:
        reasons_per_row[idx].append("invalid_or_out_of_range_monthly_spend")

    # 5. Contract type check
    contract_str = work["contract_type"].astype("string").str.strip()
    bad_contract = contract_str.isna() | (~contract_str.isin(ALLOWED_CONTRACTS))
    for idx in work.index[bad_contract]:
        reasons_per_row[idx].append("invalid_contract_type")

    # 6. Payment method check
    payment_str = work["payment_method"].astype("string").str.strip()
    bad_payment = payment_str.isna() | (~payment_str.isin(ALLOWED_PAYMENTS))
    for idx in work.index[bad_payment]:
        reasons_per_row[idx].append("invalid_payment_method")

    # 7. Support calls check (0 to 50)
    calls_num = pd.to_numeric(work["support_calls"], errors="coerce")
    bad_calls = calls_num.isna() | (calls_num < 0) | (calls_num > 50)
    for idx in work.index[bad_calls]:
        reasons_per_row[idx].append("invalid_or_out_of_range_support_calls")

    # 8. Last login days check (0 to 365)
    login_num = pd.to_numeric(work["last_login_days"], errors="coerce")
    bad_login = login_num.isna() | (login_num < 0) | (login_num > 365)
    for idx in work.index[bad_login]:
        reasons_per_row[idx].append("invalid_or_out_of_range_last_login_days")

    # 9. Signup date parse check
    parsed_dates = pd.to_datetime(work["signup_date"], errors="coerce", format="mixed")
    bad_date = parsed_dates.isna()
    for idx in work.index[bad_date]:
        reasons_per_row[idx].append("invalid_signup_date")

    # 10. Churn label check (0 or 1)
    churn_num = pd.to_numeric(work["churn"], errors="coerce")
    bad_churn = churn_num.isna() | (~churn_num.isin([0, 1]))
    for idx in work.index[bad_churn]:
        reasons_per_row[idx].append("invalid_churn_label")

    rejection_reasons = ["; ".join(r) if r else "" for r in reasons_per_row]
    work["rejection_reason"] = rejection_reasons

    invalid_mask = work["rejection_reason"] != ""
    invalid_df = work.loc[invalid_mask].drop(columns=["rejection_reason"]).copy()
    invalid_df["rejection_reason"] = work.loc[invalid_mask, "rejection_reason"]

    valid_df = work.loc[~invalid_mask].drop(columns=["rejection_reason"]).copy()

    return ValidationResult(
        valid_df=valid_df.reset_index(drop=True),
        invalid_df=invalid_df.reset_index(drop=True),
        total_rows=len(work),
    )
