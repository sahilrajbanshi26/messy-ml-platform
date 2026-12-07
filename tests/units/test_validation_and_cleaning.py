import pandas as pd

from src.preprocessing.clean_churn import clean_and_quarantine_churn
from src.validation.validate_churn import normalize_column_names, validate_churn_dataframe


def _sample_raw_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Customer_ID": "CUST-10001",
                "Age ": 32,
                "tenureMonths": 14,
                "Monthly_Spend": "79.50",
                "Contract Type": "Month-to-Month",
                "PaymentMethod": "UPI",
                "Support-Calls": 2,
                "Last_Login_Days": 5,
                "Signup_Date": "2026-03-15",
                "Churn": 0,
            },
            {
                "Customer_ID": "CUST-10001",
                "Age ": 32,
                "tenureMonths": 14,
                "Monthly_Spend": "79.50",
                "Contract Type": "Month-to-Month",
                "PaymentMethod": "UPI",
                "Support-Calls": 2,
                "Last_Login_Days": 5,
                "Signup_Date": "2026-03-15",
                "Churn": 0,
            },
            {
                "Customer_ID": "CORRUPT_ROW_###",
                "Age ": 999,
                "tenureMonths": 10,
                "Monthly_Spend": -25.0,
                "Contract Type": "UNKNOWN_PLAN",
                "PaymentMethod": "crypto_test",
                "Support-Calls": 3,
                "Last_Login_Days": 12,
                "Signup_Date": "2026-13-45",
                "Churn": "maybe",
            },
        ]
    )


def test_normalize_column_names_standardizes_headers() -> None:
    df = pd.DataFrame({"Age ": [25], "tenureMonths": [6], "PaymentMethod": ["UPI"]})
    normalized = normalize_column_names(df)
    assert list(normalized.columns) == ["age", "tenure_months", "payment_method"]


def test_validate_and_clean_splits_valid_duplicates_and_invalid_rows() -> None:
    raw_df = _sample_raw_df()
    validation = validate_churn_dataframe(raw_df)

    assert validation.total_rows == 3
    assert validation.valid_count == 2
    assert validation.invalid_count == 1
    assert "invalid_or_corrupt_customer_id" in str(validation.invalid_df.loc[0, "rejection_reason"])

    cleaning = clean_and_quarantine_churn(validation, batch_id="batch_test_001")

    assert cleaning.cleaned_count == 1
    assert cleaning.quarantine_count == 2
    assert cleaning.cleaned_df.loc[0, "customer_id"] == "CUST-10001"
    assert cleaning.cleaned_df.loc[0, "monthly_spend"] == 79.5
    assert cleaning.cleaned_df.loc[0, "batch_id"] == "batch_test_001"
    assert "duplicate_customer_id" in cleaning.quarantine_df["rejection_reason"].values


def test_validate_handles_non_default_dataframe_index() -> None:
    raw_df = _sample_raw_df()
    raw_df.index = [10, 20, 30]

    validation = validate_churn_dataframe(raw_df)

    assert validation.total_rows == 3
    assert validation.valid_count == 2
    assert validation.invalid_count == 1
    assert "invalid_or_corrupt_customer_id" in str(validation.invalid_df.loc[0, "rejection_reason"])
