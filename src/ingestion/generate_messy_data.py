from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from configs.settings import get_settings

VALID_CONTRACTS = ["Month-to-Month", "One-Year", "Two-Year"]
VALID_PAYMENTS = ["Credit Card", "Bank Transfer", "Electronic Check", "UPI"]


def generate_messy_churn_dataframe(
    num_rows: int = 500,
    seed: int = 42,
    messiness_rate: float = 0.12,
) -> pd.DataFrame:
    """Create a realistic messy customer churn dataset with intentional data problems."""
    rng = np.random.default_rng(seed)

    ages = rng.integers(18, 75, size=num_rows).astype(object)
    tenures = rng.integers(1, 72, size=num_rows).astype(object)
    monthly_spends = np.round(rng.uniform(19.99, 149.99, size=num_rows), 2).astype(object)
    contracts = rng.choice(VALID_CONTRACTS, size=num_rows, p=[0.55, 0.25, 0.20]).astype(object)
    payments = rng.choice(VALID_PAYMENTS, size=num_rows).astype(object)
    support_calls = rng.poisson(lam=1.4, size=num_rows).astype(object)
    last_login_days = rng.integers(0, 90, size=num_rows).astype(object)

    base_dates = pd.Timestamp("2026-01-01") + pd.to_timedelta(
        rng.integers(0, 300, size=num_rows), unit="D"
    )
    signup_dates: list[Any] = [d.strftime("%Y-%m-%d") for d in base_dates]

    # Imbalanced target (~26% churn)
    churn_prob = np.where(
        (np.array(contracts) == "Month-to-Month") & (np.array(support_calls) >= 3),
        0.55,
        0.20,
    )
    churned: list[Any] = [int(rng.random() < p) for p in churn_prob]
    customer_ids: list[Any] = [f"CUST-{10000 + i}" for i in range(num_rows)]

    # Inject realistic data quality problems
    n_bad = max(1, int(num_rows * messiness_rate))

    # 1. Missing values
    for idx in rng.choice(num_rows, size=n_bad, replace=False):
        field = int(rng.integers(0, 4))
        if field == 0:
            ages[idx] = np.nan
        elif field == 1:
            monthly_spends[idx] = ""
        elif field == 2:
            payments[idx] = None
        else:
            last_login_days[idx] = np.nan

    # 2. Invalid categorical values & unexpected categories
    for idx in rng.choice(num_rows, size=max(1, n_bad // 2), replace=False):
        contracts[idx] = rng.choice(["m2m", "UNKNOWN_PLAN", "yearly_old", " "])
        payments[idx] = rng.choice(["cash_on_delivery", "INVALID_METHOD", "crypto_test"])

    # 3. Inconsistent date formats & invalid dates
    for i, idx in enumerate(rng.choice(num_rows, size=n_bad, replace=False)):
        dt = base_dates[idx]
        if i % 3 == 0:
            signup_dates[idx] = dt.strftime("%d/%m/%Y")
        elif i % 3 == 1:
            signup_dates[idx] = dt.strftime("%b %d, %Y")
        else:
            signup_dates[idx] = "2026-13-45"

    # 4. Invalid numerical values & extreme outliers
    for idx in rng.choice(num_rows, size=max(1, n_bad // 2), replace=False):
        ages[idx] = int(rng.choice([-5, 0, 195, 999]))
        monthly_spends[idx] = float(rng.choice([-49.5, 0.0, 99999.99]))
        support_calls[idx] = int(rng.choice([-2, 75]))

    # 5. Corrupted records / unexpected strings
    for idx in rng.choice(num_rows, size=max(1, n_bad // 3), replace=False):
        churned[idx] = rng.choice(["yes", "NO", "maybe", -1])
        customer_ids[idx] = "CORRUPT_ROW_###"

    df = pd.DataFrame(
        {
            "Customer_ID": customer_ids,
            "Age ": ages,
            "tenureMonths": tenures,
            "Monthly_Spend": monthly_spends,
            "Contract Type": contracts,
            "PaymentMethod": payments,
            "Support-Calls": support_calls,
            "Last_Login_Days": last_login_days,
            "Signup_Date": signup_dates,
            "Churn": churned,
        }
    )

    # 6. Duplicate records (exact & near-duplicate IDs)
    dup_count = max(1, n_bad // 2)
    dup_rows = df.sample(n=dup_count, random_state=seed)
    df = pd.concat([df, dup_rows], ignore_index=True)

    # Shuffle rows
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def save_messy_churn_csv(
    output_path: Path | None = None,
    num_rows: int = 500,
    seed: int = 42,
    messiness_rate: float = 0.12,
) -> Path:
    settings = get_settings()
    target_dir = output_path.parent if output_path else settings.raw_data_dir
    target_dir.mkdir(parents=True, exist_ok=True)

    target_file = output_path or (target_dir / f"churn_messy_seed_{seed}.csv")
    df = generate_messy_churn_dataframe(
        num_rows=num_rows,
        seed=seed,
        messiness_rate=messiness_rate,
    )
    df.to_csv(target_file, index=False)
    return target_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic messy customer churn CSV.")
    parser.add_argument("--rows", type=int, default=500, help="Number of base rows to generate.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument(
        "--messiness-rate",
        type=float,
        default=0.12,
        help="Approximate fraction of rows with injected data issues.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional custom output CSV path.",
    )
    args = parser.parse_args()

    saved_path = save_messy_churn_csv(
        output_path=args.output,
        num_rows=args.rows,
        seed=args.seed,
        messiness_rate=args.messiness_rate,
    )
    print(f"Generated messy churn dataset at: {saved_path}")


if __name__ == "__main__":
    main()
