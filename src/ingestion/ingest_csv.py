from __future__ import annotations

import argparse
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from src.database.persist_batch import persist_churn_batch
from src.preprocessing.clean_churn import clean_and_quarantine_churn
from src.validation.validate_churn import validate_churn_dataframe


def build_batch_id() -> str:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"batch_{stamp}"


def load_raw_csv(csv_path: str | Path) -> pd.DataFrame:
    path = Path(csv_path)
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def ingest_dataframe_to_database(
    df: pd.DataFrame,
    source_name: str,
    batch_id: str | None = None,
) -> dict[str, int]:
    active_batch_id = batch_id or build_batch_id()
    validation = validate_churn_dataframe(df)
    cleaning = clean_and_quarantine_churn(validation, active_batch_id)
    return persist_churn_batch(
        batch_id=active_batch_id,
        raw_df=df,
        cleaned_df=cleaning.cleaned_df,
        quarantine_df=cleaning.quarantine_df,
        source_name=source_name,
    )


def ingest_csv_to_database(csv_path: str | Path, batch_id: str | None = None) -> dict[str, int]:
    path = Path(csv_path)
    return ingest_dataframe_to_database(
        load_raw_csv(path),
        source_name=path.name,
        batch_id=batch_id,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate, clean, and persist customer churn CSV into PostgreSQL."
    )
    parser.add_argument("--csv-path", required=True, help="Path to raw churn CSV file.")
    parser.add_argument("--batch-id", default=None, help="Optional batch identifier.")
    args = parser.parse_args()
    counts = ingest_csv_to_database(args.csv_path, batch_id=args.batch_id)
    print(f"Persisted customer batch to PostgreSQL: {counts}")


if __name__ == "__main__":
    main()
