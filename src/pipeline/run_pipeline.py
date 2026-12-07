from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from src.database.persist_batch import persist_churn_batch
from src.ingestion.ingest_csv import build_batch_id, load_raw_csv
from src.models.train_churn import train_churn_model
from src.monitoring.drift_check import compute_batch_drift
from src.preprocessing.clean_churn import clean_and_quarantine_churn
from src.validation.validate_churn import validate_churn_dataframe


def run_end_to_end_pipeline(
    csv_path: str | Path = "data/raw/churn_messy_seed_42.csv",
    batch_id: str | None = None,
    reference_batch_id: str | None = None,
    persist_to_mongo: bool = True,
) -> dict[str, Any]:
    if not persist_to_mongo and reference_batch_id:
        raise ValueError("reference_batch_id requires MongoDB persistence.")

    active_batch_id = batch_id or build_batch_id()
    source_path = Path(csv_path)
    raw_df = load_raw_csv(source_path)
    val_res = validate_churn_dataframe(raw_df)
    clean_res = clean_and_quarantine_churn(val_res, active_batch_id)
    quarantine_combined = pd.concat(
        [val_res.invalid_df, clean_res.quarantine_df], ignore_index=True
    )

    persist_counts: dict[str, int] | None = None
    if persist_to_mongo:
        persist_counts = persist_churn_batch(
            batch_id=active_batch_id,
            raw_df=raw_df,
            cleaned_df=clean_res.cleaned_df,
            quarantine_df=quarantine_combined,
            source_name=source_path.name,
        )

    drift_summary = compute_batch_drift(
        current_df=clean_res.cleaned_df,
        reference_df=None if persist_to_mongo else pd.DataFrame(),
        batch_id=active_batch_id,
        reference_batch_id=reference_batch_id,
        persist_report=persist_to_mongo,
    )
    train_metrics = train_churn_model(
        batch_id=active_batch_id if persist_to_mongo else None,
        records_df=None if persist_to_mongo else clean_res.cleaned_df,
    )
    return {
        "batch_id": active_batch_id,
        "persisted": persist_counts,
        "drift": drift_summary,
        "training": train_metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run customer churn ETL, feature build, and model training."
    )
    parser.add_argument(
        "--csv-path",
        default="data/raw/churn_messy_seed_42.csv",
        help="Path to input churn CSV file.",
    )
    parser.add_argument("--batch-id", default=None, help="Optional explicit batch ID.")
    parser.add_argument(
        "--reference-batch-id",
        default=None,
        help="Optional baseline batch ID for drift comparison.",
    )
    parser.add_argument(
        "--no-mongo",
        action="store_true",
        help="Skip MongoDB persistence step.",
    )
    args = parser.parse_args()
    summary = run_end_to_end_pipeline(
        csv_path=args.csv_path,
        batch_id=args.batch_id,
        reference_batch_id=args.reference_batch_id,
        persist_to_mongo=not args.no_mongo,
    )
    print("PIPELINE_SUMMARY:", summary)


if __name__ == "__main__":
    main()
