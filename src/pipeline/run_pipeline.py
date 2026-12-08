from __future__ import annotations

import argparse
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from src.database.persist_batch import persist_churn_batch
from src.ingestion.ingest_csv import build_batch_id, load_raw_csv
from src.models.evaluate_and_register import run as evaluate_candidate
from src.monitoring.drift_check import compute_batch_drift
from src.monitoring.retraining_policy import evaluate_retraining_trigger
from src.preprocessing.clean_churn import clean_and_quarantine_churn
from src.validation.validate_churn import validate_churn_dataframe


def run_end_to_end_pipeline(
    csv_path: str | Path = "data/raw/churn_messy_seed_42.csv",
    batch_id: str | None = None,
    reference_batch_id: str | None = None,
    persist_to_database: bool = True,
) -> dict[str, Any]:
    if not persist_to_database and reference_batch_id:
        raise ValueError("reference_batch_id requires database persistence.")

    active_batch_id = batch_id or build_batch_id()
    source_path = Path(csv_path)
    raw_df = load_raw_csv(source_path)
    val_res = validate_churn_dataframe(raw_df)
    clean_res = clean_and_quarantine_churn(val_res, active_batch_id)
    quarantine_combined = clean_res.quarantine_df

    persist_counts: dict[str, int] | None = None
    if persist_to_database:
        persist_counts = persist_churn_batch(
            batch_id=active_batch_id,
            raw_df=raw_df,
            cleaned_df=clean_res.cleaned_df,
            quarantine_df=quarantine_combined,
            source_name=source_path.name,
        )

    drift_summary = compute_batch_drift(
        current_df=clean_res.cleaned_df,
        reference_df=None if persist_to_database else pd.DataFrame(),
        batch_id=active_batch_id,
        reference_batch_id=reference_batch_id,
        persist_report=persist_to_database,
    )
    decision = evaluate_retraining_trigger(
        labeled_data=clean_res.cleaned_df,
        quarantine_count=len(quarantine_combined),
        total_input_rows=len(raw_df),
        drift_report=drift_summary,
    )
    train_metrics = None
    if decision["candidate_training"]:
        safe_batch_id = re.sub(r"[^A-Za-z0-9._-]+", "-", active_batch_id).strip("-._")[:24]
        candidate_version = (
            f"candidate-{safe_batch_id or 'batch'}-{datetime.now(UTC).strftime('%Y%m%d%H%M%S%f')}"
        )
        train_metrics = evaluate_candidate(
            version=candidate_version,
            records_df=clean_res.cleaned_df,
        )
    return {
        "batch_id": active_batch_id,
        "persisted": persist_counts,
        "drift": drift_summary,
        "retraining_decision": decision,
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
        "--no-persist",
        action="store_true",
        help="Skip PostgreSQL persistence step.",
    )
    args = parser.parse_args()
    summary = run_end_to_end_pipeline(
        csv_path=args.csv_path,
        batch_id=args.batch_id,
        reference_batch_id=args.reference_batch_id,
        persist_to_database=not args.no_persist,
    )
    print("PIPELINE_SUMMARY:", summary)


if __name__ == "__main__":
    main()
