from __future__ import annotations

import argparse
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from prefect import flow, get_run_logger, task

from src.database.persist_batch import persist_churn_batch
from src.features.build_features import load_cleaned_records_df
from src.ingestion.ingest_csv import build_batch_id, load_raw_csv
from src.models.evaluate_and_register import run as evaluate_candidate
from src.models.model_registry import approve_candidate, rollback_approved_model
from src.monitoring.drift_check import compute_batch_drift
from src.monitoring.evidently_monitor import (
    run_evidently_classification,
    run_evidently_data_drift,
)
from src.monitoring.labeled_performance import (
    evaluate_labeled_performance,
    load_delayed_labeled_predictions,
)
from src.monitoring.retraining_policy import evaluate_retraining_trigger
from src.preprocessing.clean_churn import clean_and_quarantine_churn
from src.validation.validate_churn import validate_churn_dataframe


@task(name="ingest-csv", retries=2, retry_delay_seconds=5, log_prints=True)
def ingest_csv_task(csv_path: str) -> pd.DataFrame:
    logger = get_run_logger()
    try:
        raw_df = load_raw_csv(csv_path)
        logger.info("Read %s raw rows from %s", len(raw_df), csv_path)
        return raw_df
    except Exception:
        logger.exception("CSV ingestion failed for %s", csv_path)
        raise


@task(name="validate-and-clean", retries=1, retry_delay_seconds=3, log_prints=True)
def validate_clean_task(raw_df: pd.DataFrame, batch_id: str) -> dict[str, Any]:
    logger = get_run_logger()
    try:
        validation = validate_churn_dataframe(raw_df)
        cleaning = clean_and_quarantine_churn(validation, batch_id)
        quarantine_df = cleaning.quarantine_df
        logger.info(
            "Validated batch %s: %s cleaned, %s quarantined",
            batch_id,
            len(cleaning.cleaned_df),
            len(quarantine_df),
        )
        return {
            "cleaned_df": cleaning.cleaned_df,
            "quarantine_df": quarantine_df,
        }
    except Exception:
        logger.exception("Validation/cleaning failed for batch %s", batch_id)
        raise


@task(name="persist-batch", retries=2, retry_delay_seconds=5, log_prints=True)
def persist_batch_task(
    batch_id: str,
    raw_df: pd.DataFrame,
    cleaned_df: pd.DataFrame,
    quarantine_df: pd.DataFrame,
    source_name: str,
) -> dict[str, int]:
    logger = get_run_logger()
    try:
        counts = persist_churn_batch(
            batch_id=batch_id,
            raw_df=raw_df,
            cleaned_df=cleaned_df,
            quarantine_df=quarantine_df,
            source_name=source_name,
        )
        logger.info("Persisted batch %s: %s", batch_id, counts)
        return counts
    except Exception:
        logger.exception("PostgreSQL persistence failed for batch %s", batch_id)
        raise


@task(name="compute-data-drift", retries=2, retry_delay_seconds=5, log_prints=True)
def drift_task(
    batch_id: str,
    current_df: pd.DataFrame,
    reference_batch_id: str | None,
    persist_report: bool,
) -> dict[str, Any]:
    logger = get_run_logger()
    try:
        report = compute_batch_drift(
            current_df=current_df,
            reference_df=(
                pd.DataFrame() if not persist_report and reference_batch_id is None else None
            ),
            batch_id=batch_id,
            reference_batch_id=reference_batch_id,
            persist_report=persist_report,
        )
        logger.info(
            "Drift check for %s finished with status=%s max_psi=%s",
            batch_id,
            report["status"],
            report["max_psi"],
        )
        return report
    except Exception:
        logger.exception("Data drift check failed for batch %s", batch_id)
        raise


@task(name="evaluate-retraining-policy", log_prints=True)
def retraining_decision_task(
    cleaned_df: pd.DataFrame,
    quarantine_df: pd.DataFrame,
    raw_row_count: int,
    drift_report: dict[str, Any],
    labeled_performance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return evaluate_retraining_trigger(
        labeled_data=cleaned_df,
        quarantine_count=len(quarantine_df),
        total_input_rows=raw_row_count,
        drift_report=drift_report,
        labeled_performance=labeled_performance,
    )


@task(name="load-drift-reference", retries=2, retry_delay_seconds=5)
def load_drift_reference_task(
    current_batch_id: str,
    reference_batch_id: str | None,
) -> pd.DataFrame:
    if reference_batch_id:
        return load_cleaned_records_df(batch_id=reference_batch_id)
    history = load_cleaned_records_df()
    if history.empty or "batch_id" not in history:
        return pd.DataFrame()
    return history.loc[history["batch_id"] != current_batch_id].copy()


@task(name="evidently-data-drift", retries=1, retry_delay_seconds=3, log_prints=True)
def evidently_data_drift_task(
    batch_id: str,
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
) -> dict[str, Any]:
    result = run_evidently_data_drift(reference_df, current_df)
    if result["status"] == "available":
        safe_id = re.sub(r"[^A-Za-z0-9._-]+", "-", batch_id)
        path = Path("artifacts/monitoring") / f"evidently-drift-{safe_id}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


@task(name="monitor-delayed-label-performance", retries=2, retry_delay_seconds=5, log_prints=True)
def labeled_performance_task() -> dict[str, Any]:
    joined = load_delayed_labeled_predictions()
    all_performance = evaluate_labeled_performance(joined)
    pointer_path = Path("artifacts/models/approved.json")
    approved_version = None
    if pointer_path.exists():
        approval = json.loads(pointer_path.read_text(encoding="utf-8"))
        if isinstance(approval, dict) and approval.get("approval_status") == "approved":
            approved_version = approval.get("model_version")
    active_rows = (
        joined.loc[joined["model_version"] == approved_version]
        if approved_version and "model_version" in joined
        else pd.DataFrame()
    )
    performance = evaluate_labeled_performance(active_rows)
    classification_report = run_evidently_classification(active_rows)
    result = {
        "active_model_version": approved_version,
        "performance": performance,
        "by_model_version": all_performance.get("by_model_version", {}),
        "evidently": classification_report,
    }
    if joined.empty:
        return result
    path = Path("artifacts/monitoring/labeled_performance.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


@task(name="train-and-evaluate-candidate", log_prints=True)
def train_candidate_task(batch_id: str, cleaned_df: pd.DataFrame) -> dict[str, Any]:
    logger = get_run_logger()
    safe_batch_id = re.sub(r"[^A-Za-z0-9._-]+", "-", batch_id).strip("-._")[:24]
    version = f"candidate-{safe_batch_id or 'batch'}-{datetime.now(UTC).strftime('%Y%m%d%H%M%S%f')}"
    try:
        candidate = evaluate_candidate(version=version, records_df=cleaned_df)
        logger.info("Created candidate %s; approval remains a separate manual action.", version)
        return candidate
    except Exception:
        logger.exception("Candidate training/evaluation failed for batch %s", batch_id)
        raise


@flow(name="customer-churn-batch-pipeline", log_prints=True)
def run_pipeline_flow(
    csv_path: str = "data/raw/churn_messy_seed_42.csv",
    batch_id: str | None = None,
    reference_batch_id: str | None = None,
    persist_to_database: bool = True,
    labeled_performance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    logger = get_run_logger()
    active_batch_id = batch_id or build_batch_id()
    raw_df = ingest_csv_task(csv_path)
    batch_data = validate_clean_task(raw_df, active_batch_id)
    cleaned_df = batch_data["cleaned_df"]
    quarantine_df = batch_data["quarantine_df"]

    persisted_counts = None
    if persist_to_database:
        persisted_counts = persist_batch_task(
            active_batch_id,
            raw_df,
            cleaned_df,
            quarantine_df,
            Path(csv_path).name,
        )

    drift_report = drift_task(
        active_batch_id,
        cleaned_df,
        reference_batch_id,
        persist_to_database,
    )
    if persist_to_database:
        reference_df = load_drift_reference_task(active_batch_id, reference_batch_id)
        evidently_drift = evidently_data_drift_task(active_batch_id, reference_df, cleaned_df)
        label_monitoring = labeled_performance_task()
    else:
        evidently_drift = {
            "status": "unavailable",
            "reason": "Evidently reference data requires persisted history.",
        }
        label_monitoring = {
            "performance": {
                "status": "unavailable",
                "reason": "Delayed labels are loaded from PostgreSQL.",
            },
            "evidently": {"status": "unavailable"},
        }
    active_performance = labeled_performance or label_monitoring["performance"]
    decision = retraining_decision_task(
        cleaned_df,
        quarantine_df,
        len(raw_df),
        drift_report,
        active_performance,
    )
    candidate = None
    if decision["candidate_training"]:
        candidate = train_candidate_task(active_batch_id, cleaned_df)
    else:
        logger.info(
            "No candidate training triggered for %s: %s",
            active_batch_id,
            decision["deferred_reason"],
        )

    return {
        "batch_id": active_batch_id,
        "persisted": persisted_counts,
        "drift": drift_report,
        "evidently_data_drift": evidently_drift,
        "labeled_monitoring": label_monitoring,
        "retraining_decision": decision,
        "candidate": candidate,
        "approval_required": candidate is not None,
    }


@flow(name="approve-churn-model", log_prints=True)
def promote_model_flow(version: str, reason: str) -> dict[str, Any]:
    """Promotion is invoked explicitly; batch and retraining flows never call it."""
    logger = get_run_logger()
    logger.info("Explicit approval requested for candidate %s", version)
    return approve_candidate(version=version, reason=reason)


@flow(name="rollback-churn-model", log_prints=True)
def rollback_model_flow(version: str | None = None) -> dict[str, Any]:
    logger = get_run_logger()
    logger.warning("Explicit model rollback requested to %s", version or "previous approved model")
    return rollback_approved_model(version=version)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Prefect churn MLOps flows locally.")
    commands = parser.add_subparsers(dest="action", required=True)
    run_parser = commands.add_parser("run")
    run_parser.add_argument("--csv-path", default="data/raw/churn_messy_seed_42.csv")
    run_parser.add_argument("--batch-id", default=None)
    run_parser.add_argument("--reference-batch-id", default=None)
    run_parser.add_argument("--no-persist", action="store_true")
    approve_parser = commands.add_parser("approve")
    approve_parser.add_argument("--version", required=True)
    approve_parser.add_argument("--reason", default="Manual review")
    rollback_parser = commands.add_parser("rollback")
    rollback_parser.add_argument("--version", default=None)
    args = parser.parse_args()

    if args.action == "run":
        outcome = run_pipeline_flow(
            csv_path=args.csv_path,
            batch_id=args.batch_id,
            reference_batch_id=args.reference_batch_id,
            persist_to_database=not args.no_persist,
        )
    elif args.action == "approve":
        outcome = promote_model_flow(version=args.version, reason=args.reason)
    else:
        outcome = rollback_model_flow(version=args.version)
    print(outcome)


if __name__ == "__main__":
    main()
