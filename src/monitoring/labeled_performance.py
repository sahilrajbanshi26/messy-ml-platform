from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sqlalchemy import and_, func, select

from src.database.connection import get_session
from src.database.models import CustomerOutcomeLabel, PredictionLog
from src.monitoring.evidently_monitor import run_evidently_classification


def join_delayed_labels(
    predictions: pd.DataFrame,
    labels: pd.DataFrame,
) -> pd.DataFrame:
    required_predictions = {
        "customer_id",
        "model_version",
        "churn_probability",
        "predicted_churn",
        "predicted_at",
    }
    required_labels = {"customer_id", "churned", "labeled_at"}
    if not required_predictions.issubset(predictions.columns):
        raise ValueError(
            f"Predictions are missing fields: {sorted(required_predictions - set(predictions))}"
        )
    if not required_labels.issubset(labels.columns):
        raise ValueError(f"Labels are missing fields: {sorted(required_labels - set(labels))}")
    if predictions.empty or labels.empty:
        return pd.DataFrame()

    prediction_rows = predictions.copy()
    label_rows = labels.rename(columns={"churned": "actual_churn"}).copy()
    prediction_rows["predicted_at"] = pd.to_datetime(
        prediction_rows["predicted_at"], utc=True, errors="coerce"
    )
    label_rows["labeled_at"] = pd.to_datetime(label_rows["labeled_at"], utc=True, errors="coerce")
    prediction_rows = prediction_rows.dropna(subset=["customer_id", "predicted_at"])
    label_rows = label_rows.dropna(subset=["customer_id", "labeled_at", "actual_churn"])
    prediction_rows = prediction_rows.sort_values("predicted_at")
    label_rows = label_rows.sort_values("labeled_at")
    joined = pd.merge_asof(
        label_rows,
        prediction_rows,
        by="customer_id",
        left_on="labeled_at",
        right_on="predicted_at",
        direction="backward",
        allow_exact_matches=True,
    )
    return joined.dropna(subset=["predicted_at"]).reset_index(drop=True)


def load_delayed_labeled_predictions() -> pd.DataFrame:
    ranked = (
        select(
            CustomerOutcomeLabel.customer_id.label("customer_id"),
            CustomerOutcomeLabel.churned.label("actual_churn"),
            CustomerOutcomeLabel.labeled_at.label("labeled_at"),
            PredictionLog.model_version.label("model_version"),
            PredictionLog.churn_probability.label("churn_probability"),
            PredictionLog.predicted_churn.label("predicted_churn"),
            PredictionLog.predicted_at.label("predicted_at"),
            func.row_number()
            .over(
                partition_by=CustomerOutcomeLabel.id,
                order_by=(PredictionLog.predicted_at.desc(), PredictionLog.id.desc()),
            )
            .label("prediction_rank"),
        )
        .join(
            PredictionLog,
            and_(
                PredictionLog.customer_id == CustomerOutcomeLabel.customer_id,
                PredictionLog.predicted_at <= CustomerOutcomeLabel.labeled_at,
            ),
        )
        .subquery()
    )
    statement = select(ranked).where(ranked.c.prediction_rank == 1)
    with get_session() as session:
        rows = session.execute(statement).mappings().all()
    return pd.DataFrame(
        [
            {
                "customer_id": row["customer_id"],
                "actual_churn": row["actual_churn"],
                "labeled_at": row["labeled_at"],
                "model_version": row["model_version"],
                "churn_probability": row["churn_probability"],
                "predicted_churn": row["predicted_churn"],
                "predicted_at": row["predicted_at"],
            }
            for row in rows
        ]
    )


def _performance_metrics(joined: pd.DataFrame) -> dict[str, Any]:
    if joined.empty:
        return {"status": "unavailable", "reason": "No prediction has a later joined label."}
    actual = pd.to_numeric(joined["actual_churn"], errors="coerce")
    probability = pd.to_numeric(joined["churn_probability"], errors="coerce")
    predicted = pd.to_numeric(joined["predicted_churn"], errors="coerce")
    valid = actual.isin([0, 1]) & probability.notna() & predicted.isin([0, 1])
    measured = joined.loc[valid].copy()
    actual = actual.loc[valid].astype(int)
    probability = probability.loc[valid].astype(float)
    predicted = predicted.loc[valid].astype(int)
    if measured.empty:
        return {
            "status": "unavailable",
            "reason": "Joined labels contain no valid binary outcomes.",
        }

    metrics: dict[str, Any] = {
        "status": "available",
        "labeled_outcomes": int(len(measured)),
        "positive_rate": float(actual.mean()),
        "precision": float(precision_score(actual, predicted, zero_division=0)),
        "recall": float(recall_score(actual, predicted, zero_division=0)),
        "f1": float(f1_score(actual, predicted, zero_division=0)),
        "accuracy": float(accuracy_score(actual, predicted)),
        "roc_auc": None,
        "pr_auc": None,
    }
    if actual.nunique() == 2:
        metrics["roc_auc"] = float(roc_auc_score(actual, probability))
        metrics["pr_auc"] = float(average_precision_score(actual, probability))
    else:
        metrics["reason"] = "ROC-AUC and PR-AUC require both outcome classes."
    return metrics


def evaluate_labeled_performance(joined: pd.DataFrame) -> dict[str, Any]:
    overall = _performance_metrics(joined)
    if joined.empty or "model_version" not in joined:
        return overall
    by_model = {
        str(version): _performance_metrics(model_rows)
        for version, model_rows in joined.groupby("model_version", dropna=False)
    }
    return {**overall, "by_model_version": by_model}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Join delayed customer outcomes to prior predictions and evaluate them."
    )
    parser.add_argument(
        "--out-json",
        default="artifacts/monitoring/labeled_performance.json",
        help="Output path for metrics and Evidently report.",
    )
    args = parser.parse_args()
    joined = load_delayed_labeled_predictions()
    all_performance = evaluate_labeled_performance(joined)
    approved_path = Path("artifacts/models/approved.json")
    approved_version = None
    if approved_path.exists():
        approval = json.loads(approved_path.read_text(encoding="utf-8"))
        if isinstance(approval, dict) and approval.get("approval_status") == "approved":
            approved_version = approval.get("model_version")
    active_rows = (
        joined.loc[joined["model_version"] == approved_version]
        if approved_version and "model_version" in joined
        else pd.DataFrame()
    )
    result = {
        "active_model_version": approved_version,
        "performance": evaluate_labeled_performance(active_rows),
        "by_model_version": all_performance.get("by_model_version", {}),
        "evidently": run_evidently_classification(active_rows),
        "joined_rows": int(len(joined)),
    }
    output = Path(args.out_json)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
