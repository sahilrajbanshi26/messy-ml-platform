from __future__ import annotations

import json
from typing import Any

import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.core.datasets import BinaryClassification
from evidently.presets import ClassificationPreset, DataDriftPreset

DATA_DRIFT_NUMERIC_COLUMNS = (
    "age",
    "tenure_months",
    "monthly_spend",
    "support_calls",
    "last_login_days",
)
DATA_DRIFT_CATEGORICAL_COLUMNS = ("contract_type", "payment_method")


def _snapshot_dict(snapshot: Any) -> dict[str, Any]:
    return json.loads(snapshot.json())


def run_evidently_data_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
) -> dict[str, Any]:
    if reference_df.empty or current_df.empty:
        return {
            "status": "unavailable",
            "reason": "A non-empty reference and current dataset are required.",
        }
    numeric = [
        column
        for column in DATA_DRIFT_NUMERIC_COLUMNS
        if column in reference_df.columns and column in current_df.columns
    ]
    categorical = [
        column
        for column in DATA_DRIFT_CATEGORICAL_COLUMNS
        if column in reference_df.columns and column in current_df.columns
    ]
    if not numeric and not categorical:
        raise ValueError("No compatible monitored columns are present in both datasets.")
    definition = DataDefinition(
        numerical_columns=numeric,
        categorical_columns=categorical,
    )
    reference = Dataset.from_pandas(reference_df, data_definition=definition)
    current = Dataset.from_pandas(current_df, data_definition=definition)
    snapshot = Report([DataDriftPreset()]).run(
        current_data=current,
        reference_data=reference,
    )
    return {"status": "available", "report": _snapshot_dict(snapshot)}


def run_evidently_classification(joined_labels: pd.DataFrame) -> dict[str, Any]:
    if joined_labels.empty:
        return {
            "status": "unavailable",
            "reason": "No prediction has a later joined customer outcome label.",
        }
    required = {
        "actual_churn",
        "predicted_churn",
        "churn_probability",
    }
    if not required.issubset(joined_labels.columns):
        raise ValueError(
            f"Joined labels are missing fields: {sorted(required - set(joined_labels))}"
        )
    if joined_labels["actual_churn"].nunique() < 2:
        return {
            "status": "unavailable",
            "reason": "Classification monitoring requires joined labels from both classes.",
        }
    definition = DataDefinition(
        classification=[
            BinaryClassification(
                target="actual_churn",
                prediction_labels="predicted_churn",
                prediction_probas="churn_probability",
                pos_label=1,
            )
        ]
    )
    dataset = Dataset.from_pandas(joined_labels, data_definition=definition)
    snapshot = Report([ClassificationPreset()]).run(current_data=dataset)
    return {"status": "available", "report": _snapshot_dict(snapshot)}
