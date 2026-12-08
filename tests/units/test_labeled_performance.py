from __future__ import annotations

import pandas as pd

from src.monitoring.labeled_performance import (
    evaluate_labeled_performance,
    join_delayed_labels,
)


def test_delayed_labels_join_to_latest_prediction_before_label_time() -> None:
    predictions = pd.DataFrame(
        [
            {
                "customer_id": "C-1",
                "model_version": "v1",
                "churn_probability": 0.1,
                "predicted_churn": 0,
                "predicted_at": "2025-01-01T00:00:00Z",
            },
            {
                "customer_id": "C-1",
                "model_version": "v2",
                "churn_probability": 0.8,
                "predicted_churn": 1,
                "predicted_at": "2025-02-01T00:00:00Z",
            },
            {
                "customer_id": "C-1",
                "model_version": "v3",
                "churn_probability": 0.9,
                "predicted_churn": 1,
                "predicted_at": "2025-04-01T00:00:00Z",
            },
            {
                "customer_id": "C-2",
                "model_version": "v2",
                "churn_probability": 0.2,
                "predicted_churn": 0,
                "predicted_at": "2025-01-15T00:00:00Z",
            },
        ]
    )
    labels = pd.DataFrame(
        [
            {
                "customer_id": "C-1",
                "churned": 1,
                "labeled_at": "2025-03-01T00:00:00Z",
            },
            {
                "customer_id": "C-2",
                "churned": 0,
                "labeled_at": "2025-02-01T00:00:00Z",
            },
            {
                "customer_id": "C-3",
                "churned": 1,
                "labeled_at": "2025-02-01T00:00:00Z",
            },
        ]
    )

    joined = join_delayed_labels(predictions, labels)
    assert len(joined) == 2
    c1 = joined.loc[joined["customer_id"] == "C-1"].iloc[0]
    assert c1["model_version"] == "v2"
    assert c1["actual_churn"] == 1
    assert joined.loc[joined["customer_id"] == "C-2", "model_version"].iloc[0] == "v2"
    measured = evaluate_labeled_performance(joined)
    assert measured["by_model_version"]["v2"]["labeled_outcomes"] == 2


def test_performance_metrics_do_not_claim_auc_for_single_class() -> None:
    report = evaluate_labeled_performance(
        pd.DataFrame(
            {
                "actual_churn": [0, 0],
                "churn_probability": [0.2, 0.3],
                "predicted_churn": [0, 0],
            }
        )
    )
    assert report["status"] == "available"
    assert report["labeled_outcomes"] == 2
    assert report["roc_auc"] is None
    assert "both outcome classes" in report["reason"]
