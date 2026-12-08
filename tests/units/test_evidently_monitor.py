from __future__ import annotations

import pandas as pd

from src.monitoring.evidently_monitor import (
    run_evidently_classification,
    run_evidently_data_drift,
)


def test_evidently_data_drift_report_runs_for_reference_and_current_data() -> None:
    reference = pd.DataFrame(
        {
            "age": [20, 30, 40, 50],
            "contract_type": ["Monthly", "Annual", "Monthly", "Annual"],
        }
    )
    current = pd.DataFrame(
        {
            "age": [22, 33, 45, 55],
            "contract_type": ["Annual", "Annual", "Monthly", "Monthly"],
        }
    )
    result = run_evidently_data_drift(reference, current)
    assert result["status"] == "available"
    assert "report" in result


def test_evidently_classification_requires_joined_binary_labels() -> None:
    result = run_evidently_classification(
        pd.DataFrame(
            {
                "actual_churn": [0, 1, 0, 1],
                "predicted_churn": [0, 1, 1, 0],
                "churn_probability": [0.1, 0.9, 0.7, 0.3],
            }
        )
    )
    assert result["status"] == "available"
    assert "report" in result
    unavailable = run_evidently_classification(
        pd.DataFrame(
            {
                "actual_churn": [0, 0],
                "predicted_churn": [0, 1],
                "churn_probability": [0.1, 0.8],
            }
        )
    )
    assert unavailable["status"] == "unavailable"
    assert run_evidently_classification(pd.DataFrame())["status"] == "unavailable"
