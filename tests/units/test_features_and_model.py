from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.features.build_features import build_churn_features
from src.models import train_churn as train_module


def test_build_churn_features_handles_zero_tenure_and_ratios() -> None:
    raw = pd.DataFrame(
        [
            {
                "customer_id": "C1",
                "tenure_months": 0,
                "monthly_spend": 500.0,
                "support_calls": 3,
                "last_login_days": 35,
                "churn": 1,
            }
        ]
    )
    featured = build_churn_features(raw)

    assert featured.loc[0, "estimated_total_spend"] == 0.0
    assert featured.loc[0, "calls_per_tenure_month"] == 3.0
    assert featured.loc[0, "spend_per_call"] == pytest.approx(125.0)
    assert featured.loc[0, "is_inactive_30d"] == 1
    assert featured.loc[0, "is_high_support_3plus"] == 1
    assert "churn" in featured.columns


def test_build_churn_features_defaults_missing_numeric_inputs() -> None:
    featured = build_churn_features(pd.DataFrame([{"customer_id": "C1"}]))

    assert featured.loc[0, "estimated_total_spend"] == 0.0
    assert featured.loc[0, "calls_per_tenure_month"] == 0.0
    assert featured.loc[0, "spend_per_call"] == 0.0


def test_train_churn_model_writes_artifact(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    sample_df = pd.DataFrame(
        [
            {
                "customer_id": f"C{i}",
                "tenure_months": float(i + 1),
                "monthly_spend": float(300 + i * 100),
                "support_calls": float(i % 4),
                "last_login_days": float(i * 5),
                "contract_type": "Month-to-Month" if i % 2 == 0 else "Yearly",
                "payment_method": "UPI",
                "churn": i % 2,
            }
            for i in range(20)
        ]
    )
    monkeypatch.setattr(train_module, "load_cleaned_records_df", lambda batch_id=None: sample_df)
    artifact_file = tmp_path / "test_churn_model.joblib"

    metrics = train_module.train_churn_model(output_path=artifact_file)

    assert artifact_file.exists()
    assert metrics["rows_used"] == 20
    assert 0.0 <= metrics["accuracy"] <= 1.0


def test_train_churn_model_can_train_from_provided_records(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    sample_df = pd.DataFrame(
        [
            {
                "customer_id": f"C{i}",
                "tenure_months": float(i + 1),
                "monthly_spend": float(300 + i * 100),
                "support_calls": float(i % 4),
                "last_login_days": float(i * 5),
                "contract_type": "Month-to-Month" if i % 2 == 0 else "One-Year",
                "payment_method": "UPI",
                "churned": i % 2,
            }
            for i in range(20)
        ]
    )
    monkeypatch.setattr(
        train_module,
        "load_cleaned_records_df",
        lambda batch_id=None: pytest.fail(f"Database loader must not be used: {batch_id}"),
    )

    artifact_file = tmp_path / "provided_records_model.joblib"
    metrics = train_module.train_churn_model(records_df=sample_df, output_path=artifact_file)

    assert artifact_file.exists()
    assert metrics["rows_used"] == 20
