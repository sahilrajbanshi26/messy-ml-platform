from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.monitoring.retraining_policy import evaluate_retraining_trigger


def _policy(path: Path) -> Path:
    path.write_text(
        """
quality:
  max_quarantine_rate: 0.25
  trigger_quarantine_rate: 0.1
triggers:
  min_candidate_labeled_rows: 10
  min_new_labeled_rows: 20
  max_psi: 0.2
  labeled_performance:
    enabled: true
    min_outcomes: 5
    metric: roc_auc
    minimum: 0.6
    minimum_drop_from_baseline: 0.05
""",
        encoding="utf-8",
    )
    return path


def test_quality_gate_blocks_training_before_any_retraining_trigger(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Quality gate blocked"):
        evaluate_retraining_trigger(
            labeled_data=pd.DataFrame({"churned": [0] * 10}),
            quarantine_count=3,
            total_input_rows=10,
            drift_report={"max_psi": 1.0},
            policy_path=_policy(tmp_path / "policy.yml"),
        )


def test_drift_or_labeled_performance_trigger_candidate_only(tmp_path: Path) -> None:
    decision = evaluate_retraining_trigger(
        labeled_data=pd.DataFrame({"churned": [0, 1] * 5}),
        quarantine_count=0,
        total_input_rows=10,
        drift_report={"max_psi": 0.25},
        labeled_performance={
            "labeled_outcomes": 10,
            "roc_auc": 0.55,
            "baseline_roc_auc": 0.8,
        },
        policy_path=_policy(tmp_path / "policy.yml"),
    )
    assert decision["candidate_training"] is True
    assert decision["reasons"] == [
        "data_drift",
        "labeled_performance_below_roc_auc_minimum",
    ]


def test_policy_defers_when_no_condition_fires(tmp_path: Path) -> None:
    decision = evaluate_retraining_trigger(
        labeled_data=pd.DataFrame({"churned": [0, 1] * 5}),
        quarantine_count=0,
        total_input_rows=10,
        drift_report={"max_psi": 0.01},
        policy_path=_policy(tmp_path / "policy.yml"),
    )
    assert decision["candidate_training"] is False
    assert decision["deferred_reason"] == "No configured retraining trigger fired."


def test_data_quality_degradation_triggers_candidate_below_hard_gate(tmp_path: Path) -> None:
    decision = evaluate_retraining_trigger(
        labeled_data=pd.DataFrame({"churned": [0, 1] * 5}),
        quarantine_count=2,
        total_input_rows=20,
        drift_report={"max_psi": 0.0},
        policy_path=_policy(tmp_path / "policy.yml"),
    )
    assert decision["candidate_training"] is True
    assert decision["reasons"] == ["data_quality_degradation"]
