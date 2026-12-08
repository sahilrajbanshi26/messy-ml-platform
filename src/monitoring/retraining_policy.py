from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import yaml

DEFAULT_POLICY_PATH = Path("configs/retraining.yml")


def load_retraining_policy(path: Path = DEFAULT_POLICY_PATH) -> dict[str, Any]:
    try:
        policy = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"Could not load retraining policy {path}: {exc}") from exc
    if not isinstance(policy, dict):
        raise ValueError(f"Retraining policy {path} must contain a YAML object.")
    return policy


def evaluate_retraining_trigger(
    labeled_data: pd.DataFrame,
    quarantine_count: int,
    total_input_rows: int,
    drift_report: dict[str, Any],
    labeled_performance: dict[str, Any] | None = None,
    policy_path: Path = DEFAULT_POLICY_PATH,
) -> dict[str, Any]:
    policy = load_retraining_policy(policy_path)
    quality = policy.get("quality", {})
    triggers = policy.get("triggers", {})
    if total_input_rows < 0 or quarantine_count < 0 or quarantine_count > total_input_rows:
        raise ValueError("Input and quarantine row counts are inconsistent.")
    quarantine_rate = quarantine_count / total_input_rows if total_input_rows else 0.0
    max_quarantine_rate = float(quality["max_quarantine_rate"])
    quality_trigger_rate = float(quality.get("trigger_quarantine_rate", max_quarantine_rate))
    if not 0.0 <= quality_trigger_rate <= max_quarantine_rate <= 1.0:
        raise ValueError(
            "Retraining policy quarantine thresholds must satisfy 0 <= trigger <= gate <= 1."
        )
    if quarantine_rate > max_quarantine_rate:
        raise ValueError(
            f"Quality gate blocked candidate training: quarantine rate {quarantine_rate:.3f} "
            f"exceeds {max_quarantine_rate:.3f}."
        )

    target_column = "churned" if "churned" in labeled_data else "churn"
    labeled_count = (
        int(labeled_data[target_column].notna().sum()) if target_column in labeled_data else 0
    )
    min_candidate_rows = int(triggers["min_candidate_labeled_rows"])
    if labeled_count < min_candidate_rows:
        return {
            "candidate_training": False,
            "reasons": [],
            "labeled_rows": labeled_count,
            "quarantine_rate": quarantine_rate,
            "deferred_reason": (
                f"Only {labeled_count} labeled rows; {min_candidate_rows} are required."
            ),
        }

    reasons: list[str] = []
    if quarantine_rate >= quality_trigger_rate:
        reasons.append("data_quality_degradation")
    if labeled_count >= int(triggers["min_new_labeled_rows"]):
        reasons.append("new_labeled_data_volume")
    if float(drift_report.get("max_psi", 0.0)) >= float(triggers["max_psi"]):
        reasons.append("data_drift")

    performance_policy = triggers.get("labeled_performance", {})
    if labeled_performance and performance_policy.get("enabled", False):
        metric = str(performance_policy["metric"])
        outcome_count = int(labeled_performance.get("labeled_outcomes", 0))
        current = labeled_performance.get(metric)
        minimum = float(performance_policy["minimum"])
        baseline = labeled_performance.get(f"baseline_{metric}")
        minimum_drop = float(performance_policy["minimum_drop_from_baseline"])
        enough_outcomes = outcome_count >= int(performance_policy["min_outcomes"])
        if enough_outcomes and isinstance(current, (int, float)):
            if current < minimum:
                reasons.append(f"labeled_performance_below_{metric}_minimum")
            elif isinstance(baseline, (int, float)) and current <= baseline - minimum_drop:
                reasons.append(f"labeled_performance_{metric}_regression")

    return {
        "candidate_training": bool(reasons),
        "reasons": reasons,
        "labeled_rows": labeled_count,
        "quarantine_rate": quarantine_rate,
        "deferred_reason": None if reasons else "No configured retraining trigger fired.",
    }
