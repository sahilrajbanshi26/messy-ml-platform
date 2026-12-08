from __future__ import annotations

import json
from pathlib import Path

import mlflow
import pytest
from mlflow.tracking import MlflowClient

from src.models.model_registry import approve_candidate, rollback_approved_model


def _create_candidate(
    root: Path,
    model_name: str,
    version: str,
    registry_version: str,
    metrics: dict[str, float] | None = None,
) -> None:
    candidate_dir = root / version
    candidate_dir.mkdir(parents=True)
    model_file = candidate_dir / "model.joblib"
    model_file.write_bytes(b"test-model-artifact")
    candidate_metrics = metrics or {"roc_auc": 0.8, "pr_auc": 0.4}
    (candidate_dir / "metrics.json").write_text(
        json.dumps(
            {
                "selected_model": "baseline_logreg",
                "baseline_logreg": candidate_metrics,
            }
        ),
        encoding="utf-8",
    )
    (candidate_dir / "manifest.json").write_text(
        json.dumps(
            {
                "model_version": version,
                "candidate_status": "pending_approval",
                "artifact_path": model_file.as_posix(),
                "mlflow": {
                    "registered_model_name": model_name,
                    "registered_model_version": registry_version,
                },
            }
        ),
        encoding="utf-8",
    )


def _register_test_model(client: MlflowClient, name: str, version: str) -> None:
    if client.get_registered_model(name) is None:
        client.create_registered_model(name)
    created = client.create_model_version(
        name,
        source=f"file:///tmp/{version}/model.joblib",
        run_id=None,
    )
    client.set_model_version_tag(name, str(created.version), "approval_status", "pending")


def test_approval_promotion_and_rollback_preserve_previous_model(tmp_path: Path) -> None:
    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri, registry_uri=tracking_uri)
    model_name = "test-churn-registry"
    client.create_registered_model(model_name)
    root = tmp_path / "models"
    root.mkdir()
    policy = tmp_path / "policy.yml"
    policy.write_text("minimum_metrics: {roc_auc: 0.6, pr_auc: 0.2}\n", encoding="utf-8")

    for version, registry_version in (("candidate-one", "1"), ("candidate-two", "2")):
        _create_candidate(root, model_name, version, registry_version)
        _register_test_model(client, model_name, version)
        pointer = approve_candidate(
            version,
            out_root=root,
            reason="reviewed",
            tracking_uri=tracking_uri,
            approval_policy_path=policy,
        )
        assert pointer["model_version"] == version

    current = json.loads((root / "approved.json").read_text(encoding="utf-8"))
    previous = json.loads((root / "previous_approved.json").read_text(encoding="utf-8"))
    assert current["model_version"] == "candidate-two"
    assert previous["model_version"] == "candidate-one"
    assert client.get_model_version_by_alias(model_name, "champion").version == 2

    rolled_back = rollback_approved_model(out_root=root, tracking_uri=tracking_uri)
    assert rolled_back["model_version"] == "candidate-one"
    assert client.get_model_version_by_alias(model_name, "champion").version == 1


def test_approval_rejects_candidate_below_configured_metric_policy(tmp_path: Path) -> None:
    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri, registry_uri=tracking_uri)
    model_name = "test-churn-rejected"
    client.create_registered_model(model_name)
    root = tmp_path / "models"
    root.mkdir()
    _create_candidate(
        root,
        model_name,
        "candidate-low",
        "1",
        {"roc_auc": 0.5, "pr_auc": 0.1},
    )
    _register_test_model(client, model_name, "candidate-low")
    policy = tmp_path / "policy.yml"
    policy.write_text("minimum_metrics: {roc_auc: 0.6, pr_auc: 0.2}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="did not meet approval policy"):
        approve_candidate(
            "candidate-low",
            out_root=root,
            tracking_uri=tracking_uri,
            approval_policy_path=policy,
        )
    assert not (root / "approved.json").exists()
