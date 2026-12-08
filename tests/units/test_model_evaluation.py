from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

import joblib
import pandas as pd
from mlflow.tracking import MlflowClient

from src.models.evaluate_and_register import CATEGORICAL_COLS, NUMERIC_COLS, run


def test_evaluate_and_register_writes_artifacts_and_manifest(tmp_path: Path) -> None:
    out_root = tmp_path / "models"
    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    experiment_name = f"test-{uuid4().hex}"
    result = run(
        version="v1.0.0-test",
        data_csv=None,
        out_root=out_root,
        tracking_uri=tracking_uri,
        experiment_name=experiment_name,
    )

    version_dir = out_root / "v1.0.0-test"
    model_file = version_dir / "model.joblib"
    metrics_file = version_dir / "metrics.json"
    manifest_file = version_dir / "manifest.json"
    latest_file = out_root / "latest.json"

    assert model_file.exists()
    assert metrics_file.exists()
    assert manifest_file.exists()
    assert not latest_file.exists()
    assert result["candidate"]["approval_status"] == "pending"

    metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
    assert metrics["selected_model"] in {"logreg_baseline", "random_forest_challenger"}
    for key in ("roc_auc", "precision", "recall", "f1", "accuracy"):
        assert 0.0 <= metrics["baseline_logreg"][key] <= 1.0
        assert 0.0 <= metrics["challenger_rf"][key] <= 1.0

    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert manifest["model_version"] == "v1.0.0-test"
    assert manifest["rows_total"] == 1200
    assert len(manifest["dataset_sha256_16"]) == 16
    assert manifest["features"]["numeric"] == NUMERIC_COLS
    assert manifest["features"]["categorical"] == CATEGORICAL_COLS

    assert manifest["candidate_status"] == "pending_approval"
    assert manifest["dataset_sha256"] == manifest["dataset_version"]
    client = MlflowClient(tracking_uri=tracking_uri, registry_uri=tracking_uri)
    registered = client.get_model_version(
        manifest["mlflow"]["registered_model_name"],
        manifest["mlflow"]["registered_model_version"],
    )
    assert registered.tags["approval_status"] == "pending"
    assert client.get_experiment_by_name(experiment_name) is not None

    loaded = joblib.load(model_file)
    sample = pd.DataFrame(
        [
            {
                "age": 28.0,
                "tenure_months": 2.0,
                "monthly_spend": 400.0,
                "support_calls": 3.0,
                "last_login_days": 30.0,
                "estimated_total_spend": 800.0,
                "calls_per_tenure_month": 1.5,
                "spend_per_call": 133.33,
                "is_inactive_30d": 1,
                "is_high_support_3plus": 1,
                "contract_type": "Month-to-Month",
                "payment_method": "UPI",
            }
        ]
    )
    probs = loaded.predict_proba(sample)[:, 1]
    assert probs.shape == (1,)
    assert 0.0 <= float(probs[0]) <= 1.0
    assert result["manifest"]["model_version"] == "v1.0.0-test"
