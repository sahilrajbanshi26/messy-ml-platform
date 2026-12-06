from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

from src.models.evaluate_and_register import CATEGORICAL_COLS, NUMERIC_COLS, run


def test_evaluate_and_register_writes_artifacts_and_manifest(tmp_path: Path) -> None:
    out_root = tmp_path / "models"
    result = run(version="v1.0.0-test", data_csv=None, out_root=out_root)

    version_dir = out_root / "v1.0.0-test"
    model_file = version_dir / "model.joblib"
    metrics_file = version_dir / "metrics.json"
    manifest_file = version_dir / "manifest.json"
    latest_file = out_root / "latest.json"

    assert model_file.exists()
    assert metrics_file.exists()
    assert manifest_file.exists()
    assert latest_file.exists()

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

    latest = json.loads(latest_file.read_text(encoding="utf-8"))
    assert latest["model_version"] == "v1.0.0-test"
    assert latest["artifact_path"].endswith("v1.0.0-test/model.joblib")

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
