from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
from fastapi.testclient import TestClient

from src.api import app as api_app


class _DummyModel:
    def predict_proba(self, df):
        probs = np.tile([0.2, 0.8], (len(df), 1))
        return probs


def _make_client(monkeypatch, tmp_path: Path, mongo_db: MagicMock | None = None) -> TestClient:
    fake_model_file = tmp_path / "churn_logreg.joblib"
    fake_model_file.write_bytes(b"dummy")
    monkeypatch.setenv("MODEL_PATH", str(fake_model_file))
    monkeypatch.setattr(api_app.joblib, "load", lambda _path: _DummyModel())
    monkeypatch.setattr(
        api_app,
        "build_churn_features",
        lambda df: df.assign(
            estimated_total_spend=0.0,
            calls_per_tenure_month=0.0,
            spend_per_call=0.0,
            is_inactive_30d=0,
            is_high_support_3plus=0,
        ),
    )
    if mongo_db is not None:
        monkeypatch.setattr(api_app, "get_mongo_db", lambda: mongo_db)
    return TestClient(api_app.app)


def test_mongo_health_ok(monkeypatch, tmp_path: Path) -> None:
    mock_db = MagicMock()
    mock_db.name = "churn_mlops"
    mock_db.command.return_value = {"ok": 1.0}

    with _make_client(monkeypatch, tmp_path, mongo_db=mock_db) as client:
        res = client.get("/db/mongo-health")

    assert res.status_code == 200
    assert res.json() == {
        "status": "ok",
        "database": "churn_mlops",
        "collection": api_app.PREDICTION_LOG_COLLECTION,
    }
    mock_db.command.assert_called_with("ping")


def test_mongo_health_unavailable_returns_503(monkeypatch, tmp_path: Path) -> None:
    mock_db = MagicMock()
    mock_db.command.side_effect = RuntimeError("Atlas unreachable")

    with _make_client(monkeypatch, tmp_path, mongo_db=mock_db) as client:
        res = client.get("/db/mongo-health")

    assert res.status_code == 503
    assert "MongoDB connection failed" in res.json()["detail"]


def test_log_prediction_best_effort_inserts_document(monkeypatch) -> None:
    mock_collection = MagicMock()
    mock_db = MagicMock()
    mock_db.__getitem__.return_value = mock_collection
    monkeypatch.setattr(api_app, "get_mongo_db", lambda: mock_db)

    payload = api_app.ChurnPredictionRequest(
        age=28,
        tenure_months=4,
        monthly_spend=799,
        support_calls=3,
        last_login_days=35,
        contract_type="Month-to-Month",
        payment_method="UPI",
    )
    response = api_app.ChurnPredictionResponse(
        churn_probability=0.8,
        churn_prediction=1,
        model_path="artifacts/models/churn_logreg.joblib",
        model_version="churn_logreg",
    )

    api_app._log_prediction_best_effort(payload, response)

    mock_db.__getitem__.assert_called_once_with(api_app.PREDICTION_LOG_COLLECTION)
    mock_collection.insert_one.assert_called_once()
    inserted_doc = mock_collection.insert_one.call_args.args[0]
    assert inserted_doc["churn_probability"] == 0.8
    assert inserted_doc["churn_prediction"] == 1
    assert inserted_doc["model_path"] == "artifacts/models/churn_logreg.joblib"
    assert inserted_doc["inputs"]["payment_method"] == "UPI"
    assert "logged_at" in inserted_doc


def test_log_prediction_best_effort_swallows_errors(monkeypatch) -> None:
    def _broken_db():
        raise ConnectionError("timeout")

    monkeypatch.setattr(api_app, "get_mongo_db", _broken_db)

    payload = api_app.ChurnPredictionRequest()
    response = api_app.ChurnPredictionResponse(
        churn_probability=0.2,
        churn_prediction=0,
        model_path="artifacts/models/churn_logreg.joblib",
        model_version="churn_logreg",
    )

    # Should not raise even when Mongo raises ConnectionError
    api_app._log_prediction_best_effort(payload, response)
    assert SimpleNamespace(ok=True).ok is True
