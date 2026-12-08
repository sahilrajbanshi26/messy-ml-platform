from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError

from src.api import app as api_app
from src.database.models import PredictionLog


class _DummyModel:
    def predict_proba(self, df):
        probs = np.tile([0.2, 0.8], (len(df), 1))
        return probs


def _make_client(monkeypatch, tmp_path: Path) -> TestClient:
    model_root = tmp_path / "models"
    model_dir = model_root / "approved-test"
    model_dir.mkdir(parents=True)
    (model_dir / "model.joblib").write_bytes(b"dummy")
    (model_root / "approved.json").write_text(
        json.dumps({"approval_status": "approved", "model_version": "approved-test"}),
        encoding="utf-8",
    )
    monkeypatch.setattr(api_app, "MODEL_ROOT", model_root)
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
    return TestClient(api_app.app)


def test_database_health_ok(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(api_app, "check_database_connection", lambda: True)
    with _make_client(monkeypatch, tmp_path) as client:
        response = client.get("/db/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "database": "postgresql"}


def test_database_health_unavailable_returns_503(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        api_app,
        "check_database_connection",
        MagicMock(side_effect=OperationalError("SELECT 1", {}, ConnectionError("offline"))),
    )
    with _make_client(monkeypatch, tmp_path) as client:
        response = client.get("/db/health")
    assert response.status_code == 503
    assert "PostgreSQL connection failed" in response.json()["detail"]


def test_prediction_log_is_written_to_database(monkeypatch) -> None:
    mock_session = MagicMock()

    @contextmanager
    def mock_get_session():
        yield mock_session

    monkeypatch.setattr(api_app, "get_session", mock_get_session)
    payload = api_app.ChurnPredictionRequest(
        customer_id="C-123",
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

    api_app._log_prediction(payload, response)

    logged = mock_session.add.call_args.args[0]
    assert isinstance(logged, PredictionLog)
    assert logged.churn_probability == 0.8
    assert logged.predicted_churn == 1
    assert logged.model_version == "churn_logreg"
    assert logged.customer_id == "C-123"
    assert logged.input_payload["payment_method"] == "UPI"


def test_prediction_log_errors_are_not_silently_discarded(monkeypatch) -> None:
    @contextmanager
    def broken_get_session():
        raise OperationalError("INSERT", {}, ConnectionError("offline"))
        yield

    monkeypatch.setattr(api_app, "get_session", broken_get_session)
    with pytest.raises(OperationalError):
        api_app._log_prediction(
            api_app.ChurnPredictionRequest(),
            api_app.ChurnPredictionResponse(
                churn_probability=0.2,
                churn_prediction=0,
                model_path="model.joblib",
                model_version="test",
            ),
        )
