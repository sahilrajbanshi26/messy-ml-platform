from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.api import app as api_app
from src.features.build_features import build_churn_features


def _build_test_model() -> Pipeline:
    featured_x = build_churn_features(
        pd.DataFrame(
            [
                {
                    "tenure_months": 2.0,
                    "monthly_spend": 400.0,
                    "support_calls": 3.0,
                    "last_login_days": 30.0,
                    "contract_type": "Month-to-Month",
                    "payment_method": "UPI",
                },
                {
                    "tenure_months": 12.0,
                    "monthly_spend": 1200.0,
                    "support_calls": 0.0,
                    "last_login_days": 2.0,
                    "contract_type": "Yearly",
                    "payment_method": "Card",
                },
            ]
        )
    )
    num_cols = featured_x.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = [c for c in featured_x.columns if c not in num_cols]
    for col in cat_cols:
        featured_x[col] = featured_x[col].astype(str)

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                num_cols,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                cat_cols,
            ),
        ]
    )
    pipe = Pipeline(
        steps=[
            ("prep", preprocessor),
            ("clf", DummyClassifier(strategy="prior")),
        ]
    )
    pipe.fit(featured_x, pd.Series([1, 0]))
    return pipe


def test_health_auth_cors_and_predict_endpoints(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("CHURN_API_KEY", "test-secret-key")

    model_file = tmp_path / "api_test_model.joblib"
    joblib.dump(_build_test_model(), model_file)
    monkeypatch.setenv("MODEL_PATH", str(model_file))

    sample_payload = {
        "tenure_months": 2,
        "monthly_spend": 400,
        "support_calls": 3,
        "last_login_days": 30,
    }
    monkeypatch.setenv(
        "CORS_ORIGINS",
        "https://client.example.com,http://localhost:8501",
    )

    with TestClient(api_app.app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["status"] == "ok"
        assert health_resp.json()["model_loaded"] is True

        unauth_resp = client.post("/predict", json=sample_payload)
        assert unauth_resp.status_code == 401
        assert unauth_resp.json()["path"] == "/predict"

        cors_resp = client.options(
            "/predict",
            headers={
                "Origin": "https://client.example.com",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type,x-api-key",
            },
        )
        assert cors_resp.status_code == 200
        assert cors_resp.headers["access-control-allow-origin"] == "https://client.example.com"
        assert cors_resp.headers["access-control-allow-headers"] == "Content-Type, X-API-Key"

        ui_cors_resp = client.options(
            "/predict",
            headers={
                "Origin": "http://localhost:8501",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type,x-api-key",
            },
        )
        assert ui_cors_resp.status_code == 200

        pred_resp = client.post(
            "/predict",
            json=sample_payload,
            headers={"X-API-Key": "test-secret-key"},
        )
        assert pred_resp.status_code == 200
        body = pred_resp.json()
        assert 0.0 <= body["churn_probability"] <= 1.0
        assert body["churn_prediction"] in (0, 1)
        assert body["model_version"] == "api_test_model"

    assert api_app._model_version_from_path("artifacts/models/v1.0.0/model.joblib") == "v1.0.0"


def test_unhandled_error_returns_structured_500(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("CHURN_API_KEY", "test-secret-key")
    model_file = tmp_path / "api_test_model.joblib"
    joblib.dump(_build_test_model(), model_file)
    monkeypatch.setenv("MODEL_PATH", str(model_file))

    with TestClient(api_app.app, raise_server_exceptions=False) as client:
        api_app.app.state.model = None
        err_resp = client.post(
            "/predict",
            json={"tenure_months": 1},
            headers={"X-API-Key": "test-secret-key"},
        )
        assert err_resp.status_code == 503
        assert err_resp.json()["path"] == "/predict"
