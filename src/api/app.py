from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.database.mongo import get_mongo_db
from src.features.build_features import build_churn_features
from src.models.train_churn import ARTIFACT_DIR

DEFAULT_MODEL_PATH = ARTIFACT_DIR / "churn_logreg.joblib"
PREDICTION_LOG_COLLECTION = "prediction_logs"


class ChurnPredictionRequest(BaseModel):
    tenure_months: float = Field(default=0.0, ge=0.0)
    monthly_spend: float = Field(default=0.0, ge=0.0)
    support_calls: float = Field(default=0.0, ge=0.0)
    last_login_days: float = Field(default=0.0, ge=0.0)
    contract_type: str = Field(default="Month-to-Month")
    payment_method: str = Field(default="UPI")


class ChurnPredictionResponse(BaseModel):
    churn_probability: float
    churn_prediction: int
    model_path: str


def _log_prediction_best_effort(
    payload: ChurnPredictionRequest,
    response: ChurnPredictionResponse,
) -> None:
    doc: dict[str, Any] = {
        "logged_at": datetime.now(UTC),
        "model_path": response.model_path,
        "churn_probability": response.churn_probability,
        "churn_prediction": response.churn_prediction,
        "inputs": payload.model_dump(),
    }
    try:
        db = get_mongo_db()
        db[PREDICTION_LOG_COLLECTION].insert_one(doc)
    except Exception:
        return


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    model_path = Path(DEFAULT_MODEL_PATH)
    if not model_path.exists():
        raise RuntimeError(f"Model artifact not found at {model_path}")
    app.state.model = joblib.load(model_path)
    app.state.model_path = str(model_path)
    yield


app = FastAPI(title="Customer Churn Inference API", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, Any]:
    loaded = hasattr(app.state, "model") and app.state.model is not None
    return {"status": "ok", "model_loaded": loaded}


@app.post("/predict", response_model=ChurnPredictionResponse)
def predict(payload: ChurnPredictionRequest) -> ChurnPredictionResponse:
    model = getattr(app.state, "model", None)
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")

    raw_df = pd.DataFrame([payload.model_dump()])
    featured_df = build_churn_features(raw_df)
    prob = float(model.predict_proba(featured_df)[0, 1])
    pred = int(prob >= 0.5)
    result = ChurnPredictionResponse(
        churn_probability=round(prob, 4),
        churn_prediction=pred,
        model_path=app.state.model_path,
    )
    _log_prediction_best_effort(payload, result)
    return result
