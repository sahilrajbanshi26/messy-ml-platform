from __future__ import annotations

import json
import os
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Request, Response, Security, status
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from prometheus_client import Counter
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel, Field

from src.database.mongo import get_mongo_db
from src.features.build_features import build_churn_features
from src.models.train_churn import ARTIFACT_DIR

# ============================================================
# CONFIGURATION
# ============================================================

DEFAULT_MODEL_PATH = ARTIFACT_DIR / "churn_logreg.joblib"

PREDICTION_LOG_COLLECTION = "prediction_logs"

API_KEY_HEADER_NAME = "X-API-Key"

DEFAULT_DEV_API_KEY = "dev-local-churn-key"


# ============================================================
# PROMETHEUS METRICS
# ============================================================

CHURN_PREDICTIONS_TOTAL = Counter(
    "churn_predictions_total",
    "Total number of churn predictions served",
    labelnames=["prediction", "model_version"],
)


# ============================================================
# MODEL PATH RESOLUTION
# ============================================================


def _resolve_model_path(
    default_path: str = "artifacts/models/churn_logreg.joblib",
) -> str:

    env_path = os.getenv("MODEL_PATH", "").strip()

    if env_path:
        return env_path

    latest_file = Path("artifacts/models/latest.json")

    if latest_file.exists():
        try:
            latest_data = json.loads(latest_file.read_text(encoding="utf-8"))

            candidate = str(latest_data.get("artifact_path", "")).strip()

            if candidate and Path(candidate).exists():
                return candidate

        except (OSError, ValueError, TypeError):
            pass

    return default_path


# ============================================================
# API KEY AUTHENTICATION
# ============================================================

api_key_header = APIKeyHeader(
    name=API_KEY_HEADER_NAME,
    auto_error=False,
)


def _expected_api_key() -> str:

    configured = os.getenv("CHURN_API_KEY", "").strip()

    return configured if configured else DEFAULT_DEV_API_KEY


def verify_api_key(
    provided_key: str | None = Security(api_key_header),
) -> str:

    expected = _expected_api_key()

    if not provided_key or provided_key != expected:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-API-Key header.",
        )

    return provided_key


# ============================================================
# CORS CONFIGURATION
# ============================================================


def _allowed_origins() -> list[str]:

    raw = os.getenv(
        "CORS_ORIGINS",
        "http://localhost:3000,http://localhost:8000,http://localhost:8501",
    )

    origins = [item.strip() for item in raw.split(",") if item.strip()]

    return (
        origins
        if origins
        else [
            "http://localhost:3000",
            "http://localhost:8000",
            "http://localhost:8501",
        ]
    )


def _model_version_from_path(model_path: str) -> str:
    path = Path(model_path)
    return path.parent.name if path.name == "model.joblib" else path.stem


# ============================================================
# PYDANTIC REQUEST MODEL
# ============================================================


class ChurnPredictionRequest(BaseModel):
    age: float = Field(default=30.0, ge=0.0)

    tenure_months: float = Field(default=0.0, ge=0.0)

    monthly_spend: float = Field(default=0.0, ge=0.0)

    support_calls: float = Field(default=0.0, ge=0.0)

    last_login_days: float = Field(default=0.0, ge=0.0)

    contract_type: str = Field(default="Month-to-Month")

    payment_method: str = Field(default="UPI")


# ============================================================
# PYDANTIC RESPONSE MODEL
# ============================================================


class ChurnPredictionResponse(BaseModel):
    churn_probability: float

    churn_prediction: int

    model_path: str

    model_version: str


# ============================================================
# MONGODB PREDICTION LOGGING
# ============================================================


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
        # Prediction should still succeed if MongoDB is unavailable.
        return


# ============================================================
# FASTAPI LIFESPAN / MODEL LOADING
# ============================================================


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:

    resolved_path = Path(_resolve_model_path(str(DEFAULT_MODEL_PATH)))

    if not resolved_path.exists():
        raise RuntimeError(f"Model artifact not found at {resolved_path}")

    # Load trained churn prediction model.
    app.state.model = joblib.load(resolved_path)

    app.state.model_path = str(resolved_path)

    # MongoDB connection check (best effort).
    try:
        get_mongo_db().command("ping")

    except Exception:
        pass

    yield


# ============================================================
# FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="Customer Churn Inference API",
    version="0.1.0",
    lifespan=lifespan,
)


# ============================================================
# PROMETHEUS INSTRUMENTATION
# ============================================================

Instrumentator(excluded_handlers=["/metrics"]).instrument(app).expose(
    app,
    endpoint="/metrics",
    include_in_schema=False,
)


# ============================================================
# CORS MIDDLEWARE
# ============================================================


@app.middleware("http")
async def cors_policy_middleware(
    request: Request,
    call_next: Callable[[Request], Awaitable[Response]],
) -> Response:

    origin = request.headers.get("origin")

    allowed = _allowed_origins()

    origin_allowed = origin is not None and (origin in allowed or "*" in allowed)

    if request.method == "OPTIONS" and origin is not None:
        if not origin_allowed:
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content={
                    "detail": "Disallowed CORS origin",
                    "path": str(request.url.path),
                },
            )

        preflight = Response(status_code=status.HTTP_200_OK)

        preflight.headers["access-control-allow-origin"] = origin

        preflight.headers["access-control-allow-methods"] = "GET, POST, OPTIONS"

        preflight.headers["access-control-allow-headers"] = "Content-Type, X-API-Key"

        preflight.headers["access-control-allow-credentials"] = "true"

        return preflight

    response = await call_next(request)

    if origin is not None and origin_allowed:
        response.headers["access-control-allow-origin"] = origin

        response.headers["access-control-allow-credentials"] = "true"

    return response


# ============================================================
# EXCEPTION HANDLERS
# ============================================================


@app.exception_handler(HTTPException)
async def http_exception_handler(
    request: Request,
    exc: HTTPException,
) -> JSONResponse:

    return JSONResponse(
        status_code=exc.status_code,
        content={
            "detail": exc.detail,
            "path": str(request.url.path),
        },
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(
    request: Request,
    exc: Exception,
) -> JSONResponse:

    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "detail": f"Internal inference error: {exc}",
            "path": str(request.url.path),
        },
    )


# ============================================================
# HEALTH CHECK ENDPOINT
# ============================================================


@app.get("/health")
def health() -> dict[str, Any]:

    loaded = hasattr(app.state, "model") and app.state.model is not None

    return {
        "status": "ok",
        "model_loaded": loaded,
    }


# ============================================================
# MONGODB HEALTH CHECK ENDPOINT
# ============================================================


@app.get("/db/mongo-health")
def mongo_health() -> dict[str, Any]:

    try:
        db = get_mongo_db()

        db.command("ping")

        return {
            "status": "ok",
            "database": db.name,
            "collection": PREDICTION_LOG_COLLECTION,
        }

    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"MongoDB connection failed: {exc}",
        ) from exc


# ============================================================
# CHURN PREDICTION ENDPOINT
# ============================================================


@app.post(
    "/predict",
    response_model=ChurnPredictionResponse,
    dependencies=[Depends(verify_api_key)],
)
def predict(
    payload: ChurnPredictionRequest,
) -> ChurnPredictionResponse:

    # Retrieve loaded model.
    model = getattr(app.state, "model", None)

    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not loaded.",
        )

    # Convert request data into DataFrame.
    raw_df = pd.DataFrame([payload.model_dump()])

    # Build model features.
    featured_df = build_churn_features(raw_df)

    # Calculate churn probability.
    prob = float(model.predict_proba(featured_df)[0, 1])

    # Convert probability into binary prediction.
    pred = int(prob >= 0.5)

    # Prepare API response.
    result = ChurnPredictionResponse(
        churn_probability=round(prob, 4),
        churn_prediction=pred,
        model_path=app.state.model_path,
        model_version=_model_version_from_path(app.state.model_path),
    )

    # Increment Prometheus prediction counter.
    CHURN_PREDICTIONS_TOTAL.labels(
        prediction=str(pred),
        model_version=result.model_version,
    ).inc()

    # Store prediction in MongoDB (best effort).
    _log_prediction_best_effort(
        payload,
        result,
    )

    return result
