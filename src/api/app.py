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
from sqlalchemy.exc import SQLAlchemyError

from src.database.connection import check_database_connection, get_session
from src.database.models import PredictionLog
from src.features.build_features import build_churn_features
from src.models.train_churn import ARTIFACT_DIR

# ============================================================
# CONFIGURATION
# ============================================================

MODEL_ROOT = ARTIFACT_DIR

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
    model_root: Path = MODEL_ROOT,
) -> str:
    pointer_path = model_root / "approved.json"
    try:
        approval = json.loads(pointer_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise RuntimeError(f"No approved model pointer found at {pointer_path}.") from exc
    except (OSError, json.JSONDecodeError) as exc:
        message = f"Could not read approved model pointer at {pointer_path}: {exc}"
        raise RuntimeError(message) from exc

    if not isinstance(approval, dict):
        raise RuntimeError(f"Model pointer {pointer_path} must contain a JSON object.")
    version = approval.get("model_version")
    if approval.get("approval_status") != "approved" or not isinstance(version, str) or not version:
        raise RuntimeError(f"Model pointer {pointer_path} does not identify an approved model.")
    candidate = (model_root / version / "model.joblib").resolve()
    try:
        candidate.relative_to(model_root.resolve())
    except ValueError as exc:
        raise RuntimeError("Approved model path escapes the configured model directory.") from exc
    if not candidate.is_file():
        raise RuntimeError(f"Approved model artifact is missing: {candidate}")
    return str(candidate)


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
    customer_id: str | None = Field(default=None, min_length=1, max_length=64)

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


class BatchPredictionRequest(BaseModel):
    records: list[ChurnPredictionRequest] = Field(min_length=1, max_length=500)


class BatchPredictionResponse(BaseModel):
    predictions: list[ChurnPredictionResponse]


# ============================================================
# POSTGRESQL PREDICTION LOGGING
# ============================================================


def _log_prediction(
    payload: ChurnPredictionRequest,
    response: ChurnPredictionResponse,
) -> None:
    with get_session() as session:
        session.add(
            PredictionLog(
                customer_id=payload.customer_id,
                model_version=response.model_version,
                churn_probability=response.churn_probability,
                predicted_churn=response.churn_prediction,
                input_payload=payload.model_dump(),
                predicted_at=datetime.now(UTC),
            )
        )


def _log_predictions(
    payloads: list[ChurnPredictionRequest],
    responses: list[ChurnPredictionResponse],
) -> None:
    with get_session() as session:
        session.add_all(
            PredictionLog(
                customer_id=payload.customer_id,
                model_version=response.model_version,
                churn_probability=response.churn_probability,
                predicted_churn=response.churn_prediction,
                input_payload=payload.model_dump(),
                predicted_at=datetime.now(UTC),
            )
            for payload, response in zip(payloads, responses, strict=True)
        )


def _create_prediction(
    payload: ChurnPredictionRequest,
    model: Any,
    model_path: str,
) -> ChurnPredictionResponse:
    featured_df = build_churn_features(pd.DataFrame([payload.model_dump()]))
    probability = float(model.predict_proba(featured_df)[0, 1])
    prediction = int(probability >= 0.5)
    return ChurnPredictionResponse(
        churn_probability=round(probability, 4),
        churn_prediction=prediction,
        model_path=model_path,
        model_version=_model_version_from_path(model_path),
    )


def _increment_prediction_metric(result: ChurnPredictionResponse) -> None:
    CHURN_PREDICTIONS_TOTAL.labels(
        prediction=str(result.churn_prediction),
        model_version=result.model_version,
    ).inc()


# ============================================================
# FASTAPI LIFESPAN / MODEL LOADING
# ============================================================


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:

    resolved_path = Path(_resolve_model_path(MODEL_ROOT))

    # Load trained churn prediction model.
    app.state.model = joblib.load(resolved_path)

    app.state.model_path = str(resolved_path)
    approval = json.loads((MODEL_ROOT / "approved.json").read_text(encoding="utf-8"))
    app.state.model_info = {
        "model_version": approval["model_version"],
        "approval_status": approval["approval_status"],
        "approved_at_utc": approval.get("approved_at_utc"),
        "registered_model_name": approval.get("registered_model_name"),
        "registered_model_version": approval.get("registered_model_version"),
    }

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
# POSTGRESQL HEALTH CHECK ENDPOINT
# ============================================================


@app.get("/db/health")
def database_health() -> dict[str, Any]:
    try:
        connected = check_database_connection()
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"PostgreSQL connection failed: {exc}",
        ) from exc
    if not connected:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="PostgreSQL health check returned an unexpected result.",
        )
    return {"status": "ok", "database": "postgresql"}


@app.get("/ready")
def readiness() -> dict[str, Any]:
    if not getattr(app.state, "model", None):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not loaded.",
        )
    return database_health()


@app.get("/model/info")
def model_info() -> dict[str, Any]:
    info = getattr(app.state, "model_info", None)
    if not info:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Approved model information is not loaded.",
        )
    return info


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
    model = getattr(app.state, "model", None)
    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not loaded.",
        )
    result = _create_prediction(payload, model, app.state.model_path)

    try:
        _log_prediction(payload, result)
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Prediction could not be logged because PostgreSQL is unavailable.",
        ) from exc
    _increment_prediction_metric(result)

    return result


@app.post(
    "/predict/batch",
    response_model=BatchPredictionResponse,
    dependencies=[Depends(verify_api_key)],
)
def predict_batch(payload: BatchPredictionRequest) -> BatchPredictionResponse:
    model = getattr(app.state, "model", None)
    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not loaded.",
        )
    responses = [_create_prediction(item, model, app.state.model_path) for item in payload.records]
    try:
        _log_predictions(payload.records, responses)
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Batch predictions could not be logged because PostgreSQL is unavailable.",
        ) from exc
    for response in responses:
        _increment_prediction_metric(response)
    return BatchPredictionResponse(predictions=responses)
