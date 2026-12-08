from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd

from src.database.connection import get_session
from src.database.models import DriftReport
from src.features.build_features import build_churn_features, load_cleaned_records_df

MONITORED_NUMERIC_COLS = (
    "tenure_months",
    "monthly_spend",
    "support_calls",
    "last_login_days",
    "estimated_total_spend",
    "calls_per_tenure_month",
    "spend_per_call",
)


def calculate_psi(
    reference: pd.Series,
    current: pd.Series,
    buckets: int = 5,
) -> float:
    ref_clean = pd.to_numeric(reference, errors="coerce").dropna()
    cur_clean = pd.to_numeric(current, errors="coerce").dropna()
    if ref_clean.empty or cur_clean.empty:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, buckets + 1)
    edges = np.unique(np.quantile(ref_clean.to_numpy(dtype=float), quantiles))
    if len(edges) < 2:
        return 0.0

    ref_counts, _ = np.histogram(ref_clean.to_numpy(dtype=float), bins=edges)
    cur_counts, _ = np.histogram(cur_clean.to_numpy(dtype=float), bins=edges)

    eps = 1e-6
    ref_pct = np.clip(ref_counts / max(len(ref_clean), 1), eps, 1.0)
    cur_pct = np.clip(cur_counts / max(len(cur_clean), 1), eps, 1.0)

    psi_val = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return round(max(psi_val, 0.0), 4)


def _load_reference_df(
    current_batch_id: str | None,
    reference_batch_id: str | None = None,
) -> pd.DataFrame:
    if reference_batch_id:
        return load_cleaned_records_df(batch_id=reference_batch_id)

    all_df = load_cleaned_records_df(batch_id=None)
    if all_df.empty or "batch_id" not in all_df.columns:
        return pd.DataFrame()

    if current_batch_id:
        prior_df = all_df[all_df["batch_id"] != current_batch_id]
        if not prior_df.empty:
            first_prior_batch = str(prior_df["batch_id"].iloc[0])
            return prior_df[prior_df["batch_id"] == first_prior_batch]
    return pd.DataFrame()


def _persist_drift_report(report: dict[str, Any]) -> None:
    with get_session() as session:
        session.add(
            DriftReport(
                batch_id=report.get("batch_id"),
                reference_batch_id=report.get("reference_batch_id"),
                status=report["status"],
                report=report,
                created_at=datetime.now(UTC),
            )
        )


def compute_batch_drift(
    current_df: pd.DataFrame,
    reference_df: pd.DataFrame | None = None,
    batch_id: str | None = None,
    reference_batch_id: str | None = None,
    persist_report: bool = True,
) -> dict[str, Any]:
    cur_feat = build_churn_features(current_df)
    ref_raw = (
        reference_df
        if reference_df is not None
        else _load_reference_df(
            current_batch_id=batch_id,
            reference_batch_id=reference_batch_id,
        )
    )
    ref_feat = build_churn_features(ref_raw) if not ref_raw.empty else pd.DataFrame()

    if cur_feat.empty or ref_feat.empty:
        report: dict[str, Any] = {
            "batch_id": batch_id,
            "reference_batch_id": reference_batch_id,
            "status": "baseline_or_empty",
            "max_psi": 0.0,
            "features": {},
        }
        if persist_report:
            _persist_drift_report(report)
        return report

    feature_metrics: dict[str, dict[str, float]] = {}
    max_psi = 0.0
    for col in MONITORED_NUMERIC_COLS:
        if col not in cur_feat.columns or col not in ref_feat.columns:
            continue
        psi = calculate_psi(ref_feat[col], cur_feat[col])
        ref_mean = float(pd.to_numeric(ref_feat[col], errors="coerce").mean())
        cur_mean = float(pd.to_numeric(cur_feat[col], errors="coerce").mean())
        max_psi = max(max_psi, psi)
        feature_metrics[col] = {
            "psi": psi,
            "ref_mean": round(ref_mean, 4),
            "cur_mean": round(cur_mean, 4),
        }

    if max_psi >= 0.2:
        status = "alert"
    elif max_psi >= 0.1:
        status = "warn"
    else:
        status = "ok"

    report = {
        "batch_id": batch_id,
        "reference_batch_id": reference_batch_id,
        "status": status,
        "max_psi": round(max_psi, 4),
        "features": feature_metrics,
    }
    if persist_report:
        _persist_drift_report(report)
    return report
