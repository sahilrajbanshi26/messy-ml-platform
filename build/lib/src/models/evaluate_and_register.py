from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_COLS = [
    "age",
    "tenure_months",
    "monthly_spend",
    "support_calls",
    "last_login_days",
    "estimated_total_spend",
    "calls_per_tenure_month",
    "spend_per_call",
    "is_inactive_30d",
    "is_high_support_3plus",
]
CATEGORICAL_COLS = ["contract_type", "payment_method"]


def _git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _synthetic_churn_df(n_rows: int = 1200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 65, size=n_rows).astype(float)
    tenure_months = rng.integers(1, 48, size=n_rows).astype(float)
    monthly_spend = np.round(rng.uniform(199.0, 2499.0, size=n_rows), 2)
    support_calls = rng.poisson(lam=1.4, size=n_rows).astype(float)
    last_login_days = rng.integers(0, 60, size=n_rows).astype(float)
    contract_type = rng.choice(
        ["Month-to-Month", "One Year", "Two Year"],
        size=n_rows,
        p=[0.55, 0.25, 0.20],
    )
    payment_method = rng.choice(
        ["UPI", "Card", "NetBanking", "AutoDebit"],
        size=n_rows,
    )

    df = pd.DataFrame(
        {
            "age": age,
            "tenure_months": tenure_months,
            "monthly_spend": monthly_spend,
            "support_calls": support_calls,
            "last_login_days": last_login_days,
            "contract_type": contract_type,
            "payment_method": payment_method,
        }
    )
    df["estimated_total_spend"] = df["tenure_months"] * df["monthly_spend"]
    df["calls_per_tenure_month"] = df["support_calls"] / df["tenure_months"].clip(lower=1.0)
    df["spend_per_call"] = df["monthly_spend"] / df["support_calls"].clip(lower=1.0)
    df["is_inactive_30d"] = (df["last_login_days"] >= 30).astype(int)
    df["is_high_support_3plus"] = (df["support_calls"] >= 3).astype(int)

    logits = (
        -1.4
        + 0.45 * df["is_inactive_30d"]
        + 0.55 * df["is_high_support_3plus"]
        - 0.03 * df["tenure_months"]
        + np.where(df["contract_type"] == "Month-to-Month", 0.65, -0.4)
    )
    probs = 1.0 / (1.0 + np.exp(-logits))
    df["churned"] = (rng.random(size=n_rows) < probs).astype(int)
    return df


def _dataset_hash(df: pd.DataFrame) -> str:
    payload = df.to_csv(index=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def _build_pipeline(estimator) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),
        ]
    )
    return Pipeline([("prep", preprocessor), ("clf", estimator)])


def _eval_pipeline(pipe: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    probs = pipe.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
        "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_test, preds)), 4),
    }


def run(version: str, data_csv: str | None, out_root: Path) -> dict:
    if data_csv and Path(data_csv).exists():
        raw = pd.read_csv(data_csv)
        source_label = str(Path(data_csv))
    else:
        raw = _synthetic_churn_df()
        source_label = "synthetic_churn_seed_42"

    required = set(NUMERIC_COLS + CATEGORICAL_COLS + ["churned"])
    missing = sorted(required - set(raw.columns))
    if missing:
        raise ValueError(f"Missing required columns in dataset: {missing}")

    data_sha = _dataset_hash(raw)
    X = raw[NUMERIC_COLS + CATEGORICAL_COLS]
    y = raw["churned"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    baseline = _build_pipeline(LogisticRegression(max_iter=1000, random_state=42))
    challenger = _build_pipeline(
        RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1)
    )

    baseline.fit(X_train, y_train)
    challenger.fit(X_train, y_train)

    baseline_metrics = _eval_pipeline(baseline, X_test, y_test)
    challenger_metrics = _eval_pipeline(challenger, X_test, y_test)

    selected_name = "logreg_baseline"
    selected_pipe = baseline
    if challenger_metrics["roc_auc"] > baseline_metrics["roc_auc"]:
        selected_name = "random_forest_challenger"
        selected_pipe = challenger

    version_dir = out_root / version
    version_dir.mkdir(parents=True, exist_ok=True)

    model_file = version_dir / "model.joblib"
    joblib.dump(selected_pipe, model_file)

    metrics_payload = {
        "selected_model": selected_name,
        "baseline_logreg": baseline_metrics,
        "challenger_rf": challenger_metrics,
    }
    (version_dir / "metrics.json").write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )

    manifest_payload = {
        "model_version": version,
        "selected_model": selected_name,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "git_commit": _git_sha(),
        "data_source": source_label,
        "dataset_sha256_16": data_sha,
        "rows_total": int(len(raw)),
        "features": {
            "numeric": NUMERIC_COLS,
            "categorical": CATEGORICAL_COLS,
        },
        "artifact_path": str(model_file).replace("\\", "/"),
    }
    (version_dir / "manifest.json").write_text(
        json.dumps(manifest_payload, indent=2), encoding="utf-8"
    )

    latest_pointer = {
        "model_version": version,
        "selected_model": selected_name,
        "artifact_path": str(model_file).replace("\\", "/"),
        "manifest_path": str(version_dir / "manifest.json").replace("\\", "/"),
        "metrics_path": str(version_dir / "metrics.json").replace("\\", "/"),
    }
    (out_root / "latest.json").write_text(json.dumps(latest_pointer, indent=2), encoding="utf-8")

    return {"metrics": metrics_payload, "manifest": manifest_payload}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate and register versioned churn model")
    parser.add_argument("--version", default="v1.0.0", help="Model version tag")
    parser.add_argument("--data-csv", default=None, help="Optional path to labeled CSV")
    parser.add_argument(
        "--out-root", default="artifacts/models", help="Root folder for versioned artifacts"
    )
    args = parser.parse_args()
    result = run(version=args.version, data_csv=args.data_csv, out_root=Path(args.out_root))
    print(json.dumps(result["metrics"], indent=2))


if __name__ == "__main__":
    main()
