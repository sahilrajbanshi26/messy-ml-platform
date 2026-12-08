from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from configs.settings import get_settings
from src.features.build_features import build_churn_features

ARTIFACT_DIR = Path("artifacts/models")
MODEL_VERSION_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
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
TARGET_COLUMN = "churned"


def _git_sha() -> str | None:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return commit or None


def _synthetic_churn_df(n_rows: int = 1200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "age": rng.integers(18, 65, size=n_rows).astype(float),
            "tenure_months": rng.integers(1, 48, size=n_rows).astype(float),
            "monthly_spend": np.round(rng.uniform(199.0, 2499.0, size=n_rows), 2),
            "support_calls": rng.poisson(lam=1.4, size=n_rows).astype(float),
            "last_login_days": rng.integers(0, 60, size=n_rows).astype(float),
            "contract_type": rng.choice(
                ["Month-to-Month", "One Year", "Two Year"],
                size=n_rows,
                p=[0.55, 0.25, 0.20],
            ),
            "payment_method": rng.choice(
                ["UPI", "Card", "NetBanking", "AutoDebit"],
                size=n_rows,
            ),
        }
    )
    df = build_churn_features(df)
    logits = (
        -1.4
        + 0.45 * df["is_inactive_30d"]
        + 0.55 * df["is_high_support_3plus"]
        - 0.03 * df["tenure_months"]
        + np.where(df["contract_type"] == "Month-to-Month", 0.65, -0.4)
    )
    probabilities = 1.0 / (1.0 + np.exp(-logits))
    df[TARGET_COLUMN] = (rng.random(size=n_rows) < probabilities).astype(int)
    return df


def _dataset_hash(df: pd.DataFrame) -> str:
    return hashlib.sha256(df.to_csv(index=False).encode("utf-8")).hexdigest()


def _build_pipeline(estimator: Any) -> Pipeline:
    numeric = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        [
            ("num", numeric, NUMERIC_COLS),
            ("cat", categorical, CATEGORICAL_COLS),
        ]
    )
    return Pipeline([("prep", preprocessor), ("clf", estimator)])


def _evaluate(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, float]:
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "pr_auc": float(average_precision_score(y_test, probabilities)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "accuracy": float(accuracy_score(y_test, predictions)),
    }


def _configure_mlflow(
    tracking_uri: str | None,
    experiment_name: str | None,
    local_artifact_root: Path,
) -> tuple[MlflowClient, str, str]:
    settings = get_settings()
    active_uri = tracking_uri or settings.mlflow_tracking_uri
    active_experiment = experiment_name or settings.mlflow_experiment_name
    mlflow.set_tracking_uri(active_uri)
    mlflow.set_registry_uri(active_uri)
    client = MlflowClient(tracking_uri=active_uri, registry_uri=active_uri)
    experiment = client.get_experiment_by_name(active_experiment)
    if experiment is None:
        create_args: dict[str, Any] = {}
        if active_uri.startswith("sqlite:///"):
            local_artifact_root.mkdir(parents=True, exist_ok=True)
            create_args["artifact_location"] = str(local_artifact_root.resolve())
        experiment_id = client.create_experiment(active_experiment, **create_args)
    else:
        experiment_id = experiment.experiment_id
    return client, experiment_id, active_uri


def run(
    version: str,
    data_csv: str | None = None,
    out_root: Path = ARTIFACT_DIR,
    records_df: pd.DataFrame | None = None,
    tracking_uri: str | None = None,
    experiment_name: str | None = None,
    registered_model_name: str | None = None,
) -> dict[str, Any]:
    if not MODEL_VERSION_PATTERN.fullmatch(version):
        raise ValueError("Model version may contain only letters, numbers, '.', '_' and '-'.")
    if data_csv is not None and records_df is not None:
        raise ValueError("Pass either data_csv or records_df, not both.")
    version_dir = out_root / version
    if version_dir.exists():
        raise FileExistsError(f"Candidate artifact directory already exists: {version_dir}")

    if records_df is not None:
        raw = records_df.copy()
        source_label = "postgresql_batch"
    elif data_csv is not None:
        source_path = Path(data_csv)
        if not source_path.is_file():
            raise FileNotFoundError(f"Training data does not exist: {source_path}")
        raw = pd.read_csv(source_path)
        source_label = str(source_path)
    else:
        raw = _synthetic_churn_df()
        source_label = "synthetic_churn_seed_42"

    raw = build_churn_features(raw)
    required = set(NUMERIC_COLS + CATEGORICAL_COLS + [TARGET_COLUMN])
    missing = sorted(required - set(raw.columns))
    if missing:
        raise ValueError(f"Missing required columns in dataset: {missing}")

    y = pd.to_numeric(raw[TARGET_COLUMN], errors="coerce")
    if y.isna().any() or not y.isin([0, 1]).all() or y.nunique() != 2:
        raise ValueError("Training target must contain both binary classes 0 and 1.")
    y = y.astype(int)
    if y.value_counts().min() < 2:
        raise ValueError("Training requires at least two examples of each churn class.")
    X = raw[NUMERIC_COLS + CATEGORICAL_COLS].copy()
    for column in CATEGORICAL_COLS:
        X[column] = X[column].astype("string")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )
    dataset_fingerprint = _dataset_hash(raw)
    source_commit = _git_sha()
    client, experiment_id, active_tracking_uri = _configure_mlflow(
        tracking_uri,
        experiment_name,
        out_root.parent / "mlflow-artifacts",
    )
    settings = get_settings()
    model_name = registered_model_name or settings.mlflow_registered_model_name

    estimators = {
        "logreg_baseline": LogisticRegression(max_iter=1000, random_state=42),
        "random_forest_challenger": RandomForestClassifier(
            n_estimators=150,
            random_state=42,
            n_jobs=1,
        ),
    }
    candidates: dict[str, dict[str, Any]] = {}
    for candidate_name, estimator in estimators.items():
        pipeline = _build_pipeline(estimator)
        with mlflow.start_run(
            experiment_id=experiment_id,
            run_name=f"{version}-{candidate_name}",
        ) as active_run:
            mlflow.log_params(
                {
                    "candidate": candidate_name,
                    "test_size": 0.2,
                    "random_state": 42,
                    "dataset_version": dataset_fingerprint,
                    "dataset_rows": len(raw),
                }
            )
            mlflow.set_tags(
                {
                    "model_version": version,
                    "dataset_sha256": dataset_fingerprint,
                    "data_source": source_label,
                    "approval_status": "pending",
                }
            )
            if source_commit:
                mlflow.set_tag("source_commit", source_commit)
            pipeline.fit(X_train, y_train)
            metrics = _evaluate(pipeline, X_test, y_test)
            mlflow.log_metrics(metrics)
            model_info = mlflow.sklearn.log_model(
                pipeline,
                artifact_path="model",
                serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
            )
            candidates[candidate_name] = {
                "model": pipeline,
                "metrics": metrics,
                "run_id": active_run.info.run_id,
                "model_uri": model_info.model_uri,
            }

    selected_name = max(
        candidates,
        key=lambda name: candidates[name]["metrics"]["roc_auc"],
    )
    selected = candidates[selected_name]

    version_dir.mkdir(parents=True)
    model_file = version_dir / "model.joblib"
    joblib.dump(selected["model"], model_file)

    metrics_payload = {
        "selected_model": selected_name,
        "baseline_logreg": candidates["logreg_baseline"]["metrics"],
        "challenger_rf": candidates["random_forest_challenger"]["metrics"],
    }
    registered = mlflow.register_model(selected["model_uri"], model_name)
    client.set_model_version_tag(
        model_name,
        str(registered.version),
        "approval_status",
        "pending",
    )
    manifest_payload = {
        "model_version": version,
        "candidate_status": "pending_approval",
        "selected_model": selected_name,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "git_commit": source_commit,
        "data_source": source_label,
        "dataset_version": dataset_fingerprint,
        "dataset_sha256": dataset_fingerprint,
        "dataset_sha256_16": dataset_fingerprint[:16],
        "rows_total": int(len(raw)),
        "features": {"numeric": NUMERIC_COLS, "categorical": CATEGORICAL_COLS},
        "artifact_path": model_file.as_posix(),
        "mlflow": {
            "tracking_uri": active_tracking_uri,
            "experiment_id": experiment_id,
            "run_id": selected["run_id"],
            "registered_model_name": model_name,
            "registered_model_version": str(registered.version),
        },
    }
    (version_dir / "metrics.json").write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )
    (version_dir / "manifest.json").write_text(
        json.dumps(manifest_payload, indent=2), encoding="utf-8"
    )
    for artifact in ("metrics.json", "manifest.json"):
        client.log_artifact(
            selected["run_id"],
            str(version_dir / artifact),
            artifact_path="candidate_metadata",
        )

    return {
        "metrics": metrics_payload,
        "manifest": manifest_payload,
        "candidate": {
            "model_name": model_name,
            "registry_version": str(registered.version),
            "approval_status": "pending",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and log churn model candidates to MLflow.")
    parser.add_argument("--version", required=True, help="Unique candidate version tag.")
    parser.add_argument("--data-csv", default=None, help="Optional labeled training CSV.")
    parser.add_argument("--out-root", default="artifacts/models", help="Candidate artifact root.")
    parser.add_argument("--tracking-uri", default=None, help="MLflow tracking URI.")
    args = parser.parse_args()
    result = run(
        version=args.version,
        data_csv=args.data_csv,
        out_root=Path(args.out_root),
        tracking_uri=args.tracking_uri,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
