from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features.build_features import build_churn_features, load_cleaned_records_df

ARTIFACT_DIR = Path("artifacts/models")
TARGET_CANDIDATES = ("churn", "churned", "is_churn", "target")
BASE_DROP_COLS = {"batch_id", "ingested_at", "customer_id", "signup_date"}


def _find_target_column(df: pd.DataFrame) -> str | None:
    for col in TARGET_CANDIDATES:
        if col in df.columns:
            return col
    return None


def _normalize_target(series: pd.Series) -> pd.Series:
    mapped = (
        series.astype(str)
        .str.strip()
        .str.lower()
        .map(
            {
                "1": 1,
                "1.0": 1,
                "true": 1,
                "yes": 1,
                "churn": 1,
                "0": 0,
                "0.0": 0,
                "false": 0,
                "no": 0,
            }
        )
    )
    numeric = pd.to_numeric(mapped, errors="coerce")
    if numeric.isna().any():
        raise ValueError("Found unmapped or missing target values in target column.")
    return numeric.astype(int)


def train_churn_model(
    batch_id: str | None = None,
    output_path: Path = ARTIFACT_DIR / "churn_logreg.joblib",
    records_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    raw_cleaned = (
        records_df.copy() if records_df is not None else load_cleaned_records_df(batch_id=batch_id)
    )
    featured = build_churn_features(raw_cleaned)
    target_col = _find_target_column(featured)
    if featured.empty or target_col is None:
        raise ValueError(f"No featured records with target column ({TARGET_CANDIDATES}) available.")

    y = _normalize_target(featured[target_col])
    drop_cols = BASE_DROP_COLS | set(TARGET_CANDIDATES)
    feature_cols = [c for c in featured.columns if c not in drop_cols]
    X = featured[feature_cols].copy()

    num_cols = X.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]
    for col in cat_cols:
        X[col] = X[col].astype(str)

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, num_cols),
            ("cat", categorical_pipe, cat_cols),
        ]
    )
    model = Pipeline(
        steps=[
            ("prep", preprocessor),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    )

    stratify_arg = y if y.nunique() > 1 and y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify_arg
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    acc = float(accuracy_score(y_test, preds))
    roc_auc: float | None = None
    if len(set(y_test)) > 1:
        probs = model.predict_proba(X_test)[:, 1]
        roc_auc = float(roc_auc_score(y_test, probs))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_path)

    return {
        "rows_used": len(featured),
        "test_rows": len(y_test),
        "target_col": target_col,
        "accuracy": round(acc, 4),
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
        "model_path": str(output_path),
    }


def main() -> None:
    import argparse
    import json
    from datetime import UTC, datetime

    from src.models.evaluate_and_register import run as evaluate_candidate

    parser = argparse.ArgumentParser(
        description="Train and register an unapproved churn candidate."
    )
    parser.add_argument("--batch-id", default=None, help="Optional cleaned-data batch ID.")
    parser.add_argument("--version", default=None, help="Optional unique candidate version.")
    args = parser.parse_args()
    records = load_cleaned_records_df(batch_id=args.batch_id)
    version = args.version or datetime.now(UTC).strftime("candidate-%Y%m%d%H%M%S%f")
    outcome = evaluate_candidate(version=version, records_df=records)
    print("CANDIDATE_METRICS:", json.dumps(outcome, indent=2))


if __name__ == "__main__":
    main()
