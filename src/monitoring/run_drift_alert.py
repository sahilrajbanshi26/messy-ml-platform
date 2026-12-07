from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp

NUMERIC_COLS = [
    "age",
    "tenure_months",
    "monthly_spend",
    "support_calls",
    "last_login_days",
]
CATEGORICAL_COLS = ["contract_type", "payment_method"]


def _sample_df(n_rows: int, seed: int, shift_factor: float = 1.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "age": rng.integers(18, 65, size=n_rows).astype(float),
            "tenure_months": rng.integers(1, 48, size=n_rows).astype(float),
            "monthly_spend": np.round(rng.uniform(199.0, 2499.0, size=n_rows) * shift_factor, 2),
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


def evaluate_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    alpha: float = 0.05,
    max_missing_rate: float = 0.10,
) -> dict:
    features: dict[str, dict] = {}
    drifted_cols: list[str] = []
    quality_alerts: list[str] = []

    for col in NUMERIC_COLS:
        if col not in reference_df.columns or col not in current_df.columns:
            continue
        ref_missing = float(reference_df[col].isna().mean())
        cur_missing = float(current_df[col].isna().mean())
        if cur_missing > max_missing_rate:
            quality_alerts.append(f"{col}: missing_rate={cur_missing:.3f} > {max_missing_rate}")

        ref_vals = pd.to_numeric(reference_df[col], errors="coerce").dropna().to_numpy(dtype=float)
        cur_vals = pd.to_numeric(current_df[col], errors="coerce").dropna().to_numpy(dtype=float)
        stat, p_val = cast(tuple[float, float], ks_2samp(ref_vals, cur_vals))
        is_drifted = bool(p_val < alpha)
        if is_drifted:
            drifted_cols.append(col)
        features[col] = {
            "test": "ks_2samp",
            "statistic": round(stat, 4),
            "p_value": round(p_val, 6),
            "ref_missing_rate": round(ref_missing, 4),
            "cur_missing_rate": round(cur_missing, 4),
            "drifted": is_drifted,
        }

    for col in CATEGORICAL_COLS:
        if col not in reference_df.columns or col not in current_df.columns:
            continue
        ref_missing = float(reference_df[col].isna().mean())
        cur_missing = float(current_df[col].isna().mean())
        if cur_missing > max_missing_rate:
            quality_alerts.append(f"{col}: missing_rate={cur_missing:.3f} > {max_missing_rate}")

        ref_s = reference_df[col].fillna("__MISSING__").astype(str)
        cur_s = current_df[col].fillna("__MISSING__").astype(str)
        categories = sorted(set(ref_s.unique()) | set(cur_s.unique()))
        ref_counts = np.array([(ref_s == c).sum() for c in categories], dtype=float)
        cur_counts = np.array([(cur_s == c).sum() for c in categories], dtype=float)
        table = np.vstack([ref_counts, cur_counts])
        chi2_stat, p_val, _, _ = cast(
            tuple[float, float, int, np.ndarray],
            chi2_contingency(table),
        )
        is_drifted = bool(p_val < alpha)
        if is_drifted:
            drifted_cols.append(col)
        features[col] = {
            "test": "chi2_contingency",
            "statistic": round(float(chi2_stat), 4),
            "p_value": round(float(p_val), 6),
            "ref_missing_rate": round(ref_missing, 4),
            "cur_missing_rate": round(cur_missing, 4),
            "drifted": is_drifted,
        }

    has_alert = bool(drifted_cols or quality_alerts)
    return {
        "checked_at_utc": datetime.now(UTC).isoformat(),
        "alpha": alpha,
        "reference_rows": int(len(reference_df)),
        "current_rows": int(len(current_df)),
        "drifted_features": drifted_cols,
        "quality_alerts": quality_alerts,
        "alert_triggered": has_alert,
        "features": features,
    }


def run(
    reference_csv: str | None,
    current_csv: str | None,
    alpha: float,
    out_json: Path,
    simulate_shift: float = 1.0,
) -> dict:
    ref_df = (
        pd.read_csv(reference_csv) if reference_csv else _sample_df(500, seed=101, shift_factor=1.0)
    )
    cur_df = (
        pd.read_csv(current_csv)
        if current_csv
        else _sample_df(300, seed=202, shift_factor=simulate_shift)
    )
    report = evaluate_drift(ref_df, cur_df, alpha=alpha)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run data drift and data quality checks")
    parser.add_argument("--reference-csv", default=None, help="Path to reference CSV")
    parser.add_argument("--current-csv", default=None, help="Path to current batch CSV")
    parser.add_argument("--alpha", type=float, default=0.05, help="P-value drift threshold")
    parser.add_argument(
        "--simulate-shift",
        type=float,
        default=1.0,
        help="Multiplier on monthly_spend for synthetic current batch when CSV not passed",
    )
    parser.add_argument(
        "--out-json",
        default="artifacts/monitoring/drift_report.json",
        help="Where to write drift JSON report",
    )
    parser.add_argument(
        "--fail-on-drift",
        action="store_true",
        help="Exit with code 1 when drift or a quality alert is triggered",
    )
    args = parser.parse_args()

    report = run(
        reference_csv=args.reference_csv,
        current_csv=args.current_csv,
        alpha=args.alpha,
        out_json=Path(args.out_json),
        simulate_shift=args.simulate_shift,
    )
    print(json.dumps(report, indent=2))
    if args.fail_on_drift and report["alert_triggered"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
