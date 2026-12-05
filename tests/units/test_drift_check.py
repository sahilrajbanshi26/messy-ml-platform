from __future__ import annotations

import pandas as pd

from src.monitoring.drift_check import compute_batch_drift


def test_compute_batch_drift_detects_ok_and_alert_shifts() -> None:
    ref_df = pd.DataFrame(
        [
            {
                "tenure_months": float(1 + (i % 6)),
                "monthly_spend": float(400 + (i % 5) * 50),
                "support_calls": float(i % 2),
                "last_login_days": float(2 + (i % 7)),
            }
            for i in range(25)
        ]
    )
    shifted_df = pd.DataFrame(
        [
            {
                "tenure_months": float(24 + (i % 6)),
                "monthly_spend": float(2500 + (i % 5) * 100),
                "support_calls": float(5 + (i % 3)),
                "last_login_days": float(45 + (i % 10)),
            }
            for i in range(25)
        ]
    )

    ok_report = compute_batch_drift(
        current_df=ref_df,
        reference_df=ref_df,
        batch_id="batch_cur",
        reference_batch_id="batch_ref",
        persist_report=False,
    )
    assert ok_report["status"] == "ok"
    assert ok_report["max_psi"] == 0.0

    alert_report = compute_batch_drift(
        current_df=shifted_df,
        reference_df=ref_df,
        batch_id="batch_shifted",
        reference_batch_id="batch_ref",
        persist_report=False,
    )
    assert alert_report["status"] == "alert"
    assert alert_report["max_psi"] >= 0.2
