from __future__ import annotations

from pathlib import Path

from src.monitoring.run_drift_alert import run


def test_drift_alert_detects_shifted_spend(tmp_path: Path) -> None:
    out_file = tmp_path / "drift_report.json"
    report = run(
        reference_csv=None,
        current_csv=None,
        alpha=0.05,
        out_json=out_file,
        simulate_shift=1.8,
    )
    assert out_file.exists()
    assert report["alert_triggered"] is True
    assert "monthly_spend" in report["drifted_features"]
    assert report["features"]["monthly_spend"]["test"] == "ks_2samp"
