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


def test_pipeline_forwards_reference_batch_id(monkeypatch) -> None:
    from src.pipeline import run_pipeline

    sample_df = pd.DataFrame(
        [
            {
                "customer_id": "C1",
                "tenure_months": "3",
                "monthly_spend": "500",
                "support_calls": "1",
                "last_login_days": "5",
                "churn": "0",
            },
            {
                "customer_id": "C2",
                "tenure_months": "8",
                "monthly_spend": "900",
                "support_calls": "2",
                "last_login_days": "12",
                "churn": "1",
            },
        ]
    )

    class _DummyVal:
        valid_df = sample_df
        invalid_df = pd.DataFrame()

    class _DummyClean:
        cleaned_df = sample_df
        quarantine_df = pd.DataFrame()

    captured: dict[str, object] = {}

    def _fake_drift(**kwargs: object) -> dict[str, object]:
        captured.update(kwargs)
        return {"status": "ok", "max_psi": 0.0}

    monkeypatch.setattr(run_pipeline, "load_raw_csv", lambda _p: sample_df)
    monkeypatch.setattr(run_pipeline, "validate_churn_dataframe", lambda _df: _DummyVal())
    monkeypatch.setattr(run_pipeline, "clean_and_quarantine_churn", lambda _v, _b: _DummyClean())
    monkeypatch.setattr(run_pipeline, "compute_batch_drift", _fake_drift)
    monkeypatch.setattr(
        run_pipeline,
        "evaluate_retraining_trigger",
        lambda **_kwargs: {"candidate_training": True, "reasons": ["test"]},
    )

    def _fake_train(
        version: str,
        records_df: pd.DataFrame,
    ) -> dict[str, object]:
        captured["candidate_version"] = version
        captured["training_records"] = records_df
        return {"accuracy": 1.0}

    monkeypatch.setattr(run_pipeline, "evaluate_candidate", _fake_train)
    monkeypatch.setattr(run_pipeline, "persist_churn_batch", lambda **_kwargs: {})

    out = run_pipeline.run_end_to_end_pipeline(
        csv_path="dummy.csv",
        batch_id="batch_cur_02",
        reference_batch_id="batch_seed_01",
        persist_to_database=True,
    )

    assert out["batch_id"] == "batch_cur_02"
    assert captured["reference_batch_id"] == "batch_seed_01"
    assert str(captured["candidate_version"]).startswith("candidate-batch_cur_02-")


def test_pipeline_without_persistence_uses_cleaned_records(monkeypatch) -> None:
    from src.pipeline import run_pipeline

    sample_df = pd.DataFrame(
        [
            {
                "customer_id": f"C{i}",
                "age": 25 + i,
                "tenure_months": i + 1,
                "monthly_spend": 100 + i,
                "contract_type": "Month-to-Month",
                "payment_method": "UPI",
                "support_calls": i % 3,
                "last_login_days": i,
                "signup_date": "2026-03-15",
                "churn": i % 2,
            }
            for i in range(4)
        ]
    )
    captured: dict[str, object] = {}

    monkeypatch.setattr(run_pipeline, "load_raw_csv", lambda _path: sample_df)
    monkeypatch.setattr(
        run_pipeline,
        "evaluate_retraining_trigger",
        lambda **_kwargs: {"candidate_training": True, "reasons": ["test"]},
    )

    def _fail_persist(**_kwargs: object) -> dict[str, int]:
        raise AssertionError(f"Unexpected database persist call: {_kwargs}")

    monkeypatch.setattr(run_pipeline, "persist_churn_batch", _fail_persist)

    def _fake_train(
        version: str,
        records_df: pd.DataFrame,
    ) -> dict[str, object]:
        captured["candidate_version"] = version
        captured["training_records"] = records_df
        return {"accuracy": 1.0}

    monkeypatch.setattr(run_pipeline, "evaluate_candidate", _fake_train)

    result = run_pipeline.run_end_to_end_pipeline(
        csv_path="dummy.csv",
        batch_id="batch_local",
        persist_to_database=False,
    )

    assert result["batch_id"] == "batch_local"
    assert str(captured["candidate_version"]).startswith("candidate-batch_local-")
    assert isinstance(captured["training_records"], pd.DataFrame)
    assert len(captured["training_records"]) == 4
    assert result["drift"]["status"] == "baseline_or_empty"
