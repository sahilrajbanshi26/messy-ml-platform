from __future__ import annotations

import logging

import pandas as pd

from pipelines import flows


def test_batch_flow_creates_candidate_without_promoting_it(monkeypatch) -> None:
    monkeypatch.setattr(flows, "get_run_logger", lambda: logging.getLogger("test-flow"))
    raw = pd.DataFrame({"customer_id": ["C1"]})
    cleaned = pd.DataFrame({"churned": [0, 1]})
    quarantine = pd.DataFrame()
    monkeypatch.setattr(flows, "ingest_csv_task", lambda _path: raw)
    monkeypatch.setattr(
        flows,
        "validate_clean_task",
        lambda _raw, _batch: {"cleaned_df": cleaned, "quarantine_df": quarantine},
    )
    monkeypatch.setattr(
        flows,
        "drift_task",
        lambda *_args: {"status": "ok", "max_psi": 0.0},
    )
    monkeypatch.setattr(
        flows,
        "retraining_decision_task",
        lambda *_args: {
            "candidate_training": True,
            "reasons": ["new_labeled_data_volume"],
            "deferred_reason": None,
        },
    )
    candidate = {"candidate": {"approval_status": "pending"}}
    monkeypatch.setattr(flows, "train_candidate_task", lambda *_args: candidate)
    monkeypatch.setattr(
        flows,
        "approve_candidate",
        lambda **_kwargs: (_ for _ in ()).throw(AssertionError("automatic approval attempted")),
    )

    result = flows.run_pipeline_flow.fn(
        csv_path="unused.csv",
        batch_id="flow-test",
        persist_to_database=False,
    )
    assert result["candidate"] == candidate
    assert result["approval_required"] is True
    assert result["retraining_decision"]["candidate_training"] is True
