from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.ingestion import ingest_api, ingest_csv, ingest_json


def _record(customer_id: str) -> dict[str, str]:
    return {
        "customer_id": customer_id,
        "age": "32",
        "tenure_months": "12",
        "monthly_spend": "899.50",
        "contract_type": "One-Year",
        "payment_method": "UPI",
        "support_calls": "1",
        "last_login_days": "3",
        "signup_date": "2024-01-15",
        "churn": "0",
    }


def test_json_adapter_uses_common_validation_and_persistence(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = tmp_path / "records.json"
    source.write_text(json.dumps({"records": [_record("C-1")]}), encoding="utf-8")
    captured: dict[str, object] = {}

    def persist(**kwargs):
        captured.update(kwargs)
        return {"raw_count": len(kwargs["raw_df"]), "cleaned_count": len(kwargs["cleaned_df"])}

    monkeypatch.setattr(ingest_csv, "persist_churn_batch", persist)
    result = ingest_json.ingest_json_to_database(source, batch_id="json-batch")
    assert result == {"raw_count": 1, "cleaned_count": 1}
    assert captured["source_name"] == "records.json"
    assert captured["batch_id"] == "json-batch"
    assert captured["raw_df"].iloc[0]["customer_id"] == "C-1"
    assert captured["cleaned_df"].iloc[0]["churned"] == 0


def test_common_ingestion_quarantines_each_invalid_record_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}
    invalid = _record("BAD-AGE")
    invalid["age"] = "-1"

    def persist(**kwargs):
        captured.update(kwargs)
        return {"quarantined_count": len(kwargs["quarantine_df"])}

    monkeypatch.setattr(ingest_csv, "persist_churn_batch", persist)
    result = ingest_csv.ingest_dataframe_to_database(
        pd.DataFrame([invalid]),
        source_name="unit-test",
        batch_id="invalid-batch",
    )
    assert result == {"quarantined_count": 1}
    assert len(captured["quarantine_df"]) == 1


def test_api_adapter_uses_bearer_token_and_shared_ingestion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def read(self) -> bytes:
            return json.dumps([_record("API-1")]).encode("utf-8")

    captured: dict[str, object] = {}

    def fake_urlopen(request, timeout):
        captured["request"] = request
        captured["timeout"] = timeout
        return _Response()

    def fake_persist(df, source_name, batch_id):
        captured["df"] = df
        captured["source_name"] = source_name
        captured["batch_id"] = batch_id
        return {"raw_count": len(df)}

    monkeypatch.setenv("INGEST_API_TOKEN", "test-token")
    monkeypatch.setattr(ingest_api, "urlopen", fake_urlopen)
    monkeypatch.setattr(ingest_api, "ingest_dataframe_to_database", fake_persist)
    result = ingest_api.ingest_api_to_database(
        "https://data.example.test/customers",
        batch_id="api-batch",
        timeout=4.0,
    )
    assert result == {"raw_count": 1}
    assert captured["request"].get_header("Authorization") == "Bearer test-token"
    assert captured["timeout"] == 4.0
    assert captured["source_name"] == "api:data.example.test"
    assert captured["batch_id"] == "api-batch"


def test_json_adapter_rejects_non_record_payloads() -> None:
    with pytest.raises(ValueError, match="record objects"):
        ingest_json.json_records_to_dataframe({"records": "not-a-list"})
