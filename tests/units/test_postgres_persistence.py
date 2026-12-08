from __future__ import annotations

from contextlib import contextmanager

import pandas as pd
import pytest
from sqlalchemy import create_engine, func, select

from src.database import persist_batch
from src.database.connection import Base, get_session
from src.database.models import (
    BatchRun,
    CleanedCustomerRecord,
    FeatureSnapshot,
    QuarantinedCustomerRecord,
    RawCustomerRecord,
)
from src.features import build_features


@pytest.fixture
def database(monkeypatch: pytest.MonkeyPatch):
    test_engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(test_engine)

    @contextmanager
    def test_session():
        with get_session(test_engine) as session:
            yield session

    monkeypatch.setattr(persist_batch, "get_session", test_session)
    monkeypatch.setattr(build_features, "get_session", test_session)
    yield test_engine
    test_engine.dispose()


def test_persist_batch_is_atomic_idempotent_and_loadable(database) -> None:
    raw_df = pd.DataFrame([{"Customer_ID": "C1", "Age": 31}])
    cleaned_df = pd.DataFrame(
        [
            {
                "batch_id": "batch-test",
                "customer_id": "C1",
                "age": 31,
                "tenure_months": 4,
                "monthly_spend": 50.0,
                "contract_type": "Month-to-Month",
                "payment_method": "UPI",
                "support_calls": 1,
                "last_login_days": 3,
                "churned": 0,
            }
        ]
    )
    quarantine_df = pd.DataFrame([{"Customer_ID": "bad", "rejection_reason": "invalid customer"}])

    expected = {"raw_count": 1, "cleaned_count": 1, "quarantined_count": 1}
    result = persist_batch.persist_churn_batch(
        "batch-test", raw_df, cleaned_df, quarantine_df, "customers.csv"
    )
    assert result == expected

    repeated = persist_batch.persist_churn_batch(
        "batch-test", raw_df, cleaned_df, quarantine_df, "customers.csv"
    )
    assert repeated == expected

    with get_session(database) as session:
        assert session.scalar(select(func.count()).select_from(BatchRun)) == 1
        assert session.scalar(select(func.count()).select_from(RawCustomerRecord)) == 1
        assert session.scalar(select(func.count()).select_from(CleanedCustomerRecord)) == 1
        assert session.scalar(select(func.count()).select_from(FeatureSnapshot)) == 1
        assert session.scalar(select(func.count()).select_from(QuarantinedCustomerRecord)) == 1

    loaded = build_features.load_cleaned_records_df(batch_id="batch-test")
    assert loaded[["customer_id", "churned"]].to_dict("records") == [
        {"customer_id": "C1", "churned": 0}
    ]

    with pytest.raises(ValueError, match="different raw data"):
        persist_batch.persist_churn_batch(
            "batch-test",
            pd.DataFrame([{"Customer_ID": "different"}]),
            cleaned_df,
            quarantine_df,
            "customers.csv",
        )
