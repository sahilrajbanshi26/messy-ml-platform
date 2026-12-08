from __future__ import annotations

import io
import json
import os
from collections.abc import Callable
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pandas as pd
import streamlit as st

st.set_page_config(page_title="messy-ml-platform Demo UI", layout="wide")
st.title("messy-ml-platform — Interactive Demo Console")
st.caption("Churn scoring, batch CSV uploads, model registry status, and telemetry links.")

DEFAULT_API_URL = os.getenv("CHURN_API_URL", "http://localhost:8000/predict")
API_KEY = os.getenv("CHURN_API_KEY", "dev-local-churn-key")
API_PUBLIC_URL = (
    os.getenv("CHURN_API_PUBLIC_URL") or os.getenv("APP_URL", "http://localhost:8000")
).rstrip("/")

tab_predict, tab_batch, tab_registry, tab_obs = st.tabs(
    ["Live Churn Score", "Batch CSV Scoring", "Model Registry & Drift", "Observability"]
)


REQUIRED_BATCH_COLUMNS: list[str] = [
    "age",
    "tenure_months",
    "monthly_spend",
    "support_calls",
    "last_login_days",
    "contract_type",
    "payment_method",
]


def validate_batch_columns(df: pd.DataFrame) -> list[str]:
    return [col for col in REQUIRED_BATCH_COLUMNS if col not in df.columns]


def score_batch_dataframe(
    df: pd.DataFrame,
    predict_fn: Callable[[dict[str, object]], dict[str, object]],
) -> pd.DataFrame:
    scored_rows: list[dict] = []
    for _, row in df.iterrows():
        record = {
            "age": int(row["age"]),
            "tenure_months": int(row["tenure_months"]),
            "monthly_spend": float(row["monthly_spend"]),
            "support_calls": int(row["support_calls"]),
            "last_login_days": int(row["last_login_days"]),
            "contract_type": str(row["contract_type"]),
            "payment_method": str(row["payment_method"]),
        }
        out_row = dict(record)
        try:
            res = predict_fn(record)
            out_row["prediction"] = res.get("churn_prediction", res.get("prediction"))
            out_row["churn_probability"] = res.get("churn_probability", res.get("probability"))
            out_row["model_version"] = res.get("model_version")
        except (URLError, HTTPError, ValueError) as exc:
            out_row["prediction"] = None
            out_row["churn_probability"] = None
            out_row["model_version"] = f"error: {exc}"
        scored_rows.append(out_row)
    return pd.DataFrame(scored_rows)


def _post_prediction(api_url: str, api_key: str, payload: dict) -> dict:
    req = Request(
        api_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-API-Key": api_key},
        method="POST",
    )
    with urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


with tab_predict:
    col1, col2 = st.columns(2)
    with col1:
        api_url = st.text_input("Predict Endpoint", DEFAULT_API_URL, key="single_url")
        customer_id = st.text_input("Customer ID (optional for delayed-label monitoring)")
        age = st.number_input("Age", min_value=18, max_value=100, value=28)
        tenure_months = st.number_input("Tenure (Months)", min_value=0, max_value=120, value=2)
        monthly_spend = st.number_input("Monthly Spend", min_value=0.0, value=400.0, step=10.0)
    with col2:
        support_calls = st.number_input("Support Calls", min_value=0, max_value=50, value=3)
        last_login_days = st.number_input(
            "Days Since Last Login", min_value=0, max_value=365, value=30
        )
        contract_type = st.selectbox("Contract Type", ["Month-to-Month", "One Year", "Two Year"])
        payment_method = st.selectbox("Payment Method", ["UPI", "Card", "NetBanking", "AutoDebit"])

    if st.button("Score Customer", type="primary"):
        payload = {
            "customer_id": customer_id or None,
            "age": int(age),
            "tenure_months": int(tenure_months),
            "monthly_spend": float(monthly_spend),
            "support_calls": int(support_calls),
            "last_login_days": int(last_login_days),
            "contract_type": contract_type,
            "payment_method": payment_method,
        }
        try:
            result = _post_prediction(api_url, API_KEY, payload)
            st.success("Prediction received")
            st.json(result)
        except (URLError, HTTPError) as exc:
            st.error(f"Could not reach API: {exc}")

with tab_batch:
    st.subheader("Score Customer List via CSV")
    st.caption(
        "Expected columns: age, tenure_months, monthly_spend, support_calls, "
        "last_login_days, contract_type, payment_method."
    )
    batch_url = st.text_input("Predict Endpoint", DEFAULT_API_URL, key="batch_url")

    sample_df = pd.DataFrame(
        [
            {
                "age": 26,
                "tenure_months": 2,
                "monthly_spend": 450.0,
                "support_calls": 4,
                "last_login_days": 38,
                "contract_type": "Month-to-Month",
                "payment_method": "UPI",
            },
            {
                "age": 42,
                "tenure_months": 24,
                "monthly_spend": 1200.0,
                "support_calls": 0,
                "last_login_days": 3,
                "contract_type": "Two-Year",
                "payment_method": "Card",
            },
        ]
    )
    st.download_button(
        "Download Sample CSV",
        data=sample_df.to_csv(index=False).encode("utf-8"),
        file_name="sample_customers.csv",
        mime="text/csv",
    )

    uploaded_file = st.file_uploader("Upload Customer CSV", type=["csv"])
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.write(f"Loaded **{len(df)}** rows.")
        st.dataframe(df.head(10), use_container_width=True)

        if st.button("Score Uploaded CSV", type="primary"):
            required_cols = [
                "age",
                "tenure_months",
                "monthly_spend",
                "support_calls",
                "last_login_days",
                "contract_type",
                "payment_method",
            ]
            missing_cols = [c for c in required_cols if c not in df.columns]
            if missing_cols:
                st.error(f"Missing required columns: {', '.join(missing_cols)}")
            else:
                scored_rows: list[dict] = []
                progress = st.progress(0.0, text="Scoring customers...")
                total = len(df)
                for _, row in df.iterrows():
                    record = {
                        "customer_id": (
                            str(row["customer_id"])
                            if "customer_id" in df.columns and pd.notna(row["customer_id"])
                            else None
                        ),
                        "age": int(row["age"]),
                        "tenure_months": int(row["tenure_months"]),
                        "monthly_spend": float(row["monthly_spend"]),
                        "support_calls": int(row["support_calls"]),
                        "last_login_days": int(row["last_login_days"]),
                        "contract_type": str(row["contract_type"]),
                        "payment_method": str(row["payment_method"]),
                    }
                    out_row = dict(record)
                    try:
                        res = _post_prediction(batch_url, API_KEY, record)
                        out_row["prediction"] = res.get("churn_prediction", res.get("prediction"))
                        out_row["churn_probability"] = res.get(
                            "churn_probability", res.get("probability")
                        )
                        out_row["model_version"] = res.get("model_version")
                    except (URLError, HTTPError) as exc:
                        out_row["prediction"] = None
                        out_row["churn_probability"] = None
                        out_row["model_version"] = f"error: {exc}"
                    scored_rows.append(out_row)
                    progress.progress(
                        min(1.0, (len(scored_rows)) / max(1, total)),
                        text=f"Scored {len(scored_rows)} of {total} customers...",
                    )

                result_df = pd.DataFrame(scored_rows)
                st.success("Batch scoring finished.")
                st.dataframe(result_df, use_container_width=True)

                csv_buf = io.StringIO()
                result_df.to_csv(csv_buf, index=False)
                st.download_button(
                    "Download Scored Results CSV",
                    data=csv_buf.getvalue().encode("utf-8"),
                    file_name="scored_customers.csv",
                    mime="text/csv",
                )

with tab_registry:
    approved_path = Path("artifacts/models/approved.json")
    drift_path = Path("artifacts/monitoring/drift_report.json")

    st.subheader("Approved Model Pointer (`artifacts/models/approved.json`)")
    if approved_path.exists():
        st.json(json.loads(approved_path.read_text(encoding="utf-8")))
    else:
        st.info(
            "Train a candidate, then explicitly approve it with `python -m src.cli.app approve`."
        )

    st.subheader("Latest Drift Report (`artifacts/monitoring/drift_report.json`)")
    if drift_path.exists():
        st.json(json.loads(drift_path.read_text(encoding="utf-8")))
    else:
        st.info("Run `python -m src.cli.app drift` first to generate a drift report.")

with tab_obs:
    st.markdown(
        f"- **FastAPI Swagger / Health:** [API docs]({API_PUBLIC_URL}/docs) "
        f"and [API health]({API_PUBLIC_URL}/health)"
    )
    st.markdown(f"- **Prometheus Metrics:** [{API_PUBLIC_URL}/metrics]({API_PUBLIC_URL}/metrics)")
    st.markdown(
        "Prometheus and Grafana dashboards are available in the local Docker Compose stack only."
    )
