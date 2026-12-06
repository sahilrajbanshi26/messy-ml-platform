from __future__ import annotations

import json
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

import streamlit as st

st.set_page_config(page_title="messy-ml-platform Demo UI", layout="wide")
st.title("messy-ml-platform — Interactive Demo Console")
st.caption("Churn scoring, model registry inspection, drift status, and telemetry links.")

tab_predict, tab_registry, tab_obs = st.tabs(
    ["Live Churn Score", "Model Registry & Drift", "Observability"]
)

with tab_predict:
    col1, col2 = st.columns(2)
    with col1:
        api_url = st.text_input("Predict Endpoint", "http://localhost:8000/predict")
        api_key = st.text_input("X-API-Key", "dev-local-churn-key", type="password")
        age = st.number_input("Age", min_value=18, max_value=100, value=28)
        tenure_months = st.number_input("Tenure (Months)", min_value=0, max_value=120, value=2)
        monthly_spend = st.number_input("Monthly Spend", min_value=0.0, value=400.0, step=10.0)
    with col2:
        support_calls = st.number_input("Support Calls", min_value=0, max_value=50, value=3)
        last_login_days = st.number_input(
            "Days Since Last Login", min_value=0, max_value=365, value=30
        )
        contract_type = st.selectbox("Contract Type", ["Month-to-Month", "One-Year", "Two-Year"])
        payment_method = st.selectbox("Payment Method", ["UPI", "Card", "NetBanking", "Cash"])

    if st.button("Score Customer", type="primary"):
        payload = {
            "age": int(age),
            "tenure_months": int(tenure_months),
            "monthly_spend": float(monthly_spend),
            "support_calls": int(support_calls),
            "last_login_days": int(last_login_days),
            "contract_type": contract_type,
            "payment_method": payment_method,
        }
        req = Request(
            api_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "X-API-Key": api_key},
            method="POST",
        )
        try:
            with urlopen(req, timeout=10) as resp:
                result = json.loads(resp.read().decode("utf-8"))
            st.success("Prediction received")
            st.json(result)
        except URLError as exc:
            st.error(f"Could not reach API: {exc}")

with tab_registry:
    latest_path = Path("artifacts/models/latest.json")
    drift_path = Path("artifacts/monitoring/drift_report.json")

    st.subheader("Active Model Pointer (`artifacts/models/latest.json`)")
    if latest_path.exists():
        st.json(json.loads(latest_path.read_text(encoding="utf-8")))
    else:
        st.info("Run `python -m src.cli.app evaluate` first to generate model artifacts.")

    st.subheader("Latest Drift Report (`artifacts/monitoring/drift_report.json`)")
    if drift_path.exists():
        st.json(json.loads(drift_path.read_text(encoding="utf-8")))
    else:
        st.info("Run `python -m src.cli.app drift` first to generate a drift report.")

with tab_obs:
    st.markdown(
        "- **FastAPI Swagger / Health:** `http://localhost:8000/health` and `http://localhost:8000/docs`"
    )
    st.markdown("- **Prometheus Metrics & Targets:** `http://localhost:9090/targets`")
    st.markdown(
        "- **Grafana Dashboard (`churn-mlops-overview`):** `http://localhost:3000` (`admin` / `admin`)"
    )
