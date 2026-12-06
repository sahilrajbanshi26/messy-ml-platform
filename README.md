# messy-ml-platform

Production-ready customer churn prediction and MLOps platform featuring data validation, cleaning, feature engineering, candidate model evaluation with versioned manifests, FastAPI inference with Prometheus telemetry, statistical data drift alerts, a Typer + Rich CLI, an interactive Streamlit UI, and containerized Prometheus + Grafana observability.

---

## Table of Contents
1. [Architecture & Workflow](#architecture--workflow)
2. [Stack & Port Directory](#stack--port-directory)
3. [Quickstart (Local & Docker)](#quickstart-local--docker)
4. [Developer & Operator Manual (How It Works)](#developer--operator-manual-how-it-works)
   - [Phase 1: Ingestion, Validation & Persistence](#phase-1-ingestion-validation--persistence)
   - [Phase 2: Model Evaluation & Versioned Registry](#phase-2-model-evaluation--versioned-registry)
   - [Phase 3: Data Drift & Statistical Quality Alerts](#phase-3-data-drift--statistical-quality-alerts)
   - [Phase 4: Telemetry & Grafana Observability](#phase-4-telemetry--grafana-observability)
5. [Customer & Business User Manual (Streamlit UI)](#customer--business-user-manual-streamlit-ui)
6. [Verification, Linting & CI](#verification-linting--ci)

---

## Architecture & Workflow

[Raw / Messy Customer Data]
│
▼
[Validation & Schema Gate] ─── (src/validation/validate_churn.py)
│
▼
[Feature Cleaning & Pipeline] ── (src/preprocessing/clean_churn.py)
│
▼
[MongoDB Storage] ────────────── (churn-mongo :27017)
│
┌──────┴──────────────────────────────┐
▼                                     ▼
[Model Registry Engine]              [Drift & Alerting Engine]
(evaluate_and_register.py)           (run_drift_alert.py)
• Compares LogReg vs. RF             • KS tests (numeric features)
• Writes artifacts/models/vX.Y.Z     • Chi2 tests (categorical)
• Updates artifacts/models/latest.json • Writes drift_report.json
│                                     │
└──────────────┬──────────────────────┘
▼
[FastAPI Scoring Service] (churn-api :8000)
• /predict (X-API-Key auth, model fallback)
• /metrics (Prometheus instrumentation)
│
┌──────────────┴──────────────────────┐
▼                                     ▼
[Prometheus & Grafana]              [Interactive Streamlit UI]
• Scrapes every 15s (:9090)         • Single-customer scoring (:8501)
• Dashboard: churn-mlops-overview   • Model registry inspection
on Grafana (:3000)                • Drift alert review & links

---

## Stack & Port Directory

| Container Name | Service Name | Host Port | Target URL | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| `churn-api` | `api` | `8000` | `http://localhost:8000` | FastAPI scoring endpoint (`/predict`), health check (`/health`), and Prometheus metrics (`/metrics`) |
| `churn-ui` | `ui` | `8501` | `http://localhost:8501` | Streamlit user-facing demo and operator dashboard |
| `churn-prometheus` | `prometheus` | `9090` | `http://localhost:9090` | Prometheus server scraping `api:8000/metrics` every 15s |
| `churn-grafana` | `grafana` | `3000` | `http://localhost:3000` | Grafana dashboard (`admin` / `admin`) provisioned with `churn-mlops-overview` |
| `churn-mongo` | `mongo` | `27017` | `localhost:27017` | MongoDB 7 persistence layer for batches and records |

---

## Quickstart (Local & Docker)

### 1. Boot Entire Container Stack
powershell
docker compose up -d --build
docker ps --filter "name=churn-"

### 2. Run Local PowerShell Operator Environment
powershell
# Activate virtual environment
.\MEenv\Scripts\Activate.ps1
$env:PYTHONPATH = "."

# Run linting, formatting, and unit tests
.\MEenv\Scripts\python.exe -m ruff check .
.\MEenv\Scripts\python.exe -m ruff format --check .
.\MEenv\Scripts\pytest.exe tests/units/ -v

---

## Developer & Operator Manual (How It Works)

### Phase 1: Ingestion, Validation & Persistence
1. **Generate Raw Messy Data:** Creates realistic, corrupted telecom data (missing fields, outliers, mixed string types).
2. **Validate Schema:** Ensures column integrity, value bounds, and allowed categorical levels.
3. **Clean & Persist:** Fills or drops invalid entries, normalizes data formats, and persists batches to `churn-mongo`.

### Phase 2: Model Evaluation & Versioned Registry
Train, benchmark, and register candidate models via the Typer CLI:

* **Candidate Comparison:** Trains `LogisticRegression` against `RandomForest` using ROC-AUC, accuracy, precision, and recall.
* **Artifact Generation:** Stores `model.joblib`, `metrics.json`, and `manifest.json` under `artifacts/models/<version>/`.
* **Live Pointer:** Atomically updates `artifacts/models/latest.json`.
* **Safe Rollbacks:** In case of degradation, point `latest.json` back to a previous tag (e.g., `v1.0.0`) and reload `churn-api` without rebuilding images.

### Phase 3: Data Drift & Statistical Quality Alerts
Monitor incoming production distributions against baseline data:
* **Numeric Tests:** Two-sample Kolmogorov-Smirnov (`ks_2samp`) on features like `monthly_spend`, `tenure_months`, `support_calls`, and `age`.
* **Categorical Tests:** Chi-squared contingency (`chi2_contingency`) on `contract_type` and `payment_method`.
* **Automation Gate:** Passing `--fail-on-drift` causes the command to exit with code `1` if statistical shift or missingness thresholds are breached, gating CI/CD pipelines.

### Phase 4: Telemetry & Grafana Observability
* Every inference increments the Prometheus counter `churn_predictions_total` with labels `{prediction="0|1", model_version="vX.Y.Z"}`.
* Latency and status codes are captured via `http_request_duration_seconds_count`.
* View the live metrics by visiting `http://localhost:3000` (User: `admin`, Pass: `admin`) under dashboard **Churn API & Model Telemetry** (`churn-mlops-overview`).

---

## Customer & Business User Manual (Streamlit UI)

The Streamlit interface at **`http://localhost:8501`** is designed for retention managers, customer success leads, and business analysts who need to assess customer churn risk without using terminal commands.

### How a User Interacts with the Platform:

#### Tab 1: Live Churn Score
1. **Open the App:** Navigate to `http://localhost:8501` in any web browser.
2. **Confirm API Settings:** Ensure the *Predict Endpoint* points to `http://localhost:8000/predict` and the *X-API-Key* field has the valid client key (`dev-local-churn-key`).
3. **Enter Customer Information:**
   - **Age:** Customer age (e.g., `28`).
   - **Tenure (Months):** How long they have been subscribed (e.g., `2`).
   - **Monthly Spend:** Average bill amount (e.g., `450.0`).
   - **Support Calls:** Number of customer service contacts (e.g., `4`).
   - **Days Since Last Login:** Activity gap (e.g., `45`).
   - **Contract Type:** Select `Month-to-Month`, `One-Year`, or `Two-Year`.
   - **Payment Method:** Select `UPI`, `Card`, `NetBanking`, or `Cash`.
4. **Generate Risk Assessment:** Click **Score Customer**.
5. **Review Output:**
   - `prediction: 1` indicates **High Churn Risk** (immediate outreach / retention offer recommended).
   - `prediction: 0` indicates **Stable Customer** (low risk).
   - Returns the active `model_version` responsible for the prediction for full traceability.

#### Tab 2: Model Registry & Drift Audit
* **Active Model Pointer:** View the production model version, model type, evaluation ROC-AUC, and timestamp currently serving live traffic.
* **Latest Drift Report:** Check whether production features are drifting away from training data, including p-values and detected feature shifts.

#### Tab 3: Observability Links
* Direct links to Swagger Docs (`:8000/docs`), Prometheus Scrape Targets (`:9090/targets`), and Grafana Dashboard (`:3000`).

---

## Verification, Linting & CI

All modules are guarded by strict style, linting, and automated testing standards:

* **Numeric Tests:** Two-sample Kolmogorov-Smirnov (`ks_2samp`) on features like `monthly_spend`, `tenure_months`, `support_calls`, and `age`.
* **Categorical Tests:** Chi-squared contingency (`chi2_contingency`) on `contract_type` and `payment_method`.
* **Automation Gate:** Passing `--fail-on-drift` causes the command to exit with code `1` if statistical shift or missingness thresholds are breached, gating CI/CD pipelines.

### Phase 4: Telemetry & Grafana Observability
* Every inference increments the Prometheus counter `churn_predictions_total` with labels `{prediction="0|1", model_version="vX.Y.Z"}`.
* Latency and status codes are captured via `http_request_duration_seconds_count`.
* View the live metrics by visiting `http://localhost:3000` (User: `admin`, Pass: `admin`) under dashboard **Churn API & Model Telemetry** (`churn-mlops-overview`).

---

## Customer & Business User Manual (Streamlit UI)

The Streamlit interface at **`http://localhost:8501`** is designed for retention managers, customer success leads, and business analysts who need to assess customer churn risk without using terminal commands.

### How a User Interacts with the Platform:

#### Tab 1: Live Churn Score
1. **Open the App:** Navigate to `http://localhost:8501` in any web browser.
2. **Confirm API Settings:** Ensure the *Predict Endpoint* points to `http://localhost:8000/predict` and the *X-API-Key* field has the valid client key (`dev-local-churn-key`).
3. **Enter Customer Information:**
   - **Age:** Customer age (e.g., `28`).
   - **Tenure (Months):** How long they have been subscribed (e.g., `2`).
   - **Monthly Spend:** Average bill amount (e.g., `450.0`).
   - **Support Calls:** Number of customer service contacts (e.g., `4`).
   - **Days Since Last Login:** Activity gap (e.g., `45`).
   - **Contract Type:** Select `Month-to-Month`, `One-Year`, or `Two-Year`.
   - **Payment Method:** Select `UPI`, `Card`, `NetBanking`, or `Cash`.
4. **Generate Risk Assessment:** Click **Score Customer**.
5. **Review Output:**
   - `prediction: 1` indicates **High Churn Risk** (immediate outreach / retention offer recommended).
   - `prediction: 0` indicates **Stable Customer** (low risk).
   - Returns the active `model_version` responsible for the prediction for full traceability.

#### Tab 2: Model Registry & Drift Audit
* **Active Model Pointer:** View the production model version, model type, evaluation ROC-AUC, and timestamp currently serving live traffic.
* **Latest Drift Report:** Check whether production features are drifting away from training data, including p-values and detected feature shifts.

#### Tab 3: Observability Links
* Direct links to Swagger Docs (`:8000/docs`), Prometheus Scrape Targets (`:9090/targets`), and Grafana Dashboard (`:3000`).

---

## Verification, Linting & CI

All modules are guarded by strict style, linting, and automated testing standards:

# Unit test suite
.\MEenv\Scripts\pytest.exe tests/units/ -v

Every push to `main` executes GitHub Actions CI running the full test matrix across Python 3.12.