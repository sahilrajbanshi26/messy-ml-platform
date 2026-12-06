# messy-ml-platform

Customer churn prediction and MLOps platform with data validation, feature engineering, model evaluation and versioning manifests, FastAPI inference with Prometheus metrics, automated data drift alerts, a Typer + Rich operator CLI, and containerized Prometheus + Grafana observability.

## Architecture & Services

| Service / Component | Purpose | Port / Location |
| :--- | :--- | :--- |
| **FastAPI Inference API** (`src/api/app.py`) | Serves `/health`, `/predict`, and `/metrics` (`churn_predictions_total` + HTTP telemetry) | `http://localhost:8000` (`churn-api`) |
| **MongoDB** (`src/database/mongo.py`) | Stores batches, feature records, and inference logs | `localhost:27017` (`churn-mongo`) |
| **Model Evaluation & Registry** (`src/models/evaluate_and_register.py`) | Compares LogisticRegression vs. RandomForest and writes versioned `model.joblib`, `metrics.json`, `manifest.json`, and `latest.json` | `artifacts/models/<version>/` |
| **Drift & Quality Alerts** (`src/monitoring/run_drift_alert.py`) | Runs KS tests on numeric features, chi-squared tests on categorical features, and missing-rate checks with `--fail-on-drift` | `artifacts/monitoring/drift_report.json` |
| **Operator CLI** (`src/cli/app.py`) | Typer + Rich terminal commands (`evaluate`, `drift`, `predict`) | `python -m src.cli.app` |
| **Prometheus** (`monitoring/prometheus.yml`) | Scrapes `api:8000/metrics` every 15s | `http://localhost:9090` (`churn-prometheus`) |
| **Grafana** (`monitoring/grafana/provisioning/`) | Auto-provisions Prometheus datasource and `churn-mlops-overview` dashboard | `http://localhost:3000` (`churn-grafana`) |

## Quickstart (PowerShell + `MEenv`)

# Run linter, formatter check, and unit tests
.\MEenv\Scripts\python.exe -m ruff check .
.\MEenv\Scripts\python.exe -m ruff format --check .
.\MEenv\Scripts\pytest.exe tests/units/ -v

# Evaluate models and register artifacts
.\MEenv\Scripts\python.exe -m src.cli.app evaluate --version v1.0.0

# Run drift check (exit code 1 when --fail-on-drift triggers)
.\MEenv\Scripts\python.exe -m src.cli.app drift --simulate-shift 1.5 --fail-on-drift

# Call /predict through the CLI
.\MEenv\Scripts\python.exe -m src.cli.app predict

* **Prometheus targets:** `http://localhost:9090/api/v1/targets` (`churn-api` on `api:8000`)
* **Grafana dashboard:** `http://localhost:3000` (`admin` / `admin`, UID `churn-mlops-overview`)
