# Messy ML & MLOps Platform — Customer Churn Prediction

An end-to-end Machine Learning and MLOps platform for **Customer Churn Prediction**, built with Python, Pandas, NumPy, Scikit-learn, PostgreSQL, SQLAlchemy, Alembic, Pandera, Pydantic, FastAPI, MLflow, Prefect, Evidently, Pytest, Ruff, Docker, and GitHub Actions.

## End-to-End Workflow

`Messy Data -> Ingestion -> Validation -> Cleaning & Quarantine -> PostgreSQL -> Feature Engineering -> Model Training -> Model Evaluation -> MLflow Registry -> FastAPI -> Prediction Logging -> Monitoring -> Automated Retraining`

## Local Setup

1. Create `.env` from `.env.example` and update values as needed.
2. Activate your virtual environment (`MEenv`).
3. Install dependencies in editable mode:
   ```powershell
   python -m pip install -e ".[dev]"