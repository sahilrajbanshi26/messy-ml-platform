# Messy ML Platform

An end-to-end customer churn ML/MLOps example that keeps raw input immutable, quarantines invalid
records, versions training candidates, and serves **only explicitly approved models**.

## Architecture

```text
CSV / JSON / HTTP JSON
        -> shared validation and cleaning -> PostgreSQL raw, clean, quarantine, batch lineage
        -> feature engineering -> Prefect trigger policy -> sklearn train/evaluate
        -> MLflow runs, artifacts and model registry (candidate is pending)
        -> explicit operator approval -> `champion` alias + `artifacts/models/approved.json`
        -> FastAPI inference -> prediction log -> later outcome labels -> Evidently/performance
```

Training and inference are separate. The sklearn preprocessing pipeline is fitted only on the
training split and serialized with the classifier, so prediction uses the same preprocessing.
Batch persistence is idempotent by batch ID and raw-data fingerprint. A new candidate never changes
the API model pointer; promotion and rollback are operator actions.

## Prerequisites and setup (PowerShell)

- Python 3.11+
- Docker Desktop with Compose

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Configure PostgreSQL, `MLFLOW_TRACKING_URI`, `CHURN_API_KEY`, and optional `INGEST_API_TOKEN` using
environment variables or `.env`. `.env.example` contains local-only values; replace them for any
shared environment. Never commit credentials.

Start the stateful dependencies and apply additive migrations:

```powershell
docker compose --env-file .env.example up -d --build postgres mlflow
docker compose --env-file .env.example run --rm db-migrate
```

MLflow is available at `http://localhost:5000` and uses a persistent local SQLite backend and
artifact volume in Compose. For local Python commands set:

```powershell
$env:POSTGRES_HOST = "localhost"
$env:POSTGRES_PORT = "5432"
$env:POSTGRES_DB = "churn_mlops"
$env:POSTGRES_USER = "mlops_user"
$env:POSTGRES_PASSWORD = "change_me_local_only"
$env:MLFLOW_TRACKING_URI = "http://localhost:5000"
$env:CHURN_API_KEY = "dev-local-churn-key"
```

## End-to-end demo

Generate and persist a messy, labeled batch. The Prefect flow validates and cleans it, persists the
raw and processed rows, calculates PSI and (when a reference exists) Evidently drift, then applies
the configured candidate-training policy.

```powershell
python -m src.ingestion.generate_messy_data --rows 500 --seed 42
python -m pipelines.flows run `
  --csv-path data/raw/churn_messy_seed_42.csv `
  --batch-id demo-batch-001
```

The flow output includes `candidate.manifest.model_version` when a trigger fires. Copy that value
into the explicit approval command:

```powershell
python -m src.cli.app approve --version <candidate-version> --reason "Reviewed evaluation metrics"
```

Approval checks `configs/model_approval.yml`, updates the MLflow `champion` alias, and atomically
publishes `artifacts/models/approved.json`. The API refuses to start without a valid approved
pointer; it does not fall back to `MODEL_PATH`, `latest.json`, or an unapproved artifact.

Start the API and dashboards after approval:

```powershell
docker compose --env-file .env.example up -d --build
Invoke-RestMethod http://localhost:8000/ready
$body = @{
  customer_id = "demo-customer-001"
  age = 28
  tenure_months = 2
  monthly_spend = 400
  support_calls = 3
  last_login_days = 30
  contract_type = "Month-to-Month"
  payment_method = "UPI"
} | ConvertTo-Json
Invoke-RestMethod http://localhost:8000/predict `
  -Method Post `
  -Headers @{ "X-API-Key" = $env:CHURN_API_KEY } `
  -ContentType "application/json" `
  -Body $body
```

The API is at `http://localhost:8000` (`/docs`, `/health`, `/ready`, `/db/health`, `/model/info`,
`/predict`, `/predict/batch`, `/metrics`).
The UI is at `http://localhost:8501`, Prometheus at `http://localhost:9090`, and Grafana at
`http://localhost:3000`.

The Compose `pipeline` service is opt-in. Run it with `docker compose --profile ops run --rm pipeline`
to execute the default batch flow in the container.

## Training, approval, and rollback

Direct local evaluation remains available for debugging:

```powershell
python -m src.models.evaluate_and_register --version candidate-manual-001
```

It logs both model candidates, metrics, dataset fingerprint/version, source commit when available,
and artifacts to MLflow. The selected candidate is registered as pending approval. This command
does **not** deploy it.

Approval requires a unique candidate version and a human rationale:

```powershell
python -m src.cli.app approve --version candidate-manual-001 --reason "Reviewed ROC-AUC and PR-AUC"
```

After a later candidate is approved, restore the immediately previous approved version with:

```powershell
python -m src.cli.app rollback
```

An explicit older, previously approved version can be selected with
`python -m src.cli.app rollback --version <approved-version>`. Rollback updates the MLflow alias and
approved pointer and records the action in `artifacts/models/approval_history.json`. Keep the model
artifact directory and MLflow artifact volume backed up together.

## Orchestration and retraining policy

`python -m pipelines.flows run` runs Prefect tasks for ingestion, validation/cleaning, persistence,
drift, policy evaluation, and candidate training. Database/ingestion/drift tasks have bounded retries
and log failures before re-raising. `python -m src.pipeline.run_pipeline` remains a direct CLI path.
Promotion is only available as a separate explicit flow/CLI action.

`configs/retraining.yml` controls:

- **Hard quality gate:** candidate training is blocked when the quarantined fraction is above
  `max_quarantine_rate`.
- **Data-quality trigger:** a quarantine fraction at/above `trigger_quarantine_rate` (but below the
  hard gate) can request candidate training after minimum labeled-data eligibility is met.
- **Candidate eligibility:** at least `min_candidate_labeled_rows` are required.
- **Triggers:** sufficient new labeled rows, PSI at/above `max_psi`, or performance deterioration
  from *joined labeled outcomes* can launch candidate training.
- A trigger only creates a candidate. It cannot approve or serve it. Approval has separate metric
  thresholds in `configs/model_approval.yml`.

CSV ingestion is available with `python -m src.ingestion.ingest_csv --csv-path <file>`. JSON files
can be ingested with `python -m src.ingestion.ingest_json --json-path <file>`; accepted shapes are a
record object, an array of objects, or an object containing a `records`/`data` array. The HTTP adapter
uses `python -m src.ingestion.ingest_api --url <https-url>` and an optional Bearer token from
`INGEST_API_TOKEN`. All adapters use the same validation, cleaning, quarantine, and persistence path.

## Delayed labels and monitoring limitations

Prediction requests may include `customer_id`; without it, that prediction cannot be joined to a
later outcome. When a churn outcome is confirmed by the subscription/billing system, provide a CSV
with `customer_id,churned,labeled_at` and ingest it:

```powershell
python -m src.monitoring.ingest_outcomes --csv-path data/processed/outcomes.csv
python -m src.monitoring.labeled_performance
```

Labels are stored separately and idempotently. Each label is joined to the most recent prediction
for that customer whose `predicted_at` is **not later than** `labeled_at`; predictions after the
outcome are excluded. ROC-AUC/PR-AUC require both classes. Until real labels are ingested, model
performance is reported as unavailable—not inferred from predictions. Evidently's classification
report is likewise only generated from joined labeled outcomes. Data-drift reports compare current
data with a reference batch; without a reference, the report is marked unavailable/baseline.

## Database and schema

PostgreSQL stores immutable raw records, cleaned records, quarantined records, batch fingerprints,
quality logs, feature snapshots, prediction logs, drift reports, and delayed customer outcome labels.
Migration `0002_customer_outcomes` only adds the outcome-label table; apply through Compose
`db-migrate` or locally with `python -m alembic upgrade head`. Inspect SQL before applying with:

```powershell
python -m alembic upgrade head --sql
```

## Verification

```powershell
python -m pytest tests/ -v
python -m ruff check .
python -m ruff format --check .
docker compose --env-file .env.example config --quiet
docker build --file Dockerfile .
docker build --file Dockerfile.ui .
docker build --file Dockerfile.pipeline .
docker build --file Dockerfile.mlflow .
```

CI runs the complete test discovery under `tests/`, Ruff lint/format checks, and builds the API,
Streamlit UI, pipeline, and MLflow images. Tests use temporary MLflow SQLite registries and mocked API sources; they do not need
developer credentials. PostgreSQL/Compose end-to-end verification requires Docker to be available.
