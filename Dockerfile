FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY src ./src
COPY configs ./configs
COPY artifacts ./artifacts

RUN pip install --no-cache-dir \
    fastapi \
    "uvicorn[standard]" \
    "pymongo[srv]" \
    python-dotenv \
    pandas \
    numpy \
    scikit-learn \
    joblib \
    prometheus-fastapi-instrumentator \
    prometheus-client \
    pydantic \
    pydantic-settings

RUN if [ ! -f "artifacts/models/churn_logreg.joblib" ]; then \
        python -m src.models.train_churn; \
    fi

CMD ["sh", "-c", "uvicorn src.api.app:app --host 0.0.0.0 --port ${PORT:-8000}"]