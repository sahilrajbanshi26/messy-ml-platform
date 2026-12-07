FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

WORKDIR /app

COPY src ./src
COPY configs ./configs
COPY artifacts ./artifacts

RUN pip install --no-cache-dir \
    fastapi \
    "uvicorn[standard]" \
    pymongo \
    pandas \
    numpy \
    scikit-learn \
    joblib \
    prometheus-fastapi-instrumentator \
    prometheus-client \
    pydantic \
    pydantic-settings

EXPOSE 8000

CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
