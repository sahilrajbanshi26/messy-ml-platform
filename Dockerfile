FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends nginx gettext-base \
    && rm -rf /var/lib/apt/lists/*

COPY src ./src
COPY configs ./configs
COPY artifacts ./artifacts
COPY nginx.conf.template /etc/nginx/templates/default.conf.template
COPY start.sh ./start.sh

RUN PORT=8080 envsubst '${PORT}' \
    < /etc/nginx/templates/default.conf.template \
    > /etc/nginx/conf.d/default.conf \
    && rm -f /etc/nginx/sites-enabled/default \
    && nginx -t

RUN pip install --no-cache-dir \
    fastapi \
    "uvicorn[standard]" \
    streamlit \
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

RUN chmod +x ./start.sh

RUN if [ ! -f "artifacts/models/churn_logreg.joblib" ]; then \
        python -m src.models.train_churn; \
    fi

CMD ["./start.sh"]
