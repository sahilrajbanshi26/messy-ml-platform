#!/bin/sh
set -eu

PORT="${PORT:-8000}"
export PORT
export CHURN_API_URL="${CHURN_API_URL:-http://127.0.0.1:8001/predict}"
export CHURN_API_PUBLIC_URL="${CHURN_API_PUBLIC_URL:-${APP_URL:-}}"

uvicorn src.api.app:app --host 127.0.0.1 --port 8001 &
streamlit run src/ui/app.py \
    --server.port 8501 \
    --server.address 127.0.0.1 \
    --server.headless true \
    --browser.gatherUsageStats false &

envsubst '${PORT}' \
    < /etc/nginx/templates/default.conf.template \
    > /etc/nginx/conf.d/default.conf

exec nginx -g "daemon off;"
