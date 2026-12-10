#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

exec uv run --no-dev gunicorn app.main:app \
  -k uvicorn.workers.UvicornWorker \
  -w "${APP_WORKERS:-2}" \
  -b "0.0.0.0:${APP_PORT:-8000}" \
  --timeout 60 \
  --access-logfile - \
  --error-logfile -
