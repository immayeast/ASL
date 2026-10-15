#!/usr/bin/env bash
# Runs the API on :8000 and the web app on :5173 (Ctrl+C stops both).
set -euo pipefail
cd "$(dirname "$0")/.."
(cd backend && exec .venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload) &
API=$!
trap 'kill $API 2>/dev/null' EXIT
cd frontend && npx vite --host 127.0.0.1 --port 5173
