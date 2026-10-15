#!/usr/bin/env bash
# One-time setup: Python venv + backend deps, MediaPipe models, frontend deps.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3.12}
"$PY" -m venv backend/.venv
backend/.venv/bin/pip install -r backend/requirements-dev.txt
backend/.venv/bin/python scripts/download_models.py
(cd frontend && npm ci)
[ -f .env ] || cp .env.example .env
echo "Setup done. Start with: scripts/dev.sh"
