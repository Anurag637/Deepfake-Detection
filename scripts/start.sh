#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${ROOT}/.venv/bin/python"

if [[ ! -f "${ROOT}/frontend/dist/index.html" ]]; then
  echo "Building production frontend bundle..."
  (cd "${ROOT}/frontend" && npm run build)
fi

echo "Starting VeriLens AI Studio on http://127.0.0.1:8000 ..."
cd "${ROOT}/backend"
exec "${PY}" -m uvicorn app.main:app --host 127.0.0.1 --port 8000
