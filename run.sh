#!/usr/bin/env bash
# Starts the FastAPI backend (http://localhost:8000) and the Vite dev server (http://localhost:5173).
# Open http://localhost:5173. Ctrl+C stops both.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"

[ -x "$ROOT/backend/.venv/bin/python" ] || { echo "Missing backend/.venv - see README 'Quick start'."; exit 1; }
[ -d "$ROOT/frontend/node_modules" ]    || { echo "Missing frontend/node_modules - run 'npm install' in frontend/."; exit 1; }

trap 'kill $(jobs -p) 2>/dev/null || true' EXIT INT TERM

( cd "$ROOT/backend" && exec .venv/bin/python -m uvicorn app.main:app --reload --reload-dir app --port 8000 ) &
( cd "$ROOT/frontend" && exec npm run dev ) &
wait
