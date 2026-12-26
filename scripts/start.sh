#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

cleanup() {
  echo ""
  echo "Shutting down PaperPhysics..."
  if [ -n "${BACK_PID:-}" ]; then kill "$BACK_PID" 2>/dev/null || true; fi
  if [ -n "${FRONT_PID:-}" ]; then kill "$FRONT_PID" 2>/dev/null || true; fi
}
trap cleanup INT TERM EXIT

if [ ! -d "backend/.venv" ]; then
  echo "Backend virtualenv missing. Run ./scripts/setup.sh first."
  exit 1
fi

echo "Starting PaperPhysics Backend on http://127.0.0.1:8000 ..."
(
  cd backend
  .venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000
) &
BACK_PID=$!

echo "Starting PaperPhysics Frontend on http://127.0.0.1:3000 ..."
(
  cd frontend
  NEXT_PUBLIC_API_URL=http://127.0.0.1:8000 npm run dev
) &
FRONT_PID=$!

echo "PaperPhysics is running:"
echo "  Frontend : http://127.0.0.1:3000"
echo "  Backend  : http://127.0.0.1:8000"
echo "  API Docs : http://127.0.0.1:8000/docs"
echo "Press Ctrl+C to stop both services."

wait "$BACK_PID" "$FRONT_PID"
