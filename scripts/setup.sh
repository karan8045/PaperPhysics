#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "=== PaperPhysics Setup ==="

# Choose Python 3.12 if available, else python3.11, else python3
if command -v python3.12 >/dev/null 2>&1; then
  PY=python3.12
elif command -v python3.11 >/dev/null 2>&1; then
  PY=python3.11
else
  PY=python3
fi
echo "Using Python: $($PY --version)"

if [ ! -d "backend/.venv" ]; then
  echo "Creating backend virtual environment..."
  "$PY" -m venv backend/.venv
fi

echo "Installing backend dependencies..."
backend/.venv/bin/pip install --upgrade pip
backend/.venv/bin/pip install -r backend/requirements.txt

echo "Installing frontend dependencies..."
(cd frontend && npm install)

if [ -f "examples/drawings/generate_examples.py" ]; then
  echo "Generating sample physics diagrams..."
  backend/.venv/bin/python examples/drawings/generate_examples.py
fi

echo "=== Setup complete! Run ./scripts/start.sh to launch PaperPhysics. ==="
