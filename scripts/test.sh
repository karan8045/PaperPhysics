#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "=== Running Backend Pytest Suite ==="
(cd backend && .venv/bin/pytest -v tests)

echo "=== Running Frontend Typecheck & Build ==="
(cd frontend && npx tsc --noEmit && npm run build)

echo "=== All checks passed! ==="
