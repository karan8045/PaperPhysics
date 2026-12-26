# PaperPhysics — Setup Guide

## Requirements
- **macOS (Apple Silicon recommended)**, Linux, or WSL2
- **Python 3.11 or 3.12** (Python 3.12 recommended for ARM64 wheel compatibility)
- **Node.js 20+** and `npm`

No paid API keys, cloud databases, Docker, CUDA, or accounts are required.

## One-Command Setup
```bash
./scripts/setup.sh
```
This creates `backend/.venv`, installs backend dependencies, installs frontend dependencies, and generates sample hand-drawn diagrams in `examples/drawings/`.

## One-Command Startup
```bash
./scripts/start.sh
```
- Frontend UI: `http://127.0.0.1:3000`
- Backend API: `http://127.0.0.1:8000`
- Interactive OpenAPI Docs: `http://127.0.0.1:8000/docs`

## Running Tests
```bash
./scripts/test.sh
```

## Optional: Local ML Classifier
```bash
backend/.venv/bin/python machine-learning/generators/synthetic_dataset.py
backend/.venv/bin/python machine-learning/training/train.py
```

## Troubleshooting
- **Webcam permission denied:** Allow camera access for localhost in your browser settings, or use `/upload` or `/editor`.
- **Port already in use:** Stop previous processes on ports 8000 or 3000, or set `PAPERPHYSICS_PORT` / `PORT`.
- **Python wheel errors on macOS:** Ensure Homebrew Python 3.12 is used (`python3.12 -m venv backend/.venv`).
