# PaperPhysics — Agent Task Board

Status legend: `Pending` | `In Progress` | `Blocked` | `Under Review` | `Completed` | `Verified`

| Agent | Role | Owned Paths | Status | Deliverables |
|-------|------|-------------|--------|--------------|
| Agent 0 | Master Orchestrator | `docs/`, `shared/`, `backend/app/core/`, `backend/app/schemas/`, `scripts/`, root configs | In Progress | Architecture, contracts, schemas, integration, GitHub publish, LinkedIn assets |
| Agent 1 | Computer Vision Engineer | `backend/app/vision/`, `examples/drawings/` | Pending | OpenCV pipeline, perspective warp, adaptive threshold, primitive detectors, sample PNGs |
| Agent 2 | AI & Diagram Understanding Engineer | `backend/app/recognition/` | Pending | NetworkX graph builder, semantic rules, ambiguity detection, candidates, confidence |
| Agent 3 | Computational Physics Engineer | `backend/app/physics/`, `backend/app/tracking/` | Pending | 8 systems, 5 solvers, chaos/Lyapunov, validation, reverse physics, SINDy discovery |
| Agent 4 | Mathematics & Symbolic Engineer | `backend/app/mathematics/` | Pending | SymPy derivations (3 levels), dimensional checks, Lagrangian, safe physics tutor |
| Agent 5 & 6 | Frontend, UI/UX & Visualization Engineer | `frontend/` | Pending | 10-page Next.js app, Notebook/Lab Canvas, editor, scanner, live graphs, KaTeX |
| Agent 7 | Backend & API Engineer | `backend/app/api/`, `backend/app/database/`, `backend/app/exports/`, `backend/app/main.py` | Pending | FastAPI REST + WebSocket, SQLite persistence, CSV/JSON/PDF exports, safety |
| Agent 8 | ML & Dataset Engineer | `machine-learning/` | Pending | Synthetic dataset generator, augmentations, group split, sklearn training & eval |
| Agent 9 | QA & Testing Engineer | `backend/tests/`, `frontend/tests/` | Pending | 9 scientific acceptance tests, CV tests, API/DB tests, build & E2E verification |
| Agent 10 | Performance, Packaging & Docs | `README.md`, `SETUP.md`, `CONTRIBUTING.md`, `scripts/` | Pending | One-command setup/start, clean docs, troubleshooting, Apple Silicon notes |

> Note: Agent 1 & Agent 2 share the CV/recognition pipeline and may be assigned to a dedicated `cv-recognition-engineer` subagent owning `backend/app/vision/`, `backend/app/recognition/`, and `examples/drawings/`. Frontend & Visualization (Agents 5 & 6) are coordinated in `frontend-engineer` (or split into sub-modules without file overlap). Every subagent spawned is logged in `PROGRESS.md`.
