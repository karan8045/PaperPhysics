# PaperPhysics — System Architecture

> **Tagline:** Draw it. Scan it. Simulate it.

PaperPhysics is a local-first scientific computing and educational platform that converts hand-drawn physics diagrams into interactive, mathematically accurate simulations — with zero mandatory cloud APIs, accounts, or paid services.

## High-Level Architecture

```
paperphysics/
├── backend/                     # Python 3.12 + FastAPI authoritative compute engine
│   └── app/
│       ├── core/                # Config, errors, logging
│       ├── schemas/             # Pydantic v2 versioned canonical schemas (v1.0)
│       ├── vision/              # OpenCV image preprocessing & primitive extraction
│       ├── recognition/         # NetworkX graph-based semantic diagram interpreter
│       ├── physics/             # Authoritative simulation engine
│       │   ├── systems/         # 8 physical systems (SI units, rad internally)
│       │   ├── solvers/         # Euler, Semi-Implicit Euler, RK4, Velocity Verlet, RK45
│       │   └── validation/      # Physical & numerical guards, energy drift, period analysis
│       ├── mathematics/         # SymPy symbolic equations, derivations, safe tutor
│       ├── tracking/            # Reverse physics (curve fitting) & SINDy-style discovery
│       ├── database/            # SQLite + SQLAlchemy experiment persistence
│       ├── exports/             # CSV, JSON, and ReportLab PDF scientific reports
│       └── api/                 # REST + WebSocket endpoints
├── frontend/                    # Next.js (App Router) + React + TypeScript + Tailwind
│   ├── app/                     # 10 pages (Landing, Workspace, Scanner, Upload, Editor, etc.)
│   ├── components/              # Reusable UI shell, theme, math (KaTeX), navigation
│   ├── features/                # scanner, editor, simulation, mathematics, graphs, experiments
│   ├── stores/                  # Zustand state stores (simulation, editor, theme, history)
│   ├── lib/                     # Typed API client, formatters, unit helpers
│   └── types/                   # TypeScript types mirroring backend schema v1.0
├── machine-learning/            # Optional synthetic dataset & scikit-learn pipeline
├── shared/                      # Canonical JSON Schema, system constants, fixtures
├── examples/                    # Sample drawings, experiments, and generated fixtures
├── scripts/                     # One-command setup, start, and test scripts
└── docs/                        # Orchestration, contracts, decisions, test reports
```

## Single Authoritative Physics Engine

The backend Python engine (`backend/app/physics/`) is the single source of truth for all simulation trajectories, energies, forces, and diagnostics. The frontend consumes timestamped simulation samples from the REST/WebSocket API and smoothly interpolates them at 60 FPS on an HTML5 `<canvas>` without duplicating physics equations.

The only lightweight frontend preview is the decorative hero demo on the Landing Page, which **also** runs directly against the backend API when connected (and seamlessly uses a deterministic RK4 solver mirroring the exact same nonlinear equation `θ'' + (b/(mL²))θ' + (g/L)sin(θ) = 0` only as an offline fallback labeled clearly).

## Data Flow

```
Paper Drawing / Webcam / Canvas Editor
  ──► POST /api/scan (OpenCV preprocessing + primitive extraction)
  ──► POST /api/recognize (NetworkX graph reasoning → canonical schema v1.0 + candidates)
  ──► User Confirmation & Calibration (pixel→meter scale, mass, gravity, initial state)
  ──► POST /api/simulation/create + /run (Authoritative SciPy/NumPy solver)
  ──► POST /api/equations/derive (SymPy symbolic derivation + KaTeX + 3 levels)
  ──► Live Canvas (Notebook / Laboratory Mode) + Synchronized Graphs + Diagnostics
  ──► SQLite Persistence & CSV / JSON / PDF Export
```

## Security & Privacy Defaults

- Binds to `127.0.0.1` by default (localhost-only).
- No external telemetry, no cloud uploads, no mandatory accounts.
- Camera accessed only on `/scanner` with explicit user interaction; streams stopped on unmount.
- No `eval`/`exec` or unsafe `sympy.sympify` on untrusted strings; all custom math expressions go through a strict allowlisted AST parser.
- Uploaded images validated by MIME type, magic bytes, and size limit (10 MB max); temporary files cleaned up automatically.
