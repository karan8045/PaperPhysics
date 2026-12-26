# PaperPhysics — Test Results

Last run: **2026-12-26** on Apple M5 (macOS ARM64, Python 3.12.13, Node 24.18.0).

## Backend Automated Suite (`backend/.venv/bin/pytest -v tests`)
**Result: `48 passed, 1 warning in 5.82s` (0 failures)**

### Scientific Acceptance Tests (`backend/tests/test_acceptance.py`)
- [x] **TEST 1 — Simple Pendulum (L=1m, g=9.81, θ₀=1°, b=0):** PASS — measured period matches `2.006s` within 0.5% (`RK4` energy drift `4.19e-12`).
- [x] **TEST 2 — Spring–Mass (m=1kg, k=100N/m, c=0):** PASS — `ω = 10.0 rad/s`, `T ≈ 0.628319s`.
- [x] **TEST 3 — Projectile (v₀=20m/s, θ=45°, g=9.81, h₀=0, drag=0):** PASS — `range = 40.7747m`, `flight_time = 2.8832s`, `max_height = 10.1933m`.
- [x] **TEST 4 — Inclined Plane (θ=30°, g=9.81, μ=0):** PASS — `|a| = 4.9050 m/s²`.
- [x] **TEST 5 — Ideal Atwood Machine (m₁=2kg, m₂=3kg, g=9.81):** PASS — `a = 1.9620 m/s²`, `T₁ = T₂ = 23.544 N`.
- [x] **TEST 6 — Elastic Collision (m₁=m₂, v₁=5, v₂=0, e=1):** PASS — `v₁' = 0.0`, `v₂' = 5.0 m/s`, momentum conserved.
- [x] **TEST 7 — Energy Conservation (20 oscillations, undamped):** PASS — relative energy drift well below `0.1%`.
- [x] **TEST 8 — Double Pendulum:** PASS — rest equilibrium exact (`< 1e-12`), chaos mode finite with drift `< 0.1%`, divergence & Lyapunov estimated, timestep convergence verified against `adaptive_rk45`.
- [x] **Invalid Parameter Rejection:** PASS — rejects zero/negative mass, negative length, negative spring constant, invalid restitution.

### CV & Recognition Tests (`backend/tests/test_cv_and_math.py`)
- [x] **TEST 9 — Recognition:** PASS — 9/9 physics example PNGs (`simple_pendulum`, `simple_pendulum_rotated`, `simple_pendulum_noisy`, `double_pendulum`, `spring_mass`, `inclined_plane`, `projectile`, `pulley`, `collision`) recognized, validated, and converted with `calibration_required=True`. `blank_paper.png` (`conf=0.0`) and `unrelated_random.png` rejected cleanly.

### Mathematics, Safety & Tutor Tests (`backend/tests/test_cv_and_math.py`)
- [x] **24/24 SymPy Derivations** (8 systems × 3 levels: `beginner`, `undergraduate`, `advanced`): PASS — all return `dimensional_check.verified == True`.
- [x] **Safe AST Parser:** PASS — blocks `__import__`, `open()`, `exec()`, dunder attribute traversal, and oversized exponentiation (`2**10000`).
- [x] **Grounded Tutor:** PASS — returns deterministic grounded explanation without requiring Ollama.

### API, WebSocket, DB & Export Integration Tests (`backend/tests/test_api.py`)
- [x] `/api/health` & `/api/systems` (8 systems, 5 solvers, ML model available)
- [x] Full end-to-end workflow: PNG upload → `/api/scan-and-recognize` → `/api/equations/derive` → `/api/simulation/run` → SQLite CRUD → CSV, JSON, and PDF (`%PDF`) exports
- [x] WebSocket `/ws/simulation/{session_id}` (`create`, `step`, `reset`)
- [x] Error guards: 400 on invalid params, 413 on oversized upload (>10 MB), path traversal rejected

## Optional ML Synthetic Evaluation (`machine-learning/evaluation/REPORT.md`)
- Dataset: 800 synthetic images (25 groups × 4 variants × 8 classes), strict `group_id` split (`0` group overlap).
- Selected model: `random_forest` (`0.1.0-synthetic`).
- Synthetic test accuracy: `0.8875` | Macro F1: `0.8827`.
- Disclaimer: *Evaluated on synthetic drawings only; does not establish real-world hand-drawn recognition accuracy.*

## Frontend Build Verification
- `npx tsc --noEmit && npm run build`: PASS (0 TypeScript errors, 13/13 static routes generated).
