# PaperPhysics

> **Draw it. Scan it. Simulate it.**

![PaperPhysics — Draw it. Scan it. Simulate it.](docs/paperphysics_linkedin.png)

PaperPhysics is a local-first scientific computing and educational platform that converts hand-drawn physics diagrams into interactive, mathematically accurate simulations — running completely locally on macOS (Apple Silicon), Linux, or Windows with **zero paid APIs, cloud databases, or mandatory accounts**.

![Platform](https://img.shields.io/badge/Platform-Apple%20Silicon%20%7C%20macOS%20%7C%20Linux-0D9488?style=flat-square)
![Backend](https://img.shields.io/badge/Backend-FastAPI%20%7C%20SciPy%20%7C%20SymPy%20%7C%20OpenCV-60A5FA?style=flat-square)
![Frontend](https://img.shields.io/badge/Frontend-Next.js%2015%20%7C%20TypeScript%20%7C%20KaTeX-63E6BE?style=flat-square)
![Tests](https://img.shields.io/badge/Tests-48%2F48%20Passing-22C55E?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-FBBF24?style=flat-square)

---

## What PaperPhysics Does

1. **Draw** a physical system on paper (or inside the built-in Diagram Editor).
2. **Scan** it via live webcam or upload a photo/PNG.
3. **Recognize** primitives (pivots, strings, springs, circles, blocks, ramps, arrows, wheels, ground surfaces) with OpenCV and interpret physical relationships via a deterministic NetworkX graph engine — rejecting blank pages and unrelated clutter, and never pretending pixel distances are meters.
4. **Derive** governing differential equations, 3-level step-by-step derivations (Beginner / Undergraduate / Advanced), Lagrangian mechanics, state-space forms, and SI dimensional consistency checks using SymPy + KaTeX.
5. **Simulate** using an authoritative Python/NumPy/SciPy physics engine across **8 physical systems** and **5 numerical solvers**, visualized at 60 FPS in both **Laboratory Mode** and **Notebook Mode** with live synchronized telemetry graphs.
6. **Persist & Export** experiments locally in SQLite and export CSV, JSON, or ReportLab scientific PDF reports.

---

## Supported Physical Systems

| System | Key Features |
|--------|-------------|
| **Simple Pendulum** | Nonlinear `θ'' + (b/mL²)θ' + (g/L)sin(θ) = 0`, small-angle & elliptic period comparison, tension, phase space |
| **Double Pendulum** | Exact coupled Euler-Lagrange 2×2 solve, **Chaos Mode** dual perturbed trajectory, divergence & finite-time Lyapunov estimate |
| **Spring–Mass System** | `mx'' + cx' + kx = F(t)`, undamped / underdamped / critical / overdamped regimes, resonance curve |
| **Projectile Motion** | Linear/quadratic drag, horizontal wind, vacuum analytical comparison, exact ground impact interpolation |
| **Inclined Plane** | Static-to-kinetic friction transition, stick/slip handling, applied force, free-body diagram vectors |
| **Pulley / Atwood Machine** | Ideal & massive pulley (`I_p`, `r_p`), bearing friction, separate tensions `T₁`/`T₂`, bound clamping |
| **Collision System** | Elastic, inelastic & perfectly inelastic 1D collisions, restitution `0..1`, optional walls, zero-tunneling impulse solver |
| **Orbital Mechanics** | 2-body central & up to 4-body Newtonian gravity, realistic SI `G` or scaled mode, escape velocity, angular momentum |

### Numerical Solvers
`explicit_euler` (educational comparison) · `semi_implicit_euler` · `rk4` (with O(dt⁴) cubic Hermite interpolation) · `velocity_verlet` (symplectic) · `adaptive_rk45` (SciPy Dormand-Prince).

---

## 10 Application Routes

- **`/` Landing Page** — Interactive nonlinear pendulum hero (`Turn your drawings into physics.`), 4-step workflow, system cards
- **`/workspace` Simulation Workspace** — Collapsible sidebars, high-DPI Canvas (Lab & Notebook modes), force/velocity vectors, trails, What-If gravity presets (Earth/Moon/Mars/Jupiter/Zero-G), Chaos Mode, Comparison Mode, live Recharts telemetry, data table, diagnostics, SQLite Save, CSV/JSON/PDF export
- **`/scanner` Camera Scanner** — Local-only `getUserMedia` capture, framing guide, rotation/threshold controls, before/after view, recognition confirmation & calibration
- **`/upload` Image Upload** — Drag-and-drop PNG/JPEG/WebP + one-click real sample drawings run through `/api/scan` + `/api/recognize`
- **`/editor` Interactive Diagram Editor** — Sketch tools (pencil, string, rod, spring, pivot, block, circle, ramp, arrow, ground, eraser), grid snap, undo/redo, starter presets, Recognize & Simulate
- **`/library` Simulation Library** — All 8 systems with KaTeX governing equations and SI presets
- **`/analysis` Mathematical Analysis** — 3-level SymPy derivations, dimensional checks, Lagrangian, Reverse Physics curve fitting, experimental SINDy equation discovery, and grounded Physics Tutor
- **`/history` Experiment History** — Full SQLite CRUD (search, filter, load, edit, delete, JSON export)
- **`/learn` Learning Centre** — Systems, solver stability, chaos vs randomness, small-angle limits, recognition limitations
- **`/settings` Settings** — Theme (Dark/Light), visual mode, default solver/dt, live `/api/health` diagnostics, privacy controls

---

## Quick Start

```bash
git clone https://github.com/karan8045/PaperPhysics.git
cd PaperPhysics
./scripts/setup.sh
./scripts/start.sh
```

- **Frontend:** `http://127.0.0.1:3000`
- **Backend API:** `http://127.0.0.1:8000`
- **OpenAPI Docs:** `http://127.0.0.1:8000/docs`

Run tests & build checks:
```bash
./scripts/test.sh
```

---

## Verified Scientific Acceptance & Test Results

**48 / 48 pytest tests passing** (`backend/tests/`):

| Test | Verification Result |
|------|---------------------|
| 1. Simple pendulum small-angle period | `T_meas ≈ 2.007s` vs `2.006s` (RK4, drift `4.19e-12`) |
| 2. Spring–mass frequency & period | `ω = 10.0 rad/s`, `T ≈ 0.6283s` (`E_drift = 1.01e-11`) |
| 3. Projectile vacuum metrics | `range = 40.7747m`, `T = 2.8832s`, `H = 10.1933m` |
| 4. Inclined plane (30°, μ=0) | `|a| = 4.9050 m/s²` (exact) |
| 5. Ideal Atwood machine (2kg / 3kg) | `a = 1.9620 m/s²`, `T = 23.544 N` (`E_drift = 3.41e-16`) |
| 6. Equal-mass elastic collision | `v₁' = 0.0000`, `v₂' = 5.0000 m/s` (`dp = 0`, `dE = 1.87e-16`) |
| 7. Pendulum energy conservation (20 osc.) | Relative drift `< 0.1%` (RK4 actual `≪ 0.001%`) |
| 8. Double pendulum chaos & convergence | Exact rest equilibrium, `E_drift = 5.76e-09`, `λ ≈ 0.66 s⁻¹` |
| 9. CV Recognition (11 example PNGs) | 9/9 physics diagrams recognized (~60–190 ms); blank & random rejected |

Optional synthetic ML pipeline (`machine-learning/`): strictly group-split (`0` group leakage) across 800 synthetic drawings, CPU `RandomForest` selected (`88.75%` test accuracy, `0.8827` macro F1 on **synthetic data only** — not a claim of real-world hand-drawn accuracy).

---

## Architecture & Security Highlights

- **Single authoritative physics engine** in `backend/app/physics/` (no divergent duplicated frontend physics).
- **Deterministic-first CV + NetworkX** graph reasoning — works without ML downloads or LLMs.
- **Zero unsafe execution** — strict AST-based math parser (`safe_parser.py`), zero `eval()` / `exec()` / unsafe `sympy.sympify()`.
- **Local-only privacy defaults** — binds to `127.0.0.1`, zero telemetry, explicit camera access with cleanup, MIME/magic-byte validation & 10 MB upload cap.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/API_CONTRACTS.md](docs/API_CONTRACTS.md), [docs/TEST_RESULTS.md](docs/TEST_RESULTS.md), and [SETUP.md](SETUP.md).

---

## License

MIT — see [LICENSE](LICENSE).
