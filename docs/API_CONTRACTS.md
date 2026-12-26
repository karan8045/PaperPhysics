# PaperPhysics — API Contracts (Schema v1.0)

Base URL (local default): `http://127.0.0.1:8000`

## Health
- `GET /api/health` → `{ status, version, python_version, available_systems, available_solvers, ml_model_available, ollama_available }`

## Vision & Recognition
- `POST /api/scan` (multipart image or JSON base64 + optional crop/rotation/threshold settings) → `{ scan_id, quality_metrics, guidance_messages, paper_quad, processed_image_b64, original_size, corrected_size, primitives, primitive_counts }`
- `POST /api/recognize` (`{ primitives, image_size, user_hints? }`) → `{ schema_version, system_type, confidence, is_rejected, rejection_reason, candidates[], graph: { nodes[], edges[] }, objects[], constraints[], parameters, parameter_sources, warnings[], calibration_required }`
- `POST /api/scan-and-recognize` (convenience multipart upload combining scan + recognize in one round-trip)
- `POST /api/diagram/validate` (canonical diagram dict) → `{ valid, errors[], warnings[], missing_calibration[] }`
- `POST /api/diagram/convert` (editor primitives / canonical diagram → ready-to-simulate `SimulationConfig`)

## Simulation
- `GET /api/systems` → Metadata catalog for all 8 physical systems (parameters, defaults, units, bounds, solver recommendations)
- `POST /api/simulation/create` (`SimulationConfig`) → `{ session_id, system_type, config, initial_state, status }`
- `POST /api/simulation/run` (`{ session_id?, config?, duration, sample_rate, chaos_mode?, chaos_delta? }`) → `{ session_id, system_type, solver, time[], samples[], summary, diagnostics: { energy_initial, energy_final, max_relative_energy_drift, steps_taken, compute_time_ms, nan_detected, warnings[] }, secondary_samples? }`
- `POST /api/simulation/step` (`{ session_id, dt? }`) → `{ session_id, state, energy, forces, diagnostics }`
- `POST /api/simulation/reset` (`{ session_id }`) → `{ session_id, state, t: 0 }`
- `POST /api/simulation/parameters` (`{ session_id, parameters, solver? }`) → updated config & initial preview
- `WS /ws/simulation/{session_id}` → Client sends `{ action: "play"|"pause"|"step"|"reset"|"update_params", ... }`; server streams timestamped physics frames.

## Mathematics & Tutor
- `POST /api/equations/generate` (`{ system_type, parameters, level? }`) → equations list (LaTeX + plain text), symbol definitions, units, assumptions, analytical summary
- `POST /api/equations/derive` (`{ system_type, parameters, level: "beginner"|"undergraduate"|"advanced" }`) → step-by-step derivation, Lagrangian, matrix form, dimensional check, analytical vs numerical note
- `POST /api/tutor/ask` (`{ system_type, parameters, question, simulation_summary? }`) → deterministic grounded answer citing real equations/values (+ optional local Ollama enrichment if installed)

## Research Tools (Experimental)
- `POST /api/reverse-physics/fit` (`{ system_type, times[], observations[], known_parameters }`) → fitted parameters, uncertainties, residuals, predicted curve
- `POST /api/equation-discovery/analyze` (`{ times[], positions[], velocities?, system_hint? }`) → candidate SINDy-style equations, R², complexity, warnings (labeled experimental)

## Experiments (SQLite)
- `GET /api/experiments` → list saved experiments
- `GET /api/experiments/{id}` → full experiment record
- `POST /api/experiments` → create experiment
- `PUT /api/experiments/{id}` → update experiment
- `DELETE /api/experiments/{id}` → delete experiment

## Exports
- `POST /api/export/csv` → downloadable `text/csv`
- `POST /api/export/json` → downloadable `application/json`
- `POST /api/export/report` → downloadable `application/pdf` generated via ReportLab
