"""Unified Physics Engine, system registry, chaos-mode runner, and live session manager."""

from __future__ import annotations

import copy
import math
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from app.physics.solvers.integrators import SUPPORTED_SOLVERS, SimulationNumericalError
from app.physics.systems.base import PhysicsSystem
from app.physics.systems.collision import CollisionSystem
from app.physics.systems.double_pendulum import DoublePendulumSystem
from app.physics.systems.inclined_plane import InclinedPlaneSystem
from app.physics.systems.orbital import OrbitalSystem
from app.physics.systems.projectile import ProjectileSystem
from app.physics.systems.pulley import PulleySystem
from app.physics.systems.simple_pendulum import SimplePendulumSystem
from app.physics.systems.spring_mass import SpringMassSystem
from app.physics.validation.checks import compute_energy_drift, estimate_lyapunov_exponent

SYSTEM_REGISTRY: dict[str, PhysicsSystem] = {
    "simple_pendulum": SimplePendulumSystem(),
    "double_pendulum": DoublePendulumSystem(),
    "spring_mass": SpringMassSystem(),
    "projectile": ProjectileSystem(),
    "inclined_plane": InclinedPlaneSystem(),
    "pulley": PulleySystem(),
    "collision": CollisionSystem(),
    "orbital": OrbitalSystem(),
}


def get_system(system_type: str) -> PhysicsSystem:
    """Return the PhysicsSystem instance for a given system_type."""
    if system_type not in SYSTEM_REGISTRY:
        raise ValueError(
            f"Unknown system_type {system_type!r}. Available systems: {list(SYSTEM_REGISTRY.keys())}."
        )
    return SYSTEM_REGISTRY[system_type]


def list_systems_metadata() -> list[dict[str, Any]]:
    """Return metadata catalog for all registered physical systems."""
    return [sys.metadata() for sys in SYSTEM_REGISTRY.values()]


def _sanitize_for_json(value: Any) -> Any:
    """Ensure no NaN/Inf floats leak into serialized response dictionaries."""
    if isinstance(value, float):
        return value if math.isfinite(value) else 0.0
    if isinstance(value, (np.floating,)):
        fv = float(value)
        return fv if math.isfinite(fv) else 0.0
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, dict):
        return {k: _sanitize_for_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_for_json(v) for v in value]
    return value


def run_simulation(
    system_type: str,
    parameters: dict[str, Any] | None = None,
    solver_method: str | None = None,
    time_step: float | None = None,
    duration: float = 10.0,
    sample_rate: float = 60.0,
    chaos_mode: bool = False,
    chaos_delta_rad: float = 0.001,
    session_id: str | None = None,
) -> dict[str, Any]:
    """Run a complete validated simulation and return a SimulationRunResponse-compatible dict."""
    system = get_system(system_type)
    raw_params = dict(parameters or {})
    validated_params = system.validate_parameters(raw_params)

    solver = solver_method or system.default_solver
    if solver not in SUPPORTED_SOLVERS:
        raise ValueError(
            f"Unknown solver_method {solver!r}. Supported solvers: {list(SUPPORTED_SOLVERS)}."
        )
    dt = float(time_step if time_step is not None else system.default_time_step)
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError(f"time_step must be strictly positive and finite, got {dt}.")
    if not math.isfinite(duration) or duration <= 0.0:
        raise ValueError(f"duration must be strictly positive and finite, got {duration}.")
    if not math.isfinite(sample_rate) or sample_rate <= 0.0:
        raise ValueError(f"sample_rate must be strictly positive and finite, got {sample_rate}.")

    t_start = time.perf_counter()
    warnings: list[str] = []
    nan_detected = False

    try:
        times, _states, samples, steps_taken, sim_warnings = system.simulate(
            params=validated_params,
            solver_method=solver,
            dt=dt,
            duration=duration,
            sample_rate=sample_rate,
        )
        warnings.extend(sim_warnings)
    except SimulationNumericalError:
        nan_detected = True
        raise

    summary = system.compute_summary(times, samples, validated_params)
    energies = np.array([float(s.get("total_energy", 0.0)) for s in samples], dtype=np.float64)
    if not np.all(np.isfinite(energies)):
        nan_detected = True
        raise SimulationNumericalError("Non-finite energy detected in simulation output.")

    e_initial = float(energies[0])
    e_final = float(energies[-1])
    max_drift = compute_energy_drift(energies)

    secondary_samples: list[dict[str, Any]] | None = None
    divergence: list[float] | None = None
    lyapunov_estimate: float | None = None

    if chaos_mode and system_type == "double_pendulum":
        perturbed = dict(validated_params)
        # Apply perturbation explicitly in radians and remove degree key so radian value is honored.
        perturbed["initial_angle1"] = validated_params["initial_angle1"] + float(chaos_delta_rad)
        perturbed.pop("initial_angle1_deg", None)
        perturbed_params = system.validate_parameters(perturbed)

        times2, _states2, samples2, steps2, warnings2 = system.simulate(
            params=perturbed_params,
            solver_method=solver,
            dt=dt,
            duration=duration,
            sample_rate=sample_rate,
        )
        steps_taken += steps2
        warnings.extend(warnings2)
        secondary_samples = samples2

        n_min = min(len(samples), len(samples2))
        div_arr = np.zeros(n_min, dtype=np.float64)
        for i in range(n_min):
            dx = samples2[i]["x2"] - samples[i]["x2"]
            dy = samples2[i]["y2"] - samples[i]["y2"]
            div_arr[i] = math.hypot(dx, dy)
        divergence = [float(d) for d in div_arr]
        lyapunov_estimate = float(estimate_lyapunov_exponent(times[:n_min], div_arr))
        summary["chaos_delta_rad"] = float(chaos_delta_rad)
        summary["max_tip_divergence"] = float(np.max(div_arr)) if div_arr.size > 0 else 0.0
        summary["lyapunov_estimate"] = lyapunov_estimate
    elif chaos_mode and system_type != "double_pendulum":
        warnings.append(
            f"chaos_mode is currently supported only for 'double_pendulum'; ignored for '{system_type}'."
        )

    compute_ms = (time.perf_counter() - t_start) * 1000.0
    sid = session_id or f"run-{uuid.uuid4().hex[:12]}"

    response = {
        "session_id": sid,
        "system_type": system_type,
        "solver": {"method": solver, "time_step": dt},
        "time": [float(ti) for ti in times],
        "samples": samples,
        "secondary_samples": secondary_samples,
        "divergence": divergence,
        "lyapunov_estimate": lyapunov_estimate,
        "summary": summary,
        "diagnostics": {
            "energy_initial": e_initial,
            "energy_final": e_final,
            "max_relative_energy_drift": max_drift,
            "steps_taken": int(steps_taken),
            "compute_time_ms": float(compute_ms),
            "nan_detected": nan_detected,
            "warnings": warnings,
            "solver_used": solver,
            "time_step_used": dt,
        },
    }
    return _sanitize_for_json(response)


@dataclass
class SimulationSession:
    """In-memory live simulation session with state rewind history."""

    session_id: str
    system_type: str
    parameters: dict[str, Any]
    solver_method: str
    time_step: float
    t: float
    state: np.ndarray
    initial_state_snapshot: np.ndarray
    energy_initial: float
    max_relative_energy_drift: float = 0.0
    steps_taken: int = 0
    history: list[tuple[float, np.ndarray]] = field(default_factory=list)
    max_history: int = 2000


class SimulationSessionManager:
    """Thread-safe-friendly in-memory registry for interactive simulation sessions."""

    def __init__(self) -> None:
        self._sessions: dict[str, SimulationSession] = {}

    def create(
        self,
        system_type: str,
        parameters: dict[str, Any] | None = None,
        solver_method: str | None = None,
        time_step: float | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        system = get_system(system_type)
        validated = system.validate_parameters(dict(parameters or {}))
        solver = solver_method or system.default_solver
        if solver not in SUPPORTED_SOLVERS:
            raise ValueError(f"Unsupported solver {solver!r}.")
        dt = float(time_step if time_step is not None else system.default_time_step)
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError(f"time_step must be positive and finite, got {dt}.")

        y0 = system.initial_state(validated)
        obs0 = system.compute_observables(0.0, y0, validated)
        sid = session_id or f"sim-{uuid.uuid4().hex[:12]}"
        sess = SimulationSession(
            session_id=sid,
            system_type=system_type,
            parameters=validated,
            solver_method=solver,
            time_step=dt,
            t=0.0,
            state=y0.copy(),
            initial_state_snapshot=y0.copy(),
            energy_initial=float(obs0.get("total_energy", 0.0)),
            history=[(0.0, y0.copy())],
        )
        self._sessions[sid] = sess
        return _sanitize_for_json(
            {
                "session_id": sid,
                "system_type": system_type,
                "config": {
                    "system_type": system_type,
                    "parameters": copy.deepcopy(validated),
                    "solver": {"method": solver, "time_step": dt},
                },
                "initial_state": obs0,
                "status": "ready",
            }
        )

    def get(self, session_id: str) -> SimulationSession:
        if session_id not in self._sessions:
            raise KeyError(f"Simulation session {session_id!r} not found.")
        return self._sessions[session_id]

    def step(self, session_id: str, dt: float | None = None) -> dict[str, Any]:
        sess = self.get(session_id)
        system = get_system(sess.system_type)
        step_dt = float(dt if dt is not None else sess.time_step)
        if not math.isfinite(step_dt) or step_dt <= 0.0:
            raise ValueError(f"dt must be positive and finite, got {step_dt}.")

        t_start = time.perf_counter()
        next_t, next_state, obs = system.step(
            sess.t,
            sess.state,
            step_dt,
            sess.parameters,
            sess.solver_method,
        )
        sess.t = next_t
        sess.state = next_state.copy()
        sess.steps_taken += 1
        sess.history.append((next_t, next_state.copy()))
        if len(sess.history) > sess.max_history:
            sess.history = sess.history[-sess.max_history :]

        curr_e = float(obs.get("total_energy", 0.0))
        denom = abs(sess.energy_initial) if abs(sess.energy_initial) >= 1e-12 else max(abs(curr_e), 1.0)
        rel_drift = abs(curr_e - sess.energy_initial) / denom
        sess.max_relative_energy_drift = max(sess.max_relative_energy_drift, rel_drift)
        compute_ms = (time.perf_counter() - t_start) * 1000.0

        return _sanitize_for_json(
            {
                "session_id": session_id,
                "t": next_t,
                "state": obs,
                "energy": {
                    "kinetic": obs.get("kinetic_energy", 0.0),
                    "potential": obs.get("potential_energy", 0.0),
                    "total": curr_e,
                },
                "forces": obs.get("forces", {}),
                "diagnostics": {
                    "energy_initial": sess.energy_initial,
                    "energy_final": curr_e,
                    "max_relative_energy_drift": sess.max_relative_energy_drift,
                    "steps_taken": sess.steps_taken,
                    "compute_time_ms": compute_ms,
                    "nan_detected": False,
                    "solver_used": sess.solver_method,
                    "time_step_used": step_dt,
                    "warnings": [],
                },
            }
        )

    def rewind(self, session_id: str, steps: int = 1) -> dict[str, Any]:
        sess = self.get(session_id)
        if steps <= 0:
            raise ValueError("steps must be >= 1.")
        target_idx = max(0, len(sess.history) - 1 - steps)
        t_val, y_val = sess.history[target_idx]
        sess.t = t_val
        sess.state = y_val.copy()
        sess.history = sess.history[: target_idx + 1]
        system = get_system(sess.system_type)
        obs = system.compute_observables(sess.t, sess.state, sess.parameters)
        return _sanitize_for_json(
            {
                "session_id": session_id,
                "t": sess.t,
                "state": obs,
                "history_length": len(sess.history),
            }
        )

    def reset(self, session_id: str) -> dict[str, Any]:
        sess = self.get(session_id)
        system = get_system(sess.system_type)
        sess.t = 0.0
        sess.state = sess.initial_state_snapshot.copy()
        sess.steps_taken = 0
        sess.max_relative_energy_drift = 0.0
        obs = system.compute_observables(0.0, sess.state, sess.parameters)
        sess.energy_initial = float(obs.get("total_energy", 0.0))
        sess.history = [(0.0, sess.state.copy())]
        return _sanitize_for_json({"session_id": session_id, "state": obs, "t": 0.0})

    def update_parameters(
        self,
        session_id: str,
        parameters: dict[str, Any],
        solver_method: str | None = None,
        time_step: float | None = None,
    ) -> dict[str, Any]:
        sess = self.get(session_id)
        system = get_system(sess.system_type)
        merged = dict(sess.parameters)
        # If caller explicitly supplies radian key without degree key, drop old degree key.
        for rad_key, deg_key in (
            ("initial_angle", "initial_angle_deg"),
            ("initial_angle1", "initial_angle1_deg"),
            ("initial_angle2", "initial_angle2_deg"),
            ("launch_angle", "launch_angle_deg"),
            ("slope_angle", "slope_angle_deg"),
        ):
            if rad_key in parameters and deg_key not in parameters:
                merged.pop(deg_key, None)
            elif deg_key in parameters and rad_key not in parameters:
                merged.pop(rad_key, None)
        merged.update(parameters)

        validated = system.validate_parameters(merged)
        sess.parameters = validated
        if solver_method is not None:
            if solver_method not in SUPPORTED_SOLVERS:
                raise ValueError(f"Unsupported solver {solver_method!r}.")
            sess.solver_method = solver_method
        if time_step is not None:
            if not math.isfinite(time_step) or time_step <= 0.0:
                raise ValueError(f"time_step must be positive and finite, got {time_step}.")
            sess.time_step = float(time_step)

        y0 = system.initial_state(validated)
        sess.initial_state_snapshot = y0.copy()
        sess.t = 0.0
        sess.state = y0.copy()
        sess.steps_taken = 0
        sess.max_relative_energy_drift = 0.0
        obs = system.compute_observables(0.0, y0, validated)
        sess.energy_initial = float(obs.get("total_energy", 0.0))
        sess.history = [(0.0, y0.copy())]

        return _sanitize_for_json(
            {
                "session_id": session_id,
                "system_type": sess.system_type,
                "config": {
                    "system_type": sess.system_type,
                    "parameters": copy.deepcopy(validated),
                    "solver": {"method": sess.solver_method, "time_step": sess.time_step},
                },
                "initial_state": obs,
            }
        )

    def delete(self, session_id: str) -> bool:
        return self._sessions.pop(session_id, None) is not None
