"""Atwood machine (ideal or massive pulley with optional bearing friction and bounds)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from app.physics.solvers.integrators import step_once
from app.physics.systems.base import PhysicsSystem
from app.physics.validation.checks import (
    compute_energy_drift,
    require_finite,
    require_non_negative,
    require_positive,
)


class PulleySystem(PhysicsSystem):
    system_type = "pulley"
    name = "Pulley / Atwood Machine"
    description = (
        "Two-mass Atwood machine over an ideal or massive pulley (inertia I_p, radius r_p) "
        "with optional bearing friction, exact string tensions T₁/T₂, and height clamping."
    )
    default_solver = "rk4"
    default_time_step = 0.002
    default_duration = 5.0
    recommended_solvers = ["rk4", "velocity_verlet", "adaptive_rk45"]
    default_parameters = {
        "mass1": 2.0,
        "mass2": 3.0,
        "gravity": 9.81,
        "pulley_inertia": 0.0,
        "pulley_radius": 0.1,
        "bearing_friction": 0.0,
        "initial_height1": 2.0,
        "initial_height2": 2.0,
        "initial_velocity": 0.0,
        "min_height": 0.0,
        "max_height": None,
    }
    parameters_spec = [
        {"name": "mass1", "label": "Mass 1 (left)", "unit": "kg", "type": "float", "default": 2.0, "min": 0.05, "max": 200.0, "step": 0.1},
        {"name": "mass2", "label": "Mass 2 (right)", "unit": "kg", "type": "float", "default": 3.0, "min": 0.05, "max": 200.0, "step": 0.1},
        {"name": "gravity", "label": "Gravity", "unit": "m/s²", "type": "float", "default": 9.81, "min": 0.01, "max": 50.0, "step": 0.01},
        {"name": "pulley_inertia", "label": "Pulley Inertia (I_p)", "unit": "kg·m²", "type": "float", "default": 0.0, "min": 0.0, "max": 50.0, "step": 0.01},
        {"name": "pulley_radius", "label": "Pulley Radius (r_p)", "unit": "m", "type": "float", "default": 0.1, "min": 0.01, "max": 2.0, "step": 0.01},
        {"name": "bearing_friction", "label": "Bearing Friction", "unit": "N·m·s/rad", "type": "float", "default": 0.0, "min": 0.0, "max": 10.0, "step": 0.01},
        {"name": "initial_height1", "label": "Initial Height y₁", "unit": "m", "type": "float", "default": 2.0, "min": 0.0, "max": 20.0, "step": 0.1},
        {"name": "initial_height2", "label": "Initial Height y₂", "unit": "m", "type": "float", "default": 2.0, "min": 0.0, "max": 20.0, "step": 0.1},
        {"name": "initial_velocity", "label": "Initial Velocity (m₁ up +)", "unit": "m/s", "type": "float", "default": 0.0, "min": -20.0, "max": 20.0, "step": 0.1},
    ]
    assumptions = [
        "Massless, inextensible cord connecting mass 1 and mass 2",
        "No slip between cord and pulley rim",
        "Positive generalized coordinate s raises mass 1 and lowers mass 2",
        "Ideal case (I_p = 0, friction = 0) yields T₁ = T₂ = 2·m₁·m₂·g / (m₁ + m₂)",
    ]

    def validate_parameters(self, params: dict[str, Any]) -> dict[str, Any]:
        mass1 = require_positive(params, "mass1", default=2.0)
        mass2 = require_positive(params, "mass2", default=3.0)
        gravity = require_positive(params, "gravity", default=9.81)
        inertia = require_non_negative(params, "pulley_inertia", default=0.0)
        radius = require_positive(params, "pulley_radius", default=0.1)
        bearing_friction = require_non_negative(params, "bearing_friction", default=0.0)
        y1_0 = require_finite(params, "initial_height1", default=2.0)
        y2_0 = require_finite(params, "initial_height2", default=2.0)
        v0 = require_finite(params, "initial_velocity", default=0.0)

        min_h_raw = params.get("min_height", 0.0)
        min_height = None if min_h_raw is None else require_finite({"min_height": min_h_raw}, "min_height")
        max_h_raw = params.get("max_height", None)
        max_height = None if max_h_raw is None else require_finite({"max_height": max_h_raw}, "max_height")
        if min_height is not None and max_height is not None and max_height <= min_height:
            raise ValueError(
                f"Parameter 'max_height' ({max_height}) must exceed 'min_height' ({min_height})."
            )

        return {
            "mass1": mass1,
            "mass2": mass2,
            "gravity": gravity,
            "pulley_inertia": inertia,
            "pulley_radius": radius,
            "bearing_friction": bearing_friction,
            "initial_height1": y1_0,
            "initial_height2": y2_0,
            "initial_velocity": v0,
            "min_height": min_height,
            "max_height": max_height,
        }

    def _effective_inertia_and_damping(self, params: dict[str, Any]) -> tuple[float, float]:
        r = params["pulley_radius"]
        ip = params["pulley_inertia"]
        cp = params["bearing_friction"]
        m_eff = params["mass1"] + params["mass2"] + (ip / (r * r) if ip > 0.0 else 0.0)
        c_eff = cp / (r * r) if cp > 0.0 else 0.0
        return m_eff, c_eff

    def _s_bounds(self, params: dict[str, Any]) -> tuple[float, float]:
        y1_0 = params["initial_height1"]
        y2_0 = params["initial_height2"]
        min_h = params["min_height"]
        max_h = params["max_height"]
        s_min = -math.inf
        s_max = math.inf
        if min_h is not None:
            s_min = max(s_min, min_h - y1_0)
            s_max = min(s_max, y2_0 - min_h)
        if max_h is not None:
            s_max = min(s_max, max_h - y1_0)
            s_min = max(s_min, y2_0 - max_h)
        return s_min, s_max

    def initial_state(self, params: dict[str, Any]) -> np.ndarray:
        return np.array([0.0, params["initial_velocity"]], dtype=np.float64)

    def rhs(self, t: float, state: np.ndarray, params: dict[str, Any]) -> np.ndarray:
        v = float(state[1])
        m1, m2, g = params["mass1"], params["mass2"], params["gravity"]
        m_eff, c_eff = self._effective_inertia_and_damping(params)
        a = ((m2 - m1) * g - c_eff * v) / m_eff
        return np.array([v, a], dtype=np.float64)

    def _clamp_state(self, state: np.ndarray, params: dict[str, Any]) -> tuple[np.ndarray, bool]:
        s, v = float(state[0]), float(state[1])
        s_min, s_max = self._s_bounds(params)
        if s <= s_min:
            return np.array([s_min, max(0.0, v)], dtype=np.float64) if v > 0 else np.array([s_min, 0.0], dtype=np.float64), True
        if s >= s_max:
            return np.array([s_max, min(0.0, v)], dtype=np.float64) if v < 0 else np.array([s_max, 0.0], dtype=np.float64), True
        return state, False

    def step(
        self,
        t: float,
        state: np.ndarray,
        dt: float,
        params: dict[str, Any],
        solver_method: str,
    ) -> tuple[float, np.ndarray, dict[str, Any]]:
        s, v = float(state[0]), float(state[1])
        s_min, s_max = self._s_bounds(params)
        m1, m2, g = params["mass1"], params["mass2"], params["gravity"]
        m_eff, c_eff = self._effective_inertia_and_damping(params)
        a = ((m2 - m1) * g - c_eff * v) / m_eff

        if (s <= s_min + 1e-12 and v <= 0.0 and a <= 0.0) or (
            s >= s_max - 1e-12 and v >= 0.0 and a >= 0.0
        ):
            clamped = np.array([float(np.clip(s, s_min, s_max)), 0.0], dtype=np.float64)
            return t + dt, clamped, self.compute_observables(t + dt, clamped, params)

        next_state = step_once(
            lambda ti, yi: self.rhs(ti, yi, params),
            state,
            t,
            dt,
            method=solver_method,
        )
        next_state, _ = self._clamp_state(next_state, params)
        return t + dt, next_state, self.compute_observables(t + dt, next_state, params)

    def simulate(
        self,
        params: dict[str, Any],
        solver_method: str,
        dt: float,
        duration: float,
        sample_rate: float,
    ) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], int, list[str]]:
        curr_y = self.initial_state(params)
        s_min, s_max = self._s_bounds(params)
        num_samples = max(2, int(np.floor(duration * sample_rate)) + 1)
        t_eval = np.linspace(0.0, duration, num_samples, dtype=np.float64)

        warnings: list[str] = []
        if math.isfinite(s_min) and math.isfinite(s_max) and s_min > s_max:
            warnings.append("Initial heights already violate min_height/max_height bounds.")

        t_out: list[float] = [float(t_eval[0])]
        y_out: list[np.ndarray] = [curr_y.copy()]
        eval_idx = 1
        curr_t = 0.0
        steps = 0
        m1, m2, g = params["mass1"], params["mass2"], params["gravity"]
        m_eff, c_eff = self._effective_inertia_and_damping(params)

        while curr_t < duration - 1e-15:
            step_dt = min(dt, duration - curr_t)
            next_t = curr_t + step_dt
            s, v = float(curr_y[0]), float(curr_y[1])
            a = ((m2 - m1) * g - c_eff * v) / m_eff

            at_low = s <= s_min + 1e-12 and v <= 0.0 and a <= 0.0
            at_high = s >= s_max - 1e-12 and v >= 0.0 and a >= 0.0
            if at_low or at_high:
                next_y = np.array([s_min if at_low else s_max, 0.0], dtype=np.float64)
            else:
                next_y = step_once(
                    lambda ti, yi: self.rhs(ti, yi, params),
                    curr_y,
                    curr_t,
                    step_dt,
                    method="rk4" if solver_method == "adaptive_rk45" else solver_method,
                )
                next_y, hit_bound = self._clamp_state(next_y, params)
                if hit_bound:
                    next_y[1] = 0.0
            steps += 1

            while eval_idx < t_eval.size and t_eval[eval_idx] <= next_t + 1e-12:
                dt_local = float(np.clip(t_eval[eval_idx] - curr_t, 0.0, step_dt))
                if at_low or at_high:
                    y_interp = next_y.copy()
                else:
                    # Quadratic Hermite-style interpolation using exact local acceleration.
                    s_i = float(curr_y[0]) + float(curr_y[1]) * dt_local + 0.5 * a * dt_local * dt_local
                    v_i = float(curr_y[1]) + a * dt_local
                    y_interp = np.array([s_i, v_i], dtype=np.float64)
                    y_interp, hit_i = self._clamp_state(y_interp, params)
                    if hit_i:
                        y_interp[1] = 0.0
                t_out.append(float(t_eval[eval_idx]))
                y_out.append(y_interp)
                eval_idx += 1

            curr_t = next_t
            curr_y = next_y

        t_arr = np.asarray(t_out, dtype=np.float64)
        y_arr = np.asarray(y_out, dtype=np.float64)
        samples = [
            self.compute_observables(float(ti), y_arr[i], params)
            for i, ti in enumerate(t_arr)
        ]
        return t_arr, y_arr, samples, steps, warnings

    def compute_observables(
        self, t: float, state: np.ndarray, params: dict[str, Any]
    ) -> dict[str, Any]:
        s, v = float(state[0]), float(state[1])
        m1, m2, g = params["mass1"], params["mass2"], params["gravity"]
        r = params["pulley_radius"]
        ip = params["pulley_inertia"]
        m_eff, c_eff = self._effective_inertia_and_damping(params)

        y1 = params["initial_height1"] + s
        y2 = params["initial_height2"] - s
        s_min, s_max = self._s_bounds(params)
        free_a = ((m2 - m1) * g - c_eff * v) / m_eff

        at_bound = (s <= s_min + 1e-9 and free_a <= 0.0 and abs(v) <= 1e-9) or (
            s >= s_max - 1e-9 and free_a >= 0.0 and abs(v) <= 1e-9
        )
        if at_bound:
            a = 0.0
            t1 = m1 * g
            t2 = m2 * g
        else:
            a = free_a
            t1 = m1 * (g + a)
            t2 = m2 * (g - a)

        omega = v / r
        ke_m1 = 0.5 * m1 * v * v
        ke_m2 = 0.5 * m2 * v * v
        ke_pulley = 0.5 * ip * omega * omega
        ke = ke_m1 + ke_m2 + ke_pulley
        pe = m1 * g * y1 + m2 * g * y2
        total_e = ke + pe

        return {
            "t": float(t),
            "s": s,
            "v": v,
            "a": a,
            "acceleration": a,
            "y1": y1,
            "y2": y2,
            "v1": v,
            "v2": -v,
            "pulley_angle": s / r,
            "pulley_omega": omega,
            "tension1": t1,
            "tension2": t2,
            "tension": 0.5 * (t1 + t2),
            "at_bound": at_bound,
            "kinetic_energy": ke,
            "potential_energy": pe,
            "total_energy": total_e,
            "forces": {
                "tension1": t1,
                "tension2": t2,
                "weight1": -m1 * g,
                "weight2": -m2 * g,
                "net_force": (m2 - m1) * g - c_eff * v,
            },
        }

    def compute_summary(
        self,
        times: np.ndarray,
        samples: list[dict[str, Any]],
        params: dict[str, Any],
    ) -> dict[str, Any]:
        m1, m2, g = params["mass1"], params["mass2"], params["gravity"]
        m_eff, _ = self._effective_inertia_and_damping(params)
        theoretical_a = (m2 - m1) * g / m_eff
        ideal_tension = (2.0 * m1 * m2 * g / (m1 + m2)) if (
            params["pulley_inertia"] == 0.0 and params["bearing_friction"] == 0.0
        ) else None

        energies = np.array([s["total_energy"] for s in samples], dtype=np.float64)
        vs = np.array([s["v"] for s in samples], dtype=np.float64)
        t1s = np.array([s["tension1"] for s in samples], dtype=np.float64)
        t2s = np.array([s["tension2"] for s in samples], dtype=np.float64)

        return {
            "theoretical_acceleration": float(theoretical_a),
            "ideal_tension": float(ideal_tension) if ideal_tension is not None else None,
            "initial_tension1": float(t1s[0]),
            "initial_tension2": float(t2s[0]),
            "final_y1": float(samples[-1]["y1"]),
            "final_y2": float(samples[-1]["y2"]),
            "final_velocity": float(vs[-1]),
            "max_speed": float(np.max(np.abs(vs))),
            "energy_initial": float(energies[0]),
            "energy_final": float(energies[-1]),
            "max_relative_energy_drift": compute_energy_drift(energies),
        }
