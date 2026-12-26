"""Exact event-driven 1D two-body collision system with zero overlap tunneling."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from app.physics.systems.base import PhysicsSystem
from app.physics.validation.checks import (
    compute_energy_drift,
    require_finite,
    require_positive,
    require_range,
)


class CollisionSystem(PhysicsSystem):
    system_type = "collision"
    name = "1D Two-Body Collision"
    description = (
        "Exact event-driven 1D collision between two rigid spheres with tunable coefficient "
        "of restitution (elastic to perfectly inelastic), optional walls, and zero overlap tunneling."
    )
    default_solver = "rk4"
    default_time_step = 0.005
    default_duration = 5.0
    recommended_solvers = ["rk4", "semi_implicit_euler", "adaptive_rk45"]
    default_parameters = {
        "mass1": 2.0,
        "mass2": 1.0,
        "x1_0": -2.0,
        "x2_0": 2.0,
        "v1_0": 3.0,
        "v2_0": -1.0,
        "radius1": 0.3,
        "radius2": 0.3,
        "restitution": 1.0,
        "wall_left": None,
        "wall_right": None,
    }
    parameters_spec = [
        {"name": "mass1", "label": "Mass 1", "unit": "kg", "type": "float", "default": 2.0, "min": 0.05, "max": 200.0, "step": 0.1},
        {"name": "mass2", "label": "Mass 2", "unit": "kg", "type": "float", "default": 1.0, "min": 0.05, "max": 200.0, "step": 0.1},
        {"name": "x1_0", "label": "Initial Position x₁", "unit": "m", "type": "float", "default": -2.0, "min": -50.0, "max": 50.0, "step": 0.1},
        {"name": "x2_0", "label": "Initial Position x₂", "unit": "m", "type": "float", "default": 2.0, "min": -50.0, "max": 50.0, "step": 0.1},
        {"name": "v1_0", "label": "Initial Velocity v₁", "unit": "m/s", "type": "float", "default": 3.0, "min": -50.0, "max": 50.0, "step": 0.1},
        {"name": "v2_0", "label": "Initial Velocity v₂", "unit": "m/s", "type": "float", "default": -1.0, "min": -50.0, "max": 50.0, "step": 0.1},
        {"name": "radius1", "label": "Radius 1", "unit": "m", "type": "float", "default": 0.3, "min": 0.05, "max": 5.0, "step": 0.05},
        {"name": "radius2", "label": "Radius 2", "unit": "m", "type": "float", "default": 0.3, "min": 0.05, "max": 5.0, "step": 0.05},
        {"name": "restitution", "label": "Restitution (e)", "unit": "", "type": "float", "default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05},
        {"name": "wall_left", "label": "Left Wall (optional)", "unit": "m", "type": "float", "default": None, "min": -50.0, "max": 0.0, "step": 0.5},
        {"name": "wall_right", "label": "Right Wall (optional)", "unit": "m", "type": "float", "default": None, "min": 0.0, "max": 50.0, "step": 0.5},
    ]
    assumptions = [
        "1D frictionless horizontal track with point-contact rigid spheres",
        "Exact impulse-momentum response on contact with restitution 0 ≤ e ≤ 1",
        "Event-driven collision resolution prevents overlap tunneling",
        "Total linear momentum conserved when wall boundaries are absent",
    ]

    def validate_parameters(self, params: dict[str, Any]) -> dict[str, Any]:
        mass1 = require_positive(params, "mass1", default=2.0)
        mass2 = require_positive(params, "mass2", default=1.0)
        x1_0 = require_finite(params, "x1_0", default=-2.0)
        x2_0 = require_finite(params, "x2_0", default=2.0)
        v1_0 = require_finite(params, "v1_0", default=3.0)
        v2_0 = require_finite(params, "v2_0", default=-1.0)
        radius1 = require_positive(params, "radius1", default=0.3)
        radius2 = require_positive(params, "radius2", default=0.3)
        restitution = require_range(params, "restitution", 0.0, 1.0, default=1.0)

        if x2_0 < x1_0:
            raise ValueError(
                f"Body 2 must start to the right of Body 1 (x2_0={x2_0} >= x1_0={x1_0})."
            )
        if x2_0 - x1_0 < (radius1 + radius2) - 1e-9:
            raise ValueError(
                f"Initial overlap detected: x2_0 - x1_0 = {x2_0 - x1_0:.4f} < radius1 + radius2 = {radius1 + radius2:.4f}."
            )

        wl_raw = params.get("wall_left", None)
        wr_raw = params.get("wall_right", None)
        wall_left = None if wl_raw is None else require_finite({"wall_left": wl_raw}, "wall_left")
        wall_right = None if wr_raw is None else require_finite({"wall_right": wr_raw}, "wall_right")
        if wall_left is not None and wall_right is not None and wall_right <= wall_left + 2.0 * (radius1 + radius2):
            raise ValueError("Wall spacing must exceed the combined diameters of both bodies.")
        if wall_left is not None and x1_0 - radius1 < wall_left - 1e-9:
            raise ValueError("Body 1 overlaps the left wall initially.")
        if wall_right is not None and x2_0 + radius2 > wall_right + 1e-9:
            raise ValueError("Body 2 overlaps the right wall initially.")

        return {
            "mass1": mass1,
            "mass2": mass2,
            "x1_0": x1_0,
            "x2_0": x2_0,
            "v1_0": v1_0,
            "v2_0": v2_0,
            "radius1": radius1,
            "radius2": radius2,
            "restitution": restitution,
            "wall_left": wall_left,
            "wall_right": wall_right,
        }

    def initial_state(self, params: dict[str, Any]) -> np.ndarray:
        # State: [x1, x2, v1, v2]
        return np.array(
            [params["x1_0"], params["x2_0"], params["v1_0"], params["v2_0"]],
            dtype=np.float64,
        )

    def rhs(self, t: float, state: np.ndarray, params: dict[str, Any]) -> np.ndarray:
        return np.array([float(state[2]), float(state[3]), 0.0, 0.0], dtype=np.float64)

    def _next_collision(self, state: np.ndarray, params: dict[str, Any]) -> tuple[float, str | None]:
        """Return (dt_to_collision, event_type) for the earliest upcoming impact."""
        x1, x2, v1, v2 = float(state[0]), float(state[1]), float(state[2]), float(state[3])
        r1, r2 = params["radius1"], params["radius2"]
        wl, wr = params["wall_left"], params["wall_right"]

        best_dt = math.inf
        best_kind: str | None = None

        # Body 1 <-> Body 2
        closing = v1 - v2
        gap = (x2 - x1) - (r1 + r2)
        if closing > 1e-12:
            dt_pair = max(0.0, gap / closing)
            if dt_pair < best_dt:
                best_dt = dt_pair
                best_kind = "pair"

        # Body 1 <-> Left wall
        if wl is not None and v1 < -1e-12:
            dt_wl = max(0.0, (x1 - r1 - wl) / (-v1))
            if dt_wl < best_dt:
                best_dt = dt_wl
                best_kind = "wall_left"

        # Body 2 <-> Right wall
        if wr is not None and v2 > 1e-12:
            dt_wr = max(0.0, (wr - (x2 + r2)) / v2)
            if dt_wr < best_dt:
                best_dt = dt_wr
                best_kind = "wall_right"

        return best_dt, best_kind

    def _apply_collision(self, state: np.ndarray, kind: str, params: dict[str, Any]) -> np.ndarray:
        x1, x2, v1, v2 = float(state[0]), float(state[1]), float(state[2]), float(state[3])
        m1, m2 = params["mass1"], params["mass2"]
        r1, r2 = params["radius1"], params["radius2"]
        e = params["restitution"]
        wl, wr = params["wall_left"], params["wall_right"]

        if kind == "pair":
            # Enforce zero overlap at contact.
            mid = 0.5 * ((x1 + r1) + (x2 - r2))
            x1 = mid - r1
            x2 = mid + r2
            v_rel = v1 - v2
            if v_rel > 0.0:
                impulse = -(1.0 + e) * v_rel / (1.0 / m1 + 1.0 / m2)
                v1 = v1 + impulse / m1
                v2 = v2 - impulse / m2
        elif kind == "wall_left" and wl is not None:
            x1 = wl + r1
            if v1 < 0.0:
                v1 = -e * v1
        elif kind == "wall_right" and wr is not None:
            x2 = wr - r2
            if v2 > 0.0:
                v2 = -e * v2

        return np.array([x1, x2, v1, v2], dtype=np.float64)

    def _advance_interval(
        self,
        curr_t: float,
        curr_y: np.ndarray,
        dt: float,
        params: dict[str, Any],
    ) -> tuple[np.ndarray, int, list[float]]:
        """Advance exactly `dt` seconds resolving all collisions in chronological order."""
        rem = dt
        t = curr_t
        y = curr_y.copy()
        count = 0
        event_times: list[float] = []

        for _ in range(128):
            if rem <= 1e-15:
                break
            dt_hit, kind = self._next_collision(y, params)
            if kind is None or dt_hit > rem:
                y[0] += y[2] * rem
                y[1] += y[3] * rem
                break
            # Move to exact contact time.
            y[0] += y[2] * dt_hit
            y[1] += y[3] * dt_hit
            t += dt_hit
            rem -= dt_hit
            y = self._apply_collision(y, kind, params)
            count += 1
            event_times.append(t)

        return y, count, event_times

    def step(
        self,
        t: float,
        state: np.ndarray,
        dt: float,
        params: dict[str, Any],
        solver_method: str,
    ) -> tuple[float, np.ndarray, dict[str, Any]]:
        next_state, count, _ = self._advance_interval(t, state, dt, params)
        obs = self.compute_observables(t + dt, next_state, params)
        obs["collision_count"] = count
        return t + dt, next_state, obs

    def simulate(
        self,
        params: dict[str, Any],
        solver_method: str,
        dt: float,
        duration: float,
        sample_rate: float,
    ) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], int, list[str]]:
        num_samples = max(2, int(np.floor(duration * sample_rate)) + 1)
        t_eval = np.linspace(0.0, duration, num_samples, dtype=np.float64)

        curr_t = 0.0
        curr_y = self.initial_state(params)
        total_collisions = 0
        all_event_times: list[float] = []

        y_records: list[np.ndarray] = [curr_y.copy()]
        samples: list[dict[str, Any]] = []
        obs0 = self.compute_observables(0.0, curr_y, params)
        obs0["collision_count"] = 0
        obs0["collision_times"] = []
        samples.append(obs0)

        for i in range(1, t_eval.size):
            next_t = float(t_eval[i])
            interval = next_t - curr_t
            next_y, c_count, ev_times = self._advance_interval(curr_t, curr_y, interval, params)
            total_collisions += c_count
            all_event_times.extend(ev_times)
            obs = self.compute_observables(next_t, next_y, params)
            obs["collision_count"] = total_collisions
            obs["collision_times"] = list(all_event_times)
            y_records.append(next_y.copy())
            samples.append(obs)
            curr_t = next_t
            curr_y = next_y

        return (
            t_eval,
            np.asarray(y_records, dtype=np.float64),
            samples,
            t_eval.size - 1 + total_collisions,
            [],
        )

    def compute_observables(
        self, t: float, state: np.ndarray, params: dict[str, Any]
    ) -> dict[str, Any]:
        x1, x2, v1, v2 = float(state[0]), float(state[1]), float(state[2]), float(state[3])
        m1, m2 = params["mass1"], params["mass2"]
        r1, r2 = params["radius1"], params["radius2"]

        p1 = m1 * v1
        p2 = m2 * v2
        total_p = p1 + p2
        ke1 = 0.5 * m1 * v1 * v1
        ke2 = 0.5 * m2 * v2 * v2
        ke = ke1 + ke2
        separation = (x2 - x1) - (r1 + r2)

        return {
            "t": float(t),
            "x1": x1,
            "x2": x2,
            "v1": v1,
            "v2": v2,
            "p1": p1,
            "p2": p2,
            "total_momentum": total_p,
            "ke1": ke1,
            "ke2": ke2,
            "kinetic_energy": ke,
            "potential_energy": 0.0,
            "total_energy": ke,
            "separation": max(0.0, separation),
            "collision_count": 0,
            "forces": {"contact": 0.0},
        }

    def compute_summary(
        self,
        times: np.ndarray,
        samples: list[dict[str, Any]],
        params: dict[str, Any],
    ) -> dict[str, Any]:
        m1, m2 = params["mass1"], params["mass2"]
        e = params["restitution"]
        v1_0, v2_0 = params["v1_0"], params["v2_0"]

        # Theoretical post-first-collision velocities for pair collision.
        v1_post_theory = ((m1 - e * m2) * v1_0 + (1.0 + e) * m2 * v2_0) / (m1 + m2)
        v2_post_theory = ((m2 - e * m1) * v2_0 + (1.0 + e) * m1 * v1_0) / (m1 + m2)

        energies = np.array([s["total_energy"] for s in samples], dtype=np.float64)
        momenta = np.array([s["total_momentum"] for s in samples], dtype=np.float64)
        separations = np.array([s["separation"] for s in samples], dtype=np.float64)
        e0 = float(energies[0])
        ef = float(energies[-1])
        collision_times = samples[-1].get("collision_times", [])

        return {
            "pre_collision_velocities": {"v1": float(v1_0), "v2": float(v2_0)},
            "post_collision_velocities": {
                "v1": float(samples[-1]["v1"]),
                "v2": float(samples[-1]["v2"]),
            },
            "theoretical_post_velocities": {
                "v1": float(v1_post_theory),
                "v2": float(v2_post_theory),
            },
            "initial_momentum": float(momenta[0]),
            "final_momentum": float(momenta[-1]),
            "momentum_error": float(np.max(np.abs(momenta - momenta[0]))),
            "initial_kinetic_energy": e0,
            "final_kinetic_energy": ef,
            "energy_lost": float(e0 - ef),
            "energy_loss_fraction": float((e0 - ef) / e0) if e0 > 1e-12 else 0.0,
            "collision_count": int(samples[-1].get("collision_count", 0)),
            "collision_times": collision_times,
            "min_separation": float(np.min(separations)),
            "energy_initial": e0,
            "energy_final": ef,
            "max_relative_energy_drift": compute_energy_drift(energies),
        }
