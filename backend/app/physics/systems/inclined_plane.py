"""Block on an inclined plane with static/kinetic friction, applied force, and FBD vectors."""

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
    resolve_angle_rad,
)

_VEL_EPS = 1e-8


class InclinedPlaneSystem(PhysicsSystem):
    system_type = "inclined_plane"
    name = "Inclined Plane"
    description = (
        "Block sliding on a frictional inclined plane with exact static-to-kinetic "
        "friction transition, applied tangential force, work-energy tracking, and free-body diagram vectors."
    )
    default_solver = "rk4"
    default_time_step = 0.002
    default_duration = 5.0
    recommended_solvers = ["rk4", "semi_implicit_euler", "adaptive_rk45"]
    default_parameters = {
        "slope_angle_deg": 30.0,
        "mass": 2.0,
        "gravity": 9.81,
        "static_friction": 0.3,
        "kinetic_friction": 0.2,
        "applied_force": 0.0,
        "initial_position": 0.0,
        "initial_velocity": 0.0,
    }
    parameters_spec = [
        {"name": "slope_angle_deg", "label": "Slope Angle", "unit": "deg", "type": "float", "default": 30.0, "min": 0.0, "max": 89.0, "step": 1.0},
        {"name": "mass", "label": "Block Mass", "unit": "kg", "type": "float", "default": 2.0, "min": 0.05, "max": 200.0, "step": 0.1},
        {"name": "gravity", "label": "Gravity", "unit": "m/s²", "type": "float", "default": 9.81, "min": 0.01, "max": 50.0, "step": 0.01},
        {"name": "static_friction", "label": "Static Friction (μ_s)", "unit": "", "type": "float", "default": 0.3, "min": 0.0, "max": 2.0, "step": 0.02},
        {"name": "kinetic_friction", "label": "Kinetic Friction (μ_k)", "unit": "", "type": "float", "default": 0.2, "min": 0.0, "max": 2.0, "step": 0.02},
        {"name": "applied_force", "label": "Applied Force (up-slope +)", "unit": "N", "type": "float", "default": 0.0, "min": -500.0, "max": 500.0, "step": 0.5},
        {"name": "initial_position", "label": "Initial Position (s₀)", "unit": "m", "type": "float", "default": 0.0, "min": -50.0, "max": 50.0, "step": 0.5},
        {"name": "initial_velocity", "label": "Initial Velocity (v₀)", "unit": "m/s", "type": "float", "default": 0.0, "min": -50.0, "max": 50.0, "step": 0.5},
    ]
    assumptions = [
        "Rigid uniform block treated as a point mass on a flat plane of angle θ",
        "Positive s coordinate points up the incline",
        "Coulomb friction model: static limit μ_s·N, kinetic magnitude μ_k·N",
        "Applied force acts parallel to the incline (positive up-slope)",
    ]

    def validate_parameters(self, params: dict[str, Any]) -> dict[str, Any]:
        theta = resolve_angle_rad(params, "slope_angle", "slope_angle_deg", default_deg=30.0)
        if theta < 0.0 or theta > math.pi / 2.0:
            raise ValueError(
                f"Parameter 'slope_angle' must be within [0°, 90°], got {math.degrees(theta):.2f}°."
            )
        mass = require_positive(params, "mass", default=2.0)
        gravity = require_positive(params, "gravity", default=9.81)
        mu_s = require_non_negative(params, "static_friction", default=0.3)
        mu_k = require_non_negative(params, "kinetic_friction", default=0.2)
        if mu_k > mu_s + 1e-12:
            raise ValueError(
                f"Kinetic friction mu_k ({mu_k}) cannot exceed static friction mu_s ({mu_s})."
            )
        applied_force = require_finite(params, "applied_force", default=0.0)
        s0 = require_finite(params, "initial_position", default=0.0)
        v0 = require_finite(params, "initial_velocity", default=0.0)

        return {
            "slope_angle": theta,
            "slope_angle_deg": math.degrees(theta),
            "mass": mass,
            "gravity": gravity,
            "static_friction": mu_s,
            "kinetic_friction": mu_k,
            "applied_force": applied_force,
            "initial_position": s0,
            "initial_velocity": v0,
        }

    def initial_state(self, params: dict[str, Any]) -> np.ndarray:
        # State: [s, v, work_applied, work_friction]
        return np.array(
            [params["initial_position"], params["initial_velocity"], 0.0, 0.0],
            dtype=np.float64,
        )

    def _dynamics(self, v: float, params: dict[str, Any]) -> tuple[float, float, float, float, str]:
        """Return (acceleration, friction_force, normal_force, f_drive, regime)."""
        theta = params["slope_angle"]
        m = params["mass"]
        g = params["gravity"]
        mu_s = params["static_friction"]
        mu_k = params["kinetic_friction"]
        f_app = params["applied_force"]

        normal = m * g * math.cos(theta)
        f_grav_par = -m * g * math.sin(theta)
        f_drive = f_app + f_grav_par
        f_static_max = mu_s * normal

        if abs(v) <= _VEL_EPS:
            if abs(f_drive) <= f_static_max + 1e-12:
                return 0.0, -f_drive, normal, f_drive, "static"
            direction = 1.0 if f_drive > 0.0 else -1.0
            f_fric = -direction * mu_k * normal
            acc = (f_drive + f_fric) / m
            return acc, f_fric, normal, f_drive, "kinetic_breakaway"

        direction = 1.0 if v > 0.0 else -1.0
        f_fric = -direction * mu_k * normal
        acc = (f_drive + f_fric) / m
        return acc, f_fric, normal, f_drive, "sliding"

    def rhs(self, t: float, state: np.ndarray, params: dict[str, Any]) -> np.ndarray:
        v = float(state[1])
        acc, f_fric, _, _, regime = self._dynamics(v, params)
        if regime == "static":
            return np.zeros(4, dtype=np.float64)
        f_app = params["applied_force"]
        return np.array([v, acc, f_app * v, f_fric * v], dtype=np.float64)

    def step(
        self,
        t: float,
        state: np.ndarray,
        dt: float,
        params: dict[str, Any],
        solver_method: str,
    ) -> tuple[float, np.ndarray, dict[str, Any]]:
        s, v = float(state[0]), float(state[1])
        acc, f_fric, normal, f_drive, regime = self._dynamics(v, params)
        if regime == "static":
            next_state = np.array([s, 0.0, float(state[2]), float(state[3])], dtype=np.float64)
            return t + dt, next_state, self.compute_observables(t + dt, next_state, params)

        next_state = step_once(
            lambda ti, yi: self.rhs(ti, yi, params),
            state,
            t,
            dt,
            method=solver_method,
        )
        # Prevent chatter across v=0 when static friction is sufficient to hold the block.
        if (v > _VEL_EPS and next_state[1] <= 0.0) or (v < -_VEL_EPS and next_state[1] >= 0.0):
            if abs(f_drive) <= params["static_friction"] * normal + 1e-12:
                next_state[1] = 0.0
        return t + dt, next_state, self.compute_observables(t + dt, next_state, params)

    def simulate(
        self,
        params: dict[str, Any],
        solver_method: str,
        dt: float,
        duration: float,
        sample_rate: float,
    ) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], int, list[str]]:
        state = self.initial_state(params)
        num_samples = max(2, int(np.floor(duration * sample_rate)) + 1)
        t_eval = np.linspace(0.0, duration, num_samples, dtype=np.float64)

        warnings: list[str] = []
        est_steps = int(np.ceil(duration / dt))
        if est_steps > 500_000:
            dt = duration / 500_000
            warnings.append(f"Adjusted time step to {dt:g} s to respect max_steps.")

        t_out: list[float] = [float(t_eval[0])]
        y_out: list[np.ndarray] = [state.copy()]
        eval_idx = 1

        curr_t = 0.0
        curr_y = state.copy()
        steps = 0

        # Use constant-acceleration exact stepping for sliding/static segments (handles
        # exact stick-stop interpolation with zero numerical chatter).
        mu_s = params["static_friction"]
        m = params["mass"]
        f_app = params["applied_force"]

        while curr_t < duration - 1e-15:
            step_dt = min(dt, duration - curr_t)
            next_t = curr_t + step_dt
            v0 = float(curr_y[1])
            acc, f_fric, normal, f_drive, regime = self._dynamics(v0, params)

            if regime == "static":
                next_y = np.array([curr_y[0], 0.0, curr_y[2], curr_y[3]], dtype=np.float64)
            else:
                # Exact stopping time within this step if moving against net force.
                t_stop = (-v0 / acc) if (abs(v0) > _VEL_EPS and acc != 0.0 and v0 * acc < 0.0) else math.inf
                if 0.0 < t_stop <= step_dt:
                    ds = v0 * t_stop + 0.5 * acc * t_stop * t_stop
                    mid_y = np.array(
                        [
                            curr_y[0] + ds,
                            0.0,
                            curr_y[2] + f_app * ds,
                            curr_y[3] + f_fric * ds,
                        ],
                        dtype=np.float64,
                    )
                    if abs(f_drive) <= mu_s * normal + 1e-12:
                        # Block comes to rest and sticks!
                        next_y = mid_y
                    else:
                        # Reverses direction immediately with remaining sub-step.
                        rem_dt = step_dt - t_stop
                        acc2, f_fric2, _, _, _ = self._dynamics(0.0, params)
                        ds2 = 0.5 * acc2 * rem_dt * rem_dt
                        v2 = acc2 * rem_dt
                        next_y = np.array(
                            [
                                mid_y[0] + ds2,
                                v2,
                                mid_y[2] + f_app * ds2,
                                mid_y[3] + f_fric2 * ds2,
                            ],
                            dtype=np.float64,
                        )
                else:
                    # Integrate with requested solver when no sign flip occurs.
                    if solver_method == "adaptive_rk45":
                        ds = v0 * step_dt + 0.5 * acc * step_dt * step_dt
                        v1 = v0 + acc * step_dt
                        next_y = np.array(
                            [
                                curr_y[0] + ds,
                                v1,
                                curr_y[2] + f_app * ds,
                                curr_y[3] + f_fric * ds,
                            ],
                            dtype=np.float64,
                        )
                    else:
                        next_y = step_once(
                            lambda ti, yi: self.rhs(ti, yi, params),
                            curr_y,
                            curr_t,
                            step_dt,
                            method=solver_method,
                        )
            steps += 1

            while eval_idx < t_eval.size and t_eval[eval_idx] <= next_t + 1e-12:
                alpha = float(np.clip((t_eval[eval_idx] - curr_t) / max(step_dt, 1e-15), 0.0, 1.0))
                t_out.append(float(t_eval[eval_idx]))
                y_out.append(curr_y + alpha * (next_y - curr_y))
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
        s = float(state[0])
        v = float(state[1])
        w_app = float(state[2]) if state.size > 2 else 0.0
        w_fric = float(state[3]) if state.size > 3 else 0.0

        theta = params["slope_angle"]
        m = params["mass"]
        g = params["gravity"]
        f_app = params["applied_force"]
        ct, st = math.cos(theta), math.sin(theta)

        acc, f_fric, normal, f_drive, regime = self._dynamics(v, params)
        x = s * ct
        y = s * st
        vx = v * ct
        vy = v * st
        ax = acc * ct
        ay = acc * st

        ke = 0.5 * m * v * v
        pe = m * g * y
        total_e = ke + pe
        w_grav = -m * g * (y - params["initial_position"] * st)

        return {
            "t": float(t),
            "s": s,
            "v": v,
            "a": acc,
            "x": x,
            "y": y,
            "vx": vx,
            "vy": vy,
            "ax": ax,
            "ay": ay,
            "speed": abs(v),
            "normal_force": normal,
            "friction_force": f_fric,
            "applied_force": f_app,
            "net_tangential_force": f_drive + f_fric,
            "regime": regime,
            "is_stationary": regime == "static",
            "work_applied": w_app,
            "work_friction": w_fric,
            "work_gravity": w_grav,
            "kinetic_energy": ke,
            "potential_energy": pe,
            "total_energy": total_e,
            "forces": {
                "normal": normal,
                "friction": f_fric,
                "gravity_parallel": -m * g * st,
                "gravity_perpendicular": -m * g * ct,
                "applied": f_app,
                "net_tangent": f_drive + f_fric,
            },
            "fbd": {
                "weight": [0.0, -m * g],
                "normal": [-normal * st, normal * ct],
                "friction": [f_fric * ct, f_fric * st],
                "applied": [f_app * ct, f_app * st],
                "net": [m * ax, m * ay],
            },
        }

    def compute_summary(
        self,
        times: np.ndarray,
        samples: list[dict[str, Any]],
        params: dict[str, Any],
    ) -> dict[str, Any]:
        ss = np.array([s["s"] for s in samples], dtype=np.float64)
        vs = np.array([s["v"] for s in samples], dtype=np.float64)
        energies = np.array([s["total_energy"] for s in samples], dtype=np.float64)
        theta = params["slope_angle"]
        m = params["mass"]
        g = params["gravity"]
        mu_s = params["static_friction"]
        normal = m * g * math.cos(theta)
        f_static_max = mu_s * normal
        f_drive = params["applied_force"] - m * g * math.sin(theta)
        will_slide_from_rest = bool(abs(f_drive) > f_static_max + 1e-12)
        critical_angle_deg = math.degrees(math.atan(mu_s))

        return {
            "displacement": float(ss[-1] - ss[0]),
            "final_position": float(ss[-1]),
            "final_velocity": float(vs[-1]),
            "max_speed": float(np.max(np.abs(vs))),
            "normal_force": float(normal),
            "max_static_friction": float(f_static_max),
            "driving_force": float(f_drive),
            "initial_acceleration": float(samples[0]["a"]),
            "will_slide_from_rest": will_slide_from_rest,
            "is_stationary_entire_run": bool(np.all(np.abs(vs) <= _VEL_EPS)),
            "critical_angle_deg": float(critical_angle_deg),
            "work_applied": float(samples[-1]["work_applied"]),
            "work_friction": float(samples[-1]["work_friction"]),
            "work_gravity": float(samples[-1]["work_gravity"]),
            "energy_initial": float(energies[0]),
            "energy_final": float(energies[-1]),
            "max_relative_energy_drift": compute_energy_drift(energies),
        }
