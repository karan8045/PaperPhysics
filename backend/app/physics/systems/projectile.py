"""2D projectile motion with optional aerodynamic drag, wind, and analytical no-drag comparison."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from app.physics.solvers.integrators import integrate
from app.physics.systems.base import PhysicsSystem
from app.physics.validation.checks import (
    compute_energy_drift,
    require_choice,
    require_finite,
    require_non_negative,
    require_positive,
    resolve_angle_rad,
)


class ProjectileSystem(PhysicsSystem):
    system_type = "projectile"
    name = "Projectile Motion"
    description = (
        "2D ballistic motion under uniform gravity with optional quadratic or linear "
        "air resistance, horizontal wind, exact ground-impact stopping, and analytical vacuum comparison."
    )
    default_solver = "rk4"
    default_time_step = 0.005
    default_duration = 10.0
    recommended_solvers = ["rk4", "adaptive_rk45", "velocity_verlet"]
    default_parameters = {
        "initial_velocity": 20.0,
        "launch_angle_deg": 45.0,
        "initial_height": 0.0,
        "gravity": 9.81,
        "mass": 1.0,
        "air_resistance_coeff": 0.0,
        "drag_model": "quadratic",
        "wind_velocity_x": 0.0,
    }
    parameters_spec = [
        {"name": "initial_velocity", "label": "Launch Speed", "unit": "m/s", "type": "float", "default": 20.0, "min": 0.0, "max": 300.0, "step": 0.5},
        {"name": "launch_angle_deg", "label": "Launch Angle", "unit": "deg", "type": "float", "default": 45.0, "min": -89.0, "max": 90.0, "step": 1.0},
        {"name": "initial_height", "label": "Initial Height", "unit": "m", "type": "float", "default": 0.0, "min": 0.0, "max": 500.0, "step": 0.5},
        {"name": "gravity", "label": "Gravity", "unit": "m/s²", "type": "float", "default": 9.81, "min": 0.01, "max": 50.0, "step": 0.01},
        {"name": "mass", "label": "Mass", "unit": "kg", "type": "float", "default": 1.0, "min": 0.01, "max": 500.0, "step": 0.1},
        {"name": "air_resistance_coeff", "label": "Drag Coefficient", "unit": "kg/m (or kg/s)", "type": "float", "default": 0.0, "min": 0.0, "max": 10.0, "step": 0.01},
        {"name": "drag_model", "label": "Drag Model", "unit": "", "type": "select", "default": "quadratic", "options": ["quadratic", "linear"]},
        {"name": "wind_velocity_x", "label": "Wind Velocity (x)", "unit": "m/s", "type": "float", "default": 0.0, "min": -100.0, "max": 100.0, "step": 0.5},
    ]
    assumptions = [
        "Constant uniform gravitational acceleration g downward",
        "Flat horizontal ground at y = 0 m",
        "Quadratic drag F_d = -k_d·|v_rel|·v_rel or linear drag F_d = -k_d·v_rel",
        "Point mass projectile with no Magnus/lift effect",
    ]

    def validate_parameters(self, params: dict[str, Any]) -> dict[str, Any]:
        v0 = require_non_negative(params, "initial_velocity", default=20.0)
        angle = resolve_angle_rad(params, "launch_angle", "launch_angle_deg", default_deg=45.0)
        if angle < -math.pi / 2.0 or angle > math.pi / 2.0:
            raise ValueError(
                f"Parameter 'launch_angle' must be within [-90°, 90°], got {math.degrees(angle):.2f}°."
            )
        y0 = require_non_negative(params, "initial_height", default=0.0)
        gravity = require_positive(params, "gravity", default=9.81)
        mass = require_positive(params, "mass", default=1.0)
        drag_raw = params.get("air_resistance_coeff", params.get("drag_coeff", 0.0))
        drag = require_non_negative({"air_resistance_coeff": drag_raw}, "air_resistance_coeff", default=0.0)
        drag_model = require_choice(params, "drag_model", ["quadratic", "linear"], default="quadratic")
        wind_x = require_finite(params, "wind_velocity_x", default=0.0)

        return {
            "initial_velocity": v0,
            "launch_angle": angle,
            "launch_angle_deg": math.degrees(angle),
            "initial_height": y0,
            "gravity": gravity,
            "mass": mass,
            "air_resistance_coeff": drag,
            "drag_coeff": drag,
            "drag_model": drag_model,
            "wind_velocity_x": wind_x,
        }

    def initial_state(self, params: dict[str, Any]) -> np.ndarray:
        v0 = params["initial_velocity"]
        angle = params["launch_angle"]
        return np.array(
            [
                0.0,
                params["initial_height"],
                v0 * math.cos(angle),
                v0 * math.sin(angle),
            ],
            dtype=np.float64,
        )

    def _drag_force(self, vx: float, vy: float, params: dict[str, Any]) -> tuple[float, float]:
        kd = params["air_resistance_coeff"]
        if kd <= 0.0:
            return 0.0, 0.0
        vrx = vx - params["wind_velocity_x"]
        vry = vy
        if params["drag_model"] == "linear":
            return -kd * vrx, -kd * vry
        vr = math.hypot(vrx, vry)
        return -kd * vr * vrx, -kd * vr * vry

    def rhs(self, t: float, state: np.ndarray, params: dict[str, Any]) -> np.ndarray:
        vx, vy = float(state[2]), float(state[3])
        m = params["mass"]
        g = params["gravity"]
        fdx, fdy = self._drag_force(vx, vy, params)
        ax = fdx / m
        ay = -g + fdy / m
        return np.array([vx, vy, ax, ay], dtype=np.float64)

    def _ground_event(self, params: dict[str, Any]):
        def hit_ground(t: float, y: np.ndarray) -> float:
            # Avoid triggering immediately at t=0 for ground launch with upward velocity.
            if t < 1e-6 and y[3] >= 0.0:
                return 1.0
            return float(y[1])

        hit_ground.terminal = True  # type: ignore[attr-defined]
        hit_ground.direction = -1  # type: ignore[attr-defined]
        return hit_ground

    def get_events(self, params: dict[str, Any]):
        return [self._ground_event(params)]

    def _analytical_no_drag(self, params: dict[str, Any]) -> dict[str, float]:
        v0 = params["initial_velocity"]
        angle = params["launch_angle"]
        y0 = params["initial_height"]
        g = params["gravity"]
        v0x = v0 * math.cos(angle)
        v0y = v0 * math.sin(angle)
        disc = max(0.0, v0y * v0y + 2.0 * g * y0)
        flight_time = (v0y + math.sqrt(disc)) / g
        range_x = v0x * flight_time
        max_height = y0 + (v0y * v0y) / (2.0 * g) if v0y > 0.0 else y0
        return {
            "range": float(range_x),
            "flight_time": float(flight_time),
            "max_height": float(max_height),
        }

    def compute_observables(
        self, t: float, state: np.ndarray, params: dict[str, Any]
    ) -> dict[str, Any]:
        x, y, vx, vy = float(state[0]), float(state[1]), float(state[2]), float(state[3])
        m = params["mass"]
        g = params["gravity"]
        fdx, fdy = self._drag_force(vx, vy, params)
        ax = fdx / m
        ay = -g + fdy / m
        speed = math.hypot(vx, vy)
        ke = 0.5 * m * (vx * vx + vy * vy)
        pe = m * g * max(y, 0.0)
        total_e = ke + pe

        return {
            "t": float(t),
            "x": x,
            "y": max(y, 0.0) if abs(y) < 1e-9 else y,
            "vx": vx,
            "vy": vy,
            "ax": ax,
            "ay": ay,
            "speed": speed,
            "kinetic_energy": ke,
            "potential_energy": pe,
            "total_energy": total_e,
            "forces": {
                "gravity_x": 0.0,
                "gravity_y": -m * g,
                "drag_x": fdx,
                "drag_y": fdy,
                "net_x": fdx,
                "net_y": -m * g + fdy,
            },
        }

    def simulate(
        self,
        params: dict[str, Any],
        solver_method: str,
        dt: float,
        duration: float,
        sample_rate: float,
    ) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], int, list[str]]:
        y0 = self.initial_state(params)
        # Immediate ground rest case: launched downward or flat at y=0.
        if y0[1] <= 0.0 and y0[3] <= 0.0:
            obs = self.compute_observables(0.0, y0, params)
            return np.array([0.0]), y0.reshape(1, -1), [obs], 0, []

        num_samples = max(2, int(np.floor(duration * sample_rate)) + 1)
        t_eval = np.linspace(0.0, duration, num_samples, dtype=np.float64)

        res = integrate(
            rhs=lambda ti, yi: self.rhs(ti, yi, params),
            state0=y0,
            t_span=(0.0, duration),
            dt=dt,
            method=solver_method,
            events=self.get_events(params),
            t_eval=t_eval,
        )
        # Clamp final ground contact cleanly to y=0.0 if event terminated the flight.
        y_arr = res.y.copy()
        if res.terminated_early and y_arr.shape[0] > 0:
            y_arr[-1, 1] = 0.0
        # Ensure no intermediate negative-height artifact from interpolation.
        y_arr[:, 1] = np.maximum(y_arr[:, 1], 0.0)

        samples = [
            self.compute_observables(float(ti), y_arr[i], params)
            for i, ti in enumerate(res.t)
        ]
        return res.t, y_arr, samples, res.steps_taken, res.warnings

    def compute_summary(
        self,
        times: np.ndarray,
        samples: list[dict[str, Any]],
        params: dict[str, Any],
    ) -> dict[str, Any]:
        xs = np.array([s["x"] for s in samples], dtype=np.float64)
        ys = np.array([s["y"] for s in samples], dtype=np.float64)
        speeds = np.array([s["speed"] for s in samples], dtype=np.float64)
        energies = np.array([s["total_energy"] for s in samples], dtype=np.float64)
        analytical = self._analytical_no_drag(params)

        landed = bool(ys[-1] <= 1e-4 and (times[-1] > 0.0 or params["initial_height"] == 0.0))
        return {
            "range": float(xs[-1]),
            "flight_time": float(times[-1]),
            "max_height": float(np.max(ys)),
            "impact_speed": float(speeds[-1]),
            "landed": landed,
            "analytical_no_drag": analytical,
            "range_error_vs_vacuum": float(xs[-1] - analytical["range"]),
            "flight_time_error_vs_vacuum": float(times[-1] - analytical["flight_time"]),
            "max_height_error_vs_vacuum": float(np.max(ys) - analytical["max_height"]),
            "energy_initial": float(energies[0]),
            "energy_final": float(energies[-1]),
            "max_relative_energy_drift": compute_energy_drift(energies),
        }
