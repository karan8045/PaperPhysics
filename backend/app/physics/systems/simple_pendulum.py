"""Simple nonlinear pendulum with optional viscous damping and small-angle comparison."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.special import ellipk

from app.physics.systems.base import PhysicsSystem
from app.physics.validation.checks import (
    compute_energy_drift,
    estimate_oscillation_period,
    require_finite,
    require_non_negative,
    require_positive,
    resolve_angle_rad,
)


class SimplePendulumSystem(PhysicsSystem):
    system_type = "simple_pendulum"
    name = "Simple Pendulum"
    description = (
        "Nonlinear planar pendulum with optional viscous damping, string tension, "
        "phase-space state, and exact small-angle approximation comparison."
    )
    default_solver = "rk4"
    default_time_step = 0.002
    default_duration = 10.0
    recommended_solvers = ["rk4", "velocity_verlet", "adaptive_rk45"]
    default_parameters = {
        "mass": 1.0,
        "length": 1.0,
        "gravity": 9.81,
        "initial_angle_deg": 30.0,
        "initial_angular_velocity": 0.0,
        "damping": 0.0,
    }
    parameters_spec = [
        {"name": "mass", "label": "Bob Mass", "unit": "kg", "type": "float", "default": 1.0, "min": 0.01, "max": 100.0, "step": 0.1},
        {"name": "length", "label": "Rod Length", "unit": "m", "type": "float", "default": 1.0, "min": 0.05, "max": 20.0, "step": 0.05},
        {"name": "gravity", "label": "Gravity", "unit": "m/s²", "type": "float", "default": 9.81, "min": 0.01, "max": 50.0, "step": 0.01},
        {"name": "initial_angle_deg", "label": "Initial Angle", "unit": "deg", "type": "float", "default": 30.0, "min": -179.0, "max": 179.0, "step": 1.0},
        {"name": "initial_angular_velocity", "label": "Initial Angular Velocity", "unit": "rad/s", "type": "float", "default": 0.0, "min": -20.0, "max": 20.0, "step": 0.1},
        {"name": "damping", "label": "Viscous Damping", "unit": "N·m·s/rad", "type": "float", "default": 0.0, "min": 0.0, "max": 20.0, "step": 0.05},
    ]
    assumptions = [
        "Massless, inextensible rod or string of constant length L",
        "Point mass bob of mass m under uniform vertical gravity g",
        "Motion restricted to a single vertical plane",
        "Zero angle corresponds to the downward vertical equilibrium",
    ]

    def validate_parameters(self, params: dict[str, Any]) -> dict[str, Any]:
        mass = require_positive(params, "mass", default=1.0)
        length = require_positive(params, "length", default=1.0)
        gravity = require_positive(params, "gravity", default=9.81)
        theta0 = resolve_angle_rad(
            params,
            rad_key="initial_angle",
            deg_key="initial_angle_deg",
            default_deg=30.0,
        )
        omega0 = require_finite(params, "initial_angular_velocity", default=0.0)
        damping = require_non_negative(params, "damping", default=0.0)

        return {
            "mass": mass,
            "length": length,
            "gravity": gravity,
            "initial_angle": theta0,
            "initial_angle_deg": math.degrees(theta0),
            "initial_angular_velocity": omega0,
            "damping": damping,
        }

    def initial_state(self, params: dict[str, Any]) -> np.ndarray:
        return np.array(
            [params["initial_angle"], params["initial_angular_velocity"]],
            dtype=np.float64,
        )

    def rhs(self, t: float, state: np.ndarray, params: dict[str, Any]) -> np.ndarray:
        theta, omega = float(state[0]), float(state[1])
        m = params["mass"]
        L = params["length"]
        g = params["gravity"]
        b = params["damping"]
        alpha = -(b / (m * L * L)) * omega - (g / L) * math.sin(theta)
        return np.array([omega, alpha], dtype=np.float64)

    def _small_angle_theta(self, t: float, params: dict[str, Any]) -> float:
        m = params["mass"]
        L = params["length"]
        g = params["gravity"]
        b = params["damping"]
        theta0 = params["initial_angle"]
        omega0 = params["initial_angular_velocity"]
        w_n = math.sqrt(g / L)
        gamma = b / (2.0 * m * L * L)

        if gamma <= 1e-15:
            return theta0 * math.cos(w_n * t) + (omega0 / w_n) * math.sin(w_n * t)
        if gamma < w_n - 1e-12:
            w_d = math.sqrt(w_n * w_n - gamma * gamma)
            env = math.exp(-gamma * t)
            return env * (
                theta0 * math.cos(w_d * t) + ((omega0 + gamma * theta0) / w_d) * math.sin(w_d * t)
            )
        if abs(gamma - w_n) <= 1e-12:
            return math.exp(-gamma * t) * (theta0 + (omega0 + gamma * theta0) * t)
        r = math.sqrt(gamma * gamma - w_n * w_n)
        c1 = 0.5 * (theta0 + (omega0 + gamma * theta0) / r)
        c2 = 0.5 * (theta0 - (omega0 + gamma * theta0) / r)
        return math.exp(-gamma * t) * (c1 * math.exp(r * t) + c2 * math.exp(-r * t))

    def compute_observables(
        self, t: float, state: np.ndarray, params: dict[str, Any]
    ) -> dict[str, Any]:
        theta, omega = float(state[0]), float(state[1])
        m = params["mass"]
        L = params["length"]
        g = params["gravity"]
        b = params["damping"]

        s = math.sin(theta)
        c = math.cos(theta)
        alpha = -(b / (m * L * L)) * omega - (g / L) * s

        x = L * s
        y = -L * c
        vx = L * omega * c
        vy = L * omega * s
        ax = L * alpha * c - L * omega * omega * s
        ay = L * alpha * s + L * omega * omega * c

        tension = m * L * omega * omega + m * g * c
        tension_x = -tension * s
        tension_y = tension * c
        damping_torque = -b * omega

        ke = 0.5 * m * (L * omega) ** 2
        pe = m * g * L * (1.0 - c)
        total_e = ke + pe
        theta_small = self._small_angle_theta(t, params)

        return {
            "t": float(t),
            "theta": theta,
            "theta_deg": math.degrees(theta),
            "theta_small": theta_small,
            "theta_small_deg": math.degrees(theta_small),
            "omega": omega,
            "alpha": alpha,
            "x": x,
            "y": y,
            "vx": vx,
            "vy": vy,
            "ax": ax,
            "ay": ay,
            "speed": abs(L * omega),
            "tension": tension,
            "kinetic_energy": ke,
            "potential_energy": pe,
            "total_energy": total_e,
            "forces": {
                "tension": tension,
                "tension_x": tension_x,
                "tension_y": tension_y,
                "gravity_x": 0.0,
                "gravity_y": -m * g,
                "tangential_gravity": -m * g * s,
                "damping_torque": damping_torque,
            },
        }

    def compute_summary(
        self,
        times: np.ndarray,
        samples: list[dict[str, Any]],
        params: dict[str, Any],
    ) -> dict[str, Any]:
        L = params["length"]
        g = params["gravity"]
        theta0 = abs(params["initial_angle"])
        omega0 = params["initial_angular_velocity"]
        b = params["damping"]

        period_small = 2.0 * math.pi * math.sqrt(L / g)
        period_exact_elliptic: float | None = None
        if b == 0.0 and abs(omega0) <= 1e-12 and theta0 < math.pi - 1e-4:
            k_sq = math.sin(0.5 * theta0) ** 2
            period_exact_elliptic = float(4.0 * math.sqrt(L / g) * ellipk(k_sq))

        thetas = np.array([s["theta"] for s in samples], dtype=np.float64)
        omegas = np.array([s["omega"] for s in samples], dtype=np.float64)
        tensions = np.array([s["tension"] for s in samples], dtype=np.float64)
        energies = np.array([s["total_energy"] for s in samples], dtype=np.float64)
        theta_small = np.array([s["theta_small"] for s in samples], dtype=np.float64)

        period_measured = estimate_oscillation_period(times, thetas, reference=0.0)
        max_small_angle_error_deg = float(np.max(np.abs(np.degrees(thetas - theta_small))))

        return {
            "period_small_angle": period_small,
            "period_exact_elliptic": period_exact_elliptic,
            "period_measured": period_measured,
            "period": period_measured if period_measured is not None else period_small,
            "max_angle_deg": float(np.max(np.abs(np.degrees(thetas)))),
            "max_angular_velocity": float(np.max(np.abs(omegas))),
            "max_speed": float(np.max(np.abs(omegas)) * L),
            "max_tension": float(np.max(tensions)),
            "min_tension": float(np.min(tensions)),
            "max_small_angle_error_deg": max_small_angle_error_deg,
            "energy_initial": float(energies[0]),
            "energy_final": float(energies[-1]),
            "max_relative_energy_drift": compute_energy_drift(energies),
        }
