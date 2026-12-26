"""Exact coupled nonlinear Lagrangian double pendulum."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from app.physics.systems.base import PhysicsSystem
from app.physics.validation.checks import (
    compute_energy_drift,
    require_finite,
    require_non_negative,
    require_positive,
    resolve_angle_rad,
)


class DoublePendulumSystem(PhysicsSystem):
    system_type = "double_pendulum"
    name = "Double Pendulum"
    description = (
        "Two coupled rigid pendula with independent masses and lengths, solved using "
        "exact Lagrangian equations of motion with optional joint damping and chaos mode."
    )
    default_solver = "rk4"
    default_time_step = 0.002
    default_duration = 10.0
    recommended_solvers = ["rk4", "adaptive_rk45", "velocity_verlet"]
    default_parameters = {
        "mass1": 1.0,
        "mass2": 1.0,
        "length1": 1.0,
        "length2": 1.0,
        "gravity": 9.81,
        "initial_angle1_deg": 120.0,
        "initial_angle2_deg": 120.0,
        "initial_omega1": 0.0,
        "initial_omega2": 0.0,
        "damping1": 0.0,
        "damping2": 0.0,
    }
    parameters_spec = [
        {"name": "mass1", "label": "Upper Bob Mass", "unit": "kg", "type": "float", "default": 1.0, "min": 0.05, "max": 50.0, "step": 0.1},
        {"name": "mass2", "label": "Lower Bob Mass", "unit": "kg", "type": "float", "default": 1.0, "min": 0.05, "max": 50.0, "step": 0.1},
        {"name": "length1", "label": "Upper Rod Length", "unit": "m", "type": "float", "default": 1.0, "min": 0.1, "max": 10.0, "step": 0.05},
        {"name": "length2", "label": "Lower Rod Length", "unit": "m", "type": "float", "default": 1.0, "min": 0.1, "max": 10.0, "step": 0.05},
        {"name": "gravity", "label": "Gravity", "unit": "m/s²", "type": "float", "default": 9.81, "min": 0.01, "max": 50.0, "step": 0.01},
        {"name": "initial_angle1_deg", "label": "Initial Angle 1", "unit": "deg", "type": "float", "default": 120.0, "min": -180.0, "max": 180.0, "step": 1.0},
        {"name": "initial_angle2_deg", "label": "Initial Angle 2", "unit": "deg", "type": "float", "default": 120.0, "min": -180.0, "max": 180.0, "step": 1.0},
        {"name": "initial_omega1", "label": "Initial ω₁", "unit": "rad/s", "type": "float", "default": 0.0, "min": -20.0, "max": 20.0, "step": 0.1},
        {"name": "initial_omega2", "label": "Initial ω₂", "unit": "rad/s", "type": "float", "default": 0.0, "min": -20.0, "max": 20.0, "step": 0.1},
        {"name": "damping1", "label": "Joint 1 Damping", "unit": "N·m·s/rad", "type": "float", "default": 0.0, "min": 0.0, "max": 10.0, "step": 0.01},
        {"name": "damping2", "label": "Joint 2 Damping", "unit": "N·m·s/rad", "type": "float", "default": 0.0, "min": 0.0, "max": 10.0, "step": 0.01},
    ]
    assumptions = [
        "Two massless rigid rods of fixed lengths L₁ and L₂",
        "Point masses m₁ and m₂ moving in a single vertical plane",
        "Angles θ₁, θ₂ measured counterclockwise from the downward vertical",
        "No collision between bobs or rods",
    ]

    def validate_parameters(self, params: dict[str, Any]) -> dict[str, Any]:
        mass1 = require_positive(params, "mass1", default=1.0)
        mass2 = require_positive(params, "mass2", default=1.0)
        length1 = require_positive(params, "length1", default=1.0)
        length2 = require_positive(params, "length2", default=1.0)
        gravity = require_positive(params, "gravity", default=9.81)
        theta1 = resolve_angle_rad(params, "initial_angle1", "initial_angle1_deg", default_deg=120.0)
        theta2 = resolve_angle_rad(params, "initial_angle2", "initial_angle2_deg", default_deg=120.0)
        omega1 = require_finite(params, "initial_omega1", default=0.0)
        omega2 = require_finite(params, "initial_omega2", default=0.0)
        damping1 = require_non_negative(params, "damping1", default=0.0)
        damping2 = require_non_negative(params, "damping2", default=0.0)

        return {
            "mass1": mass1,
            "mass2": mass2,
            "length1": length1,
            "length2": length2,
            "gravity": gravity,
            "initial_angle1": theta1,
            "initial_angle1_deg": math.degrees(theta1),
            "initial_angle2": theta2,
            "initial_angle2_deg": math.degrees(theta2),
            "initial_omega1": omega1,
            "initial_omega2": omega2,
            "damping1": damping1,
            "damping2": damping2,
        }

    def initial_state(self, params: dict[str, Any]) -> np.ndarray:
        return np.array(
            [
                params["initial_angle1"],
                params["initial_angle2"],
                params["initial_omega1"],
                params["initial_omega2"],
            ],
            dtype=np.float64,
        )

    def _accelerations(self, state: np.ndarray, params: dict[str, Any]) -> tuple[float, float]:
        theta1, theta2, omega1, omega2 = (
            float(state[0]),
            float(state[1]),
            float(state[2]),
            float(state[3]),
        )
        m1 = params["mass1"]
        m2 = params["mass2"]
        L1 = params["length1"]
        L2 = params["length2"]
        g = params["gravity"]
        b1 = params["damping1"]
        b2 = params["damping2"]

        M = m1 + m2
        delta = theta1 - theta2
        s = math.sin(delta)
        c = math.cos(delta)

        # Exact 2x2 Euler-Lagrange mass matrix A * [alpha1, alpha2]^T = rhs
        a11 = M * L1 * L1
        a12 = m2 * L1 * L2 * c
        a22 = m2 * L2 * L2
        rhs1 = -m2 * L1 * L2 * omega2 * omega2 * s - M * g * L1 * math.sin(theta1) - b1 * omega1
        rhs2 = m2 * L1 * L2 * omega1 * omega1 * s - m2 * g * L2 * math.sin(theta2) - b2 * omega2

        det = a11 * a22 - a12 * a12  # = m2 * L1^2 * L2^2 * (m1 + m2 * sin^2(delta)) > 0
        alpha1 = (rhs1 * a22 - rhs2 * a12) / det
        alpha2 = (a11 * rhs2 - a12 * rhs1) / det
        return alpha1, alpha2

    def rhs(self, t: float, state: np.ndarray, params: dict[str, Any]) -> np.ndarray:
        alpha1, alpha2 = self._accelerations(state, params)
        return np.array([float(state[2]), float(state[3]), alpha1, alpha2], dtype=np.float64)

    def compute_observables(
        self, t: float, state: np.ndarray, params: dict[str, Any]
    ) -> dict[str, Any]:
        theta1, theta2, omega1, omega2 = (
            float(state[0]),
            float(state[1]),
            float(state[2]),
            float(state[3]),
        )
        m1 = params["mass1"]
        m2 = params["mass2"]
        L1 = params["length1"]
        L2 = params["length2"]
        g = params["gravity"]
        b1 = params["damping1"]
        b2 = params["damping2"]

        alpha1, alpha2 = self._accelerations(state, params)
        s1, c1 = math.sin(theta1), math.cos(theta1)
        s2, c2 = math.sin(theta2), math.cos(theta2)

        x1 = L1 * s1
        y1 = -L1 * c1
        x2 = x1 + L2 * s2
        y2 = y1 - L2 * c2

        vx1 = L1 * omega1 * c1
        vy1 = L1 * omega1 * s1
        vx2 = vx1 + L2 * omega2 * c2
        vy2 = vy1 + L2 * omega2 * s2

        ax1 = L1 * alpha1 * c1 - L1 * omega1 * omega1 * s1
        ay1 = L1 * alpha1 * s1 + L1 * omega1 * omega1 * c1
        ax2 = ax1 + L2 * alpha2 * c2 - L2 * omega2 * omega2 * s2
        ay2 = ay1 + L2 * alpha2 * s2 + L2 * omega2 * omega2 * c2

        ke1 = 0.5 * m1 * (vx1 * vx1 + vy1 * vy1)
        ke2 = 0.5 * m2 * (vx2 * vx2 + vy2 * vy2)
        ke = ke1 + ke2
        pe = (m1 + m2) * g * L1 * (1.0 - c1) + m2 * g * L2 * (1.0 - c2)
        total_e = ke + pe

        return {
            "t": float(t),
            "theta1": theta1,
            "theta2": theta2,
            "theta1_deg": math.degrees(theta1),
            "theta2_deg": math.degrees(theta2),
            "omega1": omega1,
            "omega2": omega2,
            "alpha1": alpha1,
            "alpha2": alpha2,
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "vx1": vx1,
            "vy1": vy1,
            "vx2": vx2,
            "vy2": vy2,
            "ax1": ax1,
            "ay1": ay1,
            "ax2": ax2,
            "ay2": ay2,
            "speed1": math.hypot(vx1, vy1),
            "speed2": math.hypot(vx2, vy2),
            "kinetic_energy": ke,
            "potential_energy": pe,
            "total_energy": total_e,
            "forces": {
                "gravity1_y": -m1 * g,
                "gravity2_y": -m2 * g,
                "damping_torque1": -b1 * omega1,
                "damping_torque2": -b2 * omega2,
            },
        }

    def compute_summary(
        self,
        times: np.ndarray,
        samples: list[dict[str, Any]],
        params: dict[str, Any],
    ) -> dict[str, Any]:
        energies = np.array([s["total_energy"] for s in samples], dtype=np.float64)
        speeds2 = np.array([s["speed2"] for s in samples], dtype=np.float64)
        th1 = np.array([s["theta1"] for s in samples], dtype=np.float64)
        th2 = np.array([s["theta2"] for s in samples], dtype=np.float64)
        L1 = params["length1"]
        L2 = params["length2"]

        return {
            "max_tip_speed": float(np.max(speeds2)),
            "max_reach": float(L1 + L2),
            "max_angle1_deg": float(np.max(np.abs(np.degrees(th1)))),
            "max_angle2_deg": float(np.max(np.abs(np.degrees(th2)))),
            "energy_initial": float(energies[0]),
            "energy_final": float(energies[-1]),
            "max_relative_energy_drift": compute_energy_drift(energies),
            "is_chaotic_regime": bool(params["damping1"] == 0.0 and params["damping2"] == 0.0 and (abs(params["initial_angle1"]) > 0.7 or abs(params["initial_angle2"]) > 0.7)),
        }
