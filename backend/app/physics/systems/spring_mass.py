"""Driven damped harmonic oscillator (spring-mass-damper system)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from app.physics.systems.base import PhysicsSystem
from app.physics.validation.checks import (
    compute_energy_drift,
    estimate_oscillation_period,
    require_finite,
    require_non_negative,
    require_positive,
)


class SpringMassSystem(PhysicsSystem):
    system_type = "spring_mass"
    name = "Spring-Mass-Damper"
    description = (
        "1D harmonic oscillator m·x'' + c·x' + k·x = F₀·cos(ω_d·t) with damping regime "
        "classification, natural frequency, and frequency-response resonance curve."
    )
    default_solver = "rk4"
    default_time_step = 0.002
    default_duration = 10.0
    recommended_solvers = ["rk4", "velocity_verlet", "adaptive_rk45"]
    default_parameters = {
        "mass": 1.0,
        "spring_constant": 10.0,
        "damping": 0.0,
        "driving_amplitude": 0.0,
        "driving_frequency": 0.0,
        "initial_position": 1.0,
        "initial_velocity": 0.0,
        "rest_length": 1.0,
    }
    parameters_spec = [
        {"name": "mass", "label": "Mass", "unit": "kg", "type": "float", "default": 1.0, "min": 0.01, "max": 200.0, "step": 0.1},
        {"name": "spring_constant", "label": "Spring Constant (k)", "unit": "N/m", "type": "float", "default": 10.0, "min": 0.01, "max": 1000.0, "step": 0.5},
        {"name": "damping", "label": "Damping (c)", "unit": "N·s/m", "type": "float", "default": 0.0, "min": 0.0, "max": 100.0, "step": 0.1},
        {"name": "driving_amplitude", "label": "Driving Force (F₀)", "unit": "N", "type": "float", "default": 0.0, "min": 0.0, "max": 500.0, "step": 0.5},
        {"name": "driving_frequency", "label": "Driving Frequency (ω_d)", "unit": "rad/s", "type": "float", "default": 0.0, "min": 0.0, "max": 50.0, "step": 0.1},
        {"name": "initial_position", "label": "Initial Displacement (x₀)", "unit": "m", "type": "float", "default": 1.0, "min": -20.0, "max": 20.0, "step": 0.1},
        {"name": "initial_velocity", "label": "Initial Velocity (v₀)", "unit": "m/s", "type": "float", "default": 0.0, "min": -50.0, "max": 50.0, "step": 0.1},
        {"name": "rest_length", "label": "Rest Length", "unit": "m", "type": "float", "default": 1.0, "min": 0.1, "max": 10.0, "step": 0.1},
    ]
    assumptions = [
        "Linear Hooke's law restoring force F_s = -k·x",
        "Linear viscous damping force F_d = -c·v",
        "Coordinate x measures displacement from equilibrium (x = 0)",
        "Optional sinusoidal external forcing F₀·cos(ω_d·t)",
    ]

    def validate_parameters(self, params: dict[str, Any]) -> dict[str, Any]:
        mass = require_positive(params, "mass", default=1.0)
        k = require_positive(params, "spring_constant", default=10.0)
        c = require_non_negative(params, "damping", default=0.0)
        f0 = require_non_negative(params, "driving_amplitude", default=0.0)
        wd = require_non_negative(params, "driving_frequency", default=0.0)
        x0 = require_finite(params, "initial_position", default=1.0)
        v0 = require_finite(params, "initial_velocity", default=0.0)
        rest_length = require_positive(params, "rest_length", default=1.0)

        return {
            "mass": mass,
            "spring_constant": k,
            "damping": c,
            "driving_amplitude": f0,
            "driving_frequency": wd,
            "initial_position": x0,
            "initial_velocity": v0,
            "rest_length": rest_length,
        }

    def initial_state(self, params: dict[str, Any]) -> np.ndarray:
        return np.array([params["initial_position"], params["initial_velocity"]], dtype=np.float64)

    def rhs(self, t: float, state: np.ndarray, params: dict[str, Any]) -> np.ndarray:
        x, v = float(state[0]), float(state[1])
        m = params["mass"]
        k = params["spring_constant"]
        c = params["damping"]
        f0 = params["driving_amplitude"]
        wd = params["driving_frequency"]

        driving = f0 * math.cos(wd * t) if f0 != 0.0 else 0.0
        a = (driving - c * v - k * x) / m
        return np.array([v, a], dtype=np.float64)

    def _damping_regime(self, zeta: float) -> str:
        if zeta <= 1e-12:
            return "undamped"
        if zeta < 1.0 - 1e-5:
            return "underdamped"
        if abs(zeta - 1.0) <= 1e-5:
            return "critically_damped"
        return "overdamped"

    def compute_observables(
        self, t: float, state: np.ndarray, params: dict[str, Any]
    ) -> dict[str, Any]:
        x, v = float(state[0]), float(state[1])
        m = params["mass"]
        k = params["spring_constant"]
        c = params["damping"]
        f0 = params["driving_amplitude"]
        wd = params["driving_frequency"]

        spring_force = -k * x
        damping_force = -c * v
        driving_force = f0 * math.cos(wd * t) if f0 != 0.0 else 0.0
        net_force = spring_force + damping_force + driving_force
        a = net_force / m

        ke = 0.5 * m * v * v
        pe = 0.5 * k * x * x
        total_e = ke + pe

        return {
            "t": float(t),
            "x": x,
            "y": 0.0,
            "position": x,
            "velocity": v,
            "v": v,
            "acceleration": a,
            "a": a,
            "spring_force": spring_force,
            "damping_force": damping_force,
            "driving_force": driving_force,
            "net_force": net_force,
            "kinetic_energy": ke,
            "potential_energy": pe,
            "total_energy": total_e,
            "forces": {
                "spring": spring_force,
                "damping": damping_force,
                "driving": driving_force,
                "net": net_force,
            },
        }

    def compute_summary(
        self,
        times: np.ndarray,
        samples: list[dict[str, Any]],
        params: dict[str, Any],
    ) -> dict[str, Any]:
        m = params["mass"]
        k = params["spring_constant"]
        c = params["damping"]
        omega0 = math.sqrt(k / m)
        zeta = c / (2.0 * math.sqrt(k * m))
        regime = self._damping_regime(zeta)
        period_natural = 2.0 * math.pi / omega0
        damped_frequency = omega0 * math.sqrt(1.0 - zeta * zeta) if zeta < 1.0 else None

        xs = np.array([s["x"] for s in samples], dtype=np.float64)
        vs = np.array([s["v"] for s in samples], dtype=np.float64)
        energies = np.array([s["total_energy"] for s in samples], dtype=np.float64)
        period_measured = estimate_oscillation_period(times, xs, reference=0.0)

        # Steady-state frequency response magnification factor M(r) = 1 / sqrt((1-r^2)^2 + (2*zeta*r)^2)
        ratios = np.linspace(0.05, 3.0, 60)
        resonance_curve: list[dict[str, float]] = []
        for r in ratios:
            denom = math.sqrt((1.0 - r * r) ** 2 + (2.0 * zeta * r) ** 2)
            mag = min(1.0 / max(denom, 1e-3), 50.0)
            resonance_curve.append(
                {
                    "frequency_ratio": float(r),
                    "frequency": float(r * omega0),
                    "amplitude_ratio": float(mag),
                }
            )

        resonant_freq = (
            float(omega0 * math.sqrt(1.0 - 2.0 * zeta * zeta))
            if zeta < math.sqrt(0.5)
            else None
        )

        return {
            "natural_frequency": omega0,
            "omega0": omega0,
            "damped_frequency": damped_frequency,
            "damping_ratio": zeta,
            "zeta": zeta,
            "regime": regime,
            "critical_damping": float(2.0 * math.sqrt(k * m)),
            "period_natural": period_natural,
            "period_measured": period_measured,
            "period": period_measured if period_measured is not None else period_natural,
            "max_displacement": float(np.max(np.abs(xs))),
            "max_speed": float(np.max(np.abs(vs))),
            "energy_initial": float(energies[0]),
            "energy_final": float(energies[-1]),
            "max_relative_energy_drift": compute_energy_drift(energies),
            "resonant_frequency": resonant_freq,
            "resonance_curve": resonance_curve,
        }
