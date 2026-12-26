"""Base abstract class for all PaperPhysics dynamical systems."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from app.physics.solvers.integrators import EventFunc, integrate, step_once


class PhysicsSystem(ABC):
    """Abstract interface implemented by every physical system in PaperPhysics."""

    system_type: str = "unknown"
    name: str = "Unknown System"
    description: str = ""
    default_solver: str = "rk4"
    default_time_step: float = 0.002
    default_duration: float = 10.0
    default_parameters: dict[str, Any] = {}
    parameters_spec: list[dict[str, Any]] = []
    assumptions: list[str] = []
    recommended_solvers: list[str] = ["rk4", "velocity_verlet", "adaptive_rk45"]

    @abstractmethod
    def validate_parameters(self, params: dict[str, Any]) -> dict[str, Any]:
        """Validate, normalize to SI/radians, and fill defaults for system parameters."""

    @abstractmethod
    def initial_state(self, params: dict[str, Any]) -> np.ndarray:
        """Return the validated initial ODE state vector."""

    @abstractmethod
    def rhs(self, t: float, state: np.ndarray, params: dict[str, Any]) -> np.ndarray:
        """Compute time derivative dy/dt for state y at time t."""

    @abstractmethod
    def compute_observables(
        self, t: float, state: np.ndarray, params: dict[str, Any]
    ) -> dict[str, Any]:
        """Compute coordinates, velocities, accelerations, forces, and energies."""

    @abstractmethod
    def compute_summary(
        self,
        times: np.ndarray,
        samples: list[dict[str, Any]],
        params: dict[str, Any],
    ) -> dict[str, Any]:
        """Compute physical summary metrics over a completed trajectory."""

    def get_events(self, params: dict[str, Any]) -> list[EventFunc] | None:
        """Optional ODE events (e.g., projectile ground impact)."""
        return None

    def step(
        self,
        t: float,
        state: np.ndarray,
        dt: float,
        params: dict[str, Any],
        solver_method: str,
    ) -> tuple[float, np.ndarray, dict[str, Any]]:
        """Advance state by one step `dt` and return (next_t, next_state, observables)."""
        next_state = step_once(
            lambda ti, yi: self.rhs(ti, yi, params),
            state,
            t,
            dt,
            method=solver_method,
        )
        next_t = t + dt
        obs = self.compute_observables(next_t, next_state, params)
        return next_t, next_state, obs

    def simulate(
        self,
        params: dict[str, Any],
        solver_method: str,
        dt: float,
        duration: float,
        sample_rate: float,
    ) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], int, list[str]]:
        """Run a full trajectory simulation and return (times, states, samples, steps, warnings)."""
        y0 = self.initial_state(params)
        num_samples = max(2, int(np.floor(duration * sample_rate)) + 1)
        t_eval = np.linspace(0.0, duration, num_samples, dtype=np.float64)
        events = self.get_events(params)

        res = integrate(
            rhs=lambda ti, yi: self.rhs(ti, yi, params),
            state0=y0,
            t_span=(0.0, duration),
            dt=dt,
            method=solver_method,
            events=events,
            t_eval=t_eval,
        )
        samples = [
            self.compute_observables(float(ti), res.y[i], params)
            for i, ti in enumerate(res.t)
        ]
        return res.t, res.y, samples, res.steps_taken, res.warnings

    def metadata(self) -> dict[str, Any]:
        """Return API-ready metadata catalog entry for this system."""
        return {
            "system_type": self.system_type,
            "name": self.name,
            "description": self.description,
            "default_solver": self.default_solver,
            "recommended_solvers": list(self.recommended_solvers),
            "default_time_step": self.default_time_step,
            "default_duration": self.default_duration,
            "default_parameters": dict(self.default_parameters),
            "parameters": [dict(spec) for spec in self.parameters_spec],
            "assumptions": list(self.assumptions),
        }
