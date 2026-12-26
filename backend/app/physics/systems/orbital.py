"""2D Newtonian orbital mechanics (2-body central and optional N-body up to 4 bodies)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from app.physics.systems.base import PhysicsSystem
from app.physics.validation.checks import (
    compute_energy_drift,
    ensure_finite_scalar,
    require_finite,
    require_non_negative,
    require_positive,
)

G_SI = 6.67430e-11


class OrbitalSystem(PhysicsSystem):
    system_type = "orbital"
    name = "Orbital Mechanics"
    description = (
        "2D Newtonian gravitational dynamics supporting both 2-body central orbits "
        "and optional N-body systems (up to 4 bodies). Supports realistic SI G=6.67430×10⁻¹¹ "
        "or scaled gravitational constants for interactive visualization."
    )
    default_solver = "velocity_verlet"
    default_time_step = 0.005
    default_duration = 10.0
    recommended_solvers = ["velocity_verlet", "rk4", "adaptive_rk45"]
    default_parameters = {
        "gravitational_constant": 1.0,
        "central_mass": 100.0,
        "orbiter_mass": 1.0,
        "initial_radius": 5.0,
        "initial_speed": math.sqrt(20.0),
        "launch_angle_deg": 90.0,
        "softening": 0.0,
    }
    parameters_spec = [
        {"name": "gravitational_constant", "label": "Gravitational Constant (G)", "unit": "N·m²/kg²", "type": "float", "default": 1.0, "min": 1e-12, "max": 100.0, "step": 0.1},
        {"name": "central_mass", "label": "Central Mass (M)", "unit": "kg", "type": "float", "default": 100.0, "min": 0.1, "max": 1e32, "step": 1.0},
        {"name": "orbiter_mass", "label": "Orbiter Mass (m)", "unit": "kg", "type": "float", "default": 1.0, "min": 0.01, "max": 1e30, "step": 0.1},
        {"name": "initial_radius", "label": "Initial Distance (r₀)", "unit": "m", "type": "float", "default": 5.0, "min": 0.5, "max": 1e13, "step": 0.5},
        {"name": "initial_speed", "label": "Initial Speed (v₀)", "unit": "m/s", "type": "float", "default": 4.472136, "min": 0.0, "max": 1e6, "step": 0.1},
        {"name": "launch_angle_deg", "label": "Velocity Angle vs Radius", "unit": "deg", "type": "float", "default": 90.0, "min": 0.0, "max": 180.0, "step": 1.0},
        {"name": "softening", "label": "Plummer Softening (ε)", "unit": "m", "type": "float", "default": 0.0, "min": 0.0, "max": 1e6, "step": 0.01},
    ]
    assumptions = [
        "Inverse-square Newtonian gravity F = G·M·m / r²",
        "Motion restricted to the 2D orbital plane (x, y)",
        "Central body fixed at the origin in 2-body mode; all bodies move in N-body mode",
        "Velocity Verlet recommended for long-term symplectic energy conservation",
    ]

    def validate_parameters(self, params: dict[str, Any]) -> dict[str, Any]:
        g_raw = params.get("gravitational_constant", params.get("G", 1.0))
        G = require_positive({"gravitational_constant": g_raw}, "gravitational_constant", default=1.0)
        softening = require_non_negative(params, "softening", default=0.0)

        # Optional N-body mode (2 to 4 bodies)
        if "bodies" in params and params["bodies"] is not None:
            raw_bodies = params["bodies"]
            if not isinstance(raw_bodies, list) or not (2 <= len(raw_bodies) <= 4):
                raise ValueError("Parameter 'bodies' must be a list of 2 to 4 body dictionaries.")
            bodies: list[dict[str, Any]] = []
            for idx, b in enumerate(raw_bodies):
                if not isinstance(b, dict):
                    raise ValueError(f"Body {idx} must be a dict.")
                mass = ensure_finite_scalar(b.get("mass"), f"bodies[{idx}].mass")
                if mass <= 0.0:
                    raise ValueError(f"Body {idx} mass must be strictly positive, got {mass}.")
                bodies.append(
                    {
                        "name": str(b.get("name", f"Body {idx + 1}")),
                        "mass": mass,
                        "x": ensure_finite_scalar(b.get("x", 0.0), f"bodies[{idx}].x"),
                        "y": ensure_finite_scalar(b.get("y", 0.0), f"bodies[{idx}].y"),
                        "vx": ensure_finite_scalar(b.get("vx", 0.0), f"bodies[{idx}].vx"),
                        "vy": ensure_finite_scalar(b.get("vy", 0.0), f"bodies[{idx}].vy"),
                        "radius": float(b.get("radius", 0.25)),
                        "color": str(b.get("color", "")),
                    }
                )
            for i in range(len(bodies)):
                for j in range(i + 1, len(bodies)):
                    dx = bodies[j]["x"] - bodies[i]["x"]
                    dy = bodies[j]["y"] - bodies[i]["y"]
                    if math.hypot(dx, dy) <= 1e-12 and softening == 0.0:
                        raise ValueError(f"Bodies {i} and {j} cannot share the exact same position.")
            return {
                "mode": "nbody",
                "gravitational_constant": G,
                "softening": softening,
                "bodies": bodies,
            }

        central_mass = require_positive(params, "central_mass", default=100.0)
        orbiter_mass = require_positive(params, "orbiter_mass", default=1.0)

        # Accept either explicit Cartesian (initial_x/y/vx/vy) or polar (initial_radius/speed/launch_angle_deg).
        has_cartesian = any(k in params and params[k] is not None for k in ("initial_x", "initial_y", "initial_vx", "initial_vy"))
        if has_cartesian:
            x0 = require_finite(params, "initial_x", default=5.0)
            y0 = require_finite(params, "initial_y", default=0.0)
            vx0 = require_finite(params, "initial_vx", default=0.0)
            vy0 = require_finite(params, "initial_vy", default=math.sqrt(G * central_mass / max(math.hypot(x0, y0), 1e-9)))
            r0 = math.hypot(x0, y0)
            if r0 <= 1e-12 and softening == 0.0:
                raise ValueError("Initial orbital radius must be strictly positive.")
            v0 = math.hypot(vx0, vy0)
            angle_deg = 90.0
        else:
            r0 = require_positive(params, "initial_radius", default=5.0)
            default_v = math.sqrt(G * central_mass / r0)
            v0 = require_non_negative(params, "initial_speed", default=default_v)
            angle_deg = require_finite(params, "launch_angle_deg", default=90.0)
            ang_rad = math.radians(angle_deg)
            x0 = r0
            y0 = 0.0
            vx0 = v0 * math.cos(ang_rad)
            vy0 = v0 * math.sin(ang_rad)

        return {
            "mode": "central",
            "gravitational_constant": G,
            "central_mass": central_mass,
            "orbiter_mass": orbiter_mass,
            "initial_radius": r0,
            "initial_speed": v0,
            "launch_angle_deg": angle_deg,
            "initial_x": x0,
            "initial_y": y0,
            "initial_vx": vx0,
            "initial_vy": vy0,
            "softening": softening,
        }

    def initial_state(self, params: dict[str, Any]) -> np.ndarray:
        if params.get("mode") == "nbody":
            bodies = params["bodies"]
            # Canonical [q, v] layout for Velocity Verlet!
            qs: list[float] = []
            vs: list[float] = []
            for b in bodies:
                qs.extend([b["x"], b["y"]])
                vs.extend([b["vx"], b["vy"]])
            return np.array(qs + vs, dtype=np.float64)
        return np.array(
            [params["initial_x"], params["initial_y"], params["initial_vx"], params["initial_vy"]],
            dtype=np.float64,
        )

    def _nbody_accelerations(self, pos: np.ndarray, params: dict[str, Any]) -> np.ndarray:
        bodies = params["bodies"]
        n = len(bodies)
        G = params["gravitational_constant"]
        eps_sq = params["softening"] ** 2
        acc = np.zeros((n, 2), dtype=np.float64)
        for i in range(n):
            xi, yi = pos[i, 0], pos[i, 1]
            for j in range(n):
                if i == j:
                    continue
                dx = pos[j, 0] - xi
                dy = pos[j, 1] - yi
                r_sq = dx * dx + dy * dy + eps_sq
                if r_sq <= 1e-24:
                    raise ValueError("Gravitational singularity detected: two bodies collided at r=0.")
                inv_r3 = 1.0 / (r_sq * math.sqrt(r_sq))
                factor = G * bodies[j]["mass"] * inv_r3
                acc[i, 0] += factor * dx
                acc[i, 1] += factor * dy
        return acc

    def rhs(self, t: float, state: np.ndarray, params: dict[str, Any]) -> np.ndarray:
        if params.get("mode") == "nbody":
            n = len(params["bodies"])
            pos = state[: 2 * n].reshape(n, 2)
            vel = state[2 * n :].reshape(n, 2)
            acc = self._nbody_accelerations(pos, params)
            return np.concatenate([vel.reshape(-1), acc.reshape(-1)])

        x, y, vx, vy = float(state[0]), float(state[1]), float(state[2]), float(state[3])
        G = params["gravitational_constant"]
        M = params["central_mass"]
        eps_sq = params["softening"] ** 2
        r_sq = x * x + y * y + eps_sq
        if r_sq <= 1e-24:
            raise ValueError("Gravitational singularity detected: orbiter reached r=0.")
        inv_r3 = 1.0 / (r_sq * math.sqrt(r_sq))
        mu = G * M
        ax = -mu * x * inv_r3
        ay = -mu * y * inv_r3
        return np.array([vx, vy, ax, ay], dtype=np.float64)

    def compute_observables(
        self, t: float, state: np.ndarray, params: dict[str, Any]
    ) -> dict[str, Any]:
        G = params["gravitational_constant"]
        eps_sq = params["softening"] ** 2

        if params.get("mode") == "nbody":
            bodies = params["bodies"]
            n = len(bodies)
            pos = state[: 2 * n].reshape(n, 2)
            vel = state[2 * n :].reshape(n, 2)
            acc = self._nbody_accelerations(pos, params)

            ke = 0.0
            pe = 0.0
            ang_mom = 0.0
            body_snaps: list[dict[str, Any]] = []
            for i, b in enumerate(bodies):
                m_i = b["mass"]
                xi, yi = float(pos[i, 0]), float(pos[i, 1])
                vxi, vyi = float(vel[i, 0]), float(vel[i, 1])
                ke += 0.5 * m_i * (vxi * vxi + vyi * vyi)
                ang_mom += m_i * (xi * vyi - yi * vxi)
                body_snaps.append(
                    {
                        "name": b["name"],
                        "mass": m_i,
                        "x": xi,
                        "y": yi,
                        "vx": vxi,
                        "vy": vyi,
                        "ax": float(acc[i, 0]),
                        "ay": float(acc[i, 1]),
                        "radius": b["radius"],
                        "color": b["color"],
                    }
                )
            for i in range(n):
                for j in range(i + 1, n):
                    dx = float(pos[j, 0] - pos[i, 0])
                    dy = float(pos[j, 1] - pos[i, 1])
                    r_ij = math.sqrt(dx * dx + dy * dy + eps_sq)
                    pe -= G * bodies[i]["mass"] * bodies[j]["mass"] / r_ij

            # Expose body 1 (or 2nd body relative to 1st) as top-level coords for convenience.
            rel_x = float(pos[1, 0] - pos[0, 0])
            rel_y = float(pos[1, 1] - pos[0, 1])
            r_val = math.hypot(rel_x, rel_y)
            return {
                "t": float(t),
                "x": float(pos[1, 0]),
                "y": float(pos[1, 1]),
                "vx": float(vel[1, 0]),
                "vy": float(vel[1, 1]),
                "r": r_val,
                "speed": math.hypot(float(vel[1, 0]), float(vel[1, 1])),
                "angular_momentum": ang_mom,
                "kinetic_energy": ke,
                "potential_energy": pe,
                "total_energy": ke + pe,
                "bodies": body_snaps,
                "forces": {"fx": float(bodies[1]["mass"] * acc[1, 0]), "fy": float(bodies[1]["mass"] * acc[1, 1])},
            }

        x, y, vx, vy = float(state[0]), float(state[1]), float(state[2]), float(state[3])
        M = params["central_mass"]
        m = params["orbiter_mass"]
        mu = G * M
        r_sq = x * x + y * y
        r = math.sqrt(r_sq)
        r_soft = math.sqrt(r_sq + eps_sq)
        inv_r3 = 1.0 / (r_soft * r_soft * r_soft)
        ax = -mu * x * inv_r3
        ay = -mu * y * inv_r3
        speed = math.hypot(vx, vy)
        v_esc = math.sqrt(2.0 * mu / r_soft)
        v_circ = math.sqrt(mu / r_soft)

        h = x * vy - y * vx  # specific angular momentum
        ang_mom = m * h
        ke = 0.5 * m * speed * speed
        pe = -mu * m / r_soft
        total_e = ke + pe
        spec_e = total_e / m
        ecc_sq = max(0.0, 1.0 + 2.0 * spec_e * h * h / (mu * mu))
        ecc = math.sqrt(ecc_sq)

        return {
            "t": float(t),
            "x": x,
            "y": y,
            "vx": vx,
            "vy": vy,
            "ax": ax,
            "ay": ay,
            "r": r,
            "speed": speed,
            "angle": math.atan2(y, x),
            "escape_velocity": v_esc,
            "circular_velocity": v_circ,
            "angular_momentum": ang_mom,
            "specific_angular_momentum": h,
            "eccentricity": ecc,
            "kinetic_energy": ke,
            "potential_energy": pe,
            "total_energy": total_e,
            "bodies": [
                {"name": "Primary", "mass": M, "x": 0.0, "y": 0.0, "vx": 0.0, "vy": 0.0},
                {"name": "Orbiter", "mass": m, "x": x, "y": y, "vx": vx, "vy": vy},
            ],
            "forces": {
                "fx": m * ax,
                "fy": m * ay,
                "magnitude": m * math.hypot(ax, ay),
            },
        }

    def compute_summary(
        self,
        times: np.ndarray,
        samples: list[dict[str, Any]],
        params: dict[str, Any],
    ) -> dict[str, Any]:
        energies = np.array([s["total_energy"] for s in samples], dtype=np.float64)
        rs = np.array([s["r"] for s in samples], dtype=np.float64)
        speeds = np.array([s["speed"] for s in samples], dtype=np.float64)
        Ls = np.array([s["angular_momentum"] for s in samples], dtype=np.float64)

        summary: dict[str, Any] = {
            "r_min": float(np.min(rs)),
            "r_max": float(np.max(rs)),
            "speed_min": float(np.min(speeds)),
            "speed_max": float(np.max(speeds)),
            "angular_momentum_initial": float(Ls[0]),
            "angular_momentum_final": float(Ls[-1]),
            "max_angular_momentum_drift": compute_energy_drift(Ls),
            "energy_initial": float(energies[0]),
            "energy_final": float(energies[-1]),
            "max_relative_energy_drift": compute_energy_drift(energies),
        }

        if params.get("mode") == "central":
            G = params["gravitational_constant"]
            M = params["central_mass"]
            m = params["orbiter_mass"]
            mu = G * M
            spec_e = float(energies[0]) / m
            ecc = float(samples[0]["eccentricity"])
            v_esc0 = float(samples[0]["escape_velocity"])
            orbit_type = (
                "circular"
                if ecc < 1e-3
                else "elliptical"
                if ecc < 1.0 - 1e-6
                else "parabolic"
                if abs(ecc - 1.0) <= 1e-6
                else "hyperbolic"
            )
            semi_major = float(-mu / (2.0 * spec_e)) if spec_e < -1e-12 else None
            period_theory = (
                float(2.0 * math.pi * math.sqrt((semi_major ** 3) / mu))
                if semi_major is not None and semi_major > 0.0
                else None
            )
            summary.update(
                {
                    "escape_velocity": v_esc0,
                    "circular_velocity": float(samples[0]["circular_velocity"]),
                    "eccentricity": ecc,
                    "orbit_type": orbit_type,
                    "semi_major_axis": semi_major,
                    "period_theoretical": period_theory,
                }
            )
        return summary
