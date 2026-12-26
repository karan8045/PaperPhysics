"""Scientific Acceptance Tests 1-8 for PaperPhysics."""

from __future__ import annotations

import math

import numpy as np
import pytest

from app.physics import SimulationNumericalError, run_simulation
from app.physics.validation.checks import estimate_oscillation_period


def test_1_simple_pendulum_small_angle_period():
    """L=1m, g=9.81 m/s^2, theta0=1 deg, b=0 -> T approx 2.006s (within 0.5%)."""
    res = run_simulation(
        system_type="simple_pendulum",
        parameters={"mass": 1.0, "length": 1.0, "gravity": 9.81, "initial_angle_deg": 1.0, "damping": 0.0},
        solver_method="rk4",
        time_step=0.002,
        duration=20.0,
        sample_rate=120.0,
    )
    times = np.array(res["time"])
    theta = np.array([s["theta"] for s in res["samples"]])
    t_meas = estimate_oscillation_period(times, theta)
    t_expected = 2.0 * math.pi * math.sqrt(1.0 / 9.81)  # 2.006067 s
    assert t_meas is not None
    assert abs(t_meas - t_expected) / t_expected < 0.005


def test_2_spring_mass_frequency_and_period():
    """m=1kg, k=100 N/m, c=0 -> omega=10 rad/s, T approx 0.628319s."""
    res = run_simulation(
        system_type="spring_mass",
        parameters={"mass": 1.0, "spring_constant": 100.0, "damping": 0.0, "initial_position": 0.2},
        solver_method="rk4",
        time_step=0.001,
        duration=5.0,
        sample_rate=200.0,
    )
    t_expected = 2.0 * math.pi / 10.0  # 0.628319 s
    times = np.array(res["time"])
    x = np.array([s["x"] for s in res["samples"]])
    t_meas = estimate_oscillation_period(times, x)
    assert t_meas is not None
    assert abs(t_meas - t_expected) / t_expected < 0.005
    assert abs(res["summary"]["natural_frequency"] - 10.0) < 1e-6


def test_3_projectile_vacuum_metrics():
    """v0=20 m/s, angle=45 deg, g=9.81, h0=0, drag=0 -> R=40.775m, T=2.883s, H=10.194m."""
    res = run_simulation(
        system_type="projectile",
        parameters={
            "initial_velocity": 20.0,
            "launch_angle_deg": 45.0,
            "initial_height": 0.0,
            "gravity": 9.81,
            "air_resistance_coeff": 0.0,
        },
        solver_method="rk4",
        time_step=0.002,
        duration=5.0,
        sample_rate=120.0,
    )
    summary = res["summary"]
    assert abs(summary["range"] - 40.7747) < 0.05
    assert abs(summary["flight_time"] - 2.8832) < 0.02
    assert abs(summary["max_height"] - 10.1937) < 0.02


def test_4_inclined_plane_frictionless():
    """angle=30 deg, g=9.81, mu=0 -> |a| = 4.905 m/s^2."""
    res = run_simulation(
        system_type="inclined_plane",
        parameters={
            "slope_angle_deg": 30.0,
            "mass": 2.0,
            "gravity": 9.81,
            "static_friction": 0.0,
            "kinetic_friction": 0.0,
            "applied_force": 0.0,
        },
        solver_method="rk4",
        time_step=0.002,
        duration=2.0,
        sample_rate=60.0,
    )
    accs = [abs(s["a"]) for s in res["samples"]]
    assert abs(accs[0] - 4.905) < 1e-4


def test_5_ideal_atwood_machine():
    """m1=2kg, m2=3kg, g=9.81 -> a=1.962 m/s^2, T=23.544 N."""
    res = run_simulation(
        system_type="pulley",
        parameters={"mass1": 2.0, "mass2": 3.0, "gravity": 9.81, "pulley_inertia": 0.0, "bearing_friction": 0.0},
        solver_method="rk4",
        time_step=0.002,
        duration=2.0,
        sample_rate=60.0,
    )
    assert abs(res["summary"]["theoretical_acceleration"] - 1.962) < 1e-4
    assert abs(res["summary"]["initial_tension1"] - 23.544) < 1e-3
    assert abs(res["summary"]["initial_tension2"] - 23.544) < 1e-3


def test_6_elastic_collision_equal_masses():
    """m1=m2, v1=5, v2=0, e=1 -> v1'=0, v2'=5."""
    res = run_simulation(
        system_type="collision",
        parameters={
            "mass1": 1.0,
            "mass2": 1.0,
            "x1_0": -1.5,
            "x2_0": 0.5,
            "v1_0": 5.0,
            "v2_0": 0.0,
            "radius1": 0.25,
            "radius2": 0.25,
            "restitution": 1.0,
        },
        solver_method="rk4",
        time_step=0.002,
        duration=1.0,
        sample_rate=100.0,
    )
    last = res["samples"][-1]
    assert abs(last["v1"] - 0.0) < 1e-4
    assert abs(last["v2"] - 5.0) < 1e-4


def test_7_energy_conservation_20_oscillations():
    """Undamped simple pendulum over 20 oscillations -> relative energy drift < 0.1%."""
    res = run_simulation(
        system_type="simple_pendulum",
        parameters={"mass": 1.0, "length": 1.0, "gravity": 9.81, "initial_angle_deg": 45.0, "damping": 0.0},
        solver_method="rk4",
        time_step=0.002,
        duration=42.0,  # > 20 oscillations
        sample_rate=60.0,
    )
    assert res["diagnostics"]["max_relative_energy_drift"] < 0.001


def test_8_double_pendulum_integrity_and_convergence():
    """Rest equilibrium, finite values, energy conservation, chaos mode, and convergence."""
    eq = run_simulation(
        system_type="double_pendulum",
        parameters={"initial_angle1_deg": 0.0, "initial_angle2_deg": 0.0, "damping1": 0.0, "damping2": 0.0},
        solver_method="rk4",
        time_step=0.002,
        duration=3.0,
        sample_rate=60.0,
    )
    assert max(abs(s["theta1"]) + abs(s["theta2"]) for s in eq["samples"]) < 1e-12

    chaos = run_simulation(
        system_type="double_pendulum",
        parameters={"initial_angle1_deg": 120.0, "initial_angle2_deg": 120.0, "damping1": 0.0, "damping2": 0.0},
        solver_method="rk4",
        time_step=0.001,
        duration=8.0,
        sample_rate=60.0,
        chaos_mode=True,
        chaos_delta_rad=0.001,
    )
    assert chaos["diagnostics"]["nan_detected"] is False
    assert chaos["diagnostics"]["max_relative_energy_drift"] < 0.001
    assert chaos["secondary_samples"] is not None
    assert chaos["divergence"] is not None
    assert max(chaos["divergence"]) > 0.05

    # Convergence: finer dt vs coarse dt compared against adaptive_rk45
    ref = run_simulation(
        system_type="double_pendulum",
        parameters={"initial_angle1_deg": 60.0, "initial_angle2_deg": 30.0},
        solver_method="adaptive_rk45",
        time_step=0.001,
        duration=2.0,
        sample_rate=50.0,
    )
    coarse = run_simulation(
        system_type="double_pendulum",
        parameters={"initial_angle1_deg": 60.0, "initial_angle2_deg": 30.0},
        solver_method="rk4",
        time_step=0.02,
        duration=2.0,
        sample_rate=50.0,
    )
    fine = run_simulation(
        system_type="double_pendulum",
        parameters={"initial_angle1_deg": 60.0, "initial_angle2_deg": 30.0},
        solver_method="rk4",
        time_step=0.002,
        duration=2.0,
        sample_rate=50.0,
    )
    err_coarse = abs(coarse["samples"][-1]["theta1"] - ref["samples"][-1]["theta1"])
    err_fine = abs(fine["samples"][-1]["theta1"] - ref["samples"][-1]["theta1"])
    assert err_fine < err_coarse


def test_invalid_parameters_rejected():
    with pytest.raises(ValueError):
        run_simulation("simple_pendulum", {"mass": 0.0})
    with pytest.raises(ValueError):
        run_simulation("simple_pendulum", {"length": -1.0})
    with pytest.raises(ValueError):
        run_simulation("spring_mass", {"spring_constant": -5.0})
    with pytest.raises(ValueError):
        run_simulation("collision", {"restitution": 1.5})
    with pytest.raises(ValueError):
        run_simulation("pulley", {"mass1": -2.0})
