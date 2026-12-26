"""Numerical ODE integrators with immediate NaN/Inf detection."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
from scipy.integrate import solve_ivp

RHSFunc = Callable[[float, np.ndarray], np.ndarray]
EventFunc = Callable[[float, np.ndarray], float]

SUPPORTED_SOLVERS: tuple[str, ...] = (
    "explicit_euler",
    "semi_implicit_euler",
    "rk4",
    "velocity_verlet",
    "adaptive_rk45",
)


class SimulationNumericalError(RuntimeError):
    """Raised when numerical integration produces NaN, Inf, or invalid state."""


@dataclass
class IntegrationResult:
    """Result container returned by `integrate`."""

    t: np.ndarray
    y: np.ndarray  # shape: (n_samples, n_state)
    steps_taken: int
    terminated_early: bool = False
    t_events: list[np.ndarray] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _check_finite_state(state: np.ndarray, t: float, method: str) -> np.ndarray:
    if not np.all(np.isfinite(state)):
        raise SimulationNumericalError(
            f"Numerical instability detected ({method}) at t={t:.6g}: state contains NaN or Inf."
        )
    if np.any(np.abs(state) > 1e150):
        raise SimulationNumericalError(
            f"Numerical overflow risk detected ({method}) at t={t:.6g}: state magnitude exceeded 1e150."
        )
    return state


def _validate_method(method: str) -> str:
    if method not in SUPPORTED_SOLVERS:
        raise ValueError(
            f"Unknown solver method {method!r}. Supported methods: {list(SUPPORTED_SOLVERS)}."
        )
    return method


def step_once(
    rhs: RHSFunc,
    state: np.ndarray,
    t: float,
    dt: float,
    method: str = "rk4",
) -> np.ndarray:
    """Advance an ODE state by a single time step `dt` using the requested solver."""
    _validate_method(method)
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError(f"Time step 'dt' must be strictly positive and finite, got {dt}.")

    y = _check_finite_state(np.asarray(state, dtype=np.float64).copy(), t, method)
    n = y.size

    if method == "explicit_euler":
        k1 = np.asarray(rhs(t, y), dtype=np.float64)
        _check_finite_state(k1, t, method)
        return _check_finite_state(y + dt * k1, t + dt, method)

    if method == "semi_implicit_euler":
        if n < 2 or n % 2 != 0:
            k1 = np.asarray(rhs(t, y), dtype=np.float64)
            _check_finite_state(k1, t, method)
            return _check_finite_state(y + dt * k1, t + dt, method)
        half = n // 2
        deriv = np.asarray(rhs(t, y), dtype=np.float64)
        _check_finite_state(deriv, t, method)
        y_next = y.copy()
        y_next[half:] = y[half:] + dt * deriv[half:]
        deriv2 = np.asarray(rhs(t + dt, y_next), dtype=np.float64)
        _check_finite_state(deriv2, t + dt, method)
        y_next[:half] = y[:half] + dt * deriv2[:half]
        return _check_finite_state(y_next, t + dt, method)

    if method == "rk4":
        k1 = np.asarray(rhs(t, y), dtype=np.float64)
        _check_finite_state(k1, t, method)
        k2 = np.asarray(rhs(t + 0.5 * dt, y + 0.5 * dt * k1), dtype=np.float64)
        _check_finite_state(k2, t + 0.5 * dt, method)
        k3 = np.asarray(rhs(t + 0.5 * dt, y + 0.5 * dt * k2), dtype=np.float64)
        _check_finite_state(k3, t + 0.5 * dt, method)
        k4 = np.asarray(rhs(t + dt, y + dt * k3), dtype=np.float64)
        _check_finite_state(k4, t + dt, method)
        y_next = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return _check_finite_state(y_next, t + dt, method)

    if method == "velocity_verlet":
        if n < 2 or n % 2 != 0:
            return step_once(rhs, y, t, dt, method="rk4")
        half = n // 2
        q = y[:half]
        v = y[half:]
        deriv0 = np.asarray(rhs(t, y), dtype=np.float64)
        _check_finite_state(deriv0, t, method)
        a0 = deriv0[half:]
        v_half = v + 0.5 * dt * a0
        q_next = q + dt * v_half
        y_mid = np.concatenate([q_next, v_half])
        _check_finite_state(y_mid, t + dt, method)
        deriv1 = np.asarray(rhs(t + dt, y_mid), dtype=np.float64)
        _check_finite_state(deriv1, t + dt, method)
        a1 = deriv1[half:]
        v_next = v_half + 0.5 * dt * a1
        return _check_finite_state(np.concatenate([q_next, v_next]), t + dt, method)

    # adaptive_rk45 single step
    sol = solve_ivp(
        fun=rhs,
        t_span=(t, t + dt),
        y0=y,
        method="RK45",
        t_eval=[t + dt],
        rtol=1e-9,
        atol=1e-11,
    )
    if not sol.success or sol.y.shape[1] == 0:
        raise SimulationNumericalError(
            f"adaptive_rk45 failed at t={t:.6g}: {sol.message}"
        )
    return _check_finite_state(sol.y[:, -1].copy(), t + dt, method)


def _hermite_interp(
    y0: np.ndarray,
    f0: np.ndarray,
    y1: np.ndarray,
    f1: np.ndarray,
    dt: float,
    alpha: float,
) -> np.ndarray:
    """Cubic Hermite interpolation on [0, 1] (O(dt^4) accurate for smooth ODE trajectories)."""
    a = float(np.clip(alpha, 0.0, 1.0))
    a2 = a * a
    a3 = a2 * a
    h00 = 2.0 * a3 - 3.0 * a2 + 1.0
    h10 = a3 - 2.0 * a2 + a
    h01 = -2.0 * a3 + 3.0 * a2
    h11 = a3 - a2
    return h00 * y0 + h10 * dt * f0 + h01 * y1 + h11 * dt * f1


def _check_event_crossing(
    event: EventFunc,
    t0: float,
    y0: np.ndarray,
    t1: float,
    y1: np.ndarray,
    rhs: RHSFunc,
    method: str,
) -> tuple[bool, float, np.ndarray]:
    """Detect whether an event function crosses zero in (t0, t1] and refine the crossing."""
    direction = getattr(event, "direction", 0)
    g0 = float(event(t0, y0))
    g1 = float(event(t1, y1))
    if not (np.isfinite(g0) and np.isfinite(g1)):
        return False, t1, y1

    crossed = False
    if g0 > 0.0 and g1 <= 0.0 and direction <= 0:
        crossed = True
    elif g0 < 0.0 and g1 >= 0.0 and direction >= 0:
        crossed = True

    if not crossed:
        return False, t1, y1

    # Bisection refinement on the sub-step for accurate event localization.
    lo_t, lo_y, lo_g = t0, y0, g0
    hi_t, hi_y, hi_g = t1, y1, g1
    for _ in range(18):
        if hi_t - lo_t <= 1e-12:
            break
        mid_t = 0.5 * (lo_t + hi_t)
        mid_y = step_once(rhs, lo_y, lo_t, mid_t - lo_t, method=method)
        mid_g = float(event(mid_t, mid_y))
        if abs(mid_g) <= 1e-12:
            return True, mid_t, mid_y
        if (lo_g > 0.0 and mid_g <= 0.0) or (lo_g < 0.0 and mid_g >= 0.0):
            hi_t, hi_y, hi_g = mid_t, mid_y, mid_g
        else:
            lo_t, lo_y, lo_g = mid_t, mid_y, mid_g
    # Final linear interpolation for sub-tolerance precision.
    denom = hi_g - lo_g
    frac = (-lo_g / denom) if abs(denom) > 1e-15 else 1.0
    frac = float(np.clip(frac, 0.0, 1.0))
    t_cross = lo_t + frac * (hi_t - lo_t)
    y_cross = lo_y + frac * (hi_y - lo_y)
    return True, t_cross, _check_finite_state(y_cross, t_cross, method)


def integrate(
    rhs: RHSFunc,
    state0: np.ndarray | Sequence[float],
    t_span: tuple[float, float],
    dt: float = 0.002,
    method: str = "rk4",
    events: Sequence[EventFunc] | None = None,
    t_eval: Sequence[float] | np.ndarray | None = None,
    max_steps: int = 500_000,
) -> IntegrationResult:
    """Integrate an ODE system over `t_span = (t0, t1)` with unified solver interface."""
    _validate_method(method)
    t0, t1 = float(t_span[0]), float(t_span[1])
    if not (np.isfinite(t0) and np.isfinite(t1)) or t1 < t0:
        raise ValueError(f"Invalid t_span {t_span!r}: expected finite (t0, t1) with t1 >= t0.")
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError(f"Time step 'dt' must be strictly positive and finite, got {dt}.")

    y0 = _check_finite_state(np.asarray(state0, dtype=np.float64).copy(), t0, method)
    event_list = list(events) if events else []
    warnings: list[str] = []

    if t1 == t0:
        return IntegrationResult(
            t=np.array([t0], dtype=np.float64),
            y=y0.reshape(1, -1),
            steps_taken=0,
            terminated_early=False,
            t_events=[np.array([], dtype=np.float64) for _ in event_list],
            warnings=warnings,
        )

    if method == "adaptive_rk45":
        eval_arr = np.asarray(t_eval, dtype=np.float64) if t_eval is not None else None
        max_step = max(dt, (t1 - t0) / 200.0)
        # Keep tight step cap when dt is explicitly small relative to duration.
        if (t1 - t0) / dt <= 20_000:
            max_step = min(max_step, max(dt * 10.0, (t1 - t0) / 500.0))

        sol = solve_ivp(
            fun=rhs,
            t_span=(t0, t1),
            y0=y0,
            method="RK45",
            t_eval=eval_arr,
            events=event_list if event_list else None,
            rtol=1e-9,
            atol=1e-11,
            max_step=max_step,
        )
        if not sol.success:
            raise SimulationNumericalError(f"adaptive_rk45 integration failed: {sol.message}")

        t_out = np.asarray(sol.t, dtype=np.float64)
        y_out = np.asarray(sol.y.T, dtype=np.float64)
        terminated = bool(sol.status == 1)
        t_events = (
            [np.asarray(ev, dtype=np.float64) for ev in sol.t_events]
            if sol.t_events is not None
            else [np.array([], dtype=np.float64) for _ in event_list]
        )
        if terminated and event_list and sol.t_events is not None:
            # Append the exact terminal event state if t_eval skipped it.
            terminal_times = [
                float(ev[0])
                for ev, fn in zip(sol.t_events, event_list)
                if getattr(fn, "terminal", False) and len(ev) > 0
            ]
            if terminal_times:
                t_term = min(terminal_times)
                if t_out.size == 0 or abs(t_out[-1] - t_term) > 1e-12:
                    term_idx = [
                        i
                        for i, (ev, fn) in enumerate(zip(sol.t_events, event_list))
                        if getattr(fn, "terminal", False) and len(ev) > 0 and abs(float(ev[0]) - t_term) <= 1e-12
                    ][0]
                    y_term = np.asarray(sol.y_events[term_idx][0], dtype=np.float64)
                    t_out = np.append(t_out, t_term)
                    y_out = np.vstack([y_out, y_term])

        if not np.all(np.isfinite(y_out)):
            raise SimulationNumericalError("adaptive_rk45 produced NaN or Inf values.")

        return IntegrationResult(
            t=t_out,
            y=y_out,
            steps_taken=int(sol.nfev),
            terminated_early=terminated,
            t_events=t_events,
            warnings=warnings,
        )

    # Fixed-step solvers
    duration = t1 - t0
    est_steps = int(np.ceil(duration / dt))
    if est_steps > max_steps:
        new_dt = duration / max_steps
        warnings.append(
            f"Requested time step {dt:g} s exceeds max_steps ({max_steps}); adjusted to {new_dt:g} s."
        )
        dt = new_dt

    eval_arr = np.asarray(t_eval, dtype=np.float64) if t_eval is not None else None
    if eval_arr is not None:
        eval_arr = eval_arr[(eval_arr >= t0 - 1e-12) & (eval_arr <= t1 + 1e-12)]

    t_recorded: list[float] = []
    y_recorded: list[np.ndarray] = []
    event_times: list[list[float]] = [[] for _ in event_list]

    curr_t = t0
    curr_y = y0.copy()
    steps = 0
    terminated = False
    eval_idx = 0

    if eval_arr is None:
        t_recorded.append(curr_t)
        y_recorded.append(curr_y.copy())
    else:
        while eval_idx < eval_arr.size and eval_arr[eval_idx] <= curr_t + 1e-12:
            t_recorded.append(float(eval_arr[eval_idx]))
            y_recorded.append(curr_y.copy())
            eval_idx += 1

    while curr_t < t1 - 1e-15:
        step_dt = min(dt, t1 - curr_t)
        next_t = curr_t + step_dt
        if next_t > t1:
            next_t = t1
            step_dt = t1 - curr_t

        next_y = step_once(rhs, curr_y, curr_t, step_dt, method=method)
        steps += 1

        # Check events on [curr_t, next_t].
        earliest_term: tuple[float, np.ndarray, int] | None = None
        for idx, ev in enumerate(event_list):
            crossed, t_ev, y_ev = _check_event_crossing(ev, curr_t, curr_y, next_t, next_y, rhs, method)
            if crossed:
                event_times[idx].append(t_ev)
                if getattr(ev, "terminal", False):
                    if earliest_term is None or t_ev < earliest_term[0]:
                        earliest_term = (t_ev, y_ev, idx)

        if earliest_term is not None:
            t_ev, y_ev, _ = earliest_term
            if eval_arr is not None:
                if eval_idx < eval_arr.size and eval_arr[eval_idx] < t_ev - 1e-12:
                    ev_dt = max(t_ev - curr_t, 1e-15)
                    f0 = np.asarray(rhs(curr_t, curr_y), dtype=np.float64)
                    f1 = np.asarray(rhs(t_ev, y_ev), dtype=np.float64)
                    while eval_idx < eval_arr.size and eval_arr[eval_idx] < t_ev - 1e-12:
                        alpha = (eval_arr[eval_idx] - curr_t) / ev_dt
                        t_recorded.append(float(eval_arr[eval_idx]))
                        y_recorded.append(_hermite_interp(curr_y, f0, y_ev, f1, ev_dt, alpha))
                        eval_idx += 1
            t_recorded.append(float(t_ev))
            y_recorded.append(y_ev.copy())
            terminated = True
            break

        if eval_arr is None:
            t_recorded.append(next_t)
            y_recorded.append(next_y.copy())
        else:
            if eval_idx < eval_arr.size and eval_arr[eval_idx] <= next_t + 1e-12:
                f0 = np.asarray(rhs(curr_t, curr_y), dtype=np.float64)
                f1 = np.asarray(rhs(next_t, next_y), dtype=np.float64)
                while eval_idx < eval_arr.size and eval_arr[eval_idx] <= next_t + 1e-12:
                    alpha = (eval_arr[eval_idx] - curr_t) / max(step_dt, 1e-15)
                    t_recorded.append(float(eval_arr[eval_idx]))
                    y_recorded.append(_hermite_interp(curr_y, f0, next_y, f1, step_dt, alpha))
                    eval_idx += 1

        curr_t = next_t
        curr_y = next_y

    return IntegrationResult(
        t=np.asarray(t_recorded, dtype=np.float64),
        y=np.asarray(y_recorded, dtype=np.float64),
        steps_taken=steps,
        terminated_early=terminated,
        t_events=[np.asarray(lst, dtype=np.float64) for lst in event_times],
        warnings=warnings,
    )
