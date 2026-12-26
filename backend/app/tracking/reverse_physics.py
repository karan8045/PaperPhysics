"""Reverse physics parameter estimation via nonlinear least-squares curve fitting."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
from scipy.optimize import curve_fit

from app.physics.validation.checks import ensure_finite_array


def _r_squared(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if ss_tot <= 1e-18:
        return 1.0 if ss_res <= 1e-18 else 0.0
    r2 = 1.0 - ss_res / ss_tot
    return float(r2) if math.isfinite(r2) else 0.0


def _safe_std_errors(pcov: np.ndarray, n_params: int) -> list[float]:
    if pcov.shape != (n_params, n_params) or not np.all(np.isfinite(pcov)):
        return [0.0] * n_params
    diag = np.diag(pcov)
    errs: list[float] = []
    for d in diag:
        val = float(math.sqrt(d)) if (math.isfinite(d) and d >= 0.0) else 0.0
        errs.append(val)
    return errs


def _estimate_dominant_frequency(t: np.ndarray, y: np.ndarray) -> float:
    """Estimate dominant angular frequency (rad/s) via FFT peak on uniformized signal."""
    dt = float(np.median(np.diff(t)))
    if dt <= 0.0 or t.size < 8:
        return 1.0
    y_centered = y - np.mean(y)
    freqs = np.fft.rfftfreq(y_centered.size, d=dt)
    amps = np.abs(np.fft.rfft(y_centered))
    if amps.size <= 1:
        return 1.0
    amps[0] = 0.0
    peak_idx = int(np.argmax(amps))
    f_peak = float(freqs[peak_idx])
    return max(2.0 * math.pi * f_peak, 0.1)


def _fit_free_fall(
    t: np.ndarray,
    y: np.ndarray,
    known: dict[str, float],
) -> dict[str, Any]:
    """Fit y(t) = y0 + v0*t - 0.5*g*t^2 to estimate gravity g, y0, v0."""
    warnings: list[str] = []
    poly = np.polyfit(t, y, deg=2)
    g_init = max(0.1, float(-2.0 * poly[0]))
    v0_init = float(poly[1])
    y0_init = float(poly[2])

    def model(ti: np.ndarray, g: float, y0: float, v0: float) -> np.ndarray:
        return y0 + v0 * ti - 0.5 * g * ti * ti

    popt, pcov = curve_fit(
        model,
        t,
        y,
        p0=[g_init, y0_init, v0_init],
        bounds=([0.01, -np.inf, -np.inf], [100.0, np.inf, np.inf]),
        maxfev=10_000,
    )
    errs = _safe_std_errors(pcov, 3)
    pred = model(t, *popt)
    residuals = y - pred
    r2 = _r_squared(y, pred)
    if errs[0] > 0.2 * popt[0]:
        warnings.append("High uncertainty in estimated gravity g; collect longer free-fall data or reduce noise.")
    if t[-1] - t[0] < 0.2:
        warnings.append("Short observation window (<0.2 s) reduces identifiability of g vs v0.")

    return {
        "system_type": "free_fall",
        "fitted_parameters": {
            "gravity": float(popt[0]),
            "initial_height": float(popt[1]),
            "initial_velocity": float(popt[2]),
        },
        "uncertainties": {
            "gravity": errs[0],
            "initial_height": errs[1],
            "initial_velocity": errs[2],
        },
        "predicted": [float(v) for v in pred],
        "residuals": [float(v) for v in residuals],
        "r_squared": r2,
        "rmse": float(math.sqrt(float(np.mean(residuals ** 2)))),
        "warnings": warnings,
        "experimental": True,
    }


def _fit_simple_pendulum(
    t: np.ndarray,
    theta: np.ndarray,
    known: dict[str, float],
) -> dict[str, Any]:
    """Fit damped small-angle pendulum waveform theta(t) = A*exp(-gamma*t)*cos(wd*t + phi) to estimate L and b."""
    warnings: list[str] = [
        "Waveform fit uses the small-angle linear approximation; large amplitudes (>25°) slightly bias L upward."
    ]
    g = float(known.get("gravity", 9.81))
    m = float(known.get("mass", 1.0))
    if g <= 0.0 or m <= 0.0:
        raise ValueError("Known parameters 'gravity' and 'mass' must be strictly positive.")
    if "gravity" not in known:
        warnings.append("Gravity g not provided; assumed g = 9.81 m/s². Note L and g are coupled via ω = √(g/L).")

    amp_init = max(float(np.max(np.abs(theta - np.mean(theta)))), 1e-3)
    wd_init = _estimate_dominant_frequency(t, theta)
    # Initial phase estimate from first sample.
    ratio = float(np.clip((theta[0] - np.mean(theta)) / amp_init, -1.0, 1.0))
    phi_init = math.acos(ratio)

    def model(ti: np.ndarray, amp: float, gamma: float, wd: float, phi: float) -> np.ndarray:
        return amp * np.exp(-gamma * ti) * np.cos(wd * ti + phi)

    popt, pcov = curve_fit(
        model,
        t,
        theta,
        p0=[amp_init, 0.02, wd_init, phi_init],
        bounds=([0.0, 0.0, 0.05, -2.0 * math.pi], [10.0 * amp_init + 1.0, 10.0, 100.0, 2.0 * math.pi]),
        maxfev=20_000,
    )
    errs = _safe_std_errors(pcov, 4)
    pred = model(t, *popt)
    residuals = theta - pred
    r2 = _r_squared(theta, pred)

    amp_fit, gamma_fit, wd_fit, phi_fit = (float(popt[0]), float(popt[1]), float(popt[2]), float(popt[3]))
    w0_sq = wd_fit * wd_fit + gamma_fit * gamma_fit
    L_fit = g / max(w0_sq, 1e-9)
    # Error propagation for L = g / (wd^2 + gamma^2)
    dL_dwd = -2.0 * g * wd_fit / max(w0_sq * w0_sq, 1e-12)
    dL_dgamma = -2.0 * g * gamma_fit / max(w0_sq * w0_sq, 1e-12)
    L_err = math.sqrt((dL_dwd * errs[2]) ** 2 + (dL_dgamma * errs[1]) ** 2)

    # b = 2 * m * L^2 * gamma
    b_fit = 2.0 * m * L_fit * L_fit * gamma_fit
    b_err = 2.0 * m * L_fit * L_fit * errs[1]

    if "mass" not in known and b_fit > 1e-4:
        warnings.append("Mass m not provided; damping b assumes m = 1.0 kg.")
    if float(np.max(np.abs(theta))) > math.radians(25.0):
        warnings.append("Amplitude exceeds 25°: nonlinear period lengthening introduces slight bias in estimated L.")

    return {
        "system_type": "simple_pendulum",
        "fitted_parameters": {
            "length": float(L_fit),
            "damping": float(b_fit),
            "omega_d": wd_fit,
            "gamma": gamma_fit,
            "amplitude": amp_fit,
            "phase_rad": phi_fit,
        },
        "uncertainties": {
            "length": float(L_err),
            "damping": float(b_err),
            "omega_d": errs[2],
            "gamma": errs[1],
            "amplitude": errs[0],
            "phase_rad": errs[3],
        },
        "predicted": [float(v) for v in pred],
        "residuals": [float(v) for v in residuals],
        "r_squared": r2,
        "rmse": float(math.sqrt(float(np.mean(residuals ** 2)))),
        "warnings": warnings,
        "experimental": True,
    }


def _fit_spring_mass(
    t: np.ndarray,
    x: np.ndarray,
    known: dict[str, float],
) -> dict[str, Any]:
    """Fit underdamped spring-mass response x(t) = A*exp(-gamma*t)*cos(wd*t + phi) to infer k and c given m."""
    warnings: list[str] = []
    if "mass" not in known:
        warnings.append("Mass m not provided; assumed m = 1.0 kg (k/m and c/m are uniquely identifiable).")
    m = float(known.get("mass", 1.0))
    if m <= 0.0:
        raise ValueError("Known parameter 'mass' must be strictly positive.")

    amp_init = max(float(np.max(np.abs(x - np.mean(x)))), 1e-3)
    wd_init = _estimate_dominant_frequency(t, x)
    ratio = float(np.clip((x[0] - np.mean(x)) / amp_init, -1.0, 1.0))
    phi_init = math.acos(ratio)

    def model(ti: np.ndarray, amp: float, gamma: float, wd: float, phi: float) -> np.ndarray:
        return amp * np.exp(-gamma * ti) * np.cos(wd * ti + phi)

    popt, pcov = curve_fit(
        model,
        t,
        x,
        p0=[amp_init, 0.05, wd_init, phi_init],
        bounds=([0.0, 0.0, 0.05, -2.0 * math.pi], [10.0 * amp_init + 1.0, 20.0, 200.0, 2.0 * math.pi]),
        maxfev=20_000,
    )
    errs = _safe_std_errors(pcov, 4)
    pred = model(t, *popt)
    residuals = x - pred
    r2 = _r_squared(x, pred)

    amp_fit, gamma_fit, wd_fit, phi_fit = (float(popt[0]), float(popt[1]), float(popt[2]), float(popt[3]))
    k_fit = m * (wd_fit * wd_fit + gamma_fit * gamma_fit)
    c_fit = 2.0 * m * gamma_fit
    dk_dwd = 2.0 * m * wd_fit
    dk_dgamma = 2.0 * m * gamma_fit
    k_err = math.sqrt((dk_dwd * errs[2]) ** 2 + (dk_dgamma * errs[1]) ** 2)
    c_err = 2.0 * m * errs[1]

    if r2 < 0.8:
        warnings.append("Low fit R²; data may be overdamped, driven, or heavily noisy.")

    return {
        "system_type": "spring_mass",
        "fitted_parameters": {
            "spring_constant": float(k_fit),
            "damping": float(c_fit),
            "omega_d": wd_fit,
            "gamma": gamma_fit,
            "amplitude": amp_fit,
            "phase_rad": phi_fit,
        },
        "uncertainties": {
            "spring_constant": float(k_err),
            "damping": float(c_err),
            "omega_d": errs[2],
            "gamma": errs[1],
            "amplitude": errs[0],
            "phase_rad": errs[3],
        },
        "predicted": [float(v) for v in pred],
        "residuals": [float(v) for v in residuals],
        "r_squared": r2,
        "rmse": float(math.sqrt(float(np.mean(residuals ** 2)))),
        "warnings": warnings,
        "experimental": True,
    }


def _fit_projectile(
    t: np.ndarray,
    y_obs: np.ndarray,
    x_obs: np.ndarray | None,
    known: dict[str, float],
) -> dict[str, Any]:
    """Fit ballistic projectile trajectory (vacuum model) to infer v0, angle, and optionally g."""
    warnings: list[str] = ["Fits assume negligible air resistance (vacuum parabolic trajectory)."]
    g_known = known.get("gravity", None)

    if x_obs is None:
        # 1D vertical observations y(t) only: v0_y, y0, and g (or fixed g).
        warnings.append(
            "Only vertical observations y(t) supplied; horizontal speed v0x and launch angle are unidentifiable without x(t)."
        )
        poly = np.polyfit(t, y_obs, deg=2)
        if g_known is not None:
            g_val = float(g_known)
            if g_val <= 0.0:
                raise ValueError("Known 'gravity' must be strictly positive.")

            def model_1d_fixed_g(ti: np.ndarray, y0: float, vy0: float) -> np.ndarray:
                return y0 + vy0 * ti - 0.5 * g_val * ti * ti

            popt, pcov = curve_fit(model_1d_fixed_g, t, y_obs, p0=[float(poly[2]), float(poly[1])])
            errs = _safe_std_errors(pcov, 2)
            pred = model_1d_fixed_g(t, *popt)
            res = y_obs - pred
            return {
                "system_type": "projectile",
                "fitted_parameters": {"initial_height": float(popt[0]), "initial_vy": float(popt[1]), "gravity": g_val},
                "uncertainties": {"initial_height": errs[0], "initial_vy": errs[1], "gravity": 0.0},
                "predicted": [float(v) for v in pred],
                "residuals": [float(v) for v in res],
                "r_squared": _r_squared(y_obs, pred),
                "rmse": float(math.sqrt(float(np.mean(res ** 2)))),
                "warnings": warnings,
                "experimental": True,
            }

        return _fit_free_fall(t, y_obs, known) | {"system_type": "projectile", "warnings": warnings}

    # Joint 2D fit using both x(t) and y(t)!
    x_arr = ensure_finite_array(x_obs, "secondary_observations")
    if x_arr.size != t.size:
        raise ValueError("secondary_observations (x) must match length of times and observations (y).")

    t_stack = np.concatenate([t, t])
    obs_stack = np.concatenate([x_arr, y_obs])
    px = np.polyfit(t, x_arr, deg=1)
    py = np.polyfit(t, y_obs, deg=2)
    vx0_init = float(px[0])
    vy0_init = float(py[1])
    v0_init = max(math.hypot(vx0_init, vy0_init), 0.1)
    ang_init = math.atan2(vy0_init, vx0_init)
    y0_init = float(py[2])
    g_init = float(g_known) if g_known is not None else max(0.1, float(-2.0 * py[0]))

    def model_2d(ti_stack: np.ndarray, v0: float, angle_rad: float, y0: float, g: float) -> np.ndarray:
        n = ti_stack.size // 2
        tx = ti_stack[:n]
        ty = ti_stack[n:]
        vx = v0 * math.cos(angle_rad)
        vy = v0 * math.sin(angle_rad)
        return np.concatenate([x_arr[0] + vx * tx, y0 + vy * ty - 0.5 * g * ty * ty])

    if g_known is not None:
        g_val = float(g_known)
        if g_val <= 0.0:
            raise ValueError("Known 'gravity' must be strictly positive.")

        def model_2d_fixed_g(ti_stack: np.ndarray, v0: float, angle_rad: float, y0: float) -> np.ndarray:
            return model_2d(ti_stack, v0, angle_rad, y0, g_val)

        popt, pcov = curve_fit(
            model_2d_fixed_g,
            t_stack,
            obs_stack,
            p0=[v0_init, ang_init, y0_init],
            bounds=([0.0, -math.pi / 2.0, -np.inf], [500.0, math.pi / 2.0, np.inf]),
            maxfev=15_000,
        )
        errs = _safe_std_errors(pcov, 3)
        pred_stack = model_2d_fixed_g(t_stack, *popt)
        v0_fit, ang_fit, y0_fit = float(popt[0]), float(popt[1]), float(popt[2])
        g_fit, g_err = g_val, 0.0
    else:
        popt, pcov = curve_fit(
            model_2d,
            t_stack,
            obs_stack,
            p0=[v0_init, ang_init, y0_init, g_init],
            bounds=([0.0, -math.pi / 2.0, -np.inf, 0.01], [500.0, math.pi / 2.0, np.inf, 100.0]),
            maxfev=15_000,
        )
        errs = _safe_std_errors(pcov, 4)
        pred_stack = model_2d(t_stack, *popt)
        v0_fit, ang_fit, y0_fit, g_fit = float(popt[0]), float(popt[1]), float(popt[2]), float(popt[3])
        g_err = errs[3]

    residuals = obs_stack - pred_stack
    n = t.size
    return {
        "system_type": "projectile",
        "fitted_parameters": {
            "initial_velocity": v0_fit,
            "launch_angle_rad": ang_fit,
            "launch_angle_deg": math.degrees(ang_fit),
            "initial_height": y0_fit,
            "gravity": g_fit,
        },
        "uncertainties": {
            "initial_velocity": errs[0],
            "launch_angle_rad": errs[1],
            "launch_angle_deg": math.degrees(errs[1]),
            "initial_height": errs[2],
            "gravity": g_err,
        },
        "predicted": [float(v) for v in pred_stack[n:]],
        "predicted_x": [float(v) for v in pred_stack[:n]],
        "residuals": [float(v) for v in residuals[n:]],
        "r_squared": _r_squared(obs_stack, pred_stack),
        "rmse": float(math.sqrt(float(np.mean(residuals ** 2)))),
        "warnings": warnings,
        "experimental": True,
    }


def fit_reverse_physics(
    system_type: str,
    times: Sequence[float] | np.ndarray,
    observations: Sequence[float] | np.ndarray,
    known_parameters: dict[str, float] | None = None,
    secondary_observations: Sequence[float] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Fit physical parameters from observed trajectory data using scipy.optimize.curve_fit."""
    t = ensure_finite_array(times, "times")
    obs = ensure_finite_array(observations, "observations")
    if t.size != obs.size:
        raise ValueError(f"times length ({t.size}) must match observations length ({obs.size}).")
    if t.size < 5:
        raise ValueError("At least 5 observations are required for reliable curve fitting.")
    if np.any(np.diff(t) <= 0.0):
        raise ValueError("times must be strictly increasing.")

    known = dict(known_parameters or {})
    if system_type == "free_fall":
        return _fit_free_fall(t, obs, known)
    if system_type == "simple_pendulum":
        return _fit_simple_pendulum(t, obs, known)
    if system_type == "spring_mass":
        return _fit_spring_mass(t, obs, known)
    if system_type == "projectile":
        x_obs = np.asarray(secondary_observations, dtype=np.float64) if secondary_observations is not None else None
        return _fit_projectile(t, obs, x_obs, known)
    raise ValueError(
        f"Unsupported reverse-physics system_type {system_type!r}. "
        "Supported: ['free_fall', 'simple_pendulum', 'spring_mass', 'projectile']."
    )
