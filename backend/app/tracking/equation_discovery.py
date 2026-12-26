"""Experimental SINDy-style sparse equation discovery via STLSQ."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
from scipy.signal import savgol_filter

from app.physics.validation.checks import ensure_finite_array


def _estimate_derivatives(
    t: np.ndarray,
    x: np.ndarray,
    v_supplied: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Estimate velocity and acceleration from sampled positions."""
    warnings: list[str] = []
    dt_vals = np.diff(t)
    dt_med = float(np.median(dt_vals))
    is_uniform = bool(np.max(np.abs(dt_vals - dt_med)) <= 0.05 * dt_med)

    if v_supplied is not None:
        v = v_supplied.copy()
    elif is_uniform and x.size >= 11:
        win = min(11, x.size if x.size % 2 == 1 else x.size - 1)
        v = savgol_filter(x, window_length=win, polyorder=3, deriv=1, delta=dt_med)
    else:
        v = np.gradient(x, t, edge_order=2 if x.size >= 3 else 1)

    if is_uniform and v.size >= 11:
        win = min(11, v.size if v.size % 2 == 1 else v.size - 1)
        a = savgol_filter(v, window_length=win, polyorder=3, deriv=1, delta=dt_med)
    else:
        a = np.gradient(v, t, edge_order=2 if v.size >= 3 else 1)

    if not is_uniform:
        warnings.append("Non-uniform time sampling detected; numerical derivatives may be less accurate.")
    return v, a, warnings


def _build_library(
    x: np.ndarray,
    v: np.ndarray,
    poly_degree: int,
    include_velocity: bool,
) -> tuple[np.ndarray, list[str]]:
    """Construct polynomial candidate basis matrix Theta(x, v)."""
    cols: list[np.ndarray] = [np.ones_like(x)]
    names: list[str] = ["1"]

    for deg in range(1, poly_degree + 1):
        if not include_velocity:
            cols.append(x ** deg)
            names.append("x" if deg == 1 else f"x^{deg}")
        else:
            for p_v in range(deg + 1):
                p_x = deg - p_v
                term = (x ** p_x) * (v ** p_v)
                cols.append(term)
                parts: list[str] = []
                if p_x == 1:
                    parts.append("x")
                elif p_x > 1:
                    parts.append(f"x^{p_x}")
                if p_v == 1:
                    parts.append("v")
                elif p_v > 1:
                    parts.append(f"v^{p_v}")
                names.append("·".join(parts))

    return np.column_stack(cols), names


def _stlsq(
    theta: np.ndarray,
    target: np.ndarray,
    threshold: float,
    max_iter: int = 12,
) -> np.ndarray:
    """Sequentially Thresholded Least Squares (STLSQ) on column-normalized library."""
    n_features = theta.shape[1]
    norms = np.linalg.norm(theta, axis=0)
    norms[norms <= 1e-15] = 1.0
    theta_norm = theta / norms

    coef_norm, _, _, _ = np.linalg.lstsq(theta_norm, target, rcond=None)
    # Threshold relative to max normalized coefficient magnitude for scale invariance.
    target_norm = float(np.linalg.norm(target))
    effective_thresh = threshold * (target_norm if target_norm > 1e-12 else 1.0)
    # Keep minimum floor at raw threshold when target norm is order 1.
    eff = min(effective_thresh, max(threshold, 1e-4 * target_norm))

    active = np.ones(n_features, dtype=bool)
    for _ in range(max_iter):
        small = np.abs(coef_norm) < eff
        new_active = ~small
        if np.array_equal(new_active, active):
            break
        if not np.any(new_active):
            # Preserve largest single term rather than collapsing to empty zero model.
            keep = int(np.argmax(np.abs(coef_norm)))
            new_active[keep] = True
            active = new_active
            coef_norm[:] = 0.0
            c_sub, _, _, _ = np.linalg.lstsq(theta_norm[:, active], target, rcond=None)
            coef_norm[active] = c_sub
            break
        active = new_active
        coef_norm[:] = 0.0
        c_sub, _, _, _ = np.linalg.lstsq(theta_norm[:, active], target, rcond=None)
        coef_norm[active] = c_sub

    # Refit active support on unnormalized library for exact physical coefficients.
    coef = np.zeros(n_features, dtype=np.float64)
    if np.any(active):
        c_raw, _, _, _ = np.linalg.lstsq(theta[:, active], target, rcond=None)
        coef[active] = c_raw
    return coef


def _format_equation(target_label: str, names: list[str], coefs: np.ndarray) -> str:
    parts: list[str] = []
    for name, c in zip(names, coefs):
        if abs(c) <= 1e-9:
            continue
        sign = "-" if c < 0.0 else "+"
        mag = abs(float(c))
        if name == "1":
            term_str = f"{mag:.4g}"
        else:
            term_str = f"{mag:.4g}·{name}"
        if not parts:
            parts.append(f"-{term_str}" if c < 0.0 else term_str)
        else:
            parts.append(f" {sign} {term_str}")
    if not parts:
        return f"{target_label} = 0"
    return f"{target_label} = {''.join(parts)}"


def _evaluate_fit(
    theta: np.ndarray,
    target: np.ndarray,
    coefs: np.ndarray,
    names: list[str],
    target_label: str,
) -> dict[str, Any]:
    pred = theta @ coefs
    residual = target - pred
    mse = float(np.mean(residual ** 2))
    ss_res = float(np.sum(residual ** 2))
    ss_tot = float(np.sum((target - np.mean(target)) ** 2))
    if ss_tot <= 1e-18:
        r2 = 1.0 if ss_res <= 1e-18 else 0.0
    else:
        r2 = float(1.0 - ss_res / ss_tot)
    if not math.isfinite(r2):
        r2 = 0.0

    active_coefs = {
        name: float(c)
        for name, c in zip(names, coefs)
        if abs(c) > 1e-9
    }
    return {
        "target": target_label,
        "equation": _format_equation(target_label, names, coefs),
        "coefficients": active_coefs,
        "r_squared": r2,
        "mse": mse,
        "complexity": len(active_coefs),
        "library_names": names,
    }


def _bic_score(n: int, mse: float, k: int) -> float:
    """Bayesian Information Criterion for parsimonious SINDy model selection."""
    safe_mse = max(mse, 1e-18)
    return n * math.log(safe_mse) + k * math.log(max(n, 2))


def _select_best_poly_stlsq(
    x: np.ndarray,
    v: np.ndarray,
    target: np.ndarray,
    max_degree: int,
    include_velocity: bool,
    threshold: float,
    target_label: str,
) -> dict[str, Any]:
    """Run STLSQ across polynomial degrees 1..max_degree and pick the best parsimonious model."""
    candidates: list[dict[str, Any]] = []
    n = target.size
    for deg in range(1, max_degree + 1):
        theta, names = _build_library(x, v, poly_degree=deg, include_velocity=include_velocity)
        coefs = _stlsq(theta, target, threshold=threshold)
        cand = _evaluate_fit(theta, target, coefs, names, target_label)
        cand["poly_degree"] = deg
        candidates.append(cand)

    best_r2 = max(c["r_squared"] for c in candidates)
    viable = [c for c in candidates if c["r_squared"] >= best_r2 - 1e-3]
    if viable:
        viable.sort(key=lambda c: (c["complexity"], c["poly_degree"], c["mse"]))
        return viable[0]
    candidates.sort(key=lambda c: _bic_score(n, c["mse"], c["complexity"]))
    return candidates[0]


def discover_equation(
    times: Sequence[float] | np.ndarray,
    positions: Sequence[float] | np.ndarray,
    velocities: Sequence[float] | np.ndarray | None = None,
    poly_degree: int = 3,
    sparsity_threshold: float = 0.05,
    system_hint: str | None = None,
) -> dict[str, Any]:
    """Infer candidate sparse differential equation via SINDy-style STLSQ regression."""
    t = ensure_finite_array(times, "times")
    x = ensure_finite_array(positions, "positions")
    if t.size != x.size:
        raise ValueError(f"times length ({t.size}) must match positions length ({x.size}).")
    if t.size < 10:
        raise ValueError("At least 10 samples are required for equation discovery.")
    if np.any(np.diff(t) <= 0.0):
        raise ValueError("times must be strictly increasing.")
    if not (1 <= poly_degree <= 4):
        raise ValueError(f"poly_degree must be between 1 and 4, got {poly_degree}.")
    if not (0.0 < sparsity_threshold <= 1.0):
        raise ValueError(f"sparsity_threshold must lie in (0, 1], got {sparsity_threshold}.")

    v_in = ensure_finite_array(velocities, "velocities") if velocities is not None else None
    if v_in is not None and v_in.size != t.size:
        raise ValueError("velocities length must match times and positions length.")

    v, a, warnings = _estimate_derivatives(t, x, v_in)
    warnings.append(
        "EXPERIMENTAL: SINDy sparse regression is sensitive to measurement noise and derivative amplification."
    )

    # Trim edge samples where numerical differentiation is noisiest.
    trim = 2 if t.size >= 20 else 1
    xs = x[trim:-trim]
    vs = v[trim:-trim]
    acc = a[trim:-trim]

    # Candidate 2nd-order ODE: x'' = f(x, v) with parsimonious degree selection
    cand2 = _select_best_poly_stlsq(
        xs, vs, acc, poly_degree, include_velocity=True, threshold=sparsity_threshold, target_label="x''"
    )

    # Candidate 1st-order ODE: x' = f(x) with parsimonious degree selection
    cand1 = _select_best_poly_stlsq(
        xs, vs, vs, poly_degree, include_velocity=False, threshold=sparsity_threshold, target_label="x'"
    )

    if poly_degree >= 3 and cand2["poly_degree"] == 1:
        warnings.append(
            "Parsimonious model selection chose degree 1 to avoid collinear higher-order terms (e.g., x² + v²/ω² = const)."
        )

    # Choose best candidate (prefer 2nd-order for mechanical systems unless 1st-order is clearly cleaner/better).
    best = cand2 if (cand2["r_squared"] >= cand1["r_squared"] - 0.05 or system_hint in ("spring_mass", "simple_pendulum", "free_fall")) else cand1

    return {
        "experimental": True,
        "equation": best["equation"],
        "target": best["target"],
        "coefficients": best["coefficients"],
        "r_squared": best["r_squared"],
        "mse": best["mse"],
        "complexity": best["complexity"],
        "candidates": [cand2, cand1],
        "warnings": warnings,
    }
