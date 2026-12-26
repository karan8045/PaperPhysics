"""Strict parameter validation and numerical verification utilities."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np


def ensure_finite_scalar(value: Any, name: str) -> float:
    """Convert value to float and ensure it is finite (neither NaN nor Inf)."""
    if isinstance(value, bool):
        raise ValueError(f"Parameter '{name}' must be a finite number, got bool.")
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Parameter '{name}' must be a finite number, got {value!r}.") from exc
    if not math.isfinite(num):
        raise ValueError(f"Parameter '{name}' must be finite, got {value!r}.")
    return num


def ensure_finite_array(values: Any, name: str) -> np.ndarray:
    """Convert values to a 1D float64 NumPy array and verify all entries are finite."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError(f"Array '{name}' must be non-empty and contain only finite values.")
    return arr


def require_finite(params: dict[str, Any], key: str, default: float | None = None) -> float:
    """Validate and return a finite numeric parameter."""
    if key not in params or params[key] is None:
        if default is None:
            raise ValueError(f"Missing required parameter '{key}'.")
        return ensure_finite_scalar(default, key)
    return ensure_finite_scalar(params[key], key)


def require_positive(
    params: dict[str, Any],
    key: str,
    default: float | None = None,
    allow_zero: bool = False,
) -> float:
    """Validate that a parameter is strictly positive (or non-negative when allow_zero=True)."""
    value = require_finite(params, key, default=default)
    if allow_zero:
        if value < 0.0:
            raise ValueError(f"Parameter '{key}' must be non-negative (>= 0), got {value}.")
    else:
        if value <= 0.0:
            raise ValueError(f"Parameter '{key}' must be strictly positive (> 0), got {value}.")
    return value


def require_non_negative(params: dict[str, Any], key: str, default: float | None = None) -> float:
    """Validate that a parameter is >= 0."""
    return require_positive(params, key, default=default, allow_zero=True)


def require_range(
    params: dict[str, Any],
    key: str,
    low: float,
    high: float,
    default: float | None = None,
    inclusive_low: bool = True,
    inclusive_high: bool = True,
) -> float:
    """Validate that a finite numeric parameter lies within [low, high]."""
    value = require_finite(params, key, default=default)
    low_ok = value >= low if inclusive_low else value > low
    high_ok = value <= high if inclusive_high else value < high
    if not (low_ok and high_ok):
        lb = "[" if inclusive_low else "("
        rb = "]" if inclusive_high else ")"
        raise ValueError(f"Parameter '{key}' must lie in {lb}{low}, {high}{rb}, got {value}.")
    return value


def require_choice(
    params: dict[str, Any],
    key: str,
    choices: Sequence[str],
    default: str | None = None,
) -> str:
    """Validate that a string parameter belongs to allowed choices."""
    raw = params.get(key, default)
    if raw is None or not isinstance(raw, str) or raw not in choices:
        raise ValueError(f"Parameter '{key}' must be one of {list(choices)}, got {raw!r}.")
    return raw


def resolve_angle_rad(
    params: dict[str, Any],
    rad_key: str,
    deg_key: str,
    default_deg: float = 0.0,
) -> float:
    """Resolve an angle parameter to radians.

    If `rad_key` (radians) is explicitly provided without `deg_key`, use it directly.
    Otherwise convert `deg_key` (degrees) to radians, falling back to `default_deg`.
    """
    has_rad = rad_key in params and params[rad_key] is not None
    has_deg = deg_key in params and params[deg_key] is not None
    if has_rad and not has_deg:
        return ensure_finite_scalar(params[rad_key], rad_key)
    if has_deg:
        return math.radians(ensure_finite_scalar(params[deg_key], deg_key))
    return math.radians(ensure_finite_scalar(default_deg, deg_key))


def estimate_oscillation_period(
    times: Sequence[float] | np.ndarray,
    signal: Sequence[float] | np.ndarray,
    reference: float | None = None,
) -> float | None:
    """Estimate oscillation period via linearly interpolated upward zero-crossings.

    Returns None when fewer than two upward crossings exist or the signal is flat.
    """
    t = np.asarray(times, dtype=np.float64)
    y = np.asarray(signal, dtype=np.float64)
    if t.size < 4 or y.size != t.size:
        return None
    if not (np.all(np.isfinite(t)) and np.all(np.isfinite(y))):
        return None

    amp = float(np.max(y) - np.min(y))
    if amp < 1e-12:
        return None

    if reference is None:
        mean_val = float(np.mean(y))
        ref = 0.0 if abs(mean_val) < 0.25 * amp and np.min(y) < 0.0 < np.max(y) else mean_val
    else:
        ref = float(reference)

    shifted = y - ref
    crossings: list[float] = []
    for i in range(shifted.size - 1):
        y0 = shifted[i]
        y1 = shifted[i + 1]
        if y0 <= 0.0 < y1:
            denom = y1 - y0
            if denom > 0.0:
                frac = -y0 / denom
                crossings.append(float(t[i] + frac * (t[i + 1] - t[i])))

    if len(crossings) < 2:
        return None

    periods = np.diff(np.asarray(crossings, dtype=np.float64))
    periods = periods[periods > 0.0]
    if periods.size == 0:
        return None
    return float(np.mean(periods))


def compute_energy_drift(energies: Sequence[float] | np.ndarray) -> float:
    """Compute maximum relative energy drift safely, including zero initial energy."""
    arr = np.asarray(energies, dtype=np.float64)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return 0.0
    e0 = float(arr[0])
    max_abs_diff = float(np.max(np.abs(arr - e0)))
    scale = abs(e0)
    if scale < 1e-12:
        max_abs_energy = float(np.max(np.abs(arr)))
        scale = max_abs_energy if max_abs_energy >= 1e-12 else 1.0
    return float(max_abs_diff / scale)


def estimate_lyapunov_exponent(
    times: Sequence[float] | np.ndarray,
    divergence: Sequence[float] | np.ndarray,
    min_ratio: float = 1e-12,
) -> float:
    """Estimate the finite-time maximal Lyapunov exponent from trajectory divergence.

    Fits ln(d(t)) = lambda * t + c over the pre-saturation exponential growth window.
    """
    t = np.asarray(times, dtype=np.float64)
    d = np.asarray(divergence, dtype=np.float64)
    if t.size < 4 or d.size != t.size:
        return 0.0

    valid = np.isfinite(t) & np.isfinite(d) & (d > min_ratio)
    t_v = t[valid]
    d_v = d[valid]
    if t_v.size < 4:
        return 0.0

    d_max = float(np.max(d_v))
    d_init = float(d_v[0])
    if d_max <= d_init * 1.0001:
        return 0.0

    # Restrict to exponential growth region before saturation (<= 80% of peak).
    if d_max > 10.0 * d_init:
        sat_indices = np.where(d_v >= 0.8 * d_max)[0]
        if sat_indices.size > 0 and sat_indices[0] >= 10:
            t_v = t_v[: sat_indices[0]]
            d_v = d_v[: sat_indices[0]]

    if t_v.size < 3 or (t_v[-1] - t_v[0]) <= 1e-12:
        return 0.0

    log_d = np.log(d_v)
    t_mean = float(np.mean(t_v))
    y_mean = float(np.mean(log_d))
    denom = float(np.sum((t_v - t_mean) ** 2))
    if denom <= 1e-18:
        return 0.0
    slope = float(np.sum((t_v - t_mean) * (log_d - y_mean)) / denom)
    return slope if math.isfinite(slope) else 0.0
