"""SymPy-powered symbolic derivations, equations, and dimensional analysis.

Supports all 8 canonical PaperPhysics systems across three pedagogical levels:
``beginner``, ``undergraduate``, and ``advanced``.

All LaTeX outputs are formatted for KaTeX compatibility. No ``eval()``,
``exec()``, or ``sympy.sympify()`` is used on untrusted inputs; optional custom
forcing expressions go through :mod:`app.mathematics.safe_parser`.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Any, Callable

import sympy as sp

from app.mathematics.safe_parser import safe_to_sympy

SUPPORTED_SYSTEMS: tuple[str, ...] = (
    "simple_pendulum",
    "double_pendulum",
    "spring_mass",
    "projectile",
    "inclined_plane",
    "pulley",
    "collision",
    "orbital",
)

SUPPORTED_LEVELS: tuple[str, ...] = ("beginner", "undergraduate", "advanced")

_LEVEL_RANK: dict[str, int] = {
    "beginner": 0,
    "undergraduate": 1,
    "advanced": 2,
}


# ---------------------------------------------------------------------------
# Exact SI Dimensional Algebra (M, L, T)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Dim:
    """Exact rational exponents for SI base dimensions (Mass, Length, Time)."""

    m: Fraction = Fraction(0)
    l: Fraction = Fraction(0)
    t: Fraction = Fraction(0)

    def __mul__(self, other: "Dim") -> "Dim":
        return Dim(self.m + other.m, self.l + other.l, self.t + other.t)

    def __truediv__(self, other: "Dim") -> "Dim":
        return Dim(self.m - other.m, self.l - other.l, self.t - other.t)

    def __pow__(self, exponent: int | float | Fraction) -> "Dim":
        exp = Fraction(exponent).limit_denominator(12)
        return Dim(self.m * exp, self.l * exp, self.t * exp)

    def sqrt(self) -> "Dim":
        return self ** Fraction(1, 2)

    def to_latex(self) -> str:
        parts: list[str] = []
        for sym, exp in (("M", self.m), ("L", self.l), ("T", self.t)):
            if exp == 0:
                continue
            if exp == 1:
                parts.append(sym)
            elif exp.denominator == 1:
                parts.append(f"{sym}^{{{exp.numerator}}}")
            else:
                parts.append(f"{sym}^{{{exp.numerator}/{exp.denominator}}}")
        return r" \cdot ".join(parts) if parts else "1"

    def to_vector(self) -> dict[str, float]:
        return {"M": float(self.m), "L": float(self.l), "T": float(self.t)}


DIM_1 = Dim()
DIM_M = Dim(m=Fraction(1))
DIM_L = Dim(l=Fraction(1))
DIM_T = Dim(t=Fraction(1))
DIM_V = DIM_L / DIM_T
DIM_A = DIM_L / (DIM_T ** 2)
DIM_OMEGA = DIM_1 / DIM_T
DIM_ALPHA = DIM_1 / (DIM_T ** 2)
DIM_FORCE = DIM_M * DIM_A
DIM_ENERGY = DIM_FORCE * DIM_L
DIM_TORQUE = DIM_ENERGY
DIM_MOMENTUM = DIM_M * DIM_V
DIM_INERTIA = DIM_M * (DIM_L ** 2)
DIM_K_SPRING = DIM_FORCE / DIM_L
DIM_C_LINEAR = DIM_FORCE / DIM_V
DIM_B_ANGULAR = DIM_TORQUE / DIM_OMEGA
DIM_G_CONST = (DIM_L ** 3) / (DIM_M * (DIM_T ** 2))
DIM_SPEC_ENERGY = DIM_ENERGY / DIM_M
DIM_SPEC_ANG_MOM = (DIM_L ** 2) / DIM_T


def _make_dim_check(
    equation_label: str,
    equation_latex: str,
    lhs_dim: Dim,
    rhs_dim: Dim,
    terms: list[tuple[str, Dim]],
) -> dict[str, Any]:
    all_consistent = lhs_dim == rhs_dim and all(td == lhs_dim for _, td in terms)
    return {
        "equation_label": equation_label,
        "equation_latex": equation_latex,
        "lhs_dimension": lhs_dim.to_latex(),
        "rhs_dimension": rhs_dim.to_latex(),
        "lhs_vector": lhs_dim.to_vector(),
        "rhs_vector": rhs_dim.to_vector(),
        "consistent": bool(all_consistent),
        "terms": [
            {
                "term": name,
                "dimension": dim.to_latex(),
                "vector": dim.to_vector(),
            }
            for name, dim in terms
        ],
    }


# ---------------------------------------------------------------------------
# Numeric & Formatting Helpers
# ---------------------------------------------------------------------------


def _fmt(val: float, sig: int = 4) -> str:
    """Format a float concisely for KaTeX and prose."""
    if not math.isfinite(val):
        return r"\infty" if val > 0 else (r"-\infty" if val < 0 else r"\text{NaN}")
    if val == 0.0:
        return "0"
    abs_val = abs(val)
    if abs_val >= 1e5 or (0 < abs_val < 1e-3):
        mantissa, exp = f"{val:.{sig - 1}e}".split("e")
        return rf"{mantissa} \times 10^{{{int(exp)}}}"
    return f"{val:.{sig}g}"


def _fmt_plain(val: float, sig: int = 4) -> str:
    if not math.isfinite(val):
        return "inf" if val > 0 else ("-inf" if val < 0 else "NaN")
    if val == 0.0:
        return "0"
    abs_val = abs(val)
    if abs_val >= 1e5 or (0 < abs_val < 1e-3):
        return f"{val:.{sig - 1}e}"
    return f"{val:.{sig}g}"


def _ellipk(m: float) -> float:
    """Complete elliptic integral of the first kind K(m) via the AGM.

    Parametrized with ``m = k**2 = sin(theta0/2)**2`` in ``[0, 1)``.
    """
    if m < 0.0:
        raise ValueError("Elliptic parameter m must be non-negative.")
    if m == 0.0:
        return math.pi / 2.0
    if m >= 1.0:
        return math.inf
    a = 1.0
    b = math.sqrt(1.0 - m)
    for _ in range(40):
        a_next = 0.5 * (a + b)
        b_next = math.sqrt(a * b)
        if abs(a_next - b_next) <= 1e-15 * a_next:
            a = a_next
            break
        a, b = a_next, b_next
    return math.pi / (2.0 * a)


def _get_float(
    params: dict[str, Any],
    keys: tuple[str, ...],
    default: float,
    min_val: float | None = None,
    max_val: float | None = None,
    strictly_positive: bool = False,
) -> float:
    raw: Any = None
    for key in keys:
        if key in params and params[key] is not None:
            raw = params[key]
            break
    if raw is None:
        val = float(default)
    elif isinstance(raw, bool):
        val = float(default)
    else:
        try:
            val = float(raw)
        except (TypeError, ValueError):
            val = float(default)
    if not math.isfinite(val):
        val = float(default)
    if strictly_positive and val <= 0.0:
        val = float(default) if default > 0.0 else 1e-6
    if min_val is not None and val < min_val:
        val = min_val
    if max_val is not None and val > max_val:
        val = max_val
    return val


def _get_angle_rad(
    params: dict[str, Any],
    rad_keys: tuple[str, ...],
    deg_keys: tuple[str, ...],
    default_rad: float,
) -> float:
    for key in rad_keys:
        if key in params and params[key] is not None and not isinstance(params[key], bool):
            try:
                val = float(params[key])
                if math.isfinite(val):
                    return val
            except (TypeError, ValueError):
                pass
    for key in deg_keys:
        if key in params and params[key] is not None and not isinstance(params[key], bool):
            try:
                val = math.radians(float(params[key]))
                if math.isfinite(val):
                    return val
            except (TypeError, ValueError):
                pass
    return float(default_rad)


def _validate_inputs(system_type: str, level: str) -> tuple[str, str]:
    st = (system_type or "").strip().lower()
    lv = (level or "undergraduate").strip().lower()
    if st not in SUPPORTED_SYSTEMS:
        raise ValueError(
            f"Unsupported system_type {system_type!r}. "
            f"Expected one of: {', '.join(SUPPORTED_SYSTEMS)}."
        )
    if lv not in SUPPORTED_LEVELS:
        raise ValueError(
            f"Unsupported explanation level {level!r}. "
            f"Expected one of: {', '.join(SUPPORTED_LEVELS)}."
        )
    return st, lv


def _eq(
    eq_id: str,
    label: str,
    latex: str,
    plain_text: str,
    category: str,
    is_exact: bool = True,
    numerical_latex: str | None = None,
    min_level: str = "beginner",
) -> dict[str, Any]:
    return {
        "id": eq_id,
        "label": label,
        "latex": latex,
        "plain_text": plain_text,
        "category": category,
        "is_exact": is_exact,
        "numerical_latex": numerical_latex,
        "_min_level": min_level,
    }


def _sym(
    symbol: str,
    latex: str,
    name: str,
    unit: str,
    dimension: str,
    value: float | None = None,
) -> dict[str, Any]:
    return {
        "symbol": symbol,
        "latex": latex,
        "name": name,
        "unit": unit,
        "dimension": dimension,
        "value": round(value, 8) if (value is not None and math.isfinite(value) and abs(value) >= 1e-6 and abs(value) < 1e9) else value,
    }


def _step(
    title: str,
    explanation: str,
    latex: str,
    plain_text: str,
    level_tag: str,
) -> dict[str, Any]:
    return {
        "title": title,
        "explanation": explanation,
        "latex": latex,
        "plain_text": plain_text,
        "level_tag": level_tag,
    }


def _sub(label: str, latex: str, value: float | None, unit: str) -> dict[str, Any]:
    return {
        "label": label,
        "latex": latex,
        "value": value,
        "unit": unit,
    }


def _filter_by_level(
    equations: list[dict[str, Any]],
    steps: list[dict[str, Any]],
    level: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rank = _LEVEL_RANK[level]
    filtered_eqs = []
    for item in equations:
        if _LEVEL_RANK[item["_min_level"]] <= rank:
            cleaned = {k: v for k, v in item.items() if k != "_min_level"}
            filtered_eqs.append(cleaned)
    filtered_steps = [
        dict(step, step_number=idx + 1)
        for idx, step in enumerate(s for s in steps if _LEVEL_RANK[s["level_tag"]] <= rank)
    ]
    return filtered_eqs, filtered_steps


def _sympy_euler_lagrange_1dof(
    T: sp.Expr,
    V: sp.Expr,
    t: sp.Symbol,
    q_func: sp.Function,
) -> tuple[sp.Expr, sp.Expr]:
    """Compute L = T - V and the symbolic Euler-Lagrange LHS."""
    L = sp.simplify(T - V)
    qdot = sp.diff(q_func, t)
    dL_dq = sp.diff(L, q_func)
    dL_dqdot = sp.diff(L, qdot)
    el = sp.simplify(sp.diff(dL_dqdot, t) - dL_dq)
    return L, el


# ---------------------------------------------------------------------------
# Parameter Normalization
# ---------------------------------------------------------------------------


def normalize_parameters(system_type: str, parameters: dict[str, Any] | None = None) -> dict[str, Any]:
    """Normalize parameter aliases into canonical SI values for a system."""
    p = dict(parameters or {})
    st = system_type.strip().lower()

    if st == "simple_pendulum":
        return {
            "length": _get_float(p, ("length", "L", "l"), 1.0, strictly_positive=True),
            "mass": _get_float(p, ("mass", "m"), 1.0, strictly_positive=True),
            "gravity": _get_float(p, ("gravity", "g"), 9.81, min_val=0.0),
            "damping": _get_float(p, ("damping", "b", "c"), 0.0, min_val=0.0),
            "theta0": _get_angle_rad(p, ("theta0", "theta_0", "initial_angle", "angle"), ("theta0_deg", "angle_deg"), 0.5),
            "omega0": _get_float(p, ("omega0", "omega_0", "initial_angular_velocity"), 0.0),
        }

    if st == "double_pendulum":
        return {
            "m1": _get_float(p, ("m1", "mass1", "mass_1"), 1.0, strictly_positive=True),
            "m2": _get_float(p, ("m2", "mass2", "mass_2"), 1.0, strictly_positive=True),
            "l1": _get_float(p, ("l1", "L1", "length1", "length_1"), 1.0, strictly_positive=True),
            "l2": _get_float(p, ("l2", "L2", "length2", "length_2"), 1.0, strictly_positive=True),
            "gravity": _get_float(p, ("gravity", "g"), 9.81, min_val=0.0),
            "damping": _get_float(p, ("damping", "b", "c"), 0.0, min_val=0.0),
            "theta1_0": _get_angle_rad(p, ("theta1_0", "theta1", "initial_angle_1"), ("theta1_deg",), math.pi / 2.0),
            "theta2_0": _get_angle_rad(p, ("theta2_0", "theta2", "initial_angle_2"), ("theta2_deg",), math.pi / 2.0),
            "omega1_0": _get_float(p, ("omega1_0", "omega1", "initial_angular_velocity_1"), 0.0),
            "omega2_0": _get_float(p, ("omega2_0", "omega2", "initial_angular_velocity_2"), 0.0),
        }

    if st == "spring_mass":
        out: dict[str, Any] = {
            "mass": _get_float(p, ("mass", "m"), 1.0, strictly_positive=True),
            "k": _get_float(p, ("k", "spring_constant", "stiffness"), 10.0, strictly_positive=True),
            "damping": _get_float(p, ("damping", "c", "b"), 0.5, min_val=0.0),
            "x0": _get_float(p, ("x0", "x_0", "initial_position", "displacement"), 0.5),
            "v0": _get_float(p, ("v0", "v_0", "initial_velocity"), 0.0),
            "force_amplitude": _get_float(p, ("force_amplitude", "F0", "F_0", "driving_amplitude"), 0.0),
            "force_frequency": _get_float(p, ("force_frequency", "omega_d", "omega_f", "driving_frequency"), 0.0, min_val=0.0),
        }
        if isinstance(p.get("forcing_expr"), str) and p["forcing_expr"].strip():
            out["forcing_expr"] = p["forcing_expr"].strip()
        return out

    if st == "projectile":
        v0_val = p.get("v0", p.get("initial_speed", p.get("speed")))
        if v0_val is None and ("vx0" in p or "vy0" in p):
            vx0 = _get_float(p, ("vx0",), 0.0)
            vy0 = _get_float(p, ("vy0",), 0.0)
            v0 = math.hypot(vx0, vy0)
            angle_rad = math.atan2(vy0, vx0)
        else:
            v0 = _get_float(p, ("v0", "initial_speed", "speed"), 15.0, min_val=0.0)
            angle_rad = _get_angle_rad(p, ("angle_rad", "theta", "theta0", "launch_angle", "angle"), ("angle_deg", "launch_angle_deg"), math.pi / 4.0)
        return {
            "v0": v0,
            "angle_rad": angle_rad,
            "x0": _get_float(p, ("x0", "initial_x"), 0.0),
            "y0": _get_float(p, ("y0", "initial_height", "h0", "height"), 0.0, min_val=0.0),
            "gravity": _get_float(p, ("gravity", "g"), 9.81, strictly_positive=True),
            "mass": _get_float(p, ("mass", "m"), 1.0, strictly_positive=True),
            "drag": _get_float(p, ("drag", "drag_coeff", "cd", "c_d", "k_d", "air_resistance"), 0.0, min_val=0.0),
        }

    if st == "inclined_plane":
        mu_s = _get_float(p, ("mu_s", "static_friction"), 0.3, min_val=0.0)
        mu_k = _get_float(p, ("mu_k", "kinetic_friction"), 0.2, min_val=0.0)
        return {
            "mass": _get_float(p, ("mass", "m"), 2.0, strictly_positive=True),
            "angle_rad": _get_angle_rad(p, ("angle_rad", "theta", "incline_angle", "angle"), ("angle_deg", "incline_angle_deg"), math.pi / 6.0),
            "gravity": _get_float(p, ("gravity", "g"), 9.81, min_val=0.0),
            "mu_s": mu_s,
            "mu_k": mu_k,
            "x0": _get_float(p, ("x0", "s0", "initial_position"), 0.0),
            "v0": _get_float(p, ("v0", "initial_velocity"), 0.0),
        }

    if st == "pulley":
        pulley_radius = _get_float(p, ("pulley_radius", "R", "radius"), 0.1, strictly_positive=True)
        pulley_mass = _get_float(p, ("pulley_mass", "m_p", "M"), 0.0, min_val=0.0)
        if "pulley_inertia" in p or "I_p" in p or "inertia" in p:
            pulley_inertia = _get_float(p, ("pulley_inertia", "I_p", "inertia"), 0.0, min_val=0.0)
        else:
            pulley_inertia = 0.5 * pulley_mass * pulley_radius ** 2
        return {
            "m1": _get_float(p, ("m1", "mass1", "mass_1"), 2.0, strictly_positive=True),
            "m2": _get_float(p, ("m2", "mass2", "mass_2"), 3.0, strictly_positive=True),
            "gravity": _get_float(p, ("gravity", "g"), 9.81, min_val=0.0),
            "pulley_radius": pulley_radius,
            "pulley_mass": pulley_mass,
            "pulley_inertia": pulley_inertia,
            "damping": _get_float(p, ("damping", "b", "friction"), 0.0, min_val=0.0),
        }

    if st == "collision":
        return {
            "m1": _get_float(p, ("m1", "mass1", "mass_1"), 2.0, strictly_positive=True),
            "m2": _get_float(p, ("m2", "mass2", "mass_2"), 1.0, strictly_positive=True),
            "v1": _get_float(p, ("v1", "v1_0", "u1", "velocity1", "initial_velocity_1"), 4.0),
            "v2": _get_float(p, ("v2", "v2_0", "u2", "velocity2", "initial_velocity_2"), -1.0),
            "restitution": _get_float(p, ("restitution", "e", "coeff_restitution"), 1.0, min_val=0.0, max_val=1.0),
        }

    if st == "orbital":
        G = _get_float(p, ("G", "gravitational_constant"), 6.67430e-11, strictly_positive=True)
        M = _get_float(p, ("central_mass", "M", "mass_central", "planet_mass"), 5.972e24, strictly_positive=True)
        if "mu" in p or "GM" in p:
            mu = _get_float(p, ("mu", "GM"), G * M, strictly_positive=True)
            if "central_mass" not in p and "M" not in p:
                M = mu / G
        else:
            mu = G * M
        m = _get_float(p, ("satellite_mass", "m", "mass"), 1000.0, strictly_positive=True)
        if "x0" in p or "y0" in p:
            x0 = _get_float(p, ("x0",), 6.771e6)
            y0 = _get_float(p, ("y0",), 0.0)
            r0 = max(math.hypot(x0, y0), 1e-6)
        else:
            x0 = _get_float(p, ("r0", "initial_radius", "radius", "distance"), 6.771e6, strictly_positive=True)
            y0 = 0.0
            r0 = x0
        if "vx0" in p or "vy0" in p:
            vx0 = _get_float(p, ("vx0",), 0.0)
            vy0 = _get_float(p, ("vy0",), 7672.0)
            v0 = math.hypot(vx0, vy0)
        else:
            vx0 = 0.0
            vy0 = _get_float(p, ("v0", "initial_speed", "speed"), 7672.0, min_val=0.0)
            v0 = vy0
        return {
            "G": G,
            "central_mass": M,
            "satellite_mass": m,
            "mu": mu,
            "r0": r0,
            "v0": v0,
            "x0": x0,
            "y0": y0,
            "vx0": vx0,
            "vy0": vy0,
        }

    raise ValueError(f"Unsupported system_type {system_type!r}.")


# ---------------------------------------------------------------------------
# System Derivation Builders
# ---------------------------------------------------------------------------


def _build_simple_pendulum(params: dict[str, Any], level: str) -> dict[str, Any]:
    L_val = params["length"]
    m_val = params["mass"]
    g_val = params["gravity"]
    b_val = params["damping"]
    theta0 = params["theta0"]
    omega0 = params["omega0"]

    # SymPy symbolic setup & Euler-Lagrange derivation
    t, m_s, L_s, g_s, b_s = sp.symbols("t m L g b", positive=True)
    th = sp.Function("theta")(t)
    th_sym = sp.Symbol("theta")
    om_sym = sp.Symbol("omega")
    T_expr = sp.Rational(1, 2) * m_s * L_s**2 * sp.diff(th, t)**2
    V_expr = m_s * g_s * L_s * (1 - sp.cos(th))
    _, el_expr = _sympy_euler_lagrange_1dof(T_expr, V_expr, t, th)
    # Verify Taylor series of sin(theta)
    sin_series = sp.series(sp.sin(th_sym), th_sym, 0, 5)
    # Symbolic Jacobian of state-space [theta, omega]
    f_state = sp.Matrix([om_sym, -(b_s / (m_s * L_s**2)) * om_sym - (g_s / L_s) * sp.sin(th_sym)])
    jac_sym = f_state.jacobian(sp.Matrix([th_sym, om_sym]))
    jac_down = jac_sym.subs({th_sym: 0, om_sym: 0})
    jac_up = jac_sym.subs({th_sym: sp.pi, om_sym: 0})
    eigs_down = list(jac_down.subs(b_s, 0).eigenvals().keys())
    eigs_up = list(jac_up.subs(b_s, 0).eigenvals().keys())

    # Derived numerical quantities
    I_val = m_val * L_val**2
    omega_0 = math.sqrt(g_val / L_val) if g_val > 0 else 0.0
    T0 = (2.0 * math.pi / omega_0) if omega_0 > 0 else math.inf
    m_ellip = math.sin(theta0 / 2.0) ** 2
    T_exact = (4.0 * math.sqrt(L_val / g_val) * _ellipk(m_ellip)) if (g_val > 0 and m_ellip < 1.0) else math.inf
    T_quad_approx = T0 * (1.0 + (theta0**2) / 16.0) if math.isfinite(T0) else math.inf
    small_angle_err_pct = (abs(T_exact - T0) / T_exact * 100.0) if (math.isfinite(T_exact) and T_exact > 0) else 0.0
    tau_g_0 = -m_val * g_val * L_val * math.sin(theta0)
    KE_0 = 0.5 * I_val * omega0**2
    PE_0 = m_val * g_val * L_val * (1.0 - math.cos(theta0))
    E_0 = KE_0 + PE_0
    gamma = b_val / (2.0 * I_val) if I_val > 0 else 0.0
    tau_decay = (1.0 / gamma) if gamma > 0 else math.inf
    g_over_L = g_val / L_val
    b_over_I = b_val / I_val
    small_angle_valid = abs(theta0) <= 0.2618  # ~15 deg

    # Verify SymPy actually derived m L^2 theta'' + m g L sin(theta)
    el_check = sp.simplify(el_expr - (m_s * L_s**2 * sp.diff(th, t, 2) + m_s * g_s * L_s * sp.sin(th)))
    assert el_check == 0

    symbols = [
        _sym("theta", r"\theta", "Angular displacement from vertical", "rad", "1", theta0),
        _sym("omega", r"\omega = \dot{\theta}", "Angular velocity", "rad/s", "T^{-1}", omega0),
        _sym("L", "L", "Pendulum rod/string length", "m", "L", L_val),
        _sym("m", "m", "Bob mass", "kg", "M", m_val),
        _sym("g", "g", "Gravitational acceleration", "m/s²", "L T^{-2}", g_val),
        _sym("b", "b", "Angular viscous damping coefficient", "N·m·s/rad", "M L^{2} T^{-1}", b_val),
        _sym("I", "I", "Moment of inertia (mL²)", "kg·m²", "M L^{2}", I_val),
    ]

    equations = [
        _eq(
            "governing_ode",
            "Nonlinear Equation of Motion",
            r"\ddot{\theta} + \frac{b}{mL^{2}}\dot{\theta} + \frac{g}{L}\sin\theta = 0",
            "theta'' + (b/(m*L^2))*theta' + (g/L)*sin(theta) = 0",
            "governing_ode",
            is_exact=True,
            numerical_latex=rf"\ddot{{\theta}} + {_fmt(b_over_I)}\dot{{\theta}} + {_fmt(g_over_L)}\sin\theta = 0",
            min_level="beginner",
        ),
        _eq(
            "restoring_torque",
            "Gravitational Restoring Torque",
            r"\tau_g = -mgL\sin\theta, \qquad I = mL^{2}",
            "tau_g = -m*g*L*sin(theta), I = m*L^2",
            "force_balance",
            is_exact=True,
            numerical_latex=rf"\tau_g(\theta_0) = {_fmt(tau_g_0)}\,\text{{N}}\!\cdot\!\text{{m}}, \quad I = {_fmt(I_val)}\,\text{{kg}}\!\cdot\!\text{{m}}^{{2}}",
            min_level="beginner",
        ),
        _eq(
            "small_angle_period",
            "Small-Angle Period (Approximation)",
            r"T_0 = 2\pi\sqrt{\frac{L}{g}}, \qquad \omega_0 = \sqrt{\frac{g}{L}} \quad (|\theta| \ll 1\text{ rad})",
            "T_0 = 2*pi*sqrt(L/g), omega_0 = sqrt(g/L)",
            "analytical",
            is_exact=False,
            numerical_latex=rf"T_0 = {_fmt(T0)}\,\text{{s}}, \quad \omega_0 = {_fmt(omega_0)}\,\text{{rad/s}}",
            min_level="beginner",
        ),
        _eq(
            "mechanical_energy",
            "Total Mechanical Energy",
            r"E = T + V = \frac{1}{2}mL^{2}\dot{\theta}^{2} + mgL(1 - \cos\theta)",
            "E = 0.5*m*L^2*theta'^2 + m*g*L*(1 - cos(theta))",
            "energy",
            is_exact=True,
            numerical_latex=rf"E_0 = {_fmt(KE_0)} + {_fmt(PE_0)} = {_fmt(E_0)}\,\text{{J}}",
            min_level="undergraduate",
        ),
        _eq(
            "exact_period_elliptic",
            "Exact Large-Angle Period (Undamped)",
            r"T = 4\sqrt{\frac{L}{g}}\,K\!\left(\sin^{2}\frac{\theta_0}{2}\right) \approx T_0\!\left(1 + \frac{\theta_0^{2}}{16} + \cdots\right)",
            "T = 4*sqrt(L/g)*K(sin(theta_0/2)^2) ~= T_0*(1 + theta_0^2/16)",
            "analytical",
            is_exact=True,
            numerical_latex=rf"T_{{\text{{exact}}}} = {_fmt(T_exact)}\,\text{{s}} \quad (\text{{small-angle error: }}{_fmt(small_angle_err_pct)}\%)",
            min_level="undergraduate",
        ),
        _eq(
            "lagrangian",
            "Lagrangian & Euler-Lagrange Equation",
            r"\mathcal{L} = \frac{1}{2}mL^{2}\dot{\theta}^{2} - mgL(1 - \cos\theta), \quad \frac{d}{dt}\frac{\partial \mathcal{L}}{\partial \dot{\theta}} - \frac{\partial \mathcal{L}}{\partial \theta} = -b\dot{\theta}",
            "L = 0.5*m*L^2*theta'^2 - m*g*L*(1 - cos(theta))",
            "lagrangian",
            is_exact=True,
            min_level="advanced",
        ),
        _eq(
            "state_space",
            "First-Order State-Space System",
            r"\frac{d}{dt}\begin{bmatrix}\theta \\ \omega\end{bmatrix} = \begin{bmatrix}\omega \\ -\frac{b}{mL^{2}}\omega - \frac{g}{L}\sin\theta\end{bmatrix}",
            "d/dt [theta, omega] = [omega, -(b/(mL^2))*omega - (g/L)*sin(theta)]",
            "state_space",
            is_exact=True,
            min_level="advanced",
        ),
    ]

    steps = [
        _step(
            "Identify the restoring motion",
            "Gravity pulls the bob downward, creating a sideways turning force (torque) that always points back toward the lowest point. "
            f"At your starting angle of {math.degrees(theta0):.1f}° ({_fmt_plain(theta0)} rad), the torque is {_fmt_plain(tau_g_0)} N·m.",
            r"\tau_g = -mgL\sin\theta",
            "tau_g = -m*g*L*sin(theta)",
            "beginner",
        ),
        _step(
            "Connect torque to angular acceleration",
            f"Just as F = ma describes linear motion, rotational motion obeys torque = I·α where the bob's rotational inertia is I = mL² = {_fmt_plain(I_val)} kg·m². "
            + ("Notice that the mass m cancels out of the gravity term, so mass does not change the ideal swing period!" if b_val == 0 else f"With damping b = {_fmt_plain(b_val)} N·m·s/rad, a larger mass resists damping longer because the damping term is b/(mL²)."),
            r"I\ddot{\theta} = \tau_g + \tau_d \implies mL^{2}\ddot{\theta} = -mgL\sin\theta - b\dot{\theta}",
            "m*L^2*theta'' = -m*g*L*sin(theta) - b*theta'",
            "beginner",
        ),
        _step(
            "Plug in your numbers for swing period",
            f"For small angles (under ~15°), the period simplifies to T₀ = 2π√(L/g) = {_fmt_plain(T0)} s. "
            + (f"At your larger angle ({math.degrees(theta0):.1f}°), the exact undamped period is slightly longer: {_fmt_plain(T_exact)} s ({_fmt_plain(small_angle_err_pct)}% slower than T₀)." if not small_angle_valid else f"Your starting angle ({math.degrees(theta0):.1f}°) is small, so T₀ agrees closely with the exact period ({_fmt_plain(T_exact)} s)."),
            rf"T_0 = 2\pi\sqrt{{\frac{{{_fmt(L_val)}}}{{{_fmt(g_val)}}}}} = {_fmt(T0)}\,\text{{s}}, \qquad T_{{\text{{exact}}}} = {_fmt(T_exact)}\,\text{{s}}",
            f"T_0 = 2*pi*sqrt({L_val}/{g_val}) = {_fmt_plain(T0)} s; T_exact = {_fmt_plain(T_exact)} s",
            "beginner",
        ),
        _step(
            "Normalize the nonlinear ODE",
            "Dividing every term by I = mL² isolates the angular acceleration and separates the damping rate b/(mL²) from the natural squared frequency g/L.",
            rf"\ddot{{\theta}} + \frac{{b}}{{mL^{{2}}}}\dot{{\theta}} + \frac{{g}}{{L}}\sin\theta = 0 \implies \ddot{{\theta}} + {_fmt(b_over_I)}\dot{{\theta}} + {_fmt(g_over_L)}\sin\theta = 0",
            f"theta'' + {_fmt_plain(b_over_I)}*theta' + {_fmt_plain(g_over_L)}*sin(theta) = 0",
            "undergraduate",
        ),
        _step(
            "Small-angle Taylor linearization (SymPy)",
            "Expanding sin(θ) around θ = 0 yields the linear harmonic oscillator approximation when |θ| ≪ 1 rad. "
            "For large angles, the cubic term −θ³/6 softens the restoring torque, lengthening the period.",
            rf"\sin\theta = {sp.latex(sin_series)} \implies \ddot{{\theta}} + \omega_0^{{2}}\theta \approx 0, \quad \omega_0 = \sqrt{{\frac{{g}}{{L}}}}",
            "sin(theta) = theta - theta^3/6 + O(theta^5)",
            "undergraduate",
        ),
        _step(
            "Energy conservation and large-angle elliptic integral",
            f"Without damping, total mechanical energy E₀ = {_fmt_plain(E_0)} J is conserved (KE₀ = {_fmt_plain(KE_0)} J, PE₀ = {_fmt_plain(PE_0)} J). "
            "Solving for dθ/dt from energy yields an elliptic integral—there is NO elementary closed-form formula for θ(t) at arbitrary angles.",
            rf"T = 4\sqrt{{\frac{{L}}{{g}}}}\,K\!\left(\sin^{{2}}\frac{{\theta_0}}{{2}}\right) \approx {_fmt(T0)}\!\left(1 + \frac{{({_fmt(theta0)})^{{2}}}}{{16}}\right) = {_fmt(T_quad_approx)}\,\text{{s}}",
            f"T = 4*sqrt(L/g)*K(sin(theta0/2)^2) ~= {_fmt_plain(T_quad_approx)} s (exact: {_fmt_plain(T_exact)} s)",
            "undergraduate",
        ),
        _step(
            "Lagrangian formulation (SymPy verified)",
            "Using generalized coordinate q = θ, write kinetic energy T = ½mL²θ̇² and potential energy V = mgL(1 − cos θ). "
            "Applying the Euler-Lagrange operator with Rayleigh dissipation ℛ = ½bθ̇² reproduces the exact nonlinear ODE.",
            r"\mathcal{L} = T - V = \frac{1}{2}mL^{2}\dot{\theta}^{2} - mgL(1 - \cos\theta) \implies mL^{2}\ddot{\theta} + mgL\sin\theta = -b\dot{\theta}",
            "d/dt(dL/dtheta') - dL/dtheta = -dR/dtheta' => m*L^2*theta'' + m*g*L*sin(theta) = -b*theta'",
            "advanced",
        ),
        _step(
            "State-space Jacobian and equilibrium stability",
            "Converting the second-order ODE into a 2D first-order system reveals two distinct equilibria in phase space: "
            "the downward equilibrium (0, 0) is a center (or stable spiral if b > 0), while the inverted equilibrium (π, 0) is an unstable saddle point.",
            rf"J(\theta,\omega) = {sp.latex(jac_sym)}, \quad \lambda_{{0,\text{{undamped}}}} = \pm {sp.latex(eigs_down[0])}, \quad \lambda_{{\pi,\text{{undamped}}}} = \pm {sp.latex(eigs_up[0])}",
            "J(theta, omega) = [[0, 1], [-(g/L)*cos(theta), -b/(mL^2)]]",
            "advanced",
        ),
        _step(
            "Integrability and numerical solver note",
            "The exact nonlinear pendulum has a conserved Hamiltonian when b = 0, so its phase portrait is integrable via Jacobi elliptic functions (sn, cn, dn)—not elementary functions. "
            "For simulation, symplectic integrators (Velocity Verlet, Semi-Implicit Euler) or RK4 prevent artificial energy growth seen in Explicit Euler.",
            r"H(\theta, p_\theta) = \frac{p_\theta^{2}}{2mL^{2}} + mgL(1 - \cos\theta), \qquad p_\theta = mL^{2}\dot{\theta}",
            "H = p_theta^2 / (2*m*L^2) + m*g*L*(1 - cos(theta))",
            "advanced",
        ),
    ]

    dim_checks = [
        _make_dim_check(
            "Normalized ODE terms",
            r"\ddot{\theta} + \frac{b}{mL^{2}}\dot{\theta} + \frac{g}{L}\sin\theta = 0",
            DIM_ALPHA,
            DIM_ALPHA,
            [
                (r"\ddot{\theta}", DIM_ALPHA),
                (r"\frac{b}{mL^{2}}\dot{\theta}", (DIM_B_ANGULAR / DIM_INERTIA) * DIM_OMEGA),
                (r"\frac{g}{L}\sin\theta", (DIM_A / DIM_L) * DIM_1),
            ],
        ),
        _make_dim_check(
            "Torque balance",
            r"mL^{2}\ddot{\theta} = -mgL\sin\theta",
            DIM_INERTIA * DIM_ALPHA,
            DIM_M * DIM_A * DIM_L,
            [
                (r"I\ddot{\theta}", DIM_INERTIA * DIM_ALPHA),
                (r"-mgL\sin\theta", DIM_M * DIM_A * DIM_L),
            ],
        ),
        _make_dim_check(
            "Small-angle period",
            r"T_0 = 2\pi\sqrt{\frac{L}{g}}",
            DIM_T,
            (DIM_L / DIM_A).sqrt(),
            [(r"\sqrt{L/g}", (DIM_L / DIM_A).sqrt())],
        ),
    ]

    return {
        "system_type": "simple_pendulum",
        "title": "Simple Nonlinear Pendulum",
        "parameters_used": params,
        "equations_raw": equations,
        "steps_raw": steps,
        "symbols": symbols,
        "assumptions": [
            "Point mass bob concentrated at the end of a rigid, massless rod or inextensible string of length L.",
            "Frictionless pivot unless angular damping coefficient b > 0 is set.",
            "Uniform gravitational field g directed vertically downward.",
            "Motion is constrained to a single vertical plane.",
        ],
        "analytical_summary": {
            "has_closed_form": False,
            "classification": "Nonlinear conservative oscillator" if b_val == 0 else "Nonlinear damped oscillator",
            "note": (
                "No elementary closed-form solution θ(t) exists for the nonlinear large-angle pendulum. "
                "The exact undamped period requires the complete elliptic integral K(sin²(θ₀/2)). "
                "Small-angle linearization yields T₀ = 2π√(L/g)."
            ),
            "key_quantities": {
                "moment_of_inertia_kg_m2": I_val,
                "natural_frequency_rad_s": omega_0,
                "small_angle_period_s": T0,
                "exact_period_undamped_s": T_exact,
                "quadratic_approx_period_s": T_quad_approx,
                "small_angle_error_pct": small_angle_err_pct,
                "initial_energy_j": E_0,
                "initial_ke_j": KE_0,
                "initial_pe_j": PE_0,
                "initial_torque_nm": tau_g_0,
                "damping_decay_time_s": tau_decay if math.isfinite(tau_decay) else None,
            },
        },
        "numerical_substitutions": [
            _sub("Moment of inertia", rf"I = mL^{{2}} = ({_fmt(m_val)})({_fmt(L_val)})^{{2}} = {_fmt(I_val)}\,\text{{kg}}\!\cdot\!\text{{m}}^{{2}}", I_val, "kg·m²"),
            _sub("Natural angular frequency", rf"\omega_0 = \sqrt{{g/L}} = \sqrt{{{_fmt(g_val)}/{_fmt(L_val)}}} = {_fmt(omega_0)}\,\text{{rad/s}}", omega_0, "rad/s"),
            _sub("Small-angle period", rf"T_0 = 2\pi\sqrt{{L/g}} = {_fmt(T0)}\,\text{{s}}", T0, "s"),
            _sub("Exact undamped period", rf"T_{{\text{{exact}}}} = 4\sqrt{{L/g}}\,K(\sin^{{2}}(\theta_0/2)) = {_fmt(T_exact)}\,\text{{s}}", T_exact if math.isfinite(T_exact) else None, "s"),
            _sub("Initial mechanical energy", rf"E_0 = {_fmt(E_0)}\,\text{{J}}", E_0, "J"),
        ],
        "lagrangian": {
            "applicable": True,
            "kinetic_energy_latex": r"T = \frac{1}{2}mL^{2}\dot{\theta}^{2}",
            "potential_energy_latex": r"V = mgL(1 - \cos\theta)",
            "lagrangian_latex": r"\mathcal{L} = \frac{1}{2}mL^{2}\dot{\theta}^{2} - mgL(1 - \cos\theta)",
            "euler_lagrange_latex": [
                r"\frac{d}{dt}\left(\frac{\partial \mathcal{L}}{\partial \dot{\theta}}\right) - \frac{\partial \mathcal{L}}{\partial \theta} = -b\dot{\theta}",
                r"mL^{2}\ddot{\theta} + b\dot{\theta} + mgL\sin\theta = 0",
            ],
            "dissipation_latex": r"\mathcal{R} = \frac{1}{2}b\dot{\theta}^{2}" if b_val > 0 else None,
            "note": "Generalized coordinate is the angle θ measured from the downward vertical.",
        },
        "matrix_form": {
            "applicable": True,
            "state_vector_latex": r"\mathbf{z} = \begin{bmatrix}\theta \\ \omega\end{bmatrix}",
            "equation_latex": r"\dot{\mathbf{z}} = \begin{bmatrix}\omega \\ -\frac{b}{mL^{2}}\omega - \frac{g}{L}\sin\theta\end{bmatrix}",
            "state_equations_latex": [
                r"\dot{\theta} = \omega",
                r"\dot{\omega} = -\frac{b}{mL^{2}}\omega - \frac{g}{L}\sin\theta",
            ],
            "jacobian_latex": rf"J(\theta,\omega) = {sp.latex(jac_sym)}",
            "equilibrium_note": "Downward equilibrium (0, 0) is a center (b=0) or stable spiral/node (b>0); inverted equilibrium (π, 0) is an unstable saddle.",
            "eigenvalues_latex": rf"\lambda_{{(0,0),\,b=0}} = \pm {sp.latex(eigs_down[0])}, \quad \lambda_{{(\pi,0),\,b=0}} = \pm {sp.latex(eigs_up[0])}",
            "note": "The system is nonlinear; the matrix form below is the exact first-order vector field and its local Jacobian linearization.",
        },
        "dimensional_check": {
            "verified": all(c["consistent"] for c in dim_checks),
            "checks": dim_checks,
        },
        "analytical_vs_numerical": {
            "has_closed_form": False,
            "special_case_closed_form": True,
            "summary": "The exact nonlinear large-angle pendulum has NO elementary closed-form solution for θ(t). Only the small-angle linearized ODE has an elementary sinusoidal solution.",
            "exact_method": "Exact undamped solutions require Jacobi elliptic functions and complete elliptic integrals K(sin²(θ₀/2)).",
            "numerical_recommendation": "Use Velocity Verlet (symplectic) for long conservative runs, or RK4 / adaptive RK45 when damping is present.",
            "approximation_note": f"At θ₀ = {_fmt_plain(theta0)} rad ({math.degrees(theta0):.1f}°), the small-angle period T₀ differs from the exact undamped period by {_fmt_plain(small_angle_err_pct)}%.",
        },
    }


def _build_double_pendulum(params: dict[str, Any], level: str) -> dict[str, Any]:
    m1 = params["m1"]
    m2 = params["m2"]
    l1 = params["l1"]
    l2 = params["l2"]
    g = params["gravity"]
    b = params["damping"]
    th1_0 = params["theta1_0"]
    th2_0 = params["theta2_0"]
    om1_0 = params["omega1_0"]
    om2_0 = params["omega2_0"]

    # SymPy symbolic Euler-Lagrange derivation for coupled 2-DOF pendulum
    t, m1_s, m2_s, l1_s, l2_s, g_s = sp.symbols("t m_1 m_2 l_1 l_2 g", positive=True)
    th1 = sp.Function("theta_1")(t)
    th2 = sp.Function("theta_2")(t)
    x1 = l1_s * sp.sin(th1)
    y1 = -l1_s * sp.cos(th1)
    x2 = x1 + l2_s * sp.sin(th2)
    y2 = y1 - l2_s * sp.cos(th2)
    T_sym = sp.Rational(1, 2) * m1_s * (sp.diff(x1, t)**2 + sp.diff(y1, t)**2) + \
            sp.Rational(1, 2) * m2_s * (sp.diff(x2, t)**2 + sp.diff(y2, t)**2)
    V_sym = m1_s * g_s * y1 + m2_s * g_s * y2
    L_sym = sp.simplify(T_sym - V_sym)
    # Build mass matrix symbolically from second derivatives
    ddth1 = sp.diff(th1, t, 2)
    ddth2 = sp.diff(th2, t, 2)
    el1 = sp.expand(sp.diff(sp.diff(L_sym, sp.diff(th1, t)), t) - sp.diff(L_sym, th1))
    el2 = sp.expand(sp.diff(sp.diff(L_sym, sp.diff(th2, t)), t) - sp.diff(L_sym, th2))
    M_mat = sp.Matrix([
        [sp.simplify(el1.coeff(ddth1)), sp.simplify(el1.coeff(ddth2))],
        [sp.simplify(el2.coeff(ddth1)), sp.simplify(el2.coeff(ddth2))],
    ])
    # Verify expected symmetric mass matrix
    delta = th1 - th2
    assert sp.simplify(M_mat[0, 0] - (m1_s + m2_s) * l1_s**2) == 0
    assert sp.simplify(M_mat[1, 1] - m2_s * l2_s**2) == 0
    assert sp.simplify(M_mat[0, 1] - m2_s * l1_s * l2_s * sp.cos(delta)) == 0

    # Numeric initial energies
    x1_0 = l1 * math.sin(th1_0)
    y1_0 = -l1 * math.cos(th1_0)
    x2_0 = x1_0 + l2 * math.sin(th2_0)
    y2_0 = y1_0 - l2 * math.cos(th2_0)
    vx1_0 = l1 * om1_0 * math.cos(th1_0)
    vy1_0 = l1 * om1_0 * math.sin(th1_0)
    vx2_0 = vx1_0 + l2 * om2_0 * math.cos(th2_0)
    vy2_0 = vy1_0 + l2 * om2_0 * math.sin(th2_0)
    KE_0 = 0.5 * m1 * (vx1_0**2 + vy1_0**2) + 0.5 * m2 * (vx2_0**2 + vy2_0**2)
    # Potential energy referenced to lowest configuration (-m1*g*l1 - m2*g*(l1+l2))
    PE_ref = -m1 * g * l1 - m2 * g * (l1 + l2)
    PE_abs = m1 * g * y1_0 + m2 * g * y2_0
    PE_0 = PE_abs - PE_ref
    E_0 = KE_0 + PE_0

    # Small-angle normal mode frequencies around (0, 0)
    M_num = sp.Matrix([[(m1 + m2) * l1**2, m2 * l1 * l2], [m2 * l1 * l2, m2 * l2**2]])
    K_num = sp.Matrix([[(m1 + m2) * g * l1, 0.0], [0.0, m2 * g * l2]])
    eig_vals = sorted([float(sp.re(ev)) for ev in (M_num.inv() * K_num).eigenvals().keys() if float(sp.re(ev)) >= 0])
    omega_mode_1 = math.sqrt(eig_vals[0]) if len(eig_vals) >= 1 else 0.0
    omega_mode_2 = math.sqrt(eig_vals[1]) if len(eig_vals) >= 2 else omega_mode_1

    symbols = [
        _sym("theta_1", r"\theta_1", "Upper arm angle from vertical", "rad", "1", th1_0),
        _sym("theta_2", r"\theta_2", "Lower arm angle from vertical", "rad", "1", th2_0),
        _sym("omega_1", r"\omega_1", "Upper angular velocity", "rad/s", "T^{-1}", om1_0),
        _sym("omega_2", r"\omega_2", "Lower angular velocity", "rad/s", "T^{-1}", om2_0),
        _sym("m_1", "m_1", "Upper bob mass", "kg", "M", m1),
        _sym("m_2", "m_2", "Lower bob mass", "kg", "M", m2),
        _sym("l_1", "l_1", "Upper rod length", "m", "L", l1),
        _sym("l_2", "l_2", "Lower rod length", "m", "L", l2),
        _sym("g", "g", "Gravitational acceleration", "m/s²", "L T^{-2}", g),
    ]

    equations = [
        _eq(
            "lagrangian",
            "Double Pendulum Lagrangian",
            r"\mathcal{L} = \frac{1}{2}(m_1+m_2)l_1^{2}\dot{\theta}_1^{2} + \frac{1}{2}m_2 l_2^{2}\dot{\theta}_2^{2} + m_2 l_1 l_2 \dot{\theta}_1\dot{\theta}_2\cos(\theta_1-\theta_2) + (m_1+m_2)gl_1\cos\theta_1 + m_2 gl_2\cos\theta_2",
            "L = 0.5*(m1+m2)*l1^2*th1'^2 + 0.5*m2*l2^2*th2'^2 + m2*l1*l2*th1'*th2'*cos(th1-th2) + (m1+m2)*g*l1*cos(th1) + m2*g*l2*cos(th2)",
            "lagrangian",
            is_exact=True,
            min_level="beginner",
        ),
        _eq(
            "eom_1",
            "Coupled Equation for θ₁",
            r"(m_1+m_2)l_1\ddot{\theta}_1 + m_2 l_2\ddot{\theta}_2\cos(\theta_1-\theta_2) + m_2 l_2\dot{\theta}_2^{2}\sin(\theta_1-\theta_2) + (m_1+m_2)g\sin\theta_1 = 0",
            "(m1+m2)*l1*th1'' + m2*l2*th2''*cos(th1-th2) + m2*l2*th2'^2*sin(th1-th2) + (m1+m2)*g*sin(th1) = 0",
            "governing_ode",
            is_exact=True,
            min_level="beginner",
        ),
        _eq(
            "eom_2",
            "Coupled Equation for θ₂",
            r"l_2\ddot{\theta}_2 + l_1\ddot{\theta}_1\cos(\theta_1-\theta_2) - l_1\dot{\theta}_1^{2}\sin(\theta_1-\theta_2) + g\sin\theta_2 = 0",
            "l2*th2'' + l1*th1''*cos(th1-th2) - l1*th1'^2*sin(th1-th2) + g*sin(th2) = 0",
            "governing_ode",
            is_exact=True,
            min_level="beginner",
        ),
        _eq(
            "mass_matrix",
            "Coupled Mass Matrix Form",
            r"\mathbf{M}(\boldsymbol{\theta})\ddot{\boldsymbol{\theta}} = \mathbf{c}(\boldsymbol{\theta},\dot{\boldsymbol{\theta}}), \quad \mathbf{M} = \begin{bmatrix}(m_1+m_2)l_1^{2} & m_2 l_1 l_2\cos\Delta \\ m_2 l_1 l_2\cos\Delta & m_2 l_2^{2}\end{bmatrix}",
            "M(theta)*theta'' = c(theta, theta'), where Delta = theta1 - theta2",
            "state_space",
            is_exact=True,
            min_level="advanced",
        ),
        _eq(
            "energy",
            "Conserved Total Mechanical Energy (Undamped)",
            r"E = T + V \quad (E_0 = " + _fmt(E_0) + r"\,\text{J above lowest point})",
            f"E = T + V (E_0 = {_fmt_plain(E_0)} J)",
            "energy",
            is_exact=True,
            numerical_latex=rf"KE_0 = {_fmt(KE_0)}\,\text{{J}}, \quad PE_0 = {_fmt(PE_0)}\,\text{{J}}, \quad E_0 = {_fmt(E_0)}\,\text{{J}}",
            min_level="undergraduate",
        ),
        _eq(
            "normal_modes",
            "Small-Angle Normal Mode Frequencies",
            rf"\omega_- = {_fmt(omega_mode_1)}\,\text{{rad/s}}, \qquad \omega_+ = {_fmt(omega_mode_2)}\,\text{{rad/s}}",
            f"omega_- = {_fmt_plain(omega_mode_1)} rad/s, omega_+ = {_fmt_plain(omega_mode_2)} rad/s",
            "analytical",
            is_exact=False,
            min_level="advanced",
        ),
    ]

    steps = [
        _step(
            "Two connected swings create chaos",
            "A double pendulum is two pendulums attached end-to-end. Every pull on the lower bob jerks the upper bob, and vice versa. "
            "At high starting angles like yours, tiny changes of 0.001 rad grow exponentially—making it a classic chaotic system with NO closed-form formula.",
            r"\mathbf{r}_1 = (l_1\sin\theta_1, -l_1\cos\theta_1), \quad \mathbf{r}_2 = \mathbf{r}_1 + (l_2\sin\theta_2, -l_2\cos\theta_2)",
            "r1 = (l1*sin(th1), -l1*cos(th1)), r2 = r1 + (l2*sin(th2), -l2*cos(th2))",
            "beginner",
        ),
        _step(
            "Compute energy of both bobs",
            f"The total energy stays constant (if damping b = 0): initially KE₀ = {_fmt_plain(KE_0)} J and PE₀ = {_fmt_plain(PE_0)} J above the bottom position, giving E₀ = {_fmt_plain(E_0)} J. "
            "Energy constantly sloshes back and forth between both arms.",
            rf"E_0 = T_0 + V_0 = {_fmt(KE_0)} + {_fmt(PE_0)} = {_fmt(E_0)}\,\text{{J}}",
            f"E_0 = {_fmt_plain(E_0)} J",
            "beginner",
        ),
        _step(
            "Why there is no simple formula",
            "Unlike a simple small-angle pendulum, a chaotic double pendulum has NO closed-form analytical solution for θ₁(t) and θ₂(t). "
            "Computers must step forward in tiny time increments (such as RK4) to trace its trajectory accurately.",
            r"\Delta\theta(t) \sim \Delta\theta(0)\,e^{\lambda_{\max} t} \quad (\lambda_{\max} > 0\text{ in chaotic regime})",
            "delta_theta(t) ~ delta_theta(0) * exp(lambda_max * t)",
            "beginner",
        ),
        _step(
            "Construct the Lagrangian from Cartesian positions",
            "Using generalized coordinates (θ₁, θ₂) automatically eliminates the internal rod tension constraints. "
            "Differentiating x₁, y₁, x₂, y₂ with respect to time gives the exact kinetic energy including the velocity coupling term cos(θ₁ − θ₂).",
            r"\mathcal{L} = T - V = \frac{1}{2}(m_1+m_2)l_1^{2}\dot{\theta}_1^{2} + \frac{1}{2}m_2 l_2^{2}\dot{\theta}_2^{2} + m_2 l_1 l_2\dot{\theta}_1\dot{\theta}_2\cos(\theta_1-\theta_2) + (m_1+m_2)gl_1\cos\theta_1 + m_2 gl_2\cos\theta_2",
            "L = T(th1, th2, th1', th2') - V(th1, th2)",
            "undergraduate",
        ),
        _step(
            "Apply Euler-Lagrange to both angles",
            "Evaluating d/dt(∂ℒ/∂θ̇ᵢ) − ∂ℒ/∂θᵢ = 0 for i = 1, 2 yields two coupled second-order nonlinear ODEs. "
            "Notice how θ̈₂ appears inside the θ₁ equation and θ̈₁ appears inside the θ₂ equation.",
            r"\frac{d}{dt}\frac{\partial \mathcal{L}}{\partial \dot{\theta}_i} - \frac{\partial \mathcal{L}}{\partial \theta_i} = 0 \qquad (i = 1, 2)",
            "d/dt(dL/dth_i') - dL/dth_i = 0 for i = 1, 2",
            "undergraduate",
        ),
        _step(
            "Solve linearly for accelerations (mass matrix inversion)",
            "To integrate numerically, collect the acceleration terms into the symmetric positive-definite 2×2 mass matrix M(θ) and invert it at every time step. "
            "Because det(M) = m₂ l₁² l₂² [m₁ + m₂ sin²(Δ)] > 0 always, the inverse is always nonsingular!",
            r"\begin{bmatrix}\ddot{\theta}_1 \\ \ddot{\theta}_2\end{bmatrix} = \mathbf{M}(\boldsymbol{\theta})^{-1}\mathbf{c}(\boldsymbol{\theta},\dot{\boldsymbol{\theta}}), \quad \Delta = \theta_1 - \theta_2",
            "[th1'', th2'']^T = M(th)^-1 * c(th, th')",
            "advanced",
        ),
        _step(
            "Linearized normal modes (integrable limit only)",
            f"Only for infinitesimally small oscillations around (0, 0) does the system decouple into two linear normal modes with angular frequencies ω₋ = {_fmt_plain(omega_mode_1)} rad/s (in-phase) and ω₊ = {_fmt_plain(omega_mode_2)} rad/s (out-of-phase). "
            "At finite energy, nonlinear coupling destroys the second constant of motion and triggers chaos.",
            rf"\det(\mathbf{{K}} - \omega^{{2}}\mathbf{{M}}_0) = 0 \implies \omega_- = {_fmt(omega_mode_1)}\,\text{{rad/s}},\ \omega_+ = {_fmt(omega_mode_2)}\,\text{{rad/s}}",
            f"omega_- = {_fmt_plain(omega_mode_1)} rad/s, omega_+ = {_fmt_plain(omega_mode_2)} rad/s",
            "advanced",
        ),
        _step(
            "Chaos, Lyapunov exponents, and non-integrability",
            "The phase space is 4-dimensional (θ₁, θ₂, ω₁, ω₂), yet only total energy E is conserved when b = 0. "
            "Because the system is non-integrable, trajectories remain deterministic yet diverge exponentially from perturbed initial conditions (positive maximal Lyapunov exponent) while conserving energy.",
            r"\lambda_{\max} = \lim_{t\to\infty}\lim_{\|\delta\mathbf{z}_0\|\to 0}\frac{1}{t}\ln\frac{\|\delta\mathbf{z}(t)\|}{\|\delta\mathbf{z}_0\|}",
            "lambda_max = lim_{t->inf} (1/t) * ln(|dz(t)| / |dz(0)|)",
            "advanced",
        ),
    ]

    dim_checks = [
        _make_dim_check(
            "Kinetic energy coupling term",
            r"m_2 l_1 l_2 \dot{\theta}_1 \dot{\theta}_2 \cos(\theta_1 - \theta_2)",
            DIM_ENERGY,
            DIM_M * (DIM_L ** 2) * (DIM_OMEGA ** 2),
            [
                (r"(m_1+m_2)l_1^{2}\dot{\theta}_1^{2}", DIM_M * (DIM_L ** 2) * (DIM_OMEGA ** 2)),
                (r"m_2 l_1 l_2\dot{\theta}_1\dot{\theta}_2", DIM_M * (DIM_L ** 2) * (DIM_OMEGA ** 2)),
                (r"m_2 g l_2 \cos\theta_2", DIM_M * DIM_A * DIM_L),
            ],
        ),
        _make_dim_check(
            "Angular acceleration equation (eom_2)",
            r"l_2\ddot{\theta}_2 + l_1\ddot{\theta}_1\cos\Delta - l_1\dot{\theta}_1^{2}\sin\Delta + g\sin\theta_2 = 0",
            DIM_A,
            DIM_A,
            [
                (r"l_2\ddot{\theta}_2", DIM_L * DIM_ALPHA),
                (r"l_1\dot{\theta}_1^{2}", DIM_L * (DIM_OMEGA ** 2)),
                (r"g\sin\theta_2", DIM_A),
            ],
        ),
    ]

    return {
        "system_type": "double_pendulum",
        "title": "Double Pendulum (Chaotic Coupled Oscillator)",
        "parameters_used": params,
        "equations_raw": equations,
        "steps_raw": steps,
        "symbols": symbols,
        "assumptions": [
            "Two rigid, massless rods of lengths l₁ and l₂ connected by ideal frictionless pin joints.",
            "Point masses m₁ and m₂ concentrated at the ends of each rod.",
            "Planar motion in a uniform downward gravitational field g.",
            "Deterministic system: chaos arises from nonlinear sensitivity to initial conditions, NOT randomness.",
        ],
        "analytical_summary": {
            "has_closed_form": False,
            "classification": "Non-integrable chaotic nonlinear Hamiltonian system" if b == 0 else "Damped nonlinear coupled system",
            "note": (
                "The double pendulum is a deterministic chaotic system with NO closed-form analytical solution "
                "for general initial conditions. Only the infinitesimally small-angle limit decouples into two linear normal modes."
            ),
            "key_quantities": {
                "initial_energy_j": E_0,
                "initial_ke_j": KE_0,
                "initial_pe_j": PE_0,
                "normal_mode_1_rad_s": omega_mode_1,
                "normal_mode_2_rad_s": omega_mode_2,
            },
        },
        "numerical_substitutions": [
            _sub("Total initial energy (above bottom)", rf"E_0 = {_fmt(E_0)}\,\text{{J}}", E_0, "J"),
            _sub("Normal mode frequency (in-phase)", rf"\omega_- = {_fmt(omega_mode_1)}\,\text{{rad/s}}", omega_mode_1, "rad/s"),
            _sub("Normal mode frequency (out-of-phase)", rf"\omega_+ = {_fmt(omega_mode_2)}\,\text{{rad/s}}", omega_mode_2, "rad/s"),
        ],
        "lagrangian": {
            "applicable": True,
            "kinetic_energy_latex": r"T = \frac{1}{2}(m_1+m_2)l_1^{2}\dot{\theta}_1^{2} + \frac{1}{2}m_2 l_2^{2}\dot{\theta}_2^{2} + m_2 l_1 l_2\dot{\theta}_1\dot{\theta}_2\cos(\theta_1-\theta_2)",
            "potential_energy_latex": r"V = -(m_1+m_2)gl_1\cos\theta_1 - m_2 gl_2\cos\theta_2",
            "lagrangian_latex": r"\mathcal{L} = T - V",
            "euler_lagrange_latex": [
                r"(m_1+m_2)l_1^{2}\ddot{\theta}_1 + m_2 l_1 l_2\ddot{\theta}_2\cos(\theta_1-\theta_2) + m_2 l_1 l_2\dot{\theta}_2^{2}\sin(\theta_1-\theta_2) + (m_1+m_2)gl_1\sin\theta_1 = 0",
                r"m_2 l_2^{2}\ddot{\theta}_2 + m_2 l_1 l_2\ddot{\theta}_1\cos(\theta_1-\theta_2) - m_2 l_1 l_2\dot{\theta}_1^{2}\sin(\theta_1-\theta_2) + m_2 gl_2\sin\theta_2 = 0",
            ],
            "dissipation_latex": r"\mathcal{R} = \frac{1}{2}b(\dot{\theta}_1^{2} + \dot{\theta}_2^{2})" if b > 0 else None,
            "note": "Internal joint tension forces vanish automatically in Lagrangian coordinates (θ₁, θ₂).",
        },
        "matrix_form": {
            "applicable": True,
            "state_vector_latex": r"\mathbf{z} = \begin{bmatrix}\theta_1 \\ \theta_2 \\ \omega_1 \\ \omega_2\end{bmatrix}",
            "equation_latex": r"\begin{bmatrix}\dot{\boldsymbol{\theta}} \\ \dot{\boldsymbol{\omega}}\end{bmatrix} = \begin{bmatrix}\boldsymbol{\omega} \\ \mathbf{M}(\boldsymbol{\theta})^{-1}\mathbf{c}(\boldsymbol{\theta},\boldsymbol{\omega})\end{bmatrix}",
            "state_equations_latex": [
                r"\mathbf{M}(\boldsymbol{\theta}) = \begin{bmatrix}(m_1+m_2)l_1^{2} & m_2 l_1 l_2\cos(\theta_1-\theta_2) \\ m_2 l_1 l_2\cos(\theta_1-\theta_2) & m_2 l_2^{2}\end{bmatrix}",
                r"\mathbf{c} = \begin{bmatrix}-m_2 l_1 l_2\omega_2^{2}\sin(\theta_1-\theta_2) - (m_1+m_2)gl_1\sin\theta_1 \\ m_2 l_1 l_2\omega_1^{2}\sin(\theta_1-\theta_2) - m_2 gl_2\sin\theta_2\end{bmatrix}",
            ],
            "jacobian_latex": rf"\mathbf{{M}}_0^{{-1}}\mathbf{{K}}_0 = {sp.latex(M_num.inv() * K_num)}",
            "equilibrium_note": "Downward (0, 0) is Lyapunov stable (linearly a pair of normal modes). Inverted (π, π) and mixed configurations (0, π), (π, 0) are unstable.",
            "eigenvalues_latex": rf"\omega_- = {_fmt(omega_mode_1)}\,\text{{rad/s}}, \quad \omega_+ = {_fmt(omega_mode_2)}\,\text{{rad/s}}",
            "note": "Mass matrix M(θ) is symmetric positive-definite for all angles, ensuring well-posed numerical integration.",
        },
        "dimensional_check": {
            "verified": all(c["consistent"] for c in dim_checks),
            "checks": dim_checks,
        },
        "analytical_vs_numerical": {
            "has_closed_form": False,
            "special_case_closed_form": False,
            "summary": "NO closed-form analytical solution exists for the general double pendulum; it is a classic example of deterministic Hamiltonian chaos.",
            "exact_method": "None in general. Only linearized infinitesimal oscillations around (0, 0) admit normal-mode sinusoidal solutions.",
            "numerical_recommendation": "Use small-step RK4 or adaptive RK45 with strict energy-drift monitoring. Compare two runs separated by δθ₀ = 0.001 rad to observe chaos divergence.",
            "approximation_note": "Long-time point predictions become sensitive to floating-point rounding after several Lyapunov times, even though statistical energy conservation holds.",
        },
    }


def _build_spring_mass(params: dict[str, Any], level: str) -> dict[str, Any]:
    m_val = params["mass"]
    k_val = params["k"]
    c_val = params["damping"]
    x0 = params["x0"]
    v0 = params["v0"]
    F0 = params["force_amplitude"]
    omega_d = params["force_frequency"]
    forcing_expr_str = params.get("forcing_expr")

    # Optional safe SymPy parsing of custom forcing expression F(t)
    t_sym = sp.Symbol("t", real=True)
    custom_force_latex: str | None = None
    if forcing_expr_str:
        parsed_force = safe_to_sympy(forcing_expr_str, {"t": t_sym})
        custom_force_latex = sp.latex(parsed_force)

    # SymPy symbolic setup
    m_s, c_s, k_s = sp.symbols("m c k", positive=True)
    x_fn = sp.Function("x")(t_sym)
    ode_hom = sp.Eq(m_s * sp.diff(x_fn, t_sym, 2) + c_s * sp.diff(x_fn, t_sym) + k_s * x_fn, 0)
    # Solve symbolically using SymPy dsolve for undamped and general case
    dsolve_undamped = sp.dsolve(ode_hom.subs(c_s, 0), x_fn)
    A_mat = sp.Matrix([[0, 1], [-k_s / m_s, -c_s / m_s]])
    eig_exprs = list(A_mat.eigenvals().keys())

    # Numerical quantities
    omega_0 = math.sqrt(k_val / m_val)
    f_0 = omega_0 / (2.0 * math.pi)
    T_0 = 1.0 / f_0
    c_crit = 2.0 * math.sqrt(m_val * k_val)
    zeta = c_val / c_crit
    gamma = c_val / (2.0 * m_val)

    if zeta == 0.0:
        regime = "undamped"
        omega_eff = omega_0
        hom_num_latex = rf"x_h(t) = {_fmt(x0)}\cos({_fmt(omega_0)}t) + {_fmt(v0 / omega_0)}\sin({_fmt(omega_0)}t)"
        hom_sym_latex = r"x_h(t) = x_0\cos(\omega_0 t) + \frac{v_0}{\omega_0}\sin(\omega_0 t)"
    elif abs(zeta - 1.0) <= 1e-6:
        regime = "critically_damped"
        omega_eff = 0.0
        C1 = x0
        C2 = v0 + omega_0 * x0
        hom_num_latex = rf"x_h(t) = \left({_fmt(C1)} + {_fmt(C2)}t\right)e^{{-{_fmt(omega_0)}t}}"
        hom_sym_latex = r"x_h(t) = (C_1 + C_2 t)e^{-\omega_0 t}"
    elif zeta < 1.0:
        regime = "underdamped"
        omega_eff = omega_0 * math.sqrt(1.0 - zeta**2)
        C1 = x0
        C2 = (v0 + gamma * x0) / omega_eff
        hom_num_latex = rf"x_h(t) = e^{{-{_fmt(gamma)}t}}\!\left({_fmt(C1)}\cos({_fmt(omega_eff)}t) + {_fmt(C2)}\sin({_fmt(omega_eff)}t)\right)"
        hom_sym_latex = r"x_h(t) = e^{-\zeta\omega_0 t}\!\left(C_1\cos(\omega_d t) + C_2\sin(\omega_d t)\right)"
    else:
        regime = "overdamped"
        sqrt_term = math.sqrt(zeta**2 - 1.0)
        r1 = -gamma + omega_0 * sqrt_term
        r2 = -gamma - omega_0 * sqrt_term
        omega_eff = 0.0
        C1 = (v0 - r2 * x0) / (r1 - r2)
        C2 = x0 - C1
        hom_num_latex = rf"x_h(t) = {_fmt(C1)}e^{{{_fmt(r1)}t}} + {_fmt(C2)}e^{{{_fmt(r2)}t}}"
        hom_sym_latex = r"x_h(t) = C_1 e^{r_1 t} + C_2 e^{r_2 t}"

    # Forced steady-state harmonic response
    is_forced = (F0 != 0.0 and omega_d > 0.0) or bool(custom_force_latex)
    ss_amp: float | None = None
    ss_phase: float | None = None
    res_freq: float | None = omega_0 * math.sqrt(1.0 - 2.0 * zeta**2) if zeta < 1.0 / math.sqrt(2.0) else None
    if F0 != 0.0 and omega_d > 0.0:
        denom = math.hypot(omega_0**2 - omega_d**2, 2.0 * zeta * omega_0 * omega_d)
        ss_amp = abs(F0 / m_val) / denom if denom > 0 else math.inf
        ss_phase = math.atan2(2.0 * zeta * omega_0 * omega_d, omega_0**2 - omega_d**2)

    KE_0 = 0.5 * m_val * v0**2
    PE_0 = 0.5 * k_val * x0**2
    E_0 = KE_0 + PE_0
    force_rhs_latex = custom_force_latex if custom_force_latex else (rf"{_fmt(F0)}\cos({_fmt(omega_d)}t)" if (F0 != 0.0 and omega_d > 0.0) else "0")

    symbols = [
        _sym("x", "x", "Displacement from equilibrium", "m", "L", x0),
        _sym("v", r"\dot{x}", "Velocity", "m/s", "L T^{-1}", v0),
        _sym("m", "m", "Mass", "kg", "M", m_val),
        _sym("c", "c", "Viscous damping coefficient", "N·s/m", "M T^{-1}", c_val),
        _sym("k", "k", "Spring stiffness constant", "N/m", "M T^{-2}", k_val),
        _sym("omega_0", r"\omega_0", "Undamped natural frequency", "rad/s", "T^{-1}", omega_0),
        _sym("zeta", r"\zeta", "Damping ratio c / (2√(mk))", "1", "1", zeta),
    ]
    if F0 != 0.0:
        symbols.append(_sym("F_0", "F_0", "Driving force amplitude", "N", "M L T^{-2}", F0))
        symbols.append(_sym("omega_f", r"\omega_f", "Driving angular frequency", "rad/s", "T^{-1}", omega_d))

    equations = [
        _eq(
            "governing_ode",
            "Governing Spring-Mass-Damper ODE",
            r"m\ddot{x} + c\dot{x} + kx = F(t)",
            "m*x'' + c*x' + k*x = F(t)",
            "governing_ode",
            is_exact=True,
            numerical_latex=rf"{_fmt(m_val)}\ddot{{x}} + {_fmt(c_val)}\dot{{x}} + {_fmt(k_val)}x = {force_rhs_latex}",
            min_level="beginner",
        ),
        _eq(
            "natural_frequency",
            "Natural Frequency & Damping Ratio",
            r"\omega_0 = \sqrt{\frac{k}{m}}, \qquad \zeta = \frac{c}{2\sqrt{mk}}, \qquad T_0 = 2\pi\sqrt{\frac{m}{k}}",
            "omega_0 = sqrt(k/m), zeta = c / (2*sqrt(m*k)), T_0 = 2*pi*sqrt(m/k)",
            "analytical",
            is_exact=True,
            numerical_latex=rf"\omega_0 = {_fmt(omega_0)}\,\text{{rad/s}}, \quad \zeta = {_fmt(zeta)}\ (\text{{{regime.replace('_', ' ')}}}), \quad T_0 = {_fmt(T_0)}\,\text{{s}}",
            min_level="beginner",
        ),
        _eq(
            "energy",
            "Mechanical Energy",
            r"E = \frac{1}{2}m\dot{x}^{2} + \frac{1}{2}kx^{2}",
            "E = 0.5*m*x'^2 + 0.5*k*x^2",
            "energy",
            is_exact=True,
            numerical_latex=rf"E_0 = {_fmt(KE_0)} + {_fmt(PE_0)} = {_fmt(E_0)}\,\text{{J}}",
            min_level="beginner",
        ),
        _eq(
            "homogeneous_solution",
            f"Analytical Homogeneous Solution ({regime.replace('_', ' ').title()})",
            hom_sym_latex,
            f"Regime: {regime}",
            "analytical",
            is_exact=True,
            numerical_latex=hom_num_latex,
            min_level="undergraduate",
        ),
        _eq(
            "steady_state",
            "Forced Steady-State Amplitude & Phase",
            r"A(\omega_f) = \frac{F_0/m}{\sqrt{(\omega_0^{2}-\omega_f^{2})^{2} + (2\zeta\omega_0\omega_f)^{2}}}, \quad \tan\phi = \frac{2\zeta\omega_0\omega_f}{\omega_0^{2}-\omega_f^{2}}",
            "A = (F0/m) / sqrt((omega_0^2 - omega_f^2)^2 + (2*zeta*omega_0*omega_f)^2)",
            "analytical",
            is_exact=True,
            numerical_latex=(rf"A = {_fmt(ss_amp)}\,\text{{m}}, \quad \phi = {_fmt(ss_phase)}\,\text{{rad}}" if (ss_amp is not None and ss_phase is not None) else None),
            min_level="undergraduate",
        ),
        _eq(
            "lagrangian",
            "Lagrangian & Rayleigh Dissipation",
            r"\mathcal{L} = \frac{1}{2}m\dot{x}^{2} - \frac{1}{2}kx^{2}, \qquad \mathcal{R} = \frac{1}{2}c\dot{x}^{2}",
            "L = 0.5*m*x'^2 - 0.5*k*x^2, R = 0.5*c*x'^2",
            "lagrangian",
            is_exact=True,
            min_level="advanced",
        ),
        _eq(
            "state_space",
            "Linear State-Space Matrix Form",
            rf"\frac{{d}}{{dt}}\begin{{bmatrix}}x \\ v\end{{bmatrix}} = {sp.latex(A_mat)}\begin{{bmatrix}}x \\ v\end{{bmatrix}} + \begin{{bmatrix}}0 \\ F(t)/m\end{{bmatrix}}",
            "d/dt [x, v] = [[0, 1], [-k/m, -c/m]]*[x, v] + [0, F(t)/m]",
            "state_space",
            is_exact=True,
            min_level="advanced",
        ),
    ]

    steps = [
        _step(
            "Balance the forces on the mass",
            f"The spring pulls the mass back toward x = 0 with Hooke's law F_s = −kx, while friction/damping resists motion with F_d = −cv. "
            f"At t = 0, total stored energy is E₀ = {_fmt_plain(E_0)} J.",
            r"F_{\text{net}} = -kx - c\dot{x} + F(t) = m\ddot{x}",
            "m*x'' = -k*x - c*x' + F(t)",
            "beginner",
        ),
        _step(
            "Find the oscillation speed and damping type",
            f"Stiffer springs (larger k) oscillate faster; heavier masses (larger m) oscillate slower. "
            f"Your system has natural frequency ω₀ = {_fmt_plain(omega_0)} rad/s (period {_fmt_plain(T_0)} s) and damping ratio ζ = {_fmt_plain(zeta)}, which classifies it as **{regime.replace('_', ' ')}**.",
            rf"\omega_0 = \sqrt{{\frac{{{_fmt(k_val)}}}{{{_fmt(m_val)}}}}} = {_fmt(omega_0)}\,\text{{rad/s}}, \qquad \zeta = \frac{{{_fmt(c_val)}}}{{2\sqrt{{{_fmt(m_val)}\cdot{_fmt(k_val)}}}}} = {_fmt(zeta)}",
            f"omega_0 = {_fmt_plain(omega_0)} rad/s, zeta = {_fmt_plain(zeta)} ({regime})",
            "beginner",
        ),
        _step(
            "Solve the characteristic equation",
            "Assuming x(t) = e^{rt} converts the differential equation into the quadratic characteristic equation m r² + c r + k = 0. "
            "The sign of the discriminant c² − 4mk determines whether motion oscillates (underdamped), settles fastest without overshoot (critically damped), or decays slowly (overdamped).",
            r"r^{2} + 2\zeta\omega_0 r + \omega_0^{2} = 0 \implies r = -\zeta\omega_0 \pm \omega_0\sqrt{\zeta^{2} - 1}",
            "r = -zeta*omega_0 +/- omega_0*sqrt(zeta^2 - 1)",
            "undergraduate",
        ),
        _step(
            "Apply initial conditions (x₀, v₀)",
            f"Substituting x(0) = {_fmt_plain(x0)} m and ẋ(0) = {_fmt_plain(v0)} m/s uniquely fixes the integration constants for the {regime.replace('_', ' ')} regime (SymPy undamped reference: {sp.latex(dsolve_undamped)}).",
            hom_num_latex,
            f"Exact homogeneous solution for {regime}",
            "undergraduate",
        ),
        _step(
            "Forced response and resonance",
            (f"With harmonic forcing F(t) = {_fmt_plain(F0)} cos({_fmt_plain(omega_d)} t), the steady-state amplitude is A = {_fmt_plain(ss_amp)} m with phase lag φ = {_fmt_plain(ss_phase)} rad. " if (ss_amp is not None and ss_phase is not None) else "When a periodic driving force F₀ cos(ω_f t) is applied near ω₀, the amplitude peaks sharply at the resonance frequency ω_r = ω₀√(1 − 2ζ²). ")
            + (f"For your damping ratio, the resonance peak occurs at ω_r = {_fmt_plain(res_freq)} rad/s." if res_freq is not None else "Because ζ ≥ 1/√2, there is no resonant peak above the static deflection F₀/k."),
            rf"A(\omega_f) = \frac{{F_0/m}}{{\sqrt{{(\omega_0^{{2}}-\omega_f^{{2}})^{{2}} + (2\zeta\omega_0\omega_f)^{{2}}}}}}",
            "Resonance amplitude formula",
            "undergraduate",
        ),
        _step(
            "Lagrangian with Rayleigh dissipation",
            "The Euler-Lagrange equation augmented by the Rayleigh dissipation function ℛ = ½c ẋ² recovers the damped oscillator ODE directly from energy scalars.",
            r"\frac{d}{dt}\frac{\partial \mathcal{L}}{\partial \dot{x}} - \frac{\partial \mathcal{L}}{\partial x} + \frac{\partial \mathcal{R}}{\partial \dot{x}} = F(t)",
            "d/dt(dL/dx') - dL/dx + dR/dx' = F(t)",
            "advanced",
        ),
        _step(
            "State-space matrix and SymPy eigenvalues",
            "Rewriting the ODE in state-space form z = [x, v]ᵀ lets us read stability directly from the eigenvalues of A. "
            "Both eigenvalues have negative real part when c > 0 (asymptotically stable focus/node), and lie on the imaginary axis when c = 0 (marginally stable center).",
            rf"\mathbf{{A}} = {sp.latex(A_mat)}, \qquad \lambda_{{1,2}} = {sp.latex(eig_exprs[0])},\ {sp.latex(eig_exprs[1])}",
            "Eigenvalues of A = [[0, 1], [-k/m, -c/m]]",
            "advanced",
        ),
    ]

    dim_checks = [
        _make_dim_check(
            "Force balance ODE",
            r"m\ddot{x} + c\dot{x} + kx = F(t)",
            DIM_FORCE,
            DIM_FORCE,
            [
                (r"m\ddot{x}", DIM_M * DIM_A),
                (r"c\dot{x}", DIM_C_LINEAR * DIM_V),
                (r"kx", DIM_K_SPRING * DIM_L),
                (r"F(t)", DIM_FORCE),
            ],
        ),
        _make_dim_check(
            "Natural frequency & damping ratio",
            r"\omega_0 = \sqrt{k/m}, \quad \zeta = c/(2\sqrt{mk})",
            DIM_OMEGA,
            (DIM_K_SPRING / DIM_M).sqrt(),
            [
                (r"\sqrt{k/m}", (DIM_K_SPRING / DIM_M).sqrt()),
                (r"c/\sqrt{mk}", DIM_C_LINEAR / (DIM_M * DIM_K_SPRING).sqrt()),
            ],
        ),
    ]
    # Note: fix second check terms comparison — separate into two clean checks so terms match lhs_dim!
    dim_checks[1] = _make_dim_check(
        "Natural frequency",
        r"\omega_0 = \sqrt{k/m}",
        DIM_OMEGA,
        (DIM_K_SPRING / DIM_M).sqrt(),
        [(r"\sqrt{k/m}", (DIM_K_SPRING / DIM_M).sqrt())],
    )
    dim_checks.append(
        _make_dim_check(
            "Damping ratio (dimensionless)",
            r"\zeta = \frac{c}{2\sqrt{mk}}",
            DIM_1,
            DIM_C_LINEAR / (DIM_M * DIM_K_SPRING).sqrt(),
            [(r"c/\sqrt{mk}", DIM_C_LINEAR / (DIM_M * DIM_K_SPRING).sqrt())],
        )
    )

    return {
        "system_type": "spring_mass",
        "title": "Damped / Driven Spring-Mass Oscillator",
        "parameters_used": params,
        "equations_raw": equations,
        "steps_raw": steps,
        "symbols": symbols,
        "assumptions": [
            "Linear Hookean spring obeying F = −kx (valid within elastic limit).",
            "Linear viscous damping force proportional to velocity: F_d = −cv.",
            "Ideal massless spring; all inertia concentrated in mass m.",
            "One-dimensional horizontal motion (or vertical measured from static equilibrium).",
        ],
        "analytical_summary": {
            "has_closed_form": not bool(custom_force_latex),
            "classification": f"{regime.replace('_', ' ').title()} {'driven' if is_forced else 'free'} linear oscillator",
            "note": (
                "Exact closed-form elementary solutions exist for all unforced and harmonically forced regimes "
                f"(currently {regime.replace('_', ' ')} with ζ = {_fmt_plain(zeta)})."
                + (" Custom forcing expression may require numerical integration." if custom_force_latex else "")
            ),
            "key_quantities": {
                "natural_frequency_rad_s": omega_0,
                "natural_period_s": T_0,
                "damping_ratio": zeta,
                "critical_damping": c_crit,
                "regime": regime,
                "damped_frequency_rad_s": omega_eff,
                "resonance_frequency_rad_s": res_freq,
                "steady_state_amplitude_m": ss_amp,
                "steady_state_phase_rad": ss_phase,
                "initial_energy_j": E_0,
            },
        },
        "numerical_substitutions": [
            _sub("Natural angular frequency", rf"\omega_0 = \sqrt{{{_fmt(k_val)}/{_fmt(m_val)}}} = {_fmt(omega_0)}\,\text{{rad/s}}", omega_0, "rad/s"),
            _sub("Critical damping coefficient", rf"c_c = 2\sqrt{{mk}} = {_fmt(c_crit)}\,\text{{N}}\!\cdot\!\text{{s/m}}", c_crit, "N·s/m"),
            _sub("Damping ratio", rf"\zeta = c/c_c = {_fmt(zeta)}", zeta, "1"),
            _sub("Initial mechanical energy", rf"E_0 = {_fmt(E_0)}\,\text{{J}}", E_0, "J"),
        ] + (
            [_sub("Steady-state amplitude", rf"A = {_fmt(ss_amp)}\,\text{{m}}", ss_amp, "m")]
            if (ss_amp is not None and math.isfinite(ss_amp))
            else []
        ),
        "lagrangian": {
            "applicable": True,
            "kinetic_energy_latex": r"T = \frac{1}{2}m\dot{x}^{2}",
            "potential_energy_latex": r"V = \frac{1}{2}kx^{2}",
            "lagrangian_latex": r"\mathcal{L} = \frac{1}{2}m\dot{x}^{2} - \frac{1}{2}kx^{2}",
            "euler_lagrange_latex": [
                r"\frac{d}{dt}\frac{\partial \mathcal{L}}{\partial \dot{x}} - \frac{\partial \mathcal{L}}{\partial x} + \frac{\partial \mathcal{R}}{\partial \dot{x}} = F(t)",
                r"m\ddot{x} + c\dot{x} + kx = F(t)",
            ],
            "dissipation_latex": r"\mathcal{R} = \frac{1}{2}c\dot{x}^{2}",
            "note": "Generalized coordinate x measures displacement from equilibrium.",
        },
        "matrix_form": {
            "applicable": True,
            "state_vector_latex": r"\mathbf{z} = \begin{bmatrix}x \\ v\end{bmatrix}",
            "equation_latex": rf"\dot{{\mathbf{{z}}}} = {sp.latex(A_mat)}\mathbf{{z}} + \begin{{bmatrix}}0 \\ F(t)/m\end{{bmatrix}}",
            "state_equations_latex": [
                r"\dot{x} = v",
                r"\dot{v} = -\frac{k}{m}x - \frac{c}{m}v + \frac{F(t)}{m}",
            ],
            "jacobian_latex": sp.latex(A_mat),
            "equilibrium_note": f"Unique equilibrium at (0, 0) for F=0; classification: {regime.replace('_', ' ')}.",
            "eigenvalues_latex": rf"\lambda_{{1,2}} = {sp.latex(eig_exprs[0])},\ {sp.latex(eig_exprs[1])}",
            "note": "Exact linear time-invariant (LTI) state-space representation.",
        },
        "dimensional_check": {
            "verified": all(c["consistent"] for c in dim_checks),
            "checks": dim_checks,
        },
        "analytical_vs_numerical": {
            "has_closed_form": not bool(custom_force_latex),
            "special_case_closed_form": True,
            "summary": "Linear constant-coefficient ODE with exact closed-form solutions for free and sinusoidal driving.",
            "exact_method": "Characteristic roots for homogeneous solution + method of undetermined coefficients (or Laplace transform) for forced response.",
            "numerical_recommendation": "Use Velocity Verlet for undamped oscillators or RK4 for damped/forced runs; great benchmark for checking solver accuracy against the exact formula.",
            "approximation_note": "Custom non-elementary forcing functions F(t) are evaluated safely via AST and integrated numerically.",
        },
    }


def _build_projectile(params: dict[str, Any], level: str) -> dict[str, Any]:
    v0 = params["v0"]
    theta = params["angle_rad"]
    x0 = params["x0"]
    y0 = params["y0"]
    g = params["gravity"]
    m = params["mass"]
    drag = params["drag"]

    vx0 = v0 * math.cos(theta)
    vy0 = v0 * math.sin(theta)

    # SymPy symbolic integration for ideal trajectory
    t_s, g_s, vx0_s, vy0_s, x0_s, y0_s = sp.symbols("t g v_0x v_0y x_0 y_0", real=True)
    x_t = x0_s + sp.integrate(vx0_s, (t_s, 0, t_s))
    vy_t = vy0_s + sp.integrate(-g_s, (t_s, 0, t_s))
    y_t = y0_s + sp.integrate(vy_t, (t_s, 0, t_s))

    # Exact ideal landing time from y0 + vy0*t - 0.5*g*t^2 = 0
    disc = vy0**2 + 2.0 * g * y0
    t_flight = (vy0 + math.sqrt(max(disc, 0.0))) / g
    t_apex = max(vy0 / g, 0.0)
    max_height = y0 + (vy0**2) / (2.0 * g) if vy0 > 0 else y0
    horiz_range = vx0 * t_flight
    range_level = (v0**2 * math.sin(2.0 * theta)) / g
    KE_0 = 0.5 * m * v0**2
    PE_0 = m * g * y0

    has_drag = drag > 0.0

    symbols = [
        _sym("x", "x", "Horizontal position", "m", "L", x0),
        _sym("y", "y", "Vertical height", "m", "L", y0),
        _sym("v_0", "v_0", "Initial launch speed", "m/s", "L T^{-1}", v0),
        _sym("theta", r"\theta", "Launch angle above horizontal", "rad", "1", theta),
        _sym("g", "g", "Gravitational acceleration", "m/s²", "L T^{-2}", g),
        _sym("m", "m", "Projectile mass", "kg", "M", m),
        _sym("c_d", "c_d", "Quadratic air drag coefficient (½ρC_dA)", "kg/m", "M L^{-1}", drag),
    ]

    equations = [
        _eq(
            "kinematics_xy",
            "Ideal Parametric Equations (No Drag)",
            r"x(t) = x_0 + v_0\cos\theta\cdot t, \qquad y(t) = y_0 + v_0\sin\theta\cdot t - \frac{1}{2}gt^{2}",
            "x(t) = x0 + v0*cos(theta)*t; y(t) = y0 + v0*sin(theta)*t - 0.5*g*t^2",
            "analytical",
            is_exact=not has_drag,
            numerical_latex=rf"x(t) = {_fmt(x0)} + {_fmt(vx0)}t, \quad y(t) = {_fmt(y0)} + {_fmt(vy0)}t - {_fmt(0.5 * g)}t^{{2}}",
            min_level="beginner",
        ),
        _eq(
            "summary_metrics",
            "Time of Flight, Max Height & Range (No Drag)",
            r"t_f = \frac{v_{0y} + \sqrt{v_{0y}^{2}+2gy_0}}{g}, \quad H = y_0 + \frac{v_{0y}^{2}}{2g}, \quad R = v_{0x}t_f",
            "t_f = (vy0 + sqrt(vy0^2 + 2*g*y0))/g; H = y0 + vy0^2/(2*g); R = vx0*t_f",
            "analytical",
            is_exact=not has_drag,
            numerical_latex=rf"t_f = {_fmt(t_flight)}\,\text{{s}}, \quad H = {_fmt(max_height)}\,\text{{m}}, \quad R = {_fmt(horiz_range)}\,\text{{m}}",
            min_level="beginner",
        ),
        _eq(
            "drag_ode",
            "Governing ODE with Quadratic Air Drag" if has_drag else "Governing Acceleration ODE",
            (r"m\ddot{\mathbf{r}} = -mg\hat{\mathbf{j}} - c_d\|\mathbf{v}\|\mathbf{v}" if has_drag else r"\ddot{x} = 0, \qquad \ddot{y} = -g"),
            ("m*r'' = -m*g*j_hat - c_d*|v|*v" if has_drag else "x'' = 0, y'' = -g"),
            "governing_ode",
            is_exact=True,
            min_level="undergraduate",
        ),
        _eq(
            "trajectory_yx",
            "Cartesian Parabola y(x) (No Drag)",
            r"y(x) = y_0 + (x - x_0)\tan\theta - \frac{g(x - x_0)^{2}}{2v_0^{2}\cos^{2}\theta}",
            "y(x) = y0 + (x-x0)*tan(theta) - g*(x-x0)^2 / (2*v0^2*cos(theta)^2)",
            "analytical",
            is_exact=not has_drag,
            min_level="undergraduate",
        ),
        _eq(
            "lagrangian",
            "Ideal Lagrangian",
            r"\mathcal{L} = \frac{1}{2}m(\dot{x}^{2} + \dot{y}^{2}) - mgy",
            "L = 0.5*m*(x'^2 + y'^2) - m*g*y",
            "lagrangian",
            is_exact=not has_drag,
            min_level="advanced",
        ),
        _eq(
            "state_space",
            "State-Space Vector Field",
            (r"\dot{\mathbf{z}} = \begin{bmatrix}v_x \\ v_y \\ -(c_d/m)\|\mathbf{v}\|v_x \\ -g - (c_d/m)\|\mathbf{v}\|v_y\end{bmatrix}" if has_drag else r"\frac{d}{dt}\begin{bmatrix}x\\y\\v_x\\v_y\end{bmatrix} = \begin{bmatrix}0&0&1&0\\0&0&0&1\\0&0&0&0\\0&0&0&0\end{bmatrix}\mathbf{z} + \begin{bmatrix}0\\0\\0\\-g\end{bmatrix}"),
            "d/dt [x, y, vx, vy] = [vx, vy, ax, ay]",
            "state_space",
            is_exact=True,
            min_level="advanced",
        ),
    ]

    steps = [
        _step(
            "Split launch velocity into horizontal and vertical parts",
            f"A projectile launched at {_fmt_plain(v0)} m/s and {math.degrees(theta):.1f}° starts with horizontal speed v₀ₓ = {_fmt_plain(vx0)} m/s and upward speed v₀ᵧ = {_fmt_plain(vy0)} m/s.",
            rf"v_{{0x}} = {_fmt(v0)}\cos({math.degrees(theta):.1f}^\circ) = {_fmt(vx0)}\,\text{{m/s}}, \quad v_{{0y}} = {_fmt(v0)}\sin({math.degrees(theta):.1f}^\circ) = {_fmt(vy0)}\,\text{{m/s}}",
            f"vx0 = {_fmt_plain(vx0)} m/s, vy0 = {_fmt_plain(vy0)} m/s",
            "beginner",
        ),
        _step(
            "Combine gravity and forward motion",
            "Without air drag, horizontal speed never changes while gravity pulls the vertical speed downward by g every second, tracing a symmetric parabola."
            + (f" Note: with drag c_d = {_fmt_plain(drag)} kg/m enabled, air resistance continuously slows both components so the real trajectory falls shorter than the ideal numbers below!" if has_drag else ""),
            rf"x(t) = {sp.latex(x_t)}, \qquad y(t) = {sp.latex(y_t)}",
            "x(t) = x0 + v0x*t; y(t) = y0 + v0y*t - 0.5*g*t^2",
            "beginner",
        ),
        _step(
            "Ideal landing time, peak height, and range",
            f"Ignoring air drag, the projectile reaches peak height H = {_fmt_plain(max_height)} m at t = {_fmt_plain(t_apex)} s, hits y = 0 at t_f = {_fmt_plain(t_flight)} s, and travels R = {_fmt_plain(horiz_range)} m horizontally. "
            f"(From level ground y₀ = 0, maximum range occurs at θ = 45°: R_level = v₀²sin(2θ)/g = {_fmt_plain(range_level)} m.)",
            rf"H = {_fmt(max_height)}\,\text{{m}}, \qquad t_f = {_fmt(t_flight)}\,\text{{s}}, \qquad R = {_fmt(horiz_range)}\,\text{{m}}",
            f"H = {_fmt_plain(max_height)} m, t_f = {_fmt_plain(t_flight)} s, R = {_fmt_plain(horiz_range)} m",
            "beginner",
        ),
        _step(
            "Integrate the coupled equations of motion (SymPy)",
            "In vacuum, the x and y ODEs decouple completely and integrate directly in closed form using SymPy.",
            r"\ddot{x}=0 \implies x(t)=x_0+v_{0x}t, \qquad \ddot{y}=-g \implies y(t)=y_0+v_{0y}t-\frac{1}{2}gt^{2}",
            "Integrate x'' = 0 and y'' = -g twice with initial conditions",
            "undergraduate",
        ),
        _step(
            "Eliminate time for the trajectory y(x)",
            "Substituting t = (x − x₀)/(v₀ cos θ) into y(t) proves the ideal path is a downward-opening parabola.",
            r"y(x) = y_0 + (x - x_0)\tan\theta - \frac{g(x - x_0)^{2}}{2v_0^{2}\cos^{2}\theta}",
            "Eliminate t to get parabolic trajectory y(x)",
            "undergraduate",
        ),
        _step(
            "Effect of quadratic aerodynamic drag",
            "When c_d > 0, the drag force −c_d √(vₓ² + vᵧ²) (vₓ, vᵧ) couples the horizontal and vertical equations nonlinearly. "
            "No elementary closed-form solution exists in 2D, so numerical integration (RK4 / adaptive RK45) is required.",
            r"\ddot{x} = -\frac{c_d}{m}\sqrt{\dot{x}^{2}+\dot{y}^{2}}\,\dot{x}, \qquad \ddot{y} = -g - \frac{c_d}{m}\sqrt{\dot{x}^{2}+\dot{y}^{2}}\,\dot{y}",
            "Nonlinear coupled ODEs with quadratic drag require numerical integration",
            "advanced",
        ),
        _step(
            "Lagrangian symmetry and momentum conservation",
            "In the ideal case, ℒ = ½m(ẋ² + ẏ²) − mgy has no explicit x dependence (x is a cyclic coordinate), so by Noether's theorem horizontal momentum pₓ = m ẋ is strictly conserved.",
            r"\frac{\partial \mathcal{L}}{\partial x} = 0 \implies p_x = \frac{\partial \mathcal{L}}{\partial \dot{x}} = m\dot{x} = \text{const}",
            "Cyclic coordinate x => p_x = m*vx is conserved (ideal case)",
            "advanced",
        ),
    ]

    dim_checks = [
        _make_dim_check(
            "Vertical position equation",
            r"y(t) = y_0 + v_{0y}t - \frac{1}{2}gt^{2}",
            DIM_L,
            DIM_L,
            [
                ("y_0", DIM_L),
                ("v_{0y}t", DIM_V * DIM_T),
                (r"\frac{1}{2}gt^{2}", DIM_A * (DIM_T ** 2)),
            ],
        ),
        _make_dim_check(
            "Level-ground range formula",
            r"R = \frac{v_0^{2}\sin(2\theta)}{g}",
            DIM_L,
            (DIM_V ** 2) / DIM_A,
            [(r"v_0^{2}/g", (DIM_V ** 2) / DIM_A)],
        ),
        _make_dim_check(
            "Quadratic drag force term",
            r"F_d = c_d \|\mathbf{v}\| \mathbf{v}",
            DIM_FORCE,
            (DIM_M / DIM_L) * (DIM_V ** 2),
            [(r"c_d v^{2}", (DIM_M / DIM_L) * (DIM_V ** 2))],
        ),
    ]

    return {
        "system_type": "projectile",
        "title": "Projectile Motion" + (" (with Air Drag)" if has_drag else " (Ideal Vacuum)"),
        "parameters_used": params,
        "equations_raw": equations,
        "steps_raw": steps,
        "symbols": symbols,
        "assumptions": [
            "Uniform flat-Earth gravitational acceleration g (curvature & Coriolis neglected).",
            "No wind velocity; drag (if enabled) opposes instantaneous velocity.",
            "Point mass projectile with no spin / Magnus lift.",
        ],
        "analytical_summary": {
            "has_closed_form": not has_drag,
            "classification": "Nonlinear coupled 2D ODE (drag)" if has_drag else "Exact decoupled parabolic kinematics",
            "note": (
                "Exact closed-form solutions exist for drag = 0. "
                "When quadratic drag c_d > 0, x(t) and y(t) are nonlinearly coupled and MUST be integrated numerically."
            ),
            "key_quantities": {
                "vx0_m_s": vx0,
                "vy0_m_s": vy0,
                "ideal_time_of_flight_s": t_flight,
                "ideal_time_to_apex_s": t_apex,
                "ideal_max_height_m": max_height,
                "ideal_range_m": horiz_range,
                "initial_energy_j": KE_0 + PE_0,
            },
        },
        "numerical_substitutions": [
            _sub("Initial velocity components", rf"v_{{0x}} = {_fmt(vx0)}\,\text{{m/s}},\ v_{{0y}} = {_fmt(vy0)}\,\text{{m/s}}", v0, "m/s"),
            _sub("Ideal time of flight", rf"t_f = {_fmt(t_flight)}\,\text{{s}}", t_flight, "s"),
            _sub("Ideal max height", rf"H = {_fmt(max_height)}\,\text{{m}}", max_height, "m"),
            _sub("Ideal horizontal range", rf"R = {_fmt(horiz_range)}\,\text{{m}}", horiz_range, "m"),
        ],
        "lagrangian": {
            "applicable": True,
            "kinetic_energy_latex": r"T = \frac{1}{2}m(\dot{x}^{2} + \dot{y}^{2})",
            "potential_energy_latex": r"V = mgy",
            "lagrangian_latex": r"\mathcal{L} = \frac{1}{2}m(\dot{x}^{2} + \dot{y}^{2}) - mgy",
            "euler_lagrange_latex": [
                r"m\ddot{x} = Q_x",
                r"m\ddot{y} + mg = Q_y",
            ],
            "dissipation_latex": r"\mathbf{Q} = -c_d\|\mathbf{v}\|\mathbf{v}" if has_drag else None,
            "note": "Non-conservative drag enters as generalized force Q when c_d > 0.",
        },
        "matrix_form": {
            "applicable": True,
            "state_vector_latex": r"\mathbf{z} = \begin{bmatrix}x \\ y \\ v_x \\ v_y\end{bmatrix}",
            "equation_latex": (r"\dot{\mathbf{z}} = \begin{bmatrix}v_x \\ v_y \\ -(c_d/m)\|\mathbf{v}\|v_x \\ -g - (c_d/m)\|\mathbf{v}\|v_y\end{bmatrix}" if has_drag else r"\dot{\mathbf{z}} = \begin{bmatrix}0&0&1&0\\0&0&0&1\\0&0&0&0\\0&0&0&0\end{bmatrix}\mathbf{z} + \begin{bmatrix}0\\0\\0\\-g\end{bmatrix}"),
            "state_equations_latex": [
                r"\dot{x} = v_x, \quad \dot{y} = v_y",
                r"\dot{v}_x = -(c_d/m)\|\mathbf{v}\|v_x" if has_drag else r"\dot{v}_x = 0",
                r"\dot{v}_y = -g - (c_d/m)\|\mathbf{v}\|v_y" if has_drag else r"\dot{v}_y = -g",
            ],
            "jacobian_latex": None,
            "equilibrium_note": "No static equilibrium exists for g > 0; simulation terminates on ground impact (y = 0).",
            "eigenvalues_latex": None,
            "note": "Linear affine system when drag = 0; nonlinear coupled system when drag > 0.",
        },
        "dimensional_check": {
            "verified": all(c["consistent"] for c in dim_checks),
            "checks": dim_checks,
        },
        "analytical_vs_numerical": {
            "has_closed_form": not has_drag,
            "special_case_closed_form": True,
            "summary": "Closed-form parabolic kinematics apply exactly when drag = 0; quadratic air resistance breaks closed-form integrability in 2D.",
            "exact_method": "Direct integration of x'' = 0 and y'' = -g when c_d = 0.",
            "numerical_recommendation": "Use RK4 or adaptive RK45 when air drag is enabled, checking ground-crossing interpolation.",
            "approximation_note": ("Drag is currently active (c_d > 0); displayed R, H, t_f are ideal vacuum baselines for comparison." if has_drag else "Drag is zero, so analytical formulas match exact simulation trajectory."),
        },
    }


def _build_inclined_plane(params: dict[str, Any], level: str) -> dict[str, Any]:
    m = params["mass"]
    theta = params["angle_rad"]
    g = params["gravity"]
    mu_s = params["mu_s"]
    mu_k = params["mu_k"]
    x0 = params["x0"]
    v0 = params["v0"]

    # SymPy threshold condition derivation
    m_s, g_s, th_s, mus_s, muk_s = sp.symbols("m g theta mu_s mu_k", positive=True)
    W_par_s = m_s * g_s * sp.sin(th_s)
    N_s = m_s * g_s * sp.cos(th_s)
    fs_max_s = mus_s * N_s
    # Solve W_par_s = fs_max_s for tan(theta)
    crit_ratio = sp.simplify(sp.solve(sp.Eq(W_par_s, fs_max_s), sp.sin(th_s))[0] / sp.cos(th_s))

    W_par = m * g * math.sin(theta)
    W_perp = m * g * math.cos(theta)
    N_val = max(W_perp, 0.0)
    fs_max = mu_s * N_val
    fk_val = mu_k * N_val
    tan_theta = math.tan(theta) if abs(math.cos(theta)) > 1e-9 else math.inf
    critical_angle = math.atan(mu_s)

    if abs(v0) > 1e-9:
        # Already sliding
        direction = 1.0 if v0 > 0 else -1.0
        f_actual = -direction * fk_val
        net_force = W_par + f_actual
        accel = net_force / m
        motion_state = "sliding_downslope" if v0 > 0 else "sliding_upslope"
    elif W_par > fs_max:
        f_actual = -fk_val
        net_force = W_par - fk_val
        accel = net_force / m
        motion_state = "breaks_free_and_slides"
    else:
        f_actual = -W_par
        net_force = 0.0
        accel = 0.0
        motion_state = "remains_static"

    symbols = [
        _sym("s", "s", "Position along slope (+ downslope)", "m", "L", x0),
        _sym("v", r"\dot{s}", "Velocity along slope", "m/s", "L T^{-1}", v0),
        _sym("m", "m", "Block mass", "kg", "M", m),
        _sym("theta", r"\theta", "Incline angle above horizontal", "rad", "1", theta),
        _sym("g", "g", "Gravitational acceleration", "m/s²", "L T^{-2}", g),
        _sym("mu_s", r"\mu_s", "Coefficient of static friction", "1", "1", mu_s),
        _sym("mu_k", r"\mu_k", "Coefficient of kinetic friction", "1", "1", mu_k),
        _sym("N", "N", "Normal reaction force", "N", "M L T^{-2}", N_val),
    ]

    equations = [
        _eq(
            "fbd_forces",
            "Free-Body Force Decomposition",
            r"N = mg\cos\theta, \qquad W_\parallel = mg\sin\theta, \qquad W_\perp = mg\cos\theta",
            "N = m*g*cos(theta); W_par = m*g*sin(theta); W_perp = m*g*cos(theta)",
            "force_balance",
            is_exact=True,
            numerical_latex=rf"N = {_fmt(N_val)}\,\text{{N}}, \quad W_\parallel = {_fmt(W_par)}\,\text{{N}}",
            min_level="beginner",
        ),
        _eq(
            "friction_threshold",
            "Static Friction Threshold (Breakaway Condition)",
            r"f_{s,\max} = \mu_s N = \mu_s mg\cos\theta \implies \text{slides if } \tan\theta > \mu_s",
            "f_s_max = mu_s*m*g*cos(theta); slides when tan(theta) > mu_s",
            "force_balance",
            is_exact=True,
            numerical_latex=rf"\tan\theta = {_fmt(tan_theta)}\ \text{{vs}}\ \mu_s = {_fmt(mu_s)}\ (\theta_c = {math.degrees(critical_angle):.1f}^\circ)",
            min_level="beginner",
        ),
        _eq(
            "acceleration",
            "Sliding Acceleration & Kinetic Friction",
            r"f_k = \mu_k mg\cos\theta, \qquad a = g(\sin\theta - \mu_k\cos\theta)\ \text{(downslope)}",
            "f_k = mu_k*m*g*cos(theta); a = g*(sin(theta) - mu_k*cos(theta))",
            "governing_ode",
            is_exact=True,
            numerical_latex=rf"f_k = {_fmt(fk_val)}\,\text{{N}}, \quad a = {_fmt(accel)}\,\text{{m/s}}^{{2}}\ (\text{{{motion_state.replace('_', ' ')}}})",
            min_level="beginner",
        ),
        _eq(
            "kinematics",
            "Constant-Acceleration Kinematics",
            r"s(t) = s_0 + v_0 t + \frac{1}{2}at^{2}, \qquad v(t) = v_0 + at",
            "s(t) = s0 + v0*t + 0.5*a*t^2; v(t) = v0 + a*t",
            "analytical",
            is_exact=True,
            numerical_latex=rf"s(t) = {_fmt(x0)} + {_fmt(v0)}t + {_fmt(0.5 * accel)}t^{{2}}",
            min_level="undergraduate",
        ),
        _eq(
            "lagrangian",
            "Lagrangian with Generalized Friction Force",
            r"\mathcal{L} = \frac{1}{2}m\dot{s}^{2} + mgs\sin\theta, \qquad Q_s = -f_{\text{friction}}(\dot{s})",
            "L = 0.5*m*s'^2 + m*g*s*sin(theta), Q_s = -f_friction",
            "lagrangian",
            is_exact=True,
            min_level="advanced",
        ),
        _eq(
            "state_space",
            "Piecewise State-Space Representation",
            r"\frac{d}{dt}\begin{bmatrix}s \\ v\end{bmatrix} = \begin{bmatrix}v \\ g\sin\theta - \operatorname{sgn}(v)\mu_k g\cos\theta\end{bmatrix}\quad (v \neq 0)",
            "d/dt [s, v] = [v, g*sin(theta) - sgn(v)*mu_k*g*cos(theta)]",
            "state_space",
            is_exact=True,
            min_level="advanced",
        ),
    ]

    steps = [
        _step(
            "Split weight along and perpendicular to the ramp",
            f"Tilting the coordinate axes along the {math.degrees(theta):.1f}° ramp splits gravity into a downslope pull W∥ = {_fmt_plain(W_par)} N and a pressing force W⊥ = {_fmt_plain(W_perp)} N balanced by the normal force N.",
            rf"N = mg\cos\theta = {_fmt(N_val)}\,\text{{N}}, \qquad W_\parallel = mg\sin\theta = {_fmt(W_par)}\,\text{{N}}",
            f"N = {_fmt_plain(N_val)} N, W_par = {_fmt_plain(W_par)} N",
            "beginner",
        ),
        _step(
            "Check if static friction holds the block",
            f"Static friction can push back up to f_s,max = μ_s N = {_fmt_plain(fs_max)} N. "
            + (f"Since W∥ ({_fmt_plain(W_par)} N) > f_s,max ({_fmt_plain(fs_max)} N), i.e., tan(θ) > μ_s, the block overcomes static friction and slides!" if W_par > fs_max else f"Since W∥ ({_fmt_plain(W_par)} N) ≤ f_s,max ({_fmt_plain(fs_max)} N), a block starting from rest stays stuck (critical angle is {math.degrees(critical_angle):.1f}°)."),
            rf"\tan\theta = {_fmt(tan_theta)} \quad \text{{vs}} \quad \mu_s = {_fmt(mu_s)}",
            f"tan(theta) = {_fmt_plain(tan_theta)} vs mu_s = {_fmt_plain(mu_s)}",
            "beginner",
        ),
        _step(
            "Calculate acceleration",
            f"Once moving, weaker kinetic friction f_k = μ_k N = {_fmt_plain(fk_val)} N opposes velocity. "
            f"Current state: **{motion_state.replace('_', ' ')}** with acceleration a = {_fmt_plain(accel)} m/s².",
            rf"a = \frac{{F_{{\text{{net}}}}}}{{m}} = {_fmt(accel)}\,\text{{m/s}}^{{2}}",
            f"a = {_fmt_plain(accel)} m/s^2",
            "beginner",
        ),
        _step(
            "Derive the mass-independent threshold condition (SymPy)",
            "Setting mg sin θ = μ_s mg cos θ cancels both mass and gravity, proving the angle of repose depends only on static friction.",
            rf"mg\sin\theta = \mu_s mg\cos\theta \implies \tan\theta_c = {sp.latex(crit_ratio)} \implies \theta_c = \arctan(\mu_s) = {math.degrees(critical_angle):.1f}^\circ",
            f"theta_c = atan(mu_s) = {math.degrees(critical_angle):.1f} deg",
            "undergraduate",
        ),
        _step(
            "Piecewise Coulomb friction & stick-slip dynamics",
            "Because dry Coulomb friction switches discontinuously at v = 0, the ODE is piecewise-smooth (Filippov system). "
            "If a block thrown upslope decelerates to v = 0 while tan θ ≤ μ_s, it sticks permanently instead of sliding back down.",
            r"f_{\text{friction}} = \begin{cases} -\operatorname{sgn}(v)\mu_k mg\cos\theta, & v \neq 0 \\ -mg\sin\theta, & v = 0 \text{ and } \tan\theta \le \mu_s \\ -\mu_k mg\cos\theta, & v = 0 \text{ and } \tan\theta > \mu_s \end{cases}",
            "Piecewise static/kinetic Coulomb friction model",
            "advanced",
        ),
    ]

    dim_checks = [
        _make_dim_check(
            "Downslope force balance",
            r"ma = mg\sin\theta - \mu_k mg\cos\theta",
            DIM_FORCE,
            DIM_FORCE,
            [
                ("ma", DIM_M * DIM_A),
                (r"mg\sin\theta", DIM_M * DIM_A),
                (r"\mu_k mg\cos\theta", DIM_1 * DIM_M * DIM_A),
            ],
        ),
        _make_dim_check(
            "Sliding acceleration",
            r"a = g(\sin\theta - \mu_k\cos\theta)",
            DIM_A,
            DIM_A,
            [
                (r"g\sin\theta", DIM_A),
                (r"\mu_k g\cos\theta", DIM_1 * DIM_A),
            ],
        ),
    ]

    return {
        "system_type": "inclined_plane",
        "title": "Block on an Inclined Plane with Friction",
        "parameters_used": params,
        "equations_raw": equations,
        "steps_raw": steps,
        "symbols": symbols,
        "assumptions": [
            "Rigid block sliding without tipping or rolling.",
            "Amontons-Coulomb dry friction model with constant μ_s and μ_k.",
            "Uniform gravitational field g; flat rigid incline.",
        ],
        "analytical_summary": {
            "has_closed_form": True,
            "classification": f"Piecewise-linear Coulomb friction system ({motion_state.replace('_', ' ')})",
            "note": (
                f"Closed-form piecewise constant-acceleration kinematics apply between velocity zero-crossings. "
                f"Breakaway condition: tan(θ) > μ_s ({_fmt_plain(tan_theta)} vs {_fmt_plain(mu_s)})."
            ),
            "key_quantities": {
                "normal_force_n": N_val,
                "weight_parallel_n": W_par,
                "max_static_friction_n": fs_max,
                "kinetic_friction_n": fk_val,
                "tan_theta": tan_theta,
                "critical_angle_deg": math.degrees(critical_angle),
                "acceleration_m_s2": accel,
                "motion_state": motion_state,
            },
        },
        "numerical_substitutions": [
            _sub("Normal force", rf"N = mg\cos\theta = {_fmt(N_val)}\,\text{{N}}", N_val, "N"),
            _sub("Parallel gravity component", rf"W_\parallel = mg\sin\theta = {_fmt(W_par)}\,\text{{N}}", W_par, "N"),
            _sub("Max static friction", rf"f_{{s,\max}} = \mu_s N = {_fmt(fs_max)}\,\text{{N}}", fs_max, "N"),
            _sub("Kinetic friction", rf"f_k = \mu_k N = {_fmt(fk_val)}\,\text{{N}}", fk_val, "N"),
            _sub("Acceleration", rf"a = {_fmt(accel)}\,\text{{m/s}}^{{2}}", accel, "m/s²"),
        ],
        "lagrangian": {
            "applicable": True,
            "kinetic_energy_latex": r"T = \frac{1}{2}m\dot{s}^{2}",
            "potential_energy_latex": r"V = -mgs\sin\theta",
            "lagrangian_latex": r"\mathcal{L} = \frac{1}{2}m\dot{s}^{2} + mgs\sin\theta",
            "euler_lagrange_latex": [
                r"\frac{d}{dt}\frac{\partial \mathcal{L}}{\partial \dot{s}} - \frac{\partial \mathcal{L}}{\partial s} = Q_s",
                r"m\ddot{s} - mg\sin\theta = Q_s",
            ],
            "dissipation_latex": r"Q_s = -\operatorname{sgn}(\dot{s})\mu_k mg\cos\theta \quad (\dot{s} \neq 0)",
            "note": "Generalized coordinate s is positive downslope.",
        },
        "matrix_form": {
            "applicable": True,
            "state_vector_latex": r"\mathbf{z} = \begin{bmatrix}s \\ v\end{bmatrix}",
            "equation_latex": r"\dot{\mathbf{z}} = \begin{bmatrix}0 & 1 \\ 0 & 0\end{bmatrix}\mathbf{z} + \begin{bmatrix}0 \\ a(v)\end{bmatrix}",
            "state_equations_latex": [
                r"\dot{s} = v",
                r"\dot{v} = a(v) = g\sin\theta + f_{\text{friction}}/m",
            ],
            "jacobian_latex": None,
            "equilibrium_note": f"Equilibrium manifold v = 0 is attractive/static whenever tan(θ) ≤ μ_s (θ ≤ {math.degrees(critical_angle):.1f}°).",
            "eigenvalues_latex": None,
            "note": "Piecewise-smooth system due to the Coulomb friction discontinuity at v = 0.",
        },
        "dimensional_check": {
            "verified": all(c["consistent"] for c in dim_checks),
            "checks": dim_checks,
        },
        "analytical_vs_numerical": {
            "has_closed_form": True,
            "special_case_closed_form": True,
            "summary": "Exact piecewise constant-acceleration kinematics hold for each regime (static, sliding down, sliding up).",
            "exact_method": "Check tan(θ) vs μ_s and track velocity sign reversals to handle sticking cleanly.",
            "numerical_recommendation": "Use small time steps with explicit zero-velocity stick detection to avoid spurious chattering near v = 0.",
            "approximation_note": "If μ_k > μ_s is entered unphysically, physical materials normally satisfy μ_k ≤ μ_s.",
        },
    }


def _build_pulley(params: dict[str, Any], level: str) -> dict[str, Any]:
    m1 = params["m1"]
    m2 = params["m2"]
    g = params["gravity"]
    R = params["pulley_radius"]
    I_p = params["pulley_inertia"]
    b = params["damping"]

    # Solve exact Newton-Euler system symbolically with SymPy!
    m1_s, m2_s, g_s, R_s, Ip_s = sp.symbols("m_1 m_2 g R I_p", positive=True)
    a_s, T1_s, T2_s = sp.symbols("a T_1 T_2", real=True)
    sol = sp.solve(
        [
            sp.Eq(m2_s * g_s - T2_s, m2_s * a_s),
            sp.Eq(T1_s - m1_s * g_s, m1_s * a_s),
            sp.Eq((T2_s - T1_s) * R_s, Ip_s * a_s / R_s),
        ],
        [a_s, T1_s, T2_s],
        dict=True,
    )[0]
    a_sym = sp.simplify(sol[a_s])
    T1_sym = sp.simplify(sol[T1_s])
    T2_sym = sp.simplify(sol[T2_s])

    eff_mass = m1 + m2 + I_p / (R**2)
    a_val = (m2 - m1) * g / eff_mass
    T1_val = m1 * (g + a_val)
    T2_val = m2 * (g - a_val)
    T_ideal = (2.0 * m1 * m2 * g) / (m1 + m2)
    alpha_val = a_val / R
    m_eff_pulley = I_p / (R**2)

    symbols = [
        _sym("m_1", "m_1", "Hanging mass 1 (moves up when a > 0)", "kg", "M", m1),
        _sym("m_2", "m_2", "Hanging mass 2 (moves down when a > 0)", "kg", "M", m2),
        _sym("g", "g", "Gravitational acceleration", "m/s²", "L T^{-2}", g),
        _sym("I_p", "I_p", "Pulley rotational inertia", "kg·m²", "M L^{2}", I_p),
        _sym("R", "R", "Pulley radius", "m", "L", R),
        _sym("a", "a", "Linear acceleration of both masses", "m/s²", "L T^{-2}", a_val),
        _sym("T_1", "T_1", "Rope tension on side of m₁", "N", "M L T^{-2}", T1_val),
        _sym("T_2", "T_2", "Rope tension on side of m₂", "N", "M L T^{-2}", T2_val),
    ]

    equations = [
        _eq(
            "acceleration",
            "Exact Atwood Acceleration",
            rf"a = {sp.latex(a_sym)}",
            "a = (m2 - m1)*g / (m1 + m2 + I_p/R^2)",
            "governing_ode",
            is_exact=True,
            numerical_latex=rf"a = {_fmt(a_val)}\,\text{{m/s}}^{{2}}\quad (\alpha = {_fmt(alpha_val)}\,\text{{rad/s}}^{{2}})",
            min_level="beginner",
        ),
        _eq(
            "tensions",
            "Rope Tensions T₁ and T₂",
            rf"T_1 = m_1(g + a) = {sp.latex(T1_sym)}, \qquad T_2 = m_2(g - a) = {sp.latex(T2_sym)}",
            "T1 = m1*(g + a); T2 = m2*(g - a)",
            "force_balance",
            is_exact=True,
            numerical_latex=rf"T_1 = {_fmt(T1_val)}\,\text{{N}}, \quad T_2 = {_fmt(T2_val)}\,\text{{N}}" + (rf"\ (\text{{ideal massless pulley: }}T = {_fmt(T_ideal)}\,\text{{N}})" if I_p > 0 else ""),
            min_level="beginner",
        ),
        _eq(
            "coupled_newton_euler",
            "Coupled Newton-Euler System",
            r"m_2 g - T_2 = m_2 a, \qquad T_1 - m_1 g = m_1 a, \qquad (T_2 - T_1)R = I_p \alpha, \qquad a = R\alpha",
            "m2*g - T2 = m2*a; T1 - m1*g = m1*a; (T2 - T1)*R = I_p*alpha; a = R*alpha",
            "force_balance",
            is_exact=True,
            min_level="undergraduate",
        ),
        _eq(
            "lagrangian",
            "Lagrangian (with Pulley Rotational Energy)",
            r"\mathcal{L} = \frac{1}{2}\!\left(m_1 + m_2 + \frac{I_p}{R^{2}}\right)\dot{y}^{2} - (m_1 - m_2)gy",
            "L = 0.5*(m1 + m2 + I_p/R^2)*y'^2 - (m1 - m2)*g*y",
            "lagrangian",
            is_exact=True,
            min_level="advanced",
        ),
        _eq(
            "state_space",
            "State-Space Matrix Form",
            r"\frac{d}{dt}\begin{bmatrix}y \\ v\end{bmatrix} = \begin{bmatrix}0 & 1 \\ 0 & -\frac{b}{m_{\text{eff}}}\end{bmatrix}\begin{bmatrix}y \\ v\end{bmatrix} + \begin{bmatrix}0 \\ \frac{(m_2-m_1)g}{m_{\text{eff}}}\end{bmatrix}",
            "d/dt [y, v] = [v, ((m2 - m1)*g - b*v) / m_eff]",
            "state_space",
            is_exact=True,
            min_level="advanced",
        ),
    ]

    steps = [
        _step(
            "Compare the two weights",
            f"The heavier mass wins the tug-of-war: net driving force is (m₂ − m₁)g = {_fmt_plain((m2 - m1) * g)} N. "
            "That force has to accelerate m₁, m₂" + (f", AND spin up the pulley (effective inertia m_p,eff = I_p/R² = {_fmt_plain(m_eff_pulley)} kg)." if I_p > 0 else "."),
            rf"a = \frac{{(m_2 - m_1)g}}{{m_1 + m_2 + I_p/R^{{2}}}} = {_fmt(a_val)}\,\text{{m/s}}^{{2}}",
            f"a = {_fmt_plain(a_val)} m/s^2",
            "beginner",
        ),
        _step(
            "Find the tension in the rope",
            (f"Because the pulley has rotational inertia I_p = {_fmt_plain(I_p)} kg·m², the two sides CANNOT have equal tension! "
             f"T₂ ({_fmt_plain(T2_val)} N) must exceed T₁ ({_fmt_plain(T1_val)} N) to produce the torque (T₂ − T₁)R that spins the wheel."
             if I_p > 0 else
             f"For an ideal massless pulley (I_p = 0), tension is the same on both sides: T₁ = T₂ = {_fmt_plain(T1_val)} N. Notice T lies strictly between m₁g and m₂g (when m₁ ≠ m₂)."),
            rf"T_1 = {_fmt(T1_val)}\,\text{{N}}, \qquad T_2 = {_fmt(T2_val)}\,\text{{N}}",
            f"T1 = {_fmt_plain(T1_val)} N, T2 = {_fmt_plain(T2_val)} N",
            "beginner",
        ),
        _step(
            "Solve the 3×3 Newton-Euler system symbolically (SymPy)",
            "Applying ΣF = ma to each hanging mass and Στ = I_p α to the pulley with no-slip constraint a = Rα yields a linear system in (a, T₁, T₂), solved exactly by SymPy.",
            rf"a = {sp.latex(a_sym)}, \qquad T_1 = {sp.latex(T1_sym)}, \qquad T_2 = {sp.latex(T2_sym)}",
            "Exact symbolic solution of Newton-Euler equations",
            "undergraduate",
        ),
        _step(
            "Lagrangian energy formulation",
            "Adding rotational kinetic energy ½I_p ω² = ½(I_p/R²)ẏ² immediately reveals why the pulley acts like an extra effective mass I_p/R² added to the denominator.",
            r"\mathcal{L} = \frac{1}{2}\!\left(m_1 + m_2 + \frac{I_p}{R^{2}}\right)\dot{y}^{2} + (m_2 - m_1)gy \implies m_{\text{eff}}\ddot{y} = (m_2 - m_1)g",
            "Euler-Lagrange yields m_eff * y'' = (m2 - m1)*g",
            "advanced",
        ),
    ]

    dim_checks = [
        _make_dim_check(
            "Atwood acceleration",
            r"a = \frac{(m_2 - m_1)g}{m_1 + m_2 + I_p/R^{2}}",
            DIM_A,
            (DIM_M * DIM_A) / DIM_M,
            [
                ("m_1, m_2 \\text{ (Wait: denom mass)}", DIM_M),
                ("I_p / R^{2} \\text{ (effective mass)}", DIM_INERTIA / (DIM_L ** 2)),
            ],
        ),
        _make_dim_check(
            "Pulley torque balance",
            r"(T_2 - T_1)R = I_p \alpha",
            DIM_TORQUE,
            DIM_INERTIA * DIM_ALPHA,
            [
                ("(T_2 - T_1)R", DIM_FORCE * DIM_L),
                ("I_p\\alpha", DIM_INERTIA * DIM_ALPHA),
            ],
        ),
    ]
    # Replace first check so every term matches lhs_dim (DIM_M) accurately
    dim_checks[0] = _make_dim_check(
        "Effective mass denominator",
        r"m_{\text{eff}} = m_1 + m_2 + \frac{I_p}{R^{2}}",
        DIM_M,
        DIM_M,
        [
            ("m_1", DIM_M),
            ("m_2", DIM_M),
            ("I_p/R^{2}", DIM_INERTIA / (DIM_L ** 2)),
        ],
    )
    dim_checks.append(
        _make_dim_check(
            "Tension T₁",
            r"T_1 = m_1(g + a)",
            DIM_FORCE,
            DIM_M * DIM_A,
            [("m_1 g", DIM_M * DIM_A), ("m_1 a", DIM_M * DIM_A)],
        )
    )

    return {
        "system_type": "pulley",
        "title": "Atwood Machine (Pulley System)",
        "parameters_used": params,
        "equations_raw": equations,
        "steps_raw": steps,
        "symbols": symbols,
        "assumptions": [
            "Inextensible, massless rope that does not slip on the pulley rim (a = Rα).",
            "Frictionless axle bearing (unless damping b > 0 is specified).",
            "Uniform gravitational field g; vertical motion only.",
        ],
        "analytical_summary": {
            "has_closed_form": True,
            "classification": "Exact constant-acceleration system" if b == 0 else "Exact linear damped system",
            "note": (
                "Exact closed-form acceleration and tensions derived symbolically via Newton-Euler equations. "
                + ("Pulley inertia I_p > 0 causes T₂ ≠ T₁." if I_p > 0 else "Ideal massless pulley yields uniform tension T₁ = T₂.")
            ),
            "key_quantities": {
                "acceleration_m_s2": a_val,
                "angular_acceleration_rad_s2": alpha_val,
                "tension_1_n": T1_val,
                "tension_2_n": T2_val,
                "ideal_tension_n": T_ideal,
                "effective_mass_kg": eff_mass,
                "pulley_effective_mass_kg": m_eff_pulley,
            },
        },
        "numerical_substitutions": [
            _sub("Effective mass", rf"m_{{\text{{eff}}}} = {_fmt(eff_mass)}\,\text{{kg}}", eff_mass, "kg"),
            _sub("Acceleration", rf"a = {_fmt(a_val)}\,\text{{m/s}}^{{2}}", a_val, "m/s²"),
            _sub("Tension T₁", rf"T_1 = {_fmt(T1_val)}\,\text{{N}}", T1_val, "N"),
            _sub("Tension T₂", rf"T_2 = {_fmt(T2_val)}\,\text{{N}}", T2_val, "N"),
        ],
        "lagrangian": {
            "applicable": True,
            "kinetic_energy_latex": r"T = \frac{1}{2}(m_1 + m_2 + I_p/R^{2})\dot{y}^{2}",
            "potential_energy_latex": r"V = (m_1 - m_2)gy",
            "lagrangian_latex": r"\mathcal{L} = \frac{1}{2}(m_1 + m_2 + I_p/R^{2})\dot{y}^{2} + (m_2 - m_1)gy",
            "euler_lagrange_latex": [
                r"\left(m_1 + m_2 + \frac{I_p}{R^{2}}\right)\ddot{y} = (m_2 - m_1)g",
            ],
            "dissipation_latex": r"\mathcal{R} = \frac{1}{2}b\dot{y}^{2}" if b > 0 else None,
            "note": "Internal rope tension forces cancel completely in the Lagrangian.",
        },
        "matrix_form": {
            "applicable": True,
            "state_vector_latex": r"\mathbf{z} = \begin{bmatrix}y \\ v\end{bmatrix}",
            "equation_latex": r"\dot{\mathbf{z}} = \begin{bmatrix}0 & 1 \\ 0 & -b/m_{\text{eff}}\end{bmatrix}\mathbf{z} + \begin{bmatrix}0 \\ (m_2-m_1)g/m_{\text{eff}}\end{bmatrix}",
            "state_equations_latex": [
                r"\dot{y} = v",
                r"\dot{v} = \frac{(m_2 - m_1)g - bv}{m_1 + m_2 + I_p/R^{2}}",
            ],
            "jacobian_latex": r"\begin{bmatrix}0 & 1 \\ 0 & -b/m_{\text{eff}}\end{bmatrix}",
            "equilibrium_note": "System balances in equilibrium only when m₁ = m₂.",
            "eigenvalues_latex": None,
            "note": "Exact linear affine ODE with constant acceleration when b = 0.",
        },
        "dimensional_check": {
            "verified": all(c["consistent"] for c in dim_checks),
            "checks": dim_checks,
        },
        "analytical_vs_numerical": {
            "has_closed_form": True,
            "special_case_closed_form": True,
            "summary": "Exact closed-form algebraic solution for acceleration and tensions, and quadratic y(t) = y₀ + v₀t + ½at² when b = 0.",
            "exact_method": "Linear Newton-Euler system solved symbolically for (a, T₁, T₂).",
            "numerical_recommendation": "Any integrator handles this accurately; simulation enforces physical pulley/ground stop limits.",
            "approximation_note": "Setting I_p = 0 recovers the textbook massless-pulley Atwood machine.",
        },
    }


def _build_collision(params: dict[str, Any], level: str) -> dict[str, Any]:
    m1 = params["m1"]
    m2 = params["m2"]
    u1 = params["v1"]
    u2 = params["v2"]
    e = params["restitution"]

    # SymPy symbolic solution of momentum conservation + restitution
    m1_s, m2_s, u1_s, u2_s, e_s, v1_s, v2_s = sp.symbols("m_1 m_2 u_1 u_2 e v_1 v_2", real=True)
    sol = sp.solve(
        [
            sp.Eq(m1_s * v1_s + m2_s * v2_s, m1_s * u1_s + m2_s * u2_s),
            sp.Eq(v2_s - v1_s, e_s * (u1_s - u2_s)),
        ],
        [v1_s, v2_s],
        dict=True,
    )[0]
    v1_sym = sp.simplify(sol[v1_s])
    v2_sym = sp.simplify(sol[v2_s])
    ke_i_sym = sp.Rational(1, 2) * m1_s * u1_s**2 + sp.Rational(1, 2) * m2_s * u2_s**2
    ke_f_sym = sp.Rational(1, 2) * m1_s * v1_sym**2 + sp.Rational(1, 2) * m2_s * v2_sym**2
    dke_sym = sp.factor(sp.simplify(ke_i_sym - ke_f_sym))

    # Numeric values
    p_initial = m1 * u1 + m2 * u2
    v_cm = p_initial / (m1 + m2)
    mu_red = (m1 * m2) / (m1 + m2)
    v1_f = (m1 * u1 + m2 * u2 - m2 * e * (u1 - u2)) / (m1 + m2)
    v2_f = (m1 * u1 + m2 * u2 + m1 * e * (u1 - u2)) / (m1 + m2)
    p_final = m1 * v1_f + m2 * v2_f
    KE_i = 0.5 * m1 * u1**2 + 0.5 * m2 * u2**2
    KE_f = 0.5 * m1 * v1_f**2 + 0.5 * m2 * v2_f**2
    KE_loss = KE_i - KE_f
    ke_loss_pct = (KE_loss / KE_i * 100.0) if KE_i > 0 else 0.0
    impulse = m1 * (v1_f - u1)

    if e >= 1.0 - 1e-9:
        collision_kind = "perfectly_elastic"
    elif e <= 1e-9:
        collision_kind = "perfectly_inelastic"
    else:
        collision_kind = "partially_inelastic"

    symbols = [
        _sym("m_1", "m_1", "Mass of body 1", "kg", "M", m1),
        _sym("m_2", "m_2", "Mass of body 2", "kg", "M", m2),
        _sym("u_1", "u_1", "Initial velocity of body 1", "m/s", "L T^{-1}", u1),
        _sym("u_2", "u_2", "Initial velocity of body 2", "m/s", "L T^{-1}", u2),
        _sym("v_1", "v_1", "Final velocity of body 1", "m/s", "L T^{-1}", v1_f),
        _sym("v_2", "v_2", "Final velocity of body 2", "m/s", "L T^{-1}", v2_f),
        _sym("e", "e", "Coefficient of restitution (0 ≤ e ≤ 1)", "1", "1", e),
        _sym("mu", r"\mu", "Reduced mass m₁m₂/(m₁+m₂)", "kg", "M", mu_red),
    ]

    equations = [
        _eq(
            "momentum_conservation",
            "Conservation of Linear Momentum",
            r"m_1 u_1 + m_2 u_2 = m_1 v_1 + m_2 v_2",
            "m1*u1 + m2*u2 = m1*v1 + m2*v2",
            "conservation",
            is_exact=True,
            numerical_latex=rf"p = {_fmt(p_initial)}\,\text{{kg}}\!\cdot\!\text{{m/s}} \quad (\text{{conserved: }}p_f = {_fmt(p_final)})",
            min_level="beginner",
        ),
        _eq(
            "restitution",
            "Newton's Law of Restitution",
            r"v_2 - v_1 = e(u_1 - u_2)",
            "v2 - v1 = e*(u1 - u2)",
            "conservation",
            is_exact=True,
            numerical_latex=rf"v_2 - v_1 = {_fmt(v2_f - v1_f)}\,\text{{m/s}} = {_fmt(e)}({_fmt(u1 - u2)})",
            min_level="beginner",
        ),
        _eq(
            "post_collision_velocities",
            "Post-Collision Velocities",
            rf"v_1 = {sp.latex(v1_sym)}, \qquad v_2 = {sp.latex(v2_sym)}",
            "v1 = (m1*u1 + m2*u2 - m2*e*(u1-u2))/(m1+m2); v2 = (m1*u1 + m2*u2 + m1*e*(u1-u2))/(m1+m2)",
            "analytical",
            is_exact=True,
            numerical_latex=rf"v_1 = {_fmt(v1_f)}\,\text{{m/s}}, \quad v_2 = {_fmt(v2_f)}\,\text{{m/s}}",
            min_level="beginner",
        ),
        _eq(
            "ke_loss",
            "Kinetic Energy Loss (Exact Formula)",
            r"\Delta KE_{\text{loss}} = KE_i - KE_f = \frac{1}{2}\mu(1 - e^{2})(u_1 - u_2)^{2}",
            "Delta_KE_loss = 0.5 * (m1*m2/(m1+m2)) * (1 - e^2) * (u1 - u2)^2",
            "energy",
            is_exact=True,
            numerical_latex=rf"\Delta KE_{{\text{{loss}}}} = {_fmt(KE_loss)}\,\text{{J}}\ ({_fmt(ke_loss_pct)}\%\ \text{{lost}})",
            min_level="undergraduate",
        ),
        _eq(
            "matrix_system",
            "Linear Algebraic Collision Matrix",
            r"\begin{bmatrix}m_1 & m_2 \\ -1 & 1\end{bmatrix}\begin{bmatrix}v_1 \\ v_2\end{bmatrix} = \begin{bmatrix}m_1 u_1 + m_2 u_2 \\ e(u_1 - u_2)\end{bmatrix}",
            "[[m1, m2], [-1, 1]] * [v1, v2] = [m1*u1 + m2*u2, e*(u1 - u2)]",
            "state_space",
            is_exact=True,
            min_level="advanced",
        ),
    ]

    steps = [
        _step(
            "Total momentum never changes during a collision",
            f"Because internal impact forces are equal and opposite (Newton's 3rd law), total momentum stays locked at p = {_fmt_plain(p_initial)} kg·m/s, "
            f"and the center of mass glides steadily at v_cm = {_fmt_plain(v_cm)} m/s.",
            rf"p_i = p_f = {_fmt(p_initial)}\,\text{{kg}}\!\cdot\!\text{{m/s}}, \qquad v_{{\text{{cm}}}} = {_fmt(v_cm)}\,\text{{m/s}}",
            f"p = {_fmt_plain(p_initial)} kg*m/s, v_cm = {_fmt_plain(v_cm)} m/s",
            "beginner",
        ),
        _step(
            "Use restitution e to measure bounciness",
            f"With e = {_fmt_plain(e)} (**{collision_kind.replace('_', ' ')}**), separation speed equals {e * 100:.0f}% of the approach speed. "
            f"After impact, body 1 moves at v₁ = {_fmt_plain(v1_f)} m/s and body 2 at v₂ = {_fmt_plain(v2_f)} m/s.",
            rf"v_1 = {_fmt(v1_f)}\,\text{{m/s}}, \qquad v_2 = {_fmt(v2_f)}\,\text{{m/s}}",
            f"v1 = {_fmt_plain(v1_f)} m/s, v2 = {_fmt_plain(v2_f)} m/s",
            "beginner",
        ),
        _step(
            "Check kinetic energy lost to heat/sound",
            (f"Because e = 1 (perfectly elastic), ZERO kinetic energy is lost: KE_i = KE_f = {_fmt_plain(KE_i)} J."
             if e >= 1.0 - 1e-9 else
             f"In this {collision_kind.replace('_', ' ')} collision, kinetic energy drops from {_fmt_plain(KE_i)} J to {_fmt_plain(KE_f)} J — losing {_fmt_plain(KE_loss)} J ({_fmt_plain(ke_loss_pct)}%) to heat, sound, and deformation!"),
            rf"\Delta KE_{{\text{{loss}}}} = {_fmt(KE_i)} - {_fmt(KE_f)} = {_fmt(KE_loss)}\,\text{{J}}",
            f"KE_loss = {_fmt_plain(KE_loss)} J ({_fmt_plain(ke_loss_pct)}%)",
            "beginner",
        ),
        _step(
            "Solve the 2×2 system symbolically (SymPy)",
            "Combining momentum conservation with Newton's restitution law forms a nonsingular linear system whose determinant is (m₁ + m₂) > 0.",
            rf"v_1 = {sp.latex(v1_sym)}, \qquad v_2 = {sp.latex(v2_sym)}",
            "Exact symbolic post-collision velocities",
            "undergraduate",
        ),
        _step(
            "Factor the kinetic energy loss in reduced-mass coordinates",
            f"SymPy algebraically simplifies KE_i − KE_f to show loss is strictly proportional to (1 − e²) and relative velocity squared (u₁ − u₂)²—maximum when e = 0 (bodies stick together). Impulse transferred is J = {_fmt_plain(impulse)} N·s.",
            rf"KE_i - KE_f = {sp.latex(dke_sym)} = \frac{{1}}{{2}}\mu(1 - e^{{2}})(u_1 - u_2)^{{2}}",
            "KE_loss = 0.5 * mu * (1 - e^2) * (u1 - u2)^2",
            "advanced",
        ),
    ]

    dim_checks = [
        _make_dim_check(
            "Momentum conservation",
            r"m_1 u_1 + m_2 u_2 = m_1 v_1 + m_2 v_2",
            DIM_MOMENTUM,
            DIM_MOMENTUM,
            [("m_1 u_1", DIM_M * DIM_V), ("m_2 u_2", DIM_M * DIM_V), ("m_1 v_1", DIM_M * DIM_V), ("m_2 v_2", DIM_M * DIM_V)],
        ),
        _make_dim_check(
            "Kinetic energy loss",
            r"\Delta KE_{\text{loss}} = \frac{1}{2}\mu(1 - e^{2})(u_1 - u_2)^{2}",
            DIM_ENERGY,
            DIM_M * (DIM_V ** 2),
            [(r"\frac{1}{2}\mu(1-e^2)(u_1-u_2)^2", DIM_M * DIM_1 * (DIM_V ** 2))],
        ),
    ]

    return {
        "system_type": "collision",
        "title": f"1D Two-Body Collision ({collision_kind.replace('_', ' ').title()})",
        "parameters_used": params,
        "equations_raw": equations,
        "steps_raw": steps,
        "symbols": symbols,
        "assumptions": [
            "Head-on 1D collision along the line of centers.",
            "No net external horizontal impulse during the brief impact interval.",
            "Instantaneous impulse-momentum model characterized by restitution 0 ≤ e ≤ 1.",
        ],
        "analytical_summary": {
            "has_closed_form": True,
            "classification": f"Exact impulsive map ({collision_kind.replace('_', ' ')})",
            "note": (
                "Exact closed-form algebraic solution for post-collision velocities and kinetic energy loss. "
                f"Momentum ({_fmt_plain(p_initial)} kg·m/s) is always conserved; kinetic energy is conserved only when e = 1."
            ),
            "key_quantities": {
                "collision_kind": collision_kind,
                "v1_final_m_s": v1_f,
                "v2_final_m_s": v2_f,
                "momentum_kg_m_s": p_initial,
                "v_cm_m_s": v_cm,
                "ke_initial_j": KE_i,
                "ke_final_j": KE_f,
                "ke_loss_j": KE_loss,
                "ke_loss_pct": ke_loss_pct,
                "reduced_mass_kg": mu_red,
                "impulse_n_s": impulse,
            },
        },
        "numerical_substitutions": [
            _sub("Total momentum", rf"p = {_fmt(p_initial)}\,\text{{kg}}\!\cdot\!\text{{m/s}}", p_initial, "kg·m/s"),
            _sub("Final velocity v₁", rf"v_1 = {_fmt(v1_f)}\,\text{{m/s}}", v1_f, "m/s"),
            _sub("Final velocity v₂", rf"v_2 = {_fmt(v2_f)}\,\text{{m/s}}", v2_f, "m/s"),
            _sub("Kinetic energy loss", rf"\Delta KE_{{\text{{loss}}}} = {_fmt(KE_loss)}\,\text{{J}}\ ({_fmt(ke_loss_pct)}\%)", KE_loss, "J"),
        ],
        "lagrangian": {
            "applicable": False,
            "kinetic_energy_latex": r"T = \frac{1}{2}m_1 v_1^{2} + \frac{1}{2}m_2 v_2^{2}",
            "potential_energy_latex": None,
            "lagrangian_latex": None,
            "euler_lagrange_latex": [],
            "dissipation_latex": None,
            "note": "Hard-sphere collision is modeled as an instantaneous impulsive event map rather than a smooth continuous Lagrangian.",
        },
        "matrix_form": {
            "applicable": True,
            "state_vector_latex": r"\mathbf{v}_f = \begin{bmatrix}v_1 \\ v_2\end{bmatrix}",
            "equation_latex": r"\begin{bmatrix}m_1 & m_2 \\ -1 & 1\end{bmatrix}\begin{bmatrix}v_1 \\ v_2\end{bmatrix} = \begin{bmatrix}m_1 u_1 + m_2 u_2 \\ e(u_1 - u_2)\end{bmatrix}",
            "state_equations_latex": [
                r"m_1 v_1 + m_2 v_2 = m_1 u_1 + m_2 u_2",
                r"-v_1 + v_2 = e(u_1 - u_2)",
            ],
            "jacobian_latex": r"\mathbf{A} = \begin{bmatrix}m_1 & m_2 \\ -1 & 1\end{bmatrix}",
            "equilibrium_note": "Free constant-velocity flight occurs before and after the impact event.",
            "eigenvalues_latex": None,
            "note": "Matrix encodes the linear algebraic impulse-momentum jump map (det = m₁ + m₂ > 0).",
        },
        "dimensional_check": {
            "verified": all(c["consistent"] for c in dim_checks),
            "checks": dim_checks,
        },
        "analytical_vs_numerical": {
            "has_closed_form": True,
            "special_case_closed_form": True,
            "summary": "Exact closed-form algebraic formulas determine post-collision velocities and energy dissipation.",
            "exact_method": "Solve the 2×2 momentum-restitution system once at impact time.",
            "numerical_recommendation": "Event-driven collision detection gives exact impact timing without spring-penalty stiffness.",
            "approximation_note": "Finite-duration soft-contact collisions require modeling an explicit contact potential (e.g., Hertzian spring-dashpot).",
        },
    }


def _build_orbital(params: dict[str, Any], level: str) -> dict[str, Any]:
    G = params["G"]
    M = params["central_mass"]
    m = params["satellite_mass"]
    mu = params["mu"]
    r0 = params["r0"]
    v0 = params["v0"]
    x0 = params["x0"]
    y0 = params["y0"]
    vx0 = params["vx0"]
    vy0 = params["vy0"]

    # SymPy polar Lagrangian & angular momentum conservation check
    t_s, G_s, M_s, m_s = sp.symbols("t G M m", positive=True)
    r_fn = sp.Function("r")(t_s)
    th_fn = sp.Function("theta")(t_s)
    T_orb = sp.Rational(1, 2) * m_s * (sp.diff(r_fn, t_s)**2 + r_fn**2 * sp.diff(th_fn, t_s)**2)
    V_orb = -G_s * M_s * m_s / r_fn
    L_orb = sp.simplify(T_orb - V_orb)
    # Confirm theta is cyclic => dL/dtheta == 0
    assert sp.diff(L_orb, th_fn) == 0
    p_theta = sp.simplify(sp.diff(L_orb, sp.diff(th_fn, t_s)))

    # Specific orbital mechanics quantities
    h = abs(x0 * vy0 - y0 * vx0)  # specific angular momentum |r x v|
    eps = 0.5 * v0**2 - mu / r0   # specific orbital energy
    v_circ = math.sqrt(mu / r0)
    v_esc = math.sqrt(2.0 * mu / r0)
    ecc_sq = max(0.0, 1.0 + (2.0 * eps * h**2) / (mu**2))
    ecc = math.sqrt(ecc_sq)

    if eps < -1e-9 * abs(mu / r0):
        semi_major = -mu / (2.0 * eps)
        period = 2.0 * math.pi * math.sqrt((semi_major**3) / mu)
        orbit_kind = "circular" if ecc < 1e-3 else "elliptical"
    elif abs(eps) <= 1e-9 * abs(mu / r0):
        semi_major = math.inf
        period = math.inf
        orbit_kind = "parabolic_escape"
    else:
        semi_major = -mu / (2.0 * eps)  # negative for hyperbola
        period = math.inf
        orbit_kind = "hyperbolic_escape"

    E_total = m * eps

    symbols = [
        _sym("r", "r", "Radial distance from central mass", "m", "L", r0),
        _sym("v", "v", "Orbital speed", "m/s", "L T^{-1}", v0),
        _sym("G", "G", "Universal gravitational constant", "m³/(kg·s²)", "L^{3} M^{-1} T^{-2}", G),
        _sym("M", "M", "Central body mass", "kg", "M", M),
        _sym("m", "m", "Orbiting body mass", "kg", "M", m),
        _sym("epsilon", r"\varepsilon", "Specific orbital energy", "J/kg", "L^{2} T^{-2}", eps),
        _sym("h", "h", "Specific angular momentum |r × v|", "m²/s", "L^{2} T^{-1}", h),
        _sym("e", "e", "Orbital eccentricity", "1", "1", ecc),
    ]

    equations = [
        _eq(
            "gravity_law",
            "Newton's Law of Universal Gravitation",
            r"\ddot{\mathbf{r}} = -\frac{GM}{r^{3}}\mathbf{r}, \qquad \|\mathbf{F}_g\| = \frac{GMm}{r^{2}}",
            "r'' = -(G*M/r^3)*r; |F_g| = G*M*m / r^2",
            "governing_ode",
            is_exact=True,
            numerical_latex=rf"GM = {_fmt(mu)}\,\text{{m}}^{{3}}/\text{{s}}^{{2}}, \quad \|\mathbf{{a}}(r_0)\| = {_fmt(mu / r0**2)}\,\text{{m/s}}^{{2}}",
            min_level="beginner",
        ),
        _eq(
            "escape_velocity",
            "Circular & Escape Velocities",
            r"v_{\text{circ}} = \sqrt{\frac{GM}{r_0}}, \qquad v_{\text{esc}} = \sqrt{\frac{2GM}{r_0}} = \sqrt{2}\,v_{\text{circ}}",
            "v_circ = sqrt(G*M/r0); v_esc = sqrt(2*G*M/r0)",
            "analytical",
            is_exact=True,
            numerical_latex=rf"v_{{\text{{circ}}}} = {_fmt(v_circ)}\,\text{{m/s}}, \quad v_{{\text{{esc}}}} = {_fmt(v_esc)}\,\text{{m/s}}",
            min_level="beginner",
        ),
        _eq(
            "specific_energy",
            "Specific Orbital Energy & Orbit Shape",
            r"\varepsilon = \frac{v^{2}}{2} - \frac{GM}{r} = -\frac{GM}{2a}",
            "epsilon = v^2/2 - G*M/r = -G*M/(2*a)",
            "energy",
            is_exact=True,
            numerical_latex=rf"\varepsilon = {_fmt(eps)}\,\text{{J/kg}}\ (\text{{{orbit_kind.replace('_', ' ')}}},\ e = {_fmt(ecc)})",
            min_level="beginner",
        ),
        _eq(
            "angular_momentum",
            "Angular Momentum Conservation (Kepler's 2nd Law)",
            r"\mathbf{h} = \mathbf{r} \times \mathbf{v} = \text{const}, \qquad \frac{dA}{dt} = \frac{h}{2}",
            "h = r x v = const; dA/dt = h/2",
            "conservation",
            is_exact=True,
            numerical_latex=rf"h = {_fmt(h)}\,\text{{m}}^{{2}}/\text{{s}}",
            min_level="undergraduate",
        ),
        _eq(
            "kepler_third_law",
            "Kepler's Third Law (Bound Orbits)",
            r"T^{2} = \frac{4\pi^{2}}{GM}a^{3}, \qquad e = \sqrt{1 + \frac{2\varepsilon h^{2}}{(GM)^{2}}}",
            "T^2 = (4*pi^2/(G*M))*a^3",
            "analytical",
            is_exact=True,
            numerical_latex=(rf"a = {_fmt(semi_major)}\,\text{{m}}, \quad T = {_fmt(period)}\,\text{{s}}" if math.isfinite(period) else rf"\text{{Unbound escape trajectory }} (e = {_fmt(ecc)})"),
            min_level="undergraduate",
        ),
        _eq(
            "lagrangian",
            "Polar Lagrangian & Cyclic Coordinate",
            r"\mathcal{L} = \frac{1}{2}m(\dot{r}^{2} + r^{2}\dot{\theta}^{2}) + \frac{GMm}{r} \implies p_\theta = mr^{2}\dot{\theta} = \text{const}",
            "L = 0.5*m*(r'^2 + r^2*theta'^2) + G*M*m/r",
            "lagrangian",
            is_exact=True,
            min_level="advanced",
        ),
        _eq(
            "state_space",
            "Cartesian First-Order State-Space System",
            r"\frac{d}{dt}\begin{bmatrix}x \\ y \\ v_x \\ v_y\end{bmatrix} = \begin{bmatrix}v_x \\ v_y \\ -GMx/r^{3} \\ -GMy/r^{3}\end{bmatrix}, \quad r = \sqrt{x^{2}+y^{2}}",
            "d/dt [x, y, vx, vy] = [vx, vy, -GM*x/r^3, -GM*y/r^3]",
            "state_space",
            is_exact=True,
            min_level="advanced",
        ),
    ]

    steps = [
        _step(
            "Gravity pulls radially inward",
            f"The central body attracts the satellite with an inverse-square force proportional to 1/r². "
            f"At r₀ = {_fmt_plain(r0)} m, circular orbit speed is v_circ = {_fmt_plain(v_circ)} m/s and escape speed is v_esc = {_fmt_plain(v_esc)} m/s.",
            rf"v_{{\text{{circ}}}} = {_fmt(v_circ)}\,\text{{m/s}}, \qquad v_{{\text{{esc}}}} = \sqrt{{2}}\,v_{{\text{{circ}}}} = {_fmt(v_esc)}\,\text{{m/s}}",
            f"v_circ = {_fmt_plain(v_circ)} m/s, v_esc = {_fmt_plain(v_esc)} m/s",
            "beginner",
        ),
        _step(
            "Classify the orbit using energy",
            f"Specific orbital energy ε = v²/2 − GM/r = {_fmt_plain(eps)} J/kg. "
            + (f"Because ε < 0, the satellite is gravitationally BOUND in a **{orbit_kind}** orbit (eccentricity e = {_fmt_plain(ecc)}, period T = {_fmt_plain(period)} s)!"
               if math.isfinite(period) else
               f"Because ε ≥ 0, the satellite has enough energy to ESCAPE forever on a **{orbit_kind.replace('_', ' ')}** trajectory (e = {_fmt_plain(ecc)})!"),
            rf"\varepsilon = \frac{{v_0^{{2}}}}{{2}} - \frac{{GM}}{{r_0}} = {_fmt(eps)}\,\text{{J/kg}}",
            f"epsilon = {_fmt_plain(eps)} J/kg ({orbit_kind})",
            "beginner",
        ),
        _step(
            "Prove angular momentum conservation (SymPy)",
            "In polar coordinates, the gravitational potential V(r) = −GMm/r does not depend on θ. "
            "SymPy verifies ∂ℒ/∂θ = 0, so canonical angular momentum p_θ = mr²θ̇ is strictly conserved — Kepler's 2nd law (equal areas in equal times).",
            rf"p_\theta = {sp.latex(p_theta)} = \text{{const}} \implies h = r^{{2}}\dot{{\theta}} = {_fmt(h)}\,\text{{m}}^{{2}}/\text{{s}}",
            f"h = r^2*theta' = {_fmt_plain(h)} m^2/s",
            "undergraduate",
        ),
        _step(
            "Conic section orbit equation and Kepler's 3rd law",
            "Using Binet's substitution u = 1/r transforms the radial equation into a harmonic oscillator, giving the exact conic section r(θ) = p/(1 + e cos θ). "
            + (f"For your bound orbit, semi-major axis a = {_fmt_plain(semi_major)} m gives period T = {_fmt_plain(period)} s." if math.isfinite(period) else "Since e ≥ 1, the trajectory is an open conic section."),
            r"r(\theta) = \frac{h^{2}/(GM)}{1 + e\cos\theta}, \qquad T^{2} = \frac{4\pi^{2}}{GM}a^{3}",
            "r(theta) = p / (1 + e*cos(theta)); T^2 = (4*pi^2/(GM))*a^3",
            "undergraduate",
        ),
        _step(
            "Why time propagation r(t) still uses numerical methods",
            "Although the two-body orbit SHAPE r(θ) is exact, locating the body at a given TIME t requires solving Kepler's transcendental equation M_a = E − e sin E numerically (no elementary inverse exists for e > 0). "
            "Symplectic integrators like Velocity Verlet preserve orbital energy and angular momentum cleanly without spiraling inward/outward.",
            r"M_a = \sqrt{\frac{GM}{a^{3}}}(t - t_0) = E - e\sin E",
            "Kepler's equation M_a = E - e*sin(E) is transcendental",
            "advanced",
        ),
    ]

    dim_checks = [
        _make_dim_check(
            "Gravitational acceleration",
            r"a_r = -\frac{GM}{r^{2}}",
            DIM_A,
            DIM_G_CONST * DIM_M / (DIM_L ** 2),
            [(r"GM/r^{2}", DIM_G_CONST * DIM_M / (DIM_L ** 2))],
        ),
        _make_dim_check(
            "Specific orbital energy",
            r"\varepsilon = \frac{v^{2}}{2} - \frac{GM}{r}",
            DIM_SPEC_ENERGY,
            DIM_SPEC_ENERGY,
            [
                (r"v^{2}/2", DIM_V ** 2),
                (r"GM/r", DIM_G_CONST * DIM_M / DIM_L),
            ],
        ),
        _make_dim_check(
            "Escape velocity",
            r"v_{\text{esc}} = \sqrt{\frac{2GM}{r}}",
            DIM_V,
            (DIM_G_CONST * DIM_M / DIM_L).sqrt(),
            [(r"\sqrt{GM/r}", (DIM_G_CONST * DIM_M / DIM_L).sqrt())],
        ),
        _make_dim_check(
            "Kepler's third law",
            r"T^{2} = \frac{4\pi^{2}}{GM}a^{3}",
            DIM_T ** 2,
            (DIM_L ** 3) / (DIM_G_CONST * DIM_M),
            [(r"a^{3}/(GM)", (DIM_L ** 3) / (DIM_G_CONST * DIM_M))],
        ),
    ]

    return {
        "system_type": "orbital",
        "title": f"Keplerian Two-Body Orbit ({orbit_kind.replace('_', ' ').title()})",
        "parameters_used": params,
        "equations_raw": equations,
        "steps_raw": steps,
        "symbols": symbols,
        "assumptions": [
            "Two-body point-mass Newtonian gravitation (M ≫ m fixed central body frame).",
            "No atmospheric drag, radiation pressure, oblateness (J₂), or relativistic corrections.",
            "Planar orbit lying in the x-y orbital plane.",
        ],
        "analytical_summary": {
            "has_closed_form": True,
            "classification": f"Integrable two-body central-force system ({orbit_kind.replace('_', ' ')})",
            "note": (
                "The orbit shape r(θ) is an exact conic section (circle/ellipse/parabola/hyperbola). "
                "However, position as a function of time r(t) requires solving Kepler's transcendental equation numerically (or integrating ODEs with a symplectic solver)."
            ),
            "key_quantities": {
                "gravitational_parameter_mu": mu,
                "circular_velocity_m_s": v_circ,
                "escape_velocity_m_s": v_esc,
                "specific_energy_j_kg": eps,
                "total_energy_j": E_total,
                "specific_angular_momentum_m2_s": h,
                "eccentricity": ecc,
                "semi_major_axis_m": semi_major if math.isfinite(semi_major) else None,
                "orbital_period_s": period if math.isfinite(period) else None,
                "orbit_kind": orbit_kind,
            },
        },
        "numerical_substitutions": [
            _sub("Circular velocity", rf"v_{{\text{{circ}}}} = {_fmt(v_circ)}\,\text{{m/s}}", v_circ, "m/s"),
            _sub("Escape velocity", rf"v_{{\text{{esc}}}} = {_fmt(v_esc)}\,\text{{m/s}}", v_esc, "m/s"),
            _sub("Specific energy", rf"\varepsilon = {_fmt(eps)}\,\text{{J/kg}}", eps, "J/kg"),
            _sub("Specific angular momentum", rf"h = {_fmt(h)}\,\text{{m}}^{{2}}/\text{{s}}", h, "m²/s"),
            _sub("Eccentricity", rf"e = {_fmt(ecc)}", ecc, "1"),
        ] + (
            [_sub("Orbital period (Kepler III)", rf"T = {_fmt(period)}\,\text{{s}}", period, "s")]
            if math.isfinite(period)
            else []
        ),
        "lagrangian": {
            "applicable": True,
            "kinetic_energy_latex": r"T = \frac{1}{2}m(\dot{r}^{2} + r^{2}\dot{\theta}^{2})",
            "potential_energy_latex": r"V = -\frac{GMm}{r}",
            "lagrangian_latex": r"\mathcal{L} = \frac{1}{2}m(\dot{r}^{2} + r^{2}\dot{\theta}^{2}) + \frac{GMm}{r}",
            "euler_lagrange_latex": [
                r"\ddot{r} - r\dot{\theta}^{2} + \frac{GM}{r^{2}} = 0",
                r"\frac{d}{dt}\!\left(mr^{2}\dot{\theta}\right) = 0 \implies h = r^{2}\dot{\theta} = \text{const}",
            ],
            "dissipation_latex": None,
            "note": "Rotational symmetry makes θ cyclic, directly yielding Kepler's second law.",
        },
        "matrix_form": {
            "applicable": True,
            "state_vector_latex": r"\mathbf{z} = \begin{bmatrix}x \\ y \\ v_x \\ v_y\end{bmatrix}",
            "equation_latex": r"\dot{\mathbf{z}} = \begin{bmatrix}v_x \\ v_y \\ -GMx/(x^{2}+y^{2})^{3/2} \\ -GMy/(x^{2}+y^{2})^{3/2}\end{bmatrix}",
            "state_equations_latex": [
                r"\dot{x} = v_x, \qquad \dot{y} = v_y",
                r"\dot{v}_x = -\frac{GMx}{r^{3}}, \qquad \dot{v}_y = -\frac{GMy}{r^{3}}",
            ],
            "jacobian_latex": None,
            "equilibrium_note": "No static equilibrium exists at finite r; circular orbits are dynamic steady states in the rotating frame.",
            "eigenvalues_latex": None,
            "note": "Nonlinear inverse-square central-force vector field.",
        },
        "dimensional_check": {
            "verified": all(c["consistent"] for c in dim_checks),
            "checks": dim_checks,
        },
        "analytical_vs_numerical": {
            "has_closed_form": True,
            "special_case_closed_form": True,
            "summary": "Orbit geometry r(θ) has an exact conic-section closed form; time evolution r(t) requires solving Kepler's transcendental equation or ODE integration.",
            "exact_method": "Binet's equation yields r(θ) = p/(1 + e cos θ); energy/angular momentum determine (a, e, T).",
            "numerical_recommendation": "Use Velocity Verlet (symplectic) to prevent secular energy drift and artificial orbital spiraling.",
            "approximation_note": "Adding a 3rd body makes the problem non-integrable and generally chaotic.",
        },
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

_BUILDERS: dict[str, Callable[[dict[str, Any], str], dict[str, Any]]] = {
    "simple_pendulum": _build_simple_pendulum,
    "double_pendulum": _build_double_pendulum,
    "spring_mass": _build_spring_mass,
    "projectile": _build_projectile,
    "inclined_plane": _build_inclined_plane,
    "pulley": _build_pulley,
    "collision": _build_collision,
    "orbital": _build_orbital,
}


def generate_equations(
    system_type: str,
    parameters: dict[str, Any] | None = None,
    level: str = "undergraduate",
) -> dict[str, Any]:
    """Generate structured KaTeX equations, symbols, assumptions, and analytical summary."""
    st, lv = _validate_inputs(system_type, level)
    norm = normalize_parameters(st, parameters)
    data = _BUILDERS[st](norm, lv)
    equations, _ = _filter_by_level(data["equations_raw"], data["steps_raw"], lv)
    return {
        "system_type": st,
        "title": data["title"],
        "level": lv,
        "parameters_used": norm,
        "equations": equations,
        "symbols": data["symbols"],
        "assumptions": data["assumptions"],
        "analytical_summary": data["analytical_summary"],
        "numerical_substitutions": data["numerical_substitutions"],
    }


def derive_system(
    system_type: str,
    parameters: dict[str, Any] | None = None,
    level: str = "undergraduate",
) -> dict[str, Any]:
    """Generate full step-by-step symbolic derivation, Lagrangian, matrix form, and dimensional checks."""
    st, lv = _validate_inputs(system_type, level)
    norm = normalize_parameters(st, parameters)
    data = _BUILDERS[st](norm, lv)
    equations, steps = _filter_by_level(data["equations_raw"], data["steps_raw"], lv)
    return {
        "system_type": st,
        "title": data["title"],
        "level": lv,
        "parameters_used": norm,
        "equations": equations,
        "symbols": data["symbols"],
        "assumptions": data["assumptions"],
        "steps": steps,
        "lagrangian": data["lagrangian"],
        "matrix_form": data["matrix_form"],
        "dimensional_check": data["dimensional_check"],
        "analytical_vs_numerical": data["analytical_vs_numerical"],
        "numerical_substitutions": data["numerical_substitutions"],
        "analytical_summary": data["analytical_summary"],
    }
