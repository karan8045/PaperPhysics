"""Deterministic grounded physics tutor with optional local Ollama enrichment.

Every answer is grounded in the exact parameters, SymPy-derived equations, and
optional simulation summary of the active PaperPhysics experiment. If a local
Ollama model is explicitly configured via ``settings.ollama_model`` and reachable
within 0.5 seconds, it may refine the wording while preserving the grounded
equations and computed values; otherwise the deterministic answer is returned
directly without ever raising network errors.
"""

from __future__ import annotations

import math
from typing import Any

import httpx

from app.core.config import settings
from app.mathematics.derivations import (
    SUPPORTED_LEVELS,
    SUPPORTED_SYSTEMS,
    derive_system,
)


def _fmt(val: Any, sig: int = 4) -> str:
    if val is None or isinstance(val, bool):
        return "N/A"
    if isinstance(val, str):
        return val
    try:
        f = float(val)
    except (TypeError, ValueError):
        return str(val)
    if not math.isfinite(f):
        return "∞" if f > 0 else ("-∞" if f < 0 else "NaN")
    if f == 0.0:
        return "0"
    if abs(f) >= 1e5 or (0 < abs(f) < 1e-3):
        return f"{f:.{sig - 1}e}"
    return f"{f:.{sig}g}"


def _extract_summary_note(summary: dict[str, Any] | None) -> tuple[str, dict[str, Any]]:
    """Extract readable grounded facts from an optional simulation_summary dict."""
    if not summary or not isinstance(summary, dict):
        return "", {}
    facts: dict[str, Any] = {}
    bits: list[str] = []

    key_map = [
        ("measured_period_s", "measured period", "s"),
        ("period_s", "measured period", "s"),
        ("period", "measured period", "s"),
        ("max_angle_rad", "peak angle", "rad"),
        ("max_speed_m_s", "max speed", "m/s"),
        ("max_height_m", "simulated max height", "m"),
        ("range_m", "simulated range", "m"),
        ("flight_time_s", "simulated flight time", "s"),
        ("max_relative_energy_drift", "max relative energy drift", ""),
        ("energy_drift", "energy drift", ""),
        ("energy_initial", "initial energy", "J"),
        ("energy_final", "final energy", "J"),
        ("lyapunov_estimate", "estimated Lyapunov exponent", "s⁻¹"),
        ("ke_loss_j", "simulated KE loss", "J"),
        ("final_v1", "final v₁", "m/s"),
        ("final_v2", "final v₂", "m/s"),
    ]
    for key, label, unit in key_map:
        if key in summary and summary[key] is not None:
            val = summary[key]
            facts[key] = val
            unit_str = f" {unit}" if unit else ""
            if key in ("max_relative_energy_drift", "energy_drift") and isinstance(val, (int, float)):
                bits.append(f"{label} = {_fmt(val)} ({_fmt(val * 100)}%)")
            else:
                bits.append(f"{label} = {_fmt(val)}{unit_str}")

    if not bits:
        return "", facts
    return "From your latest simulation run: " + "; ".join(bits[:4]) + ".", facts


def _pick_equations(deriv: dict[str, Any], preferred_ids: tuple[str, ...]) -> list[dict[str, str]]:
    eqs = deriv.get("equations", [])
    by_id = {e["id"]: e for e in eqs}
    selected: list[dict[str, str]] = []
    for eid in preferred_ids:
        if eid in by_id:
            selected.append({"label": by_id[eid]["label"], "latex": by_id[eid]["latex"]})
    if not selected:
        for e in eqs[:2]:
            selected.append({"label": e["label"], "latex": e["latex"]})
    return selected


def _has_any(q: str, keywords: tuple[str, ...]) -> bool:
    return any(kw in q for kw in keywords)


def _try_ollama_enrichment(
    deterministic_answer: str,
    question: str,
    system_type: str,
    cited_values: dict[str, Any],
    level: str,
) -> str | None:
    """Optionally polish wording using local Ollama if explicitly configured."""
    model = (getattr(settings, "ollama_model", "") or "").strip()
    if not model:
        return None
    base_url = (getattr(settings, "ollama_base_url", "http://127.0.0.1:11434") or "").rstrip("/")
    if not base_url:
        return None

    prompt = (
        f"You are PaperPhysics Tutor ({level} level) for a {system_type.replace('_', ' ')} simulation.\n"
        f"Question: {question}\n"
        f"Verified physics facts & calculated values (DO NOT alter any number): {cited_values}\n"
        f"Draft answer: {deterministic_answer}\n"
        "Refine the explanation concisely while keeping every number and physics fact strictly faithful."
    )
    try:
        with httpx.Client(timeout=0.5) as client:
            resp = client.post(
                f"{base_url}/api/generate",
                json={"model": model, "prompt": prompt, "stream": False},
            )
            if resp.status_code == 200:
                payload = resp.json()
                text = (payload.get("response") or "").strip()
                if text:
                    return text
    except Exception:
        return None
    return None


def _default_follow_ups(system_type: str) -> list[str]:
    table = {
        "simple_pendulum": [
            "Why doesn't mass affect an ideal pendulum's period?",
            "How accurate is the small-angle approximation at my starting angle?",
            "How do Explicit Euler and Velocity Verlet differ for energy conservation?",
        ],
        "double_pendulum": [
            "Is the double pendulum random or deterministically chaotic?",
            "Why is there no closed-form equation for a double pendulum?",
            "How does energy transfer between the upper and lower arms?",
        ],
        "spring_mass": [
            "Is my spring-mass system underdamped, critically damped, or overdamped?",
            "At what driving frequency does resonance occur?",
            "How does kinetic energy trade off with spring potential energy?",
        ],
        "projectile": [
            "How does air drag change the range and peak height?",
            "Why is 45° optimal for level ground without drag?",
            "Derive the trajectory equation y(x) step by step.",
        ],
        "inclined_plane": [
            "Will the block slide or stay stuck from rest?",
            "What is the difference between static and kinetic friction here?",
            "Why does mass cancel out of the sliding threshold angle?",
        ],
        "pulley": [
            "Why are T₁ and T₂ different when the pulley has rotational inertia?",
            "What is the acceleration if the pulley is massless?",
            "How do I derive the Atwood machine equations using the Lagrangian?",
        ],
        "collision": [
            "How much kinetic energy is lost and where does it go?",
            "Why is momentum conserved even in an inelastic collision?",
            "Compare elastic (e = 1) vs perfectly inelastic (e = 0) impact.",
        ],
        "orbital": [
            "Is this orbit bound (elliptical/circular) or escaping?",
            "What is the escape velocity at my current radius?",
            "Why is angular momentum conserved throughout the orbit?",
        ],
    }
    return table.get(system_type, ["Derive the governing equation step by step."])


def ask_tutor(
    system_type: str,
    parameters: dict[str, Any] | None,
    question: str,
    simulation_summary: dict[str, Any] | None = None,
    level: str = "undergraduate",
) -> dict[str, Any]:
    """Answer a physics question grounded in actual equations, parameters, and simulation data."""
    st = (system_type or "").strip().lower()
    lv = (level or "undergraduate").strip().lower()
    if lv not in SUPPORTED_LEVELS:
        lv = "undergraduate"
    q_raw = (question or "").strip()
    if not q_raw:
        raise ValueError("Question must not be empty.")
    q = q_raw.lower()

    if st not in SUPPORTED_SYSTEMS:
        return {
            "answer": (
                f"I don't recognize the system type '{system_type}' yet. "
                f"Select one of the 8 supported systems ({', '.join(SUPPORTED_SYSTEMS)}) "
                "or confirm the recognized diagram so I can ground my answer in exact equations."
            ),
            "system_type": st,
            "level": lv,
            "topic": "unknown_system",
            "equations": [],
            "cited_values": {},
            "follow_up_questions": [
                "How does a simple pendulum work?",
                "What is the difference between chaos and randomness?",
            ],
            "grounded": True,
            "source": "deterministic",
            "ollama_used": False,
        }

    deriv = derive_system(st, parameters, level=lv)
    p = deriv["parameters_used"]
    kq = deriv["analytical_summary"]["key_quantities"]
    sim_note, sim_facts = _extract_summary_note(simulation_summary)
    cited: dict[str, Any] = dict(p)
    cited.update({k: v for k, v in kq.items() if v is not None})
    cited.update(sim_facts)

    topic = "overview"
    eqs_selected: list[dict[str, str]] = []
    answer_parts: list[str] = []

    # 1. Numerical solver / Euler drift / RK4 / Verlet
    if _has_any(q, ("euler", "verlet", "rk4", "rk45", "solver", "integrat", "drift", "numerical error", "blow up", "energy grow")):
        topic = "numerical_solvers"
        eqs_selected = _pick_equations(deriv, ("governing_ode", "energy", "state_space"))
        answer_parts.append(
            "Explicit Euler updates position and velocity using only the slope at the start of each step, "
            "which injects artificial energy into oscillatory systems — causing the amplitude and total energy to grow steadily over time. "
            "Semi-Implicit Euler and Velocity Verlet are **symplectic** integrators: they preserve phase-space area so energy oscillates tightly around its true value with near-zero long-term drift. "
            "RK4 (and adaptive RK45) achieves 4th/5th-order local accuracy, making it ideal for damped, driven, drag, or chaotic runs."
        )
        if st in ("simple_pendulum", "double_pendulum", "orbital", "spring_mass"):
            answer_parts.append(f"Recommendation for {deriv['title']}: {deriv['analytical_vs_numerical']['numerical_recommendation']}")
        if sim_note:
            answer_parts.append(sim_note)

    # 2. Chaos vs randomness / Lyapunov / butterfly effect
    elif _has_any(q, ("chaos", "chaotic", "random", "lyapunov", "butterfly", "sensitive", "predict", "unpredictable")):
        topic = "chaos_vs_randomness"
        eqs_selected = _pick_equations(deriv, ("eom_1", "eom_2", "lagrangian", "governing_ode"))
        if st == "double_pendulum":
            lyap_str = f" Your simulation estimates a Lyapunov exponent of {_fmt(sim_facts['lyapunov_estimate'])} s⁻¹." if "lyapunov_estimate" in sim_facts else ""
            answer_parts.append(
                "A double pendulum is **deterministically chaotic**, NOT random. Its equations of motion are completely exact and contain no coin flips or noise. "
                "Chaos happens because tiny differences in initial angle (even Δθ₀ = 0.001 rad) separate exponentially over time as Δθ(t) ~ Δθ₀ e^(λt). "
                "Furthermore, the double pendulum has NO closed-form analytical solution for general starting angles — only numerical integration reveals its path."
                + lyap_str
            )
            answer_parts.append(
                f"With your current energy E₀ = {_fmt(kq['initial_energy_j'])} J (θ₁₀ = {_fmt(p['theta1_0'])} rad, θ₂₀ = {_fmt(p['theta2_0'])} rad), "
                f"small-angle normal modes would be ω₋ = {_fmt(kq['normal_mode_1_rad_s'])} rad/s and ω₊ = {_fmt(kq['normal_mode_2_rad_s'])} rad/s, "
                "but nonlinear coupling dominates at large energy."
            )
        else:
            answer_parts.append(
                "Chaos is NOT randomness: a chaotic system obeys strictly deterministic equations yet amplifies microscopic differences in initial conditions exponentially (positive Lyapunov exponent). "
                f"By contrast, your current **{deriv['title']}** is not chaotic on its own — "
                + ("its 1D phase space (θ, ω) is integrable (though large-angle motion still lacks elementary closed-form solutions)." if st == "simple_pendulum" else "switch to the **Double Pendulum** in Chaos Mode to watch two trajectories separated by 0.001 rad diverge dramatically!")
            )
        if sim_note:
            answer_parts.append(sim_note)

    # 3. Simple pendulum: why mass doesn't affect period
    elif st == "simple_pendulum" and _has_any(q, ("mass", "heavy", "heavier", "weight", "lighter")):
        topic = "pendulum_mass_independence"
        eqs_selected = _pick_equations(deriv, ("governing_ode", "small_angle_period", "restoring_torque"))
        answer_parts.append(
            f"In an ideal undamped pendulum (b = 0), mass cancels cleanly out of Newton's second law for rotation: "
            f"Iθ̈ = τ gives mL²θ̈ = −mgL sin θ, which divides by mL² to leave θ̈ = −(g/L) sin θ. "
            f"Although a heavier bob feels more gravitational torque (−mgL sin θ = {_fmt(kq['initial_torque_nm'])} N·m for m = {_fmt(p['mass'])} kg), "
            f"it also has proportionally more rotational inertia (I = mL² = {_fmt(kq['moment_of_inertia_kg_m2'])} kg·m²), so the angular acceleration is identical!"
        )
        answer_parts.append(
            f"Thus T₀ = 2π√(L/g) = {_fmt(kq['small_angle_period_s'])} s (exact undamped period {_fmt(kq['exact_period_undamped_s'])} s) depends only on L = {_fmt(p['length'])} m, g = {_fmt(p['gravity'])} m/s², and starting angle θ₀ = {_fmt(p['theta0'])} rad."
        )
        if p["damping"] > 0:
            answer_parts.append(
                f"Important exception in your current run: because damping b = {_fmt(p['damping'])} N·m·s/rad is non-zero, "
                f"the damping term b/(mL²) DOES depend on mass! A heavier bob resists damping longer (decay time τ = 2mL²/b = {_fmt(kq['damping_decay_time_s'])} s)."
            )

    # 3b. Inclined plane: static vs kinetic friction threshold (check before generic damping/friction)
    elif st == "inclined_plane" and _has_any(q, ("static", "kinetic", "slide", "stuck", "slip", "threshold", "angle", "normal", "friction")):
        topic = "friction_threshold"
        eqs_selected = _pick_equations(deriv, ("fbd_forces", "friction_threshold", "acceleration"))
        will_slide = kq["tan_theta"] > p["mu_s"]
        answer_parts.append(
            f"The normal force pressing the block against the ramp is N = mg cos(θ) = {_fmt(kq['normal_force_n'])} N, "
            f"and the downslope pull of gravity is W∥ = mg sin(θ) = {_fmt(kq['weight_parallel_n'])} N. "
            f"Static friction adjusts to balance W∥ up to its maximum f_s,max = μ_s N = {_fmt(kq['max_static_friction_n'])} N; "
            f"kinetic friction applies once moving at f_k = μ_k N = {_fmt(kq['kinetic_friction_n'])} N. "
            f"From rest, the block slides if and only if **tan(θ) > μ_s** (critical angle θ_c = arctan(μ_s) = {_fmt(kq['critical_angle_deg'])}°). "
            f"At θ = {math.degrees(p['angle_rad']):.1f}°, tan(θ) = {_fmt(kq['tan_theta'])} vs μ_s = {_fmt(p['mu_s'])}, so from rest it **{'BREAKS FREE AND SLIDES' if will_slide else 'STAYS STUCK'}** "
            f"(computed acceleration: a = {_fmt(kq['acceleration_m_s2'])} m/s²)."
        )
        if sim_note:
            answer_parts.append(sim_note)

    # 4. Why it slows down / damping / friction energy loss
    elif _has_any(q, ("slow down", "slows down", "stop", "decay", "damp", "lose energy", "friction")):
        topic = "damping_and_dissipation"
        if st == "simple_pendulum":
            eqs_selected = _pick_equations(deriv, ("governing_ode", "mechanical_energy"))
            if p["damping"] > 0:
                answer_parts.append(
                    f"The pendulum slows down because the angular damping torque τ_d = −bω (b = {_fmt(p['damping'])} N·m·s/rad) continuously opposes motion and converts mechanical energy into heat. "
                    f"The rate of energy loss is dE/dt = −bω² ≤ 0. Its amplitude envelope decays roughly as e^(−t/τ) with decay time constant τ = 2I/b = {_fmt(kq['damping_decay_time_s'])} s."
                )
            else:
                answer_parts.append(
                    f"Right now damping is set to **b = 0**, so an ideal simple pendulum should NOT slow down — total mechanical energy E₀ = {_fmt(kq['initial_energy_j'])} J is conserved! "
                    "If you notice slight amplitude change in a numerical run, check your solver's energy drift (Explicit Euler adds energy; RK4/Verlet keep it nearly constant). Increase damping b > 0 to model air drag and pivot friction."
                )
        elif st == "spring_mass":
            eqs_selected = _pick_equations(deriv, ("governing_ode", "natural_frequency", "homogeneous_solution"))
            answer_parts.append(
                f"The mass loses amplitude because viscous damping F_d = −cv (c = {_fmt(p['damping'])} N·s/m) dissipates power at rate P = −cv². "
                f"With damping ratio ζ = {_fmt(kq['damping_ratio'])}, your oscillator is **{kq['regime'].replace('_', ' ')}**."
            )
            if kq["regime"] == "underdamped":
                answer_parts.append(f"It oscillates at damped frequency ω_d = {_fmt(kq['damped_frequency_rad_s'])} rad/s inside a decaying exponential envelope e^(−{_fmt(p['damping']/(2*p['mass']))}t).")
            elif kq["regime"] == "critically_damped":
                answer_parts.append("It returns to equilibrium as quickly as possible without overshooting!")
            elif kq["regime"] == "overdamped":
                answer_parts.append("Strong damping prevents any oscillation; the mass creeps back slowly to equilibrium.")
        elif st == "inclined_plane":
            eqs_selected = _pick_equations(deriv, ("friction_threshold", "acceleration"))
            answer_parts.append(
                f"Static friction (up to f_s,max = μ_s N = {_fmt(kq['max_static_friction_n'])} N) prevents sliding from rest whenever tan(θ) ≤ μ_s "
                f"(currently tan({math.degrees(p['angle_rad']):.1f}°) = {_fmt(kq['tan_theta'])} vs μ_s = {_fmt(p['mu_s'])}, critical angle θ_c = {_fmt(kq['critical_angle_deg'])}°). "
                f"Once moving, kinetic friction f_k = μ_k N = {_fmt(kq['kinetic_friction_n'])} N opposes velocity and drains mechanical energy into heat, giving acceleration a = {_fmt(kq['acceleration_m_s2'])} m/s²."
            )
        else:
            eqs_selected = _pick_equations(deriv, ("governing_ode", "energy"))
            answer_parts.append(
                f"In **{deriv['title']}**, motion slows down only when dissipative forces (damping, friction, or air drag) convert mechanical energy into heat. "
                + deriv["analytical_summary"]["note"]
            )
        if sim_note:
            answer_parts.append(sim_note)

    # 5. Small-angle approximation (pendulum)
    elif st == "simple_pendulum" and _has_any(q, ("small angle", "small-angle", "elliptic", "approx", "exact period", "sin")):
        topic = "small_angle_approximation"
        eqs_selected = _pick_equations(deriv, ("small_angle_period", "exact_period_elliptic"))
        answer_parts.append(
            f"The textbook formula T₀ = 2π√(L/g) = {_fmt(kq['small_angle_period_s'])} s uses the Taylor approximation sin(θ) ≈ θ, which ignores the −θ³/6 term. "
            f"At your starting angle θ₀ = {_fmt(p['theta0'])} rad ({math.degrees(p['theta0']):.1f}°), the exact undamped period requires the complete elliptic integral K(sin²(θ₀/2)) and equals **{_fmt(kq['exact_period_undamped_s'])} s** "
            f"— an error of **{_fmt(kq['small_angle_error_pct'])}%**! "
            "No elementary closed-form formula exists for θ(t) at large angles."
        )
        if sim_note:
            answer_parts.append(sim_note)

    # 6. Restoring force / torque
    elif _has_any(q, ("restoring", "torque", "pull back", "force pointing")):
        topic = "restoring_force"
        if st == "simple_pendulum":
            eqs_selected = _pick_equations(deriv, ("restoring_torque", "governing_ode"))
            answer_parts.append(
                f"The restoring torque is τ_g = −mgL sin(θ). The minus sign means gravity always pulls the bob back toward θ = 0 (bottom center). "
                f"At your initial angle θ₀ = {_fmt(p['theta0'])} rad ({math.degrees(p['theta0']):.1f}°), τ_g = {_fmt(kq['initial_torque_nm'])} N·m. "
                "The tangential restoring force is F_t = −mg sin(θ)."
            )
        elif st == "spring_mass":
            eqs_selected = _pick_equations(deriv, ("governing_ode", "energy"))
            f_spring_0 = -p["k"] * p["x0"]
            answer_parts.append(
                f"Hooke's law gives the linear restoring force F_s = −kx. At your starting displacement x₀ = {_fmt(p['x0'])} m with k = {_fmt(p['k'])} N/m, "
                f"the spring pulls back with F_s = {_fmt(f_spring_0)} N."
            )
        else:
            eqs_selected = _pick_equations(deriv, ("governing_ode", "fbd_forces"))
            answer_parts.append(f"The active force balance for {deriv['title']}: {deriv['equations'][0]['plain_text']}.")

    # 7. Energy conservation / kinetic & potential exchange
    elif _has_any(q, ("energy", "kinetic", "potential", "conserved", "conservation")):
        topic = "energy_exchange"
        eqs_selected = _pick_equations(deriv, ("energy", "mechanical_energy", "specific_energy", "ke_loss"))
        if st == "simple_pendulum":
            answer_parts.append(
                f"A swinging pendulum continuously trades gravitational potential energy PE = mgL(1 − cos θ) for kinetic energy KE = ½mL²ω². "
                f"At the peak (ω = 0), all energy is potential; at the bottom (θ = 0), all energy is kinetic. "
                f"Your initial energies are KE₀ = {_fmt(kq['initial_ke_j'])} J, PE₀ = {_fmt(kq['initial_pe_j'])} J, total E₀ = {_fmt(kq['initial_energy_j'])} J."
            )
        elif st == "double_pendulum":
            answer_parts.append(
                f"Total energy E₀ = {_fmt(kq['initial_energy_j'])} J (KE₀ = {_fmt(kq['initial_ke_j'])} J, PE₀ = {_fmt(kq['initial_pe_j'])} J above the lowest point) "
                "is conserved when damping b = 0, constantly flowing back and forth between both arms and between kinetic and potential forms."
            )
        elif st == "spring_mass":
            answer_parts.append(
                f"Kinetic energy ½mv² and elastic potential energy ½kx² swap back and forth every quarter-cycle. "
                f"Initial total energy is E₀ = {_fmt(kq['initial_energy_j'])} J. "
                + (f"Because damping c = {_fmt(p['damping'])} N·s/m > 0, total energy steadily decreases unless driven by F(t)." if p["damping"] > 0 else "With c = 0 and no forcing, E₀ stays constant.")
            )
        elif st == "collision":
            answer_parts.append(
                f"Linear momentum (p = {_fmt(kq['momentum_kg_m_s'])} kg·m/s) is ALWAYS conserved, regardless of bounce! "
                f"Kinetic energy drops from KE_i = {_fmt(kq['ke_initial_j'])} J to KE_f = {_fmt(kq['ke_final_j'])} J — "
                f"a loss of ΔKE = {_fmt(kq['ke_loss_j'])} J ({_fmt(kq['ke_loss_pct'])}%) determined by ΔKE = ½μ(1 − e²)(u₁ − u₂)²."
            )
        elif st == "orbital":
            answer_parts.append(
                f"Total specific orbital energy ε = v²/2 − GM/r = {_fmt(kq['specific_energy_j_kg'])} J/kg is conserved throughout the orbit. "
                f"Because ε is {'negative' if kq['specific_energy_j_kg'] < 0 else 'non-negative'}, the orbit is a **{kq['orbit_kind'].replace('_', ' ')}** trajectory (eccentricity e = {_fmt(kq['eccentricity'])}). "
                "At periapsis the satellite speeds up (high KE, lower PE); at apoapsis it slows down (lower KE, higher PE)."
            )
        else:
            answer_parts.append(deriv["analytical_summary"]["note"])
        if sim_note:
            answer_parts.append(sim_note)

    # 8. Resonance / driving / damping regime (spring-mass)
    elif st == "spring_mass" and _has_any(q, ("resonan", "underdamp", "overdamp", "critical", "regime", "frequency", "driving", "forced")):
        topic = "resonance_and_damping"
        eqs_selected = _pick_equations(deriv, ("natural_frequency", "steady_state", "homogeneous_solution"))
        res_txt = (
            f"Amplitude resonance peaks at driving frequency ω_r = ω₀√(1 − 2ζ²) = {_fmt(kq['resonance_frequency_rad_s'])} rad/s."
            if kq["resonance_frequency_rad_s"] is not None
            else "Because ζ ≥ 1/√2, damping suppresses the resonance peak completely."
        )
        answer_parts.append(
            f"Your oscillator has natural frequency ω₀ = {_fmt(kq['natural_frequency_rad_s'])} rad/s (period T₀ = {_fmt(kq['natural_period_s'])} s), "
            f"critical damping c_c = {_fmt(kq['critical_damping'])} N·s/m, and damping ratio ζ = {_fmt(kq['damping_ratio'])}, "
            f"so it is **{kq['regime'].replace('_', ' ')}**. {res_txt}"
        )
        if kq["steady_state_amplitude_m"] is not None:
            answer_parts.append(
                f"At your current driving force (F₀ = {_fmt(p['force_amplitude'])} N, ω_f = {_fmt(p['force_frequency'])} rad/s), "
                f"the steady-state amplitude is A = {_fmt(kq['steady_state_amplitude_m'])} m."
            )

    # 10. Orbital mechanics / escape velocity / Kepler
    elif st == "orbital" and _has_any(q, ("escape", "circular", "kepler", "orbit", "ellipse", "elliptical", "hyperbol", "parabol", "angular momentum", "bound")):
        topic = "orbital_mechanics"
        eqs_selected = _pick_equations(deriv, ("escape_velocity", "specific_energy", "kepler_third_law", "angular_momentum"))
        answer_parts.append(
            f"At r₀ = {_fmt(p['r0'])} m, circular orbit speed is v_circ = √(GM/r₀) = {_fmt(kq['circular_velocity_m_s'])} m/s "
            f"and escape velocity is v_esc = √(2GM/r₀) = √2 · v_circ = {_fmt(kq['escape_velocity_m_s'])} m/s. "
            f"Your satellite currently moves at v₀ = {_fmt(p['v0'])} m/s, giving specific orbital energy ε = {_fmt(kq['specific_energy_j_kg'])} J/kg "
            f"and eccentricity e = {_fmt(kq['eccentricity'])} (**{kq['orbit_kind'].replace('_', ' ')}** trajectory)."
        )
        if kq["orbital_period_s"] is not None:
            answer_parts.append(
                f"By Kepler's 3rd law (T² = 4π²a³/(GM)), its semi-major axis is a = {_fmt(kq['semi_major_axis_m'])} m and orbital period is T = {_fmt(kq['orbital_period_s'])} s. "
                f"Angular momentum h = r × v = {_fmt(kq['specific_angular_momentum_m2_s'])} m²/s is strictly conserved because gravity is a central force."
            )
        if sim_note:
            answer_parts.append(sim_note)

    # 11. Collision: elastic vs inelastic / momentum / restitution
    elif st == "collision" and _has_any(q, ("elastic", "inelastic", "restitution", "momentum", "bounce", "stick", "loss", "after")):
        topic = "collision_restitution"
        eqs_selected = _pick_equations(deriv, ("momentum_conservation", "restitution", "post_collision_velocities", "ke_loss"))
        answer_parts.append(
            f"With restitution e = {_fmt(p['restitution'])} (**{kq['collision_kind'].replace('_', ' ')}**), momentum stays fixed at p = {_fmt(kq['momentum_kg_m_s'])} kg·m/s "
            f"(center-of-mass speed v_cm = {_fmt(kq['v_cm_m_s'])} m/s). "
            f"Solving momentum + Newton's restitution law yields v₁ = {_fmt(kq['v1_final_m_s'])} m/s and v₂ = {_fmt(kq['v2_final_m_s'])} m/s. "
            f"Kinetic energy loss is ΔKE = ½μ(1 − e²)(u₁ − u₂)² = {_fmt(kq['ke_loss_j'])} J ({_fmt(kq['ke_loss_pct'])}% lost). "
            "At e = 1 (elastic), 0% is lost; at e = 0 (perfectly inelastic), bodies stick together and KE loss is maximized."
        )
        if sim_note:
            answer_parts.append(sim_note)

    # 12. Atwood machine pulley tension & inertia
    elif st == "pulley" and _has_any(q, ("tension", "inertia", "atwood", "accel", "spin", "wheel", "massless", "t1", "t2")):
        topic = "atwood_tension_inertia"
        eqs_selected = _pick_equations(deriv, ("acceleration", "tensions", "coupled_newton_euler"))
        answer_parts.append(
            f"The net driving force (m₂ − m₁)g accelerates both hanging masses plus the pulley's effective rotational mass I_p/R² = {_fmt(kq['pulley_effective_mass_kg'])} kg, "
            f"giving total effective mass m_eff = {_fmt(kq['effective_mass_kg'])} kg and acceleration a = {_fmt(kq['acceleration_m_s2'])} m/s². "
            + (
                f"Because I_p = {_fmt(p['pulley_inertia'])} kg·m² > 0, the tensions **must differ** to exert a net torque on the pulley: "
                f"T₁ = {_fmt(kq['tension_1_n'])} N vs T₂ = {_fmt(kq['tension_2_n'])} N (compared to ideal massless pulley T = {_fmt(kq['ideal_tension_n'])} N)."
                if p["pulley_inertia"] > 0
                else f"With a massless pulley (I_p = 0), rope tension is uniform on both sides: T₁ = T₂ = {_fmt(kq['tension_1_n'])} N."
            )
        )
        if sim_note:
            answer_parts.append(sim_note)

    # 13. Projectile range / drag / max height / 45 deg
    elif st == "projectile" and _has_any(q, ("range", "height", "apex", "drag", "air", "45", "optimal", "far", "high", "time of flight")):
        topic = "projectile_kinematics"
        eqs_selected = _pick_equations(deriv, ("summary_metrics", "kinematics_xy", "drag_ode"))
        answer_parts.append(
            f"For v₀ = {_fmt(p['v0'])} m/s launched at {math.degrees(p['angle_rad']):.1f}° (v₀ₓ = {_fmt(kq['vx0_m_s'])} m/s, v₀ᵧ = {_fmt(kq['vy0_m_s'])} m/s), "
            f"the ideal no-drag formulas predict peak height H = {_fmt(kq['ideal_max_height_m'])} m, flight time t_f = {_fmt(kq['ideal_time_of_flight_s'])} s, and horizontal range R = {_fmt(kq['ideal_range_m'])} m. "
            "On level ground (y₀ = 0) with no drag, sin(2θ) peaks at θ = 45°, maximizing range."
        )
        if p["drag"] > 0:
            answer_parts.append(
                f"Because quadratic air drag c_d = {_fmt(p['drag'])} kg/m is enabled, the x and y ODEs become coupled and nonlinear — requiring numerical integration, and reducing both range and apex height below the ideal values above."
            )
        if sim_note:
            answer_parts.append(sim_note)

    # 14. Derivation / equation / Lagrangian / state-space request
    elif _has_any(q, ("deriv", "lagrang", "euler-lagrange", "matrix", "state space", "state-space", "jacobian", "dimension", "unit", "equation", "how do we get", "prove")):
        topic = "derivation"
        eqs_selected = _pick_equations(deriv, ("governing_ode", "lagrangian", "state_space", "acceleration", "momentum_conservation"))
        step_lines = [f"{s['step_number']}. **{s['title']}**: {s['explanation']}" for s in deriv["steps"][:5]]
        answer_parts.append(f"Here is the **{lv}** derivation for **{deriv['title']}**:\n\n" + "\n".join(step_lines))
        dim_status = "verified consistent in (M, L, T)" if deriv["dimensional_check"]["verified"] else "needs review"
        answer_parts.append(f"Dimensional analysis: {dim_status}. {deriv['analytical_vs_numerical']['summary']}")

    # 15. General grounded overview fallback
    else:
        topic = "overview"
        eqs_selected = _pick_equations(deriv, ("governing_ode", "small_angle_period", "natural_frequency", "summary_metrics", "friction_threshold", "acceleration", "post_collision_velocities", "escape_velocity"))
        key_preview = [f"{k.replace('_', ' ')} = {_fmt(v)}" for k, v in list(kq.items())[:5] if v is not None]
        answer_parts.append(
            f"For your active **{deriv['title']}** ({lv} view): {deriv['analytical_summary']['note']} "
            + ("Key computed values: " + ", ".join(key_preview) + "." if key_preview else "")
        )
        if sim_note:
            answer_parts.append(sim_note)
        answer_parts.append("Ask me about the derivation, energy exchange, damping/friction, chaos, numerical solver drift, or changing a parameter!")

    deterministic_answer = "\n\n".join(answer_parts)

    ollama_text = _try_ollama_enrichment(
        deterministic_answer=deterministic_answer,
        question=q_raw,
        system_type=st,
        cited_values=cited,
        level=lv,
    )

    final_answer = ollama_text if ollama_text else deterministic_answer
    return {
        "answer": final_answer,
        "system_type": st,
        "level": lv,
        "topic": topic,
        "equations": eqs_selected,
        "cited_values": cited,
        "follow_up_questions": _default_follow_ups(st),
        "grounded": True,
        "source": "ollama+deterministic" if ollama_text else "deterministic",
        "ollama_used": bool(ollama_text),
    }
