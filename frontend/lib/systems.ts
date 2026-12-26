import type { ActiveSystemType, SolverMethod, SystemType } from "@/types/paperphysics";

export interface ParameterMeta {
  key: string;
  label: string;
  unit: string;
  min: number;
  max: number;
  step: number;
  defaultValue: number;
  isAngle?: boolean;
  description?: string;
}

export interface SystemPreset {
  id: string;
  name: string;
  subtitle: string;
  parameters: Record<string, number>;
  solver?: SolverMethod;
  timeStep?: number;
  duration?: number;
  chaosMode?: boolean;
}

export interface SystemMetadata {
  id: ActiveSystemType;
  name: string;
  shortName: string;
  category: string;
  summary: string;
  governingLatex: string;
  recommendedSolver: SolverMethod;
  recommendedDt: number;
  defaultDuration: number;
  supportsChaos?: boolean;
  gravityKey?: string;
  parameters: ParameterMeta[];
  presets: SystemPreset[];
  assumptions: string[];
  limitations: string[];
}

export const GRAVITY_PRESETS = [
  { id: "earth", label: "Earth", value: 9.81, unit: "m/s²" },
  { id: "moon", label: "Moon", value: 1.62, unit: "m/s²" },
  { id: "mars", label: "Mars", value: 3.72, unit: "m/s²" },
  { id: "jupiter", label: "Jupiter", value: 24.79, unit: "m/s²" },
  { id: "zero", label: "Zero-G", value: 0.0, unit: "m/s²" },
] as const;

export const SOLVER_OPTIONS: Array<{
  id: SolverMethod;
  name: string;
  shortName: string;
  order: number;
  symplectic: boolean;
  adaptive: boolean;
  note: string;
}> = [
  {
    id: "rk4",
    name: "Runge-Kutta 4 (RK4)",
    shortName: "RK4",
    order: 4,
    symplectic: false,
    adaptive: false,
    note: "High accuracy fixed-step solver; default for general systems.",
  },
  {
    id: "velocity_verlet",
    name: "Velocity Verlet",
    shortName: "Verlet",
    order: 2,
    symplectic: true,
    adaptive: false,
    note: "Time-reversible symplectic solver ideal for conservative systems & orbits.",
  },
  {
    id: "adaptive_rk45",
    name: "Adaptive RK45 (Dormand-Prince)",
    shortName: "RK45",
    order: 5,
    symplectic: false,
    adaptive: true,
    note: "SciPy adaptive-step solver with automatic local error control.",
  },
  {
    id: "semi_implicit_euler",
    name: "Semi-Implicit Euler",
    shortName: "Symp. Euler",
    order: 1,
    symplectic: true,
    adaptive: false,
    note: "Symplectic first-order integrator with bounded oscillatory energy error.",
  },
  {
    id: "explicit_euler",
    name: "Explicit Euler",
    shortName: "Euler",
    order: 1,
    symplectic: false,
    adaptive: false,
    note: "Educational comparison only — exhibits energy growth for oscillators.",
  },
];

export const SYSTEM_LIST: SystemMetadata[] = [
  {
    id: "simple_pendulum",
    name: "Simple Pendulum",
    shortName: "Pendulum",
    category: "Oscillations",
    summary: "Nonlinear point mass suspended by a massless rigid rod under gravity with optional viscous damping.",
    governingLatex: "\\ddot{\\theta} + \\frac{b}{m L^2}\\dot{\\theta} + \\frac{g}{L}\\sin(\\theta) = 0",
    recommendedSolver: "rk4",
    recommendedDt: 0.002,
    defaultDuration: 10,
    gravityKey: "gravity",
    parameters: [
      { key: "length", label: "Rod Length (L)", unit: "m", min: 0.2, max: 5, step: 0.05, defaultValue: 1.5 },
      { key: "mass", label: "Bob Mass (m)", unit: "kg", min: 0.1, max: 20, step: 0.1, defaultValue: 1.0 },
      { key: "gravity", label: "Gravity (g)", unit: "m/s²", min: 0, max: 30, step: 0.01, defaultValue: 9.81 },
      { key: "initial_angle", label: "Initial Angle (θ₀)", unit: "rad", min: -3.05, max: 3.05, step: 0.01, defaultValue: 0.75, isAngle: true },
      { key: "initial_omega", label: "Angular Vel. (ω₀)", unit: "rad/s", min: -8, max: 8, step: 0.1, defaultValue: 0.0 },
      { key: "damping", label: "Damping (b)", unit: "N·m·s", min: 0, max: 3, step: 0.01, defaultValue: 0.0 },
    ],
    presets: [
      {
        id: "pendulum_small",
        name: "Small-Angle Harmonic",
        subtitle: "Nearly sinusoidal period ≈ 2π√(L/g)",
        parameters: { length: 1.5, mass: 1.0, gravity: 9.81, initial_angle: 0.2, initial_omega: 0, damping: 0 },
      },
      {
        id: "pendulum_large",
        name: "Large-Angle Pendulum",
        subtitle: "Visible nonlinear period lengthening at 110°",
        parameters: { length: 1.2, mass: 1.5, gravity: 9.81, initial_angle: 1.92, initial_omega: 0, damping: 0 },
      },
      {
        id: "pendulum_damped",
        name: "Damped Decay",
        subtitle: "Exponential mechanical energy dissipation",
        parameters: { length: 1.5, mass: 1.0, gravity: 9.81, initial_angle: 1.2, initial_omega: 0, damping: 0.35 },
      },
    ],
    assumptions: [
      "Point mass concentrated at the center of the bob",
      "Massless, inextensible rigid rod",
      "Frictionless pivot unless damping > 0",
    ],
    limitations: [
      "No aerodynamic drag proportional to v²",
      "Small-angle formula diverges noticeably above ~20°",
    ],
  },
  {
    id: "double_pendulum",
    name: "Double Pendulum",
    shortName: "Double Pend.",
    category: "Chaos & Nonlinear",
    summary: "Coupled two-link Lagrangian system demonstrating deterministic chaos and extreme sensitivity to initial conditions.",
    governingLatex: "\\frac{d}{dt}\\left(\\frac{\\partial \\mathcal{L}}{\\partial \\dot{\\theta}_i}\\right) - \\frac{\\partial \\mathcal{L}}{\\partial \\theta_i} = 0, \\quad i \\in \\{1,2\\}",
    recommendedSolver: "rk4",
    recommendedDt: 0.001,
    defaultDuration: 12,
    supportsChaos: true,
    gravityKey: "gravity",
    parameters: [
      { key: "length_1", label: "Length L₁", unit: "m", min: 0.3, max: 3, step: 0.05, defaultValue: 1.0 },
      { key: "length_2", label: "Length L₂", unit: "m", min: 0.3, max: 3, step: 0.05, defaultValue: 1.0 },
      { key: "mass_1", label: "Mass m₁", unit: "kg", min: 0.2, max: 10, step: 0.1, defaultValue: 1.0 },
      { key: "mass_2", label: "Mass m₂", unit: "kg", min: 0.2, max: 10, step: 0.1, defaultValue: 1.0 },
      { key: "gravity", label: "Gravity (g)", unit: "m/s²", min: 0, max: 30, step: 0.01, defaultValue: 9.81 },
      { key: "initial_angle_1", label: "Angle θ₁₀", unit: "rad", min: -3.14, max: 3.14, step: 0.01, defaultValue: 1.75, isAngle: true },
      { key: "initial_angle_2", label: "Angle θ₂₀", unit: "rad", min: -3.14, max: 3.14, step: 0.01, defaultValue: 2.1, isAngle: true },
      { key: "initial_omega_1", label: "ω₁₀", unit: "rad/s", min: -6, max: 6, step: 0.1, defaultValue: 0 },
      { key: "initial_omega_2", label: "ω₂₀", unit: "rad/s", min: -6, max: 6, step: 0.1, defaultValue: 0 },
    ],
    presets: [
      {
        id: "dp_chaos",
        name: "Chaotic Double Pendulum",
        subtitle: "Twin trajectories diverge rapidly from Δθ = 0.001 rad",
        parameters: {
          length_1: 1.0,
          length_2: 1.0,
          mass_1: 1.0,
          mass_2: 1.0,
          gravity: 9.81,
          initial_angle_1: 2.0,
          initial_angle_2: 2.3,
          initial_omega_1: 0,
          initial_omega_2: 0,
        },
        chaosMode: true,
        duration: 14,
      },
      {
        id: "dp_gentle",
        name: "Coupled Normal Modes",
        subtitle: "Quasi-periodic beat pattern at low energy",
        parameters: {
          length_1: 1.2,
          length_2: 1.2,
          mass_1: 1.5,
          mass_2: 0.8,
          gravity: 9.81,
          initial_angle_1: 0.35,
          initial_angle_2: -0.25,
          initial_omega_1: 0,
          initial_omega_2: 0,
        },
        duration: 12,
      },
    ],
    assumptions: [
      "Massless rigid rods and frictionless pivots",
      "Strictly planar 2D motion",
      "Conserved mechanical energy (damping = 0)",
    ],
    limitations: [
      "Individual trajectories diverge exponentially due to positive Lyapunov exponent",
      "Requires small timestep (dt ≤ 0.002 s) for accurate long-time phase space",
    ],
  },
  {
    id: "spring_mass",
    name: "Spring–Mass Oscillator",
    shortName: "Spring–Mass",
    category: "Oscillations",
    summary: "Hookean linear spring coupled to a block with optional viscous damping and sinusoidal driving.",
    governingLatex: "m\\ddot{x} + c\\dot{x} + k x = F_0 \\cos(\\omega_d t)",
    recommendedSolver: "velocity_verlet",
    recommendedDt: 0.002,
    defaultDuration: 10,
    parameters: [
      { key: "mass", label: "Mass (m)", unit: "kg", min: 0.1, max: 20, step: 0.1, defaultValue: 1.0 },
      { key: "spring_constant", label: "Stiffness (k)", unit: "N/m", min: 1, max: 120, step: 0.5, defaultValue: 20.0 },
      { key: "damping", label: "Damping (c)", unit: "N·s/m", min: 0, max: 15, step: 0.05, defaultValue: 0.2 },
      { key: "initial_displacement", label: "Displacement (x₀)", unit: "m", min: -2.5, max: 2.5, step: 0.05, defaultValue: 1.0 },
      { key: "initial_velocity", label: "Velocity (v₀)", unit: "m/s", min: -10, max: 10, step: 0.1, defaultValue: 0.0 },
      { key: "rest_length", label: "Rest Length (L₀)", unit: "m", min: 0.5, max: 4, step: 0.1, defaultValue: 1.5 },
      { key: "drive_amplitude", label: "Drive Force (F₀)", unit: "N", min: 0, max: 25, step: 0.5, defaultValue: 0.0 },
      { key: "drive_frequency", label: "Drive Freq (ωd)", unit: "rad/s", min: 0, max: 15, step: 0.1, defaultValue: 0.0 },
    ],
    presets: [
      {
        id: "spring_resonance",
        name: "Resonance Spring",
        subtitle: "Driven near natural frequency ω₀ = √(k/m)",
        parameters: {
          mass: 1.0,
          spring_constant: 16.0,
          damping: 0.35,
          initial_displacement: 0.0,
          initial_velocity: 0.0,
          rest_length: 1.5,
          drive_amplitude: 3.0,
          drive_frequency: 4.0,
        },
        duration: 14,
      },
      {
        id: "spring_critical",
        name: "Critically Damped",
        subtitle: "Fastest return to equilibrium without overshoot",
        parameters: {
          mass: 1.0,
          spring_constant: 16.0,
          damping: 8.0,
          initial_displacement: 1.4,
          initial_velocity: 0.0,
          rest_length: 1.5,
          drive_amplitude: 0.0,
          drive_frequency: 0.0,
        },
        duration: 6,
      },
    ],
    assumptions: ["Linear Hooke's law F = −kx", "Massless ideal spring", "1D motion along axis"],
    limitations: ["Ignores coil surge waves and plastic deformation at high stretch"],
  },
  {
    id: "projectile",
    name: "Projectile Motion",
    shortName: "Projectile",
    category: "Kinematics",
    summary: "2D ballistic launch under uniform gravity with optional quadratic aerodynamic drag.",
    governingLatex: "\\vec{a} = -g\\hat{j} - \\frac{c_d}{m}|\\vec{v}|\\vec{v}",
    recommendedSolver: "rk4",
    recommendedDt: 0.005,
    defaultDuration: 6,
    gravityKey: "gravity",
    parameters: [
      { key: "initial_speed", label: "Launch Speed (v₀)", unit: "m/s", min: 1, max: 60, step: 0.5, defaultValue: 18.0 },
      { key: "launch_angle", label: "Launch Angle (θ)", unit: "rad", min: 0.05, max: 1.52, step: 0.01, defaultValue: 0.785, isAngle: true },
      { key: "initial_height", label: "Height (y₀)", unit: "m", min: 0, max: 25, step: 0.5, defaultValue: 0.0 },
      { key: "mass", label: "Mass (m)", unit: "kg", min: 0.1, max: 50, step: 0.1, defaultValue: 1.0 },
      { key: "gravity", label: "Gravity (g)", unit: "m/s²", min: 0.1, max: 30, step: 0.01, defaultValue: 9.81 },
      { key: "drag_coefficient", label: "Drag (c_d)", unit: "kg/m", min: 0, max: 0.5, step: 0.005, defaultValue: 0.0 },
    ],
    presets: [
      {
        id: "proj_lunar",
        name: "Lunar Projectile",
        subtitle: "Extended parabolic range under g = 1.62 m/s²",
        parameters: { initial_speed: 14.0, launch_angle: 0.785, initial_height: 0, mass: 1.0, gravity: 1.62, drag_coefficient: 0 },
        duration: 14,
      },
      {
        id: "proj_drag",
        name: "Aerodynamic Drag",
        subtitle: "Asymmetric descending branch with quadratic drag",
        parameters: { initial_speed: 25.0, launch_angle: 0.85, initial_height: 0, mass: 0.8, gravity: 9.81, drag_coefficient: 0.04 },
        duration: 6,
      },
    ],
    assumptions: ["Constant gravitational acceleration", "Flat ground at y = 0", "No wind or Magnus lift"],
    limitations: ["Neglects Earth curvature and altitude-dependent air density"],
  },
  {
    id: "inclined_plane",
    name: "Inclined Plane",
    shortName: "Incline",
    category: "Forces & Friction",
    summary: "Block on a tilted surface resolving gravity into parallel and normal components with static/kinetic friction.",
    governingLatex: "m\\ddot{s} = m g \\sin\\theta - f(\\mu_s, \\mu_k, \\dot{s})",
    recommendedSolver: "rk4",
    recommendedDt: 0.005,
    defaultDuration: 6,
    gravityKey: "gravity",
    parameters: [
      { key: "mass", label: "Block Mass (m)", unit: "kg", min: 0.2, max: 30, step: 0.2, defaultValue: 2.0 },
      { key: "angle", label: "Ramp Angle (θ)", unit: "rad", min: 0.05, max: 1.35, step: 0.01, defaultValue: 0.52, isAngle: true },
      { key: "gravity", label: "Gravity (g)", unit: "m/s²", min: 0, max: 30, step: 0.01, defaultValue: 9.81 },
      { key: "mu_static", label: "Static μₛ", unit: "—", min: 0, max: 1.5, step: 0.02, defaultValue: 0.25 },
      { key: "mu_kinetic", label: "Kinetic μₖ", unit: "—", min: 0, max: 1.2, step: 0.02, defaultValue: 0.18 },
      { key: "ramp_length", label: "Ramp Length (L)", unit: "m", min: 2, max: 20, step: 0.5, defaultValue: 8.0 },
      { key: "initial_velocity", label: "Initial v₀", unit: "m/s", min: -5, max: 8, step: 0.1, defaultValue: 0.0 },
    ],
    presets: [
      {
        id: "inc_sticky",
        name: "Sticky Incline",
        subtitle: "Static friction locks block when tan(θ) ≤ μₛ",
        parameters: { mass: 3.0, angle: 0.35, gravity: 9.81, mu_static: 0.45, mu_kinetic: 0.35, ramp_length: 8, initial_velocity: 0 },
      },
      {
        id: "inc_slide",
        name: "Kinetic Slide",
        subtitle: "Constant net acceleration down a steep slope",
        parameters: { mass: 2.0, angle: 0.65, gravity: 9.81, mu_static: 0.2, mu_kinetic: 0.15, ramp_length: 10, initial_velocity: 0 },
      },
    ],
    assumptions: ["Rigid planar surface", "Coulomb static/kinetic friction model", "Translational sliding without tipping"],
    limitations: ["Does not simulate rolling resistance or velocity-dependent Stribeck friction"],
  },
  {
    id: "pulley",
    name: "Atwood Pulley",
    shortName: "Pulley",
    category: "Forces & Constraints",
    summary: "Two masses coupled over a pulley wheel with optional rotational inertia and rope tension readout.",
    governingLatex: "a = \\frac{(m_2 - m_1)g}{m_1 + m_2 + I/R^2}",
    recommendedSolver: "rk4",
    recommendedDt: 0.005,
    defaultDuration: 6,
    gravityKey: "gravity",
    parameters: [
      { key: "mass_1", label: "Mass m₁ (Left)", unit: "kg", min: 0.2, max: 25, step: 0.1, defaultValue: 2.0 },
      { key: "mass_2", label: "Mass m₂ (Right)", unit: "kg", min: 0.2, max: 25, step: 0.1, defaultValue: 3.5 },
      { key: "gravity", label: "Gravity (g)", unit: "m/s²", min: 0, max: 30, step: 0.01, defaultValue: 9.81 },
      { key: "pulley_mass", label: "Pulley Mass (M)", unit: "kg", min: 0, max: 15, step: 0.1, defaultValue: 0.5 },
      { key: "pulley_radius", label: "Pulley Radius (R)", unit: "m", min: 0.1, max: 1.5, step: 0.05, defaultValue: 0.3 },
      { key: "rope_length", label: "Rope Length", unit: "m", min: 2, max: 10, step: 0.2, defaultValue: 4.0 },
      { key: "initial_velocity", label: "Initial v₀", unit: "m/s", min: -5, max: 5, step: 0.1, defaultValue: 0.0 },
    ],
    presets: [
      {
        id: "pulley_atwood",
        name: "Atwood Machine",
        subtitle: "Classic acceleration & tension balancing with inertia",
        parameters: { mass_1: 2.0, mass_2: 3.5, gravity: 9.81, pulley_mass: 1.0, pulley_radius: 0.3, rope_length: 4.0, initial_velocity: 0 },
      },
      {
        id: "pulley_balanced",
        name: "Near Equilibrium",
        subtitle: "Tiny mass asymmetry produces slow drift",
        parameters: { mass_1: 3.0, mass_2: 3.15, gravity: 9.81, pulley_mass: 0.2, pulley_radius: 0.25, rope_length: 4.0, initial_velocity: 0 },
      },
    ],
    assumptions: ["Inextensible, massless rope without slipping", "Uniform disk pulley inertia I = ½MR²", "Frictionless axle"],
    limitations: ["Stops at travel bounds instead of bouncing"],
  },
  {
    id: "collision",
    name: "1D Collisions",
    shortName: "Collisions",
    category: "Momentum",
    summary: "Two-body linear impact conserving momentum with tunable coefficient of restitution (elastic to inelastic).",
    governingLatex: "m_1 v_1 + m_2 v_2 = m_1 v_1' + m_2 v_2', \\quad e = -\\frac{v_2' - v_1'}{v_2 - v_1}",
    recommendedSolver: "rk4",
    recommendedDt: 0.004,
    defaultDuration: 6,
    parameters: [
      { key: "mass_1", label: "Mass m₁", unit: "kg", min: 0.2, max: 20, step: 0.2, defaultValue: 2.0 },
      { key: "mass_2", label: "Mass m₂", unit: "kg", min: 0.2, max: 20, step: 0.2, defaultValue: 2.0 },
      { key: "v1_initial", label: "Initial v₁", unit: "m/s", min: -10, max: 10, step: 0.2, defaultValue: 3.0 },
      { key: "v2_initial", label: "Initial v₂", unit: "m/s", min: -10, max: 10, step: 0.2, defaultValue: -1.0 },
      { key: "x1_initial", label: "Position x₁", unit: "m", min: -5, max: 0, step: 0.2, defaultValue: -2.5 },
      { key: "x2_initial", label: "Position x₂", unit: "m", min: 0, max: 5, step: 0.2, defaultValue: 2.0 },
      { key: "restitution", label: "Restitution (e)", unit: "—", min: 0, max: 1, step: 0.05, defaultValue: 1.0 },
    ],
    presets: [
      {
        id: "col_elastic",
        name: "Elastic Newton Pair",
        subtitle: "Equal masses swap velocities perfectly (e = 1)",
        parameters: { mass_1: 2.0, mass_2: 2.0, v1_initial: 3.0, v2_initial: 0.0, x1_initial: -2.5, x2_initial: 1.0, restitution: 1.0 },
      },
      {
        id: "col_inelastic",
        name: "Perfectly Inelastic",
        subtitle: "Bodies stick together losing kinetic energy (e = 0)",
        parameters: { mass_1: 3.0, mass_2: 1.5, v1_initial: 3.5, v2_initial: -1.5, x1_initial: -2.5, x2_initial: 2.0, restitution: 0.0 },
      },
    ],
    assumptions: ["Instantaneous impulse at contact", "Frictionless horizontal track", "Strictly 1D collinear impact"],
    limitations: ["Does not resolve deformation duration or thermal radiation"],
  },
  {
    id: "orbital",
    name: "Orbital Motion",
    shortName: "Orbital",
    category: "Gravitation",
    summary: "Two-body inverse-square central gravity demonstrating Keplerian ellipses, angular momentum & energy conservation.",
    governingLatex: "\\ddot{\\vec{r}} = -\\frac{G M}{|\\vec{r}|^3}\\vec{r}",
    recommendedSolver: "velocity_verlet",
    recommendedDt: 0.005,
    defaultDuration: 15,
    parameters: [
      { key: "mu", label: "Std. Gravity (GM)", unit: "m³/s²", min: 0.5, max: 40, step: 0.5, defaultValue: 10.0 },
      { key: "x0", label: "Initial x₀", unit: "m", min: 0.5, max: 8, step: 0.1, defaultValue: 2.5 },
      { key: "y0", label: "Initial y₀", unit: "m", min: -5, max: 5, step: 0.1, defaultValue: 0.0 },
      { key: "vx0", label: "Initial vx₀", unit: "m/s", min: -6, max: 6, step: 0.1, defaultValue: 0.0 },
      { key: "vy0", label: "Initial vy₀", unit: "m/s", min: -6, max: 6, step: 0.1, defaultValue: 2.4 },
      { key: "satellite_mass", label: "Sat. Mass (m)", unit: "kg", min: 0.1, max: 20, step: 0.1, defaultValue: 1.0 },
    ],
    presets: [
      {
        id: "orb_ellipse",
        name: "Elliptical Orbit",
        subtitle: "Classic Keplerian sweep with periapsis speedup",
        parameters: { mu: 10.0, x0: 2.5, y0: 0.0, vx0: 0.0, vy0: 2.4, satellite_mass: 1.0 },
        solver: "velocity_verlet",
        duration: 18,
      },
      {
        id: "orb_circular",
        name: "Circular Orbit",
        subtitle: "v₀ = √(GM/r₀) gives constant radius & speed",
        parameters: { mu: 10.0, x0: 2.5, y0: 0.0, vx0: 0.0, vy0: 2.0, satellite_mass: 1.0 },
        solver: "velocity_verlet",
        duration: 16,
      },
    ],
    assumptions: ["Central mass fixed at origin (M ≫ m)", "Inverse-square Newtonian gravity", "Vacuum trajectory"],
    limitations: ["Non-relativistic; ignores orbital decay and third-body perturbations"],
  },
];

export const SYSTEMS_BY_ID: Record<ActiveSystemType, SystemMetadata> = Object.fromEntries(
  SYSTEM_LIST.map((s) => [s.id, s])
) as Record<ActiveSystemType, SystemMetadata>;

export function getSystemMeta(systemType: SystemType): SystemMetadata {
  if (systemType === "unknown" || !(systemType in SYSTEMS_BY_ID)) {
    return SYSTEMS_BY_ID.simple_pendulum;
  }
  return SYSTEMS_BY_ID[systemType];
}

export function getDefaultParameters(systemType: ActiveSystemType): Record<string, number> {
  const meta = getSystemMeta(systemType);
  const params: Record<string, number> = {};
  for (const p of meta.parameters) {
    params[p.key] = p.defaultValue;
  }
  return params;
}

export function formatNumber(val: unknown, digits = 3): string {
  if (typeof val !== "number" || !Number.isFinite(val)) return "—";
  if (Math.abs(val) !== 0 && (Math.abs(val) < 1e-3 || Math.abs(val) >= 1e5)) {
    return val.toExponential(2);
  }
  return val.toFixed(digits);
}

export function radToDeg(rad: number): number {
  return (rad * 180) / Math.PI;
}

export function degToRad(deg: number): number {
  return (deg * Math.PI) / 180;
}
