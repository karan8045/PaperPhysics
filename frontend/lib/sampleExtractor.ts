import type { ActiveSystemType, SimulationSample } from "@/types/paperphysics";

export interface ExtractedPoint {
  x: number;
  y: number;
}

export interface NormalizedSample {
  t: number;
  state: Record<string, number>;
  positions: Record<string, ExtractedPoint>;
  velocities: Record<string, ExtractedPoint>;
  accelerations: Record<string, ExtractedPoint>;
  forces: Record<string, ExtractedPoint>;
  kinetic: number;
  potential: number;
  totalEnergy: number;
  primaryPosLabel: string;
  primaryPosUnit: string;
  primaryPosValue: number;
  primaryVelLabel: string;
  primaryVelUnit: string;
  primaryVelValue: number;
  momentum: number | null;
}

function toNum(v: unknown): number | null {
  return typeof v === "number" && Number.isFinite(v) ? v : null;
}

function toPoint(v: unknown): ExtractedPoint | null {
  if (Array.isArray(v) && v.length >= 2) {
    const x = toNum(v[0]);
    const y = toNum(v[1]);
    if (x !== null && y !== null) return { x, y };
  }
  if (v && typeof v === "object") {
    const obj = v as Record<string, unknown>;
    const x = toNum(obj.x);
    const y = toNum(obj.y);
    if (x !== null && y !== null) return { x, y };
  }
  return null;
}

function readMapPoints(raw: unknown): Record<string, ExtractedPoint> {
  const out: Record<string, ExtractedPoint> = {};
  if (!raw || typeof raw !== "object") return out;
  for (const [k, v] of Object.entries(raw as Record<string, unknown>)) {
    const p = toPoint(v);
    if (p) out[k] = p;
  }
  return out;
}

export function extractSample(
  sample: SimulationSample | undefined,
  systemType: ActiveSystemType,
  params: Record<string, number>,
  fallbackT = 0
): NormalizedSample {
  const t = toNum(sample?.t) ?? fallbackT;
  const rawState: Record<string, number> = {};

  if (sample?.state && typeof sample.state === "object") {
    for (const [k, v] of Object.entries(sample.state)) {
      const n = toNum(v);
      if (n !== null) rawState[k] = n;
    }
  }
  if (sample) {
    for (const [k, v] of Object.entries(sample)) {
      if (k === "t") continue;
      const n = toNum(v);
      if (n !== null && !(k in rawState)) rawState[k] = n;
    }
  }

  const positions = readMapPoints(sample?.positions);
  const velocities = readMapPoints(sample?.velocities);
  const accelerations = readMapPoints(sample?.accelerations);
  const forces = readMapPoints(sample?.forces);

  const energyObj = (sample?.energy && typeof sample.energy === "object"
    ? sample.energy
    : {}) as Record<string, unknown>;

  const kinetic =
    toNum(energyObj.kinetic) ??
    toNum(energyObj.ke) ??
    toNum(rawState.kinetic_energy) ??
    toNum(rawState.ke) ??
    0;
  const potential =
    toNum(energyObj.potential) ??
    toNum(energyObj.pe) ??
    toNum(rawState.potential_energy) ??
    toNum(rawState.pe) ??
    0;
  const totalEnergy =
    toNum(energyObj.total) ??
    toNum(rawState.total_energy) ??
    toNum(rawState.energy) ??
    kinetic + potential;

  // Derive fallback geometry strictly from sample state if backend didn't emit explicit `positions`
  if (systemType === "simple_pendulum") {
    const L = params.length || 1.5;
    const theta = rawState.theta ?? rawState.angle ?? 0;
    const omega = rawState.omega ?? rawState.angular_velocity ?? 0;
    if (!positions.bob && !positions.mass) {
      positions.bob = { x: L * Math.sin(theta), y: -L * Math.cos(theta) };
    }
    if (!positions.pivot) positions.pivot = { x: 0, y: 0 };
    if (!velocities.bob) {
      velocities.bob = { x: L * omega * Math.cos(theta), y: L * omega * Math.sin(theta) };
    }
    return {
      t,
      state: rawState,
      positions,
      velocities,
      accelerations,
      forces,
      kinetic,
      potential,
      totalEnergy,
      primaryPosLabel: "Angle θ",
      primaryPosUnit: "rad",
      primaryPosValue: theta,
      primaryVelLabel: "Angular Velocity ω",
      primaryVelUnit: "rad/s",
      primaryVelValue: omega,
      momentum: (params.mass || 1) * L * L * omega,
    };
  }

  if (systemType === "double_pendulum") {
    const L1 = params.length_1 || 1.0;
    const L2 = params.length_2 || 1.0;
    const t1 = rawState.theta_1 ?? rawState.theta1 ?? 0;
    const t2 = rawState.theta_2 ?? rawState.theta2 ?? 0;
    const w1 = rawState.omega_1 ?? rawState.omega1 ?? 0;
    const w2 = rawState.omega_2 ?? rawState.omega2 ?? 0;
    const p1 = positions.bob_1 || positions.mass_1 || positions.bob1 || {
      x: L1 * Math.sin(t1),
      y: -L1 * Math.cos(t1),
    };
    const p2 = positions.bob_2 || positions.mass_2 || positions.bob2 || {
      x: p1.x + L2 * Math.sin(t2),
      y: p1.y - L2 * Math.cos(t2),
    };
    positions.pivot = positions.pivot || { x: 0, y: 0 };
    positions.bob_1 = p1;
    positions.bob_2 = p2;
    return {
      t,
      state: rawState,
      positions,
      velocities,
      accelerations,
      forces,
      kinetic,
      potential,
      totalEnergy,
      primaryPosLabel: "Angle θ₂",
      primaryPosUnit: "rad",
      primaryPosValue: t2,
      primaryVelLabel: "Angular Velocity ω₂",
      primaryVelUnit: "rad/s",
      primaryVelValue: w2,
      momentum: w1,
    };
  }

  if (systemType === "spring_mass") {
    const x = rawState.x ?? rawState.displacement ?? positions.mass?.x ?? 0;
    const v = rawState.v ?? rawState.vx ?? rawState.velocity ?? velocities.mass?.x ?? 0;
    const rest = params.rest_length || 1.5;
    if (!positions.mass) positions.mass = { x: rest + x, y: 0 };
    if (!velocities.mass) velocities.mass = { x: v, y: 0 };
    return {
      t,
      state: rawState,
      positions,
      velocities,
      accelerations,
      forces,
      kinetic,
      potential,
      totalEnergy,
      primaryPosLabel: "Displacement x",
      primaryPosUnit: "m",
      primaryPosValue: x,
      primaryVelLabel: "Velocity v",
      primaryVelUnit: "m/s",
      primaryVelValue: v,
      momentum: (params.mass || 1) * v,
    };
  }

  if (systemType === "projectile") {
    const x = rawState.x ?? positions.projectile?.x ?? positions.mass?.x ?? 0;
    const y = rawState.y ?? positions.projectile?.y ?? positions.mass?.y ?? 0;
    const vx = rawState.vx ?? velocities.projectile?.x ?? velocities.mass?.x ?? 0;
    const vy = rawState.vy ?? velocities.projectile?.y ?? velocities.mass?.y ?? 0;
    if (!positions.projectile) positions.projectile = { x, y };
    if (!velocities.projectile) velocities.projectile = { x: vx, y: vy };
    return {
      t,
      state: rawState,
      positions,
      velocities,
      accelerations,
      forces,
      kinetic,
      potential,
      totalEnergy,
      primaryPosLabel: "Height y",
      primaryPosUnit: "m",
      primaryPosValue: y,
      primaryVelLabel: "Speed |v|",
      primaryVelUnit: "m/s",
      primaryVelValue: Math.hypot(vx, vy),
      momentum: (params.mass || 1) * Math.hypot(vx, vy),
    };
  }

  if (systemType === "inclined_plane") {
    const s = rawState.s ?? rawState.position ?? 0;
    const v = rawState.v ?? rawState.velocity ?? 0;
    const ang = params.angle ?? 0.52;
    if (!positions.block) {
      positions.block = { x: s * Math.cos(ang), y: -s * Math.sin(ang) };
    }
    return {
      t,
      state: rawState,
      positions,
      velocities,
      accelerations,
      forces,
      kinetic,
      potential,
      totalEnergy,
      primaryPosLabel: "Position s",
      primaryPosUnit: "m",
      primaryPosValue: s,
      primaryVelLabel: "Speed v",
      primaryVelUnit: "m/s",
      primaryVelValue: v,
      momentum: (params.mass || 1) * v,
    };
  }

  if (systemType === "pulley") {
    const y = rawState.y ?? rawState.displacement ?? rawState.position ?? rawState.x ?? 0;
    const v = rawState.v ?? rawState.vy ?? rawState.velocity ?? 0;
    return {
      t,
      state: rawState,
      positions,
      velocities,
      accelerations,
      forces,
      kinetic,
      potential,
      totalEnergy,
      primaryPosLabel: "Displacement y",
      primaryPosUnit: "m",
      primaryPosValue: y,
      primaryVelLabel: "Velocity v",
      primaryVelUnit: "m/s",
      primaryVelValue: v,
      momentum: ((params.mass_1 || 2) + (params.mass_2 || 3.5)) * v,
    };
  }

  if (systemType === "collision") {
    const x1 = rawState.x1 ?? rawState.x_1 ?? positions.body_1?.x ?? positions.mass_1?.x ?? -2;
    const x2 = rawState.x2 ?? rawState.x_2 ?? positions.body_2?.x ?? positions.mass_2?.x ?? 2;
    const v1 = rawState.v1 ?? rawState.v_1 ?? velocities.body_1?.x ?? velocities.mass_1?.x ?? 0;
    const v2 = rawState.v2 ?? rawState.v_2 ?? velocities.body_2?.x ?? velocities.mass_2?.x ?? 0;
    if (!positions.body_1) positions.body_1 = { x: x1, y: 0 };
    if (!positions.body_2) positions.body_2 = { x: x2, y: 0 };
    if (!velocities.body_1) velocities.body_1 = { x: v1, y: 0 };
    if (!velocities.body_2) velocities.body_2 = { x: v2, y: 0 };
    const pTotal = (params.mass_1 || 2) * v1 + (params.mass_2 || 2) * v2;
    return {
      t,
      state: rawState,
      positions,
      velocities,
      accelerations,
      forces,
      kinetic,
      potential,
      totalEnergy,
      primaryPosLabel: "Position x₁",
      primaryPosUnit: "m",
      primaryPosValue: x1,
      primaryVelLabel: "Velocity v₁",
      primaryVelUnit: "m/s",
      primaryVelValue: v1,
      momentum: pTotal,
    };
  }

  // orbital
  const x = rawState.x ?? positions.satellite?.x ?? positions.body?.x ?? 2.5;
  const y = rawState.y ?? positions.satellite?.y ?? positions.body?.y ?? 0;
  const vx = rawState.vx ?? velocities.satellite?.x ?? velocities.body?.x ?? 0;
  const vy = rawState.vy ?? velocities.satellite?.y ?? velocities.body?.y ?? 0;
  if (!positions.satellite) positions.satellite = { x, y };
  if (!velocities.satellite) velocities.satellite = { x: vx, y: vy };
  const r = Math.hypot(x, y);
  const v = Math.hypot(vx, vy);
  const L = (params.satellite_mass || 1) * (x * vy - y * vx);
  return {
    t,
    state: rawState,
    positions,
    velocities,
    accelerations,
    forces,
    kinetic,
    potential,
    totalEnergy,
    primaryPosLabel: "Radius |r|",
    primaryPosUnit: "m",
    primaryPosValue: r,
    primaryVelLabel: "Speed |v|",
    primaryVelUnit: "m/s",
    primaryVelValue: v,
    momentum: L,
  };
}
