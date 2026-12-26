"use client";

import { useEffect, useRef, useState } from "react";
import { extractSample } from "@/lib/sampleExtractor";
import { formatNumber } from "@/lib/systems";
import type { OverlayOptions } from "@/stores/useLabStore";
import type {
  ActiveSystemType,
  SimulationSample,
  ThemeMode,
  VisualMode,
} from "@/types/paperphysics";

interface SimulationCanvasProps {
  systemType: ActiveSystemType;
  parameters: Record<string, number>;
  samples: SimulationSample[];
  secondarySamples?: SimulationSample[] | null;
  secondaryLabel?: string;
  currentIndex: number;
  visualMode: VisualMode;
  theme: ThemeMode;
  overlays: OverlayOptions;
  onDragAngle?: (angleRad: number) => void;
  className?: string;
}

interface Palette {
  bg: string;
  gridMinor: string;
  gridMajor: string;
  axis: string;
  text: string;
  muted: string;
  accent: string;
  blue: string;
  gold: string;
  danger: string;
  surface: string;
  rod: string;
  hatch: string;
  paperLine: string;
}

function getPalette(theme: ThemeMode, mode: VisualMode): Palette {
  if (mode === "notebook") {
    return {
      bg: "#F8F3E6",
      gridMinor: "rgba(92, 114, 145, 0.14)",
      gridMajor: "rgba(92, 114, 145, 0.25)",
      axis: "rgba(44, 52, 64, 0.55)",
      text: "#1F2937",
      muted: "#57534E",
      accent: "#0F766E",
      blue: "#1D4ED8",
      gold: "#B45309",
      danger: "#B91C1C",
      surface: "#44403C",
      rod: "#292524",
      hatch: "rgba(41, 37, 36, 0.35)",
      paperLine: "rgba(180, 120, 120, 0.28)",
    };
  }
  if (theme === "light") {
    return {
      bg: "#FFFFFF",
      gridMinor: "rgba(15, 23, 42, 0.055)",
      gridMajor: "rgba(15, 23, 42, 0.11)",
      axis: "rgba(15, 23, 42, 0.38)",
      text: "#0F172A",
      muted: "#475569",
      accent: "#0D9488",
      blue: "#2563EB",
      gold: "#D97706",
      danger: "#DC2626",
      surface: "#334155",
      rod: "#0F172A",
      hatch: "rgba(51, 65, 85, 0.28)",
      paperLine: "transparent",
    };
  }
  return {
    bg: "#0A0E15",
    gridMinor: "rgba(148, 163, 184, 0.06)",
    gridMajor: "rgba(148, 163, 184, 0.12)",
    axis: "rgba(148, 163, 184, 0.34)",
    text: "#F1F5F9",
    muted: "#94A3B8",
    accent: "#63E6BE",
    blue: "#60A5FA",
    gold: "#FBBF24",
    danger: "#F87171",
    surface: "#64748B",
    rod: "#CBD5E1",
    hatch: "rgba(148, 163, 184, 0.3)",
    paperLine: "transparent",
  };
}

// Deterministic tiny hand-drawn wobble for Notebook mode
function wobble(seed: number, amount = 1.4): number {
  const s = Math.sin(seed * 127.1 + 311.7) * 43758.5453;
  return ((s - Math.floor(s)) - 0.5) * 2 * amount;
}

function drawSketchLine(
  ctx: CanvasRenderingContext2D,
  x1: number,
  y1: number,
  x2: number,
  y2: number,
  notebook: boolean,
  seed = 1
) {
  ctx.beginPath();
  if (!notebook) {
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();
    return;
  }
  const dist = Math.hypot(x2 - x1, y2 - y1);
  const steps = Math.max(4, Math.min(18, Math.floor(dist / 16)));
  ctx.moveTo(x1 + wobble(seed, 0.8), y1 + wobble(seed + 1, 0.8));
  for (let i = 1; i <= steps; i++) {
    const u = i / steps;
    const j = i === steps ? 0.6 : 1.1;
    ctx.lineTo(
      x1 + (x2 - x1) * u + wobble(seed + i * 3.1, j),
      y1 + (y2 - y1) * u + wobble(seed + i * 7.3, j)
    );
  }
  ctx.stroke();
}

function drawArrow(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  dx: number,
  dy: number,
  color: string,
  label?: string,
  notebook = false
) {
  const len = Math.hypot(dx, dy);
  if (len < 4) return;
  const maxLen = 110;
  const scale = len > maxLen ? maxLen / len : 1;
  const ex = x + dx * scale;
  const ey = y + dy * scale;
  const angle = Math.atan2(ey - y, ex - x);

  ctx.save();
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = notebook ? 1.8 : 2;
  drawSketchLine(ctx, x, y, ex, ey, notebook, x * 0.1 + y * 0.07);

  ctx.beginPath();
  ctx.moveTo(ex, ey);
  ctx.lineTo(ex - 8 * Math.cos(angle - 0.42), ey - 8 * Math.sin(angle - 0.42));
  ctx.lineTo(ex - 8 * Math.cos(angle + 0.42), ey - 8 * Math.sin(angle + 0.42));
  ctx.closePath();
  ctx.fill();

  if (label) {
    ctx.font = notebook ? '600 11px "JetBrains Mono", monospace' : '600 10px "JetBrains Mono", monospace';
    ctx.fillText(label, ex + Math.cos(angle) * 6 - 4, ey + Math.sin(angle) * 6 + 3);
  }
  ctx.restore();
}

function drawSpring(
  ctx: CanvasRenderingContext2D,
  x1: number,
  y1: number,
  x2: number,
  y2: number,
  coils: number,
  amp: number,
  color: string,
  notebook: boolean
) {
  const dx = x2 - x1;
  const dy = y2 - y1;
  const len = Math.hypot(dx, dy) || 1;
  const ux = dx / len;
  const uy = dy / len;
  const nx = -uy;
  const ny = ux;
  const lead = Math.min(18, len * 0.12);
  const body = Math.max(10, len - 2 * lead);
  const segs = coils * 2;

  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = notebook ? 2.1 : 2;
  ctx.lineJoin = "round";
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x1 + ux * lead, y1 + uy * lead);
  for (let i = 1; i < segs; i++) {
    const along = lead + (body * i) / segs;
    const sign = i % 2 === 1 ? 1 : -1;
    const jitter = notebook ? wobble(i * 4.7, 1.0) : 0;
    ctx.lineTo(
      x1 + ux * along + nx * (sign * amp + jitter),
      y1 + uy * along + ny * (sign * amp + jitter)
    );
  }
  ctx.lineTo(x2 - ux * lead, y2 - uy * lead);
  ctx.lineTo(x2, y2);
  ctx.stroke();
  ctx.restore();
}

function drawHatchGround(
  ctx: CanvasRenderingContext2D,
  x1: number,
  y1: number,
  x2: number,
  y2: number,
  palette: Palette,
  notebook: boolean
) {
  ctx.save();
  ctx.strokeStyle = palette.surface;
  ctx.lineWidth = 2;
  drawSketchLine(ctx, x1, y1, x2, y2, notebook, 12);

  const dx = x2 - x1;
  const dy = y2 - y1;
  const len = Math.hypot(dx, dy) || 1;
  const ux = dx / len;
  const uy = dy / len;
  ctx.strokeStyle = palette.hatch;
  ctx.lineWidth = 1.1;
  for (let d = 6; d < len; d += 12) {
    const px = x1 + ux * d;
    const py = y1 + uy * d;
    drawSketchLine(ctx, px, py, px - ux * 6 - uy * 8, py - uy * 6 + ux * 8, notebook, d);
  }
  ctx.restore();
}

export function SimulationCanvas({
  systemType,
  parameters,
  samples,
  secondarySamples,
  secondaryLabel = "Chaos",
  currentIndex,
  visualMode,
  theme,
  overlays,
  onDragAngle,
  className = "",
}: SimulationCanvasProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const dragRef = useRef<{
    mode: "pan" | "bob" | null;
    startX: number;
    startY: number;
    origPanX: number;
    origPanY: number;
  }>({ mode: null, startX: 0, startY: 0, origPanX: 0, origPanY: 0 });
  const [size, setSize] = useState({ w: 800, h: 480 });

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const observer = new ResizeObserver((entries) => {
      const rect = entries[0]?.contentRect;
      if (rect && rect.width > 20 && rect.height > 20) {
        setSize({ w: rect.width, h: rect.height });
      }
    });
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(size.w * dpr);
    canvas.height = Math.round(size.h * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const palette = getPalette(theme, visualMode);
    const notebook = visualMode === "notebook";
    const w = size.w;
    const h = size.h;

    // Background fill
    ctx.fillStyle = palette.bg;
    ctx.fillRect(0, 0, w, h);

    // Subtle notebook paper horizontal ruling + margin line
    if (notebook) {
      ctx.save();
      ctx.strokeStyle = palette.gridMinor;
      ctx.lineWidth = 1;
      for (let y = 24; y < h; y += 26) {
        ctx.beginPath();
        ctx.moveTo(0, y);
        ctx.lineTo(w, y);
        ctx.stroke();
      }
      ctx.strokeStyle = palette.paperLine;
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(52, 0);
      ctx.lineTo(52, h);
      ctx.stroke();
      ctx.restore();
    }

    // World-to-screen mapping per system
    let ppm = 95 * zoom;
    let originX = w / 2 + pan.x;
    let originY = h / 2 + pan.y;

    if (systemType === "simple_pendulum") {
      const L = parameters.length || 1.5;
      ppm = Math.min(w, h) * 0.34 / Math.max(0.6, L) * zoom;
      originY = h * 0.22 + pan.y;
    } else if (systemType === "double_pendulum") {
      const Lsum = (parameters.length_1 || 1) + (parameters.length_2 || 1);
      ppm = Math.min(w, h) * 0.38 / Math.max(1.0, Lsum) * zoom;
      originY = h * 0.44 + pan.y;
    } else if (systemType === "spring_mass") {
      const rest = parameters.rest_length || 1.5;
      const amp = Math.max(0.8, Math.abs(parameters.initial_displacement || 1));
      ppm = Math.min(w * 0.65 / (rest + amp * 1.8), 160) * zoom;
      originX = w * 0.22 + pan.x;
      originY = h * 0.56 + pan.y;
    } else if (systemType === "projectile") {
      const v0 = parameters.initial_speed || 18;
      const g = Math.max(0.5, parameters.gravity || 9.81);
      const estRange = Math.max(8, (v0 * v0) / g * 1.15);
      ppm = Math.min(w * 0.78 / estRange, h * 0.65 / Math.max(4, estRange * 0.42)) * zoom;
      originX = w * 0.1 + pan.x;
      originY = h * 0.8 + pan.y;
    } else if (systemType === "inclined_plane") {
      const L = parameters.ramp_length || 8;
      ppm = Math.min(w * 0.68 / L, h * 0.62 / (L * 0.65)) * zoom;
      originX = w * 0.18 + pan.x;
      originY = h * 0.22 + pan.y;
    } else if (systemType === "pulley") {
      const rope = parameters.rope_length || 4;
      ppm = Math.min(h * 0.62 / rope, 100) * zoom;
      originY = h * 0.22 + pan.y;
    } else if (systemType === "collision") {
      ppm = Math.min(w * 0.1, 88) * zoom;
      originY = h * 0.58 + pan.y;
    } else if (systemType === "orbital") {
      const r0 = Math.max(1.5, Math.hypot(parameters.x0 || 2.5, parameters.y0 || 0));
      ppm = Math.min(w, h) * 0.25 / r0 * zoom;
    }

    const toSx = (wx: number) => originX + wx * ppm;
    const toSy = (wy: number) => originY - wy * ppm;

    // Grid & axes
    if (overlays.grid && !notebook) {
      const stepWorld = ppm < 18 ? 5 : ppm < 45 ? 2 : ppm < 110 ? 1 : 0.5;
      const stepPx = stepWorld * ppm;
      ctx.save();
      ctx.strokeStyle = palette.gridMinor;
      ctx.lineWidth = 1;
      const startX = ((originX % stepPx) + stepPx) % stepPx;
      const startY = ((originY % stepPx) + stepPx) % stepPx;
      for (let x = startX; x < w; x += stepPx) {
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, h);
        ctx.stroke();
      }
      for (let y = startY; y < h; y += stepPx) {
        ctx.beginPath();
        ctx.moveTo(0, y);
        ctx.lineTo(w, y);
        ctx.stroke();
      }
      ctx.strokeStyle = palette.gridMajor;
      const majorPx = stepPx * 2;
      const mx = ((originX % majorPx) + majorPx) % majorPx;
      const my = ((originY % majorPx) + majorPx) % majorPx;
      for (let x = mx; x < w; x += majorPx) {
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, h);
        ctx.stroke();
      }
      for (let y = my; y < h; y += majorPx) {
        ctx.beginPath();
        ctx.moveTo(0, y);
        ctx.lineTo(w, y);
        ctx.stroke();
      }
      ctx.restore();
    }

    if (overlays.axes) {
      ctx.save();
      ctx.strokeStyle = palette.axis;
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 4]);
      drawSketchLine(ctx, 0, originY, w, originY, false);
      drawSketchLine(ctx, originX, 0, originX, h, false);
      ctx.restore();
    }

    const idx = Math.max(0, Math.min(Math.max(0, samples.length - 1), currentIndex));
    const currentRaw = samples[idx];
    const norm = extractSample(currentRaw, systemType, parameters);

    const drawTrail = (
      arr: SimulationSample[],
      pointGetter: (s: SimulationSample) => { x: number; y: number } | null,
      color: string,
      maxPts = 220,
      lineWidth = 1.8
    ) => {
      if (!overlays.trails || arr.length < 2) return;
      const end = Math.min(idx, arr.length - 1);
      const start = Math.max(0, end - maxPts);
      if (end <= start) return;
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = lineWidth;
      ctx.globalAlpha = 0.65;
      ctx.beginPath();
      let started = false;
      for (let i = start; i <= end; i++) {
        const p = pointGetter(arr[i]);
        if (!p) continue;
        const sx = toSx(p.x);
        const sy = toSy(p.y);
        if (!started) {
          ctx.moveTo(sx, sy);
          started = true;
        } else {
          ctx.lineTo(sx, sy);
        }
      }
      ctx.stroke();
      ctx.restore();
    };

    // Draw system-specific scene
    if (systemType === "simple_pendulum") {
      const L = parameters.length || 1.5;
      const theta = currentRaw
        ? norm.state.theta ?? norm.state.angle ?? parameters.initial_angle ?? 0.75
        : parameters.initial_angle ?? 0.75;
      const bobPos = currentRaw
        ? norm.positions.bob || { x: L * Math.sin(theta), y: -L * Math.cos(theta) }
        : { x: L * Math.sin(theta), y: -L * Math.cos(theta) };

      // Ghost snapshots
      if (overlays.ghost && samples.length > 5) {
        const ghostOffsets = [15, 30, 45];
        for (const off of ghostOffsets) {
          const gi = idx - off;
          if (gi < 0) continue;
          const gs = extractSample(samples[gi], systemType, parameters);
          const gb = gs.positions.bob;
          if (!gb) continue;
          ctx.save();
          ctx.globalAlpha = 0.16;
          ctx.strokeStyle = palette.accent;
          ctx.fillStyle = palette.accent;
          ctx.lineWidth = 1.5;
          drawSketchLine(ctx, toSx(0), toSy(0), toSx(gb.x), toSy(gb.y), false);
          ctx.beginPath();
          ctx.arc(toSx(gb.x), toSy(gb.y), 14, 0, Math.PI * 2);
          ctx.fill();
          ctx.restore();
        }
      }

      // Secondary trajectory (comparison mode)
      if (secondarySamples && secondarySamples.length > 0) {
        const secIdx = Math.min(idx, secondarySamples.length - 1);
        const sec = extractSample(secondarySamples[secIdx], systemType, parameters);
        drawTrail(secondarySamples, (s) => extractSample(s, systemType, parameters).positions.bob || null, palette.blue, 140, 1.5);
        if (sec.positions.bob) {
          ctx.save();
          ctx.globalAlpha = 0.65;
          ctx.strokeStyle = palette.blue;
          ctx.lineWidth = 2;
          drawSketchLine(ctx, toSx(0), toSy(0), toSx(sec.positions.bob.x), toSy(sec.positions.bob.y), notebook);
          ctx.fillStyle = palette.blue;
          ctx.beginPath();
          ctx.arc(toSx(sec.positions.bob.x), toSy(sec.positions.bob.y), 13, 0, Math.PI * 2);
          ctx.fill();
          ctx.restore();
        }
      }

      drawTrail(samples, (s) => extractSample(s, systemType, parameters).positions.bob || null, palette.accent, 180, 2);

      // Ceiling support
      drawHatchGround(ctx, toSx(0) - 65, toSy(0), toSx(0) + 65, toSy(0), palette, notebook);

      // Angle arc
      ctx.save();
      ctx.strokeStyle = palette.muted;
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(toSx(0), toSy(0));
      ctx.lineTo(toSx(0), toSy(-L * 0.45));
      ctx.stroke();
      ctx.setLineDash([]);
      const rArc = Math.min(48, L * ppm * 0.3);
      ctx.strokeStyle = palette.gold;
      ctx.beginPath();
      const startA = Math.PI / 2;
      const endA = Math.PI / 2 - theta;
      ctx.arc(toSx(0), toSy(0), rArc, Math.min(startA, endA), Math.max(startA, endA));
      ctx.stroke();
      if (overlays.labels) {
        ctx.fillStyle = palette.gold;
        ctx.font = '11px "JetBrains Mono", monospace';
        ctx.fillText(`θ=${formatNumber(theta, 2)} rad`, toSx(0) + 8, toSy(0) + rArc + 14);
      }
      ctx.restore();

      // Rod & Bob
      const bx = toSx(bobPos.x);
      const by = toSy(bobPos.y);
      ctx.save();
      ctx.strokeStyle = palette.rod;
      ctx.lineWidth = notebook ? 2.4 : 2.2;
      drawSketchLine(ctx, toSx(0), toSy(0), bx, by, notebook, 3);
      ctx.restore();

      // Pivot dot
      ctx.fillStyle = palette.text;
      ctx.beginPath();
      ctx.arc(toSx(0), toSy(0), 5, 0, Math.PI * 2);
      ctx.fill();

      // Vectors
      if (overlays.vectors) {
        const vb = norm.velocities.bob;
        if (vb) drawArrow(ctx, bx, by, vb.x * 16, -vb.y * 16, palette.blue, "v", notebook);
        const mg = (parameters.mass || 1) * (parameters.gravity ?? 9.81);
        if (mg > 0.01) drawArrow(ctx, bx, by, 0, Math.min(58, mg * 4), palette.gold, "mg", notebook);
      }

      const bobRadius = Math.max(12, Math.min(24, 12 + Math.sqrt(parameters.mass || 1) * 4));
      ctx.save();
      if (!notebook && theme === "dark") {
        ctx.shadowColor = palette.accent;
        ctx.shadowBlur = 16;
      }
      ctx.fillStyle = notebook ? "#0F766E" : palette.accent;
      ctx.strokeStyle = notebook ? "#1F2937" : palette.bg;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(bx, by, bobRadius, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.restore();

      if (overlays.labels) {
        ctx.fillStyle = palette.text;
        ctx.font = '11px "JetBrains Mono", monospace';
        ctx.fillText(`m=${formatNumber(parameters.mass || 1, 1)} kg`, bx + bobRadius + 8, by + 4);
      }
    } else if (systemType === "double_pendulum") {
      const L1 = parameters.length_1 || 1;
      const L2 = parameters.length_2 || 1;
      const t1 = parameters.initial_angle_1 ?? 1.75;
      const t2 = parameters.initial_angle_2 ?? 2.1;
      const p1 = currentRaw
        ? norm.positions.bob_1 || { x: L1 * Math.sin(t1), y: -L1 * Math.cos(t1) }
        : { x: L1 * Math.sin(t1), y: -L1 * Math.cos(t1) };
      const p2 = currentRaw
        ? norm.positions.bob_2 || { x: p1.x + L2 * Math.sin(t2), y: p1.y - L2 * Math.cos(t2) }
        : { x: p1.x + L2 * Math.sin(t2), y: p1.y - L2 * Math.cos(t2) };

      drawTrail(samples, (s) => extractSample(s, systemType, parameters).positions.bob_2 || null, palette.accent, 260, 2);

      // Chaos / Comparison perturbed twin
      if (secondarySamples && secondarySamples.length > 0) {
        drawTrail(secondarySamples, (s) => extractSample(s, systemType, parameters).positions.bob_2 || null, palette.gold, 260, 1.8);
        const si = Math.min(idx, secondarySamples.length - 1);
        const sec = extractSample(secondarySamples[si], systemType, parameters);
        const sp1 = sec.positions.bob_1;
        const sp2 = sec.positions.bob_2;
        if (sp1 && sp2) {
          ctx.save();
          ctx.globalAlpha = 0.8;
          ctx.strokeStyle = palette.gold;
          ctx.lineWidth = 2;
          drawSketchLine(ctx, toSx(0), toSy(0), toSx(sp1.x), toSy(sp1.y), notebook, 8);
          drawSketchLine(ctx, toSx(sp1.x), toSy(sp1.y), toSx(sp2.x), toSy(sp2.y), notebook, 9);
          ctx.fillStyle = palette.gold;
          ctx.beginPath();
          ctx.arc(toSx(sp1.x), toSy(sp1.y), 9, 0, Math.PI * 2);
          ctx.fill();
          ctx.beginPath();
          ctx.arc(toSx(sp2.x), toSy(sp2.y), 11, 0, Math.PI * 2);
          ctx.fill();
          ctx.restore();
        }
      }

      // Support & primary pendulum
      drawHatchGround(ctx, toSx(0) - 55, toSy(0), toSx(0) + 55, toSy(0), palette, notebook);
      ctx.strokeStyle = palette.rod;
      ctx.lineWidth = 2.4;
      drawSketchLine(ctx, toSx(0), toSy(0), toSx(p1.x), toSy(p1.y), notebook, 2);
      drawSketchLine(ctx, toSx(p1.x), toSy(p1.y), toSx(p2.x), toSy(p2.y), notebook, 5);

      ctx.fillStyle = palette.text;
      ctx.beginPath();
      ctx.arc(toSx(0), toSy(0), 5, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = palette.blue;
      ctx.beginPath();
      ctx.arc(toSx(p1.x), toSy(p1.y), 11, 0, Math.PI * 2);
      ctx.fill();

      ctx.save();
      if (!notebook && theme === "dark") {
        ctx.shadowColor = palette.accent;
        ctx.shadowBlur = 16;
      }
      ctx.fillStyle = palette.accent;
      ctx.beginPath();
      ctx.arc(toSx(p2.x), toSy(p2.y), 13, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();

      if (secondarySamples && secondarySamples.length > 0 && overlays.labels) {
        ctx.font = '11px "JetBrains Mono", monospace';
        ctx.fillStyle = palette.accent;
        ctx.fillText("Primary", 18, h - 36);
        ctx.fillStyle = palette.gold;
        ctx.fillText(`${secondaryLabel} Twin`, 18, h - 18);
      }
    } else if (systemType === "spring_mass") {
      const rest = parameters.rest_length || 1.5;
      const disp = currentRaw
        ? norm.state.x ?? norm.state.displacement ?? parameters.initial_displacement ?? 1.0
        : parameters.initial_displacement ?? 1.0;
      const massX = rest + disp;
      const blockW = 54;
      const blockH = 44;
      const sx = toSx(massX);
      const sy = toSy(0);

      // Wall & floor
      drawHatchGround(ctx, toSx(0) - 2, sy - 70, toSx(0) - 2, sy + blockH / 2 + 6, palette, notebook);
      drawHatchGround(ctx, toSx(0) - 4, sy + blockH / 2 + 2, toSx(rest + 2.8), sy + blockH / 2 + 2, palette, notebook);

      // Equilibrium dashed line
      ctx.save();
      ctx.strokeStyle = palette.muted;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(toSx(rest), sy - 65);
      ctx.lineTo(toSx(rest), sy + blockH / 2 + 20);
      ctx.stroke();
      ctx.restore();
      if (overlays.labels) {
        ctx.fillStyle = palette.muted;
        ctx.font = '10px "JetBrains Mono", monospace';
        ctx.fillText("x=0", toSx(rest) - 10, sy + blockH / 2 + 34);
      }

      // Spring
      drawSpring(ctx, toSx(0), sy, sx - blockW / 2, sy, 9, 13, palette.accent, notebook);

      // Mass block
      ctx.save();
      ctx.fillStyle = palette.blue;
      ctx.strokeStyle = palette.text;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.roundRect(sx - blockW / 2, sy - blockH / 2, blockW, blockH, notebook ? 3 : 6);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = "#FFFFFF";
      ctx.font = '600 11px "JetBrains Mono", monospace';
      ctx.textAlign = "center";
      ctx.fillText(`${formatNumber(parameters.mass || 1, 1)}kg`, sx, sy + 4);
      ctx.restore();

      if (overlays.vectors) {
        const vx = norm.velocities.mass?.x ?? norm.state.v ?? 0;
        const Fspring = -(parameters.spring_constant || 20) * disp;
        drawArrow(ctx, sx, sy - blockH / 2 - 14, vx * 12, 0, palette.blue, "v", notebook);
        drawArrow(ctx, sx, sy - blockH / 2 - 30, Fspring * 2.2, 0, palette.gold, "Fₛ", notebook);
      }
    } else if (systemType === "projectile") {
      // Ground
      drawHatchGround(ctx, 20, toSy(0), w - 20, toSy(0), palette, notebook);

      // Full trajectory preview path
      if (samples.length > 1) {
        ctx.save();
        ctx.strokeStyle = palette.muted;
        ctx.globalAlpha = 0.25;
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        samples.forEach((s, i) => {
          const ps = extractSample(s, systemType, parameters).positions.projectile;
          if (!ps) return;
          if (i === 0) ctx.moveTo(toSx(ps.x), toSy(Math.max(0, ps.y)));
          else ctx.lineTo(toSx(ps.x), toSy(Math.max(0, ps.y)));
        });
        ctx.stroke();
        ctx.restore();
      }

      drawTrail(samples, (s) => extractSample(s, systemType, parameters).positions.projectile || null, palette.accent, 400, 2.2);

      if (secondarySamples && secondarySamples.length > 0) {
        drawTrail(secondarySamples, (s) => extractSample(s, systemType, parameters).positions.projectile || null, palette.blue, 400, 1.8);
      }

      const pos = norm.positions.projectile || { x: 0, y: parameters.initial_height || 0 };
      const px = toSx(pos.x);
      const py = toSy(Math.max(0, pos.y));

      if (overlays.vectors) {
        const vel = norm.velocities.projectile;
        if (vel) {
          drawArrow(ctx, px, py, vel.x * 3.5, -vel.y * 3.5, palette.blue, "v", notebook);
          drawArrow(ctx, px, py, vel.x * 3.5, 0, palette.muted, "vx", notebook);
        }
        drawArrow(ctx, px, py, 0, 38, palette.gold, "mg", notebook);
      }

      ctx.save();
      if (!notebook && theme === "dark") {
        ctx.shadowColor = palette.accent;
        ctx.shadowBlur = 14;
      }
      ctx.fillStyle = palette.accent;
      ctx.beginPath();
      ctx.arc(px, py, 10, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();

      if (overlays.labels) {
        ctx.fillStyle = palette.text;
        ctx.font = '11px "JetBrains Mono", monospace';
        ctx.fillText(`(${formatNumber(pos.x, 1)}m, ${formatNumber(Math.max(0, pos.y), 1)}m)`, px + 14, py - 8);
      }
    } else if (systemType === "inclined_plane") {
      const L = parameters.ramp_length || 8;
      const ang = parameters.angle ?? 0.52;
      const topX = 0;
      const topY = 0;
      const botX = L * Math.cos(ang);
      const botY = -L * Math.sin(ang);

      // Triangle ramp
      ctx.save();
      ctx.fillStyle = notebook ? "rgba(120, 113, 108, 0.14)" : "rgba(96, 165, 250, 0.08)";
      ctx.strokeStyle = palette.surface;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(toSx(topX), toSy(topY));
      ctx.lineTo(toSx(botX), toSy(botY));
      ctx.lineTo(toSx(topX), toSy(botY));
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
      ctx.restore();

      drawHatchGround(ctx, toSx(topX) - 20, toSy(botY), toSx(botX) + 50, toSy(botY), palette, notebook);

      const s = Math.max(0, Math.min(L, currentRaw ? norm.state.s ?? norm.state.position ?? 0 : 0.4));
      const bx = topX + s * Math.cos(ang);
      const by = topY - s * Math.sin(ang);
      const screenX = toSx(bx);
      const screenY = toSy(by);

      ctx.save();
      ctx.translate(screenX, screenY);
      ctx.rotate(ang);
      ctx.fillStyle = palette.accent;
      ctx.strokeStyle = palette.text;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.roundRect(-24, -34, 48, 34, 4);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = notebook ? "#FFFFFF" : "#061310";
      ctx.font = '600 10px "JetBrains Mono", monospace';
      ctx.textAlign = "center";
      ctx.fillText(`${formatNumber(parameters.mass || 2, 1)}kg`, 0, -13);
      ctx.restore();

      if (overlays.vectors) {
        const cx = screenX + 17 * Math.sin(ang);
        const cy = screenY - 17 * Math.cos(ang);
        drawArrow(ctx, cx, cy, 0, 48, palette.gold, "mg", notebook);
        drawArrow(ctx, cx, cy, 36 * Math.sin(ang), -36 * Math.cos(ang), palette.blue, "N", notebook);
      }
      if (overlays.labels) {
        ctx.fillStyle = palette.gold;
        ctx.font = '11px "JetBrains Mono", monospace';
        ctx.fillText(`θ=${formatNumber((ang * 180) / Math.PI, 1)}°`, toSx(botX) - 70, toSy(botY) - 10);
      }
    } else if (systemType === "pulley") {
      const rPx = Math.max(24, (parameters.pulley_radius || 0.3) * 85);
      const px = toSx(0);
      const py = toSy(0);
      const ropeLen = parameters.rope_length || 4.0;
      const disp = currentRaw ? norm.state.y ?? norm.state.displacement ?? norm.state.position ?? 0 : 0;
      const y1 = Math.max(0.4, Math.min(ropeLen - 0.4, ropeLen / 2 - disp));
      const y2 = ropeLen - y1;

      // Overhead mount
      drawHatchGround(ctx, px - 55, py - rPx - 24, px + 55, py - rPx - 24, palette, notebook);
      ctx.strokeStyle = palette.rod;
      ctx.lineWidth = 3;
      drawSketchLine(ctx, px, py - rPx - 24, px, py, notebook);

      // Rope
      ctx.strokeStyle = palette.rod;
      ctx.lineWidth = 2;
      drawSketchLine(ctx, px - rPx, py, px - rPx, py + y1 * ppm, notebook, 2);
      drawSketchLine(ctx, px + rPx, py, px + rPx, py + y2 * ppm, notebook, 3);

      // Pulley wheel
      ctx.fillStyle = notebook ? "#E7E5E4" : palette.surface;
      ctx.strokeStyle = palette.text;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      ctx.arc(px, py, rPx, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      // Rotation spoke indicating motion
      const spin = disp / Math.max(0.1, parameters.pulley_radius || 0.3);
      ctx.strokeStyle = palette.accent;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(px - Math.cos(spin) * (rPx - 4), py - Math.sin(spin) * (rPx - 4));
      ctx.lineTo(px + Math.cos(spin) * (rPx - 4), py + Math.sin(spin) * (rPx - 4));
      ctx.stroke();

      // Masses
      const drawMass = (x: number, y: number, m: number, color: string, label: string) => {
        const s = 38 + Math.min(18, m * 1.4);
        ctx.fillStyle = color;
        ctx.strokeStyle = palette.text;
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.roundRect(x - s / 2, y, s, s * 0.85, 5);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = notebook ? "#FFFFFF" : "#061310";
        ctx.font = '600 10px "JetBrains Mono", monospace';
        ctx.textAlign = "center";
        ctx.fillText(`${label} ${formatNumber(m, 1)}kg`, x, y + s * 0.48);
      };
      drawMass(px - rPx, py + y1 * ppm, parameters.mass_1 || 2, palette.blue, "m₁");
      drawMass(px + rPx, py + y2 * ppm, parameters.mass_2 || 3.5, palette.accent, "m₂");
    } else if (systemType === "collision") {
      drawHatchGround(ctx, 24, toSy(0) + 28, w - 24, toSy(0) + 28, palette, notebook);

      const x1 = norm.positions.body_1?.x ?? parameters.x1_initial ?? -2.5;
      const x2 = norm.positions.body_2?.x ?? parameters.x2_initial ?? 2.0;
      const v1 = norm.velocities.body_1?.x ?? parameters.v1_initial ?? 3;
      const v2 = norm.velocities.body_2?.x ?? parameters.v2_initial ?? -1;

      const drawCart = (x: number, v: number, m: number, color: string, label: string) => {
        const sx = toSx(x);
        const sy = toSy(0);
        const bw = Math.max(44, Math.min(72, 36 + m * 5));
        const bh = 48;
        ctx.fillStyle = color;
        ctx.strokeStyle = palette.text;
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.roundRect(sx - bw / 2, sy - bh / 2, bw, bh, 6);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = notebook ? "#FFFFFF" : "#061310";
        ctx.font = '600 11px "JetBrains Mono", monospace';
        ctx.textAlign = "center";
        ctx.fillText(`${label}: ${formatNumber(m, 1)}kg`, sx, sy + 4);
        if (overlays.vectors && Math.abs(v) > 0.05) {
          drawArrow(ctx, sx, sy - bh / 2 - 14, v * 16, 0, color, `v=${formatNumber(v, 1)}`, notebook);
        }
      };

      drawCart(x1, v1, parameters.mass_1 || 2, palette.accent, "m₁");
      drawCart(x2, v2, parameters.mass_2 || 2, palette.blue, "m₂");
    } else if (systemType === "orbital") {
      // Full orbital trail
      drawTrail(samples, (s) => extractSample(s, systemType, parameters).positions.satellite || null, palette.accent, 600, 2);

      // Central star
      ctx.save();
      if (!notebook && theme === "dark") {
        ctx.shadowColor = palette.gold;
        ctx.shadowBlur = 28;
      }
      ctx.fillStyle = palette.gold;
      ctx.beginPath();
      ctx.arc(toSx(0), toSy(0), 18, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();

      const sat = norm.positions.satellite || { x: parameters.x0 || 2.5, y: parameters.y0 || 0 };
      const sx = toSx(sat.x);
      const sy = toSy(sat.y);

      // Radius line
      ctx.save();
      ctx.strokeStyle = palette.muted;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(toSx(0), toSy(0));
      ctx.lineTo(sx, sy);
      ctx.stroke();
      ctx.restore();

      if (overlays.vectors) {
        const vel = norm.velocities.satellite;
        if (vel) drawArrow(ctx, sx, sy, vel.x * 16, -vel.y * 16, palette.blue, "v", notebook);
        const r = Math.max(0.2, Math.hypot(sat.x, sat.y));
        drawArrow(ctx, sx, sy, (-sat.x / r) * 34, (sat.y / r) * 34, palette.gold, "Fg", notebook);
      }

      ctx.save();
      if (!notebook && theme === "dark") {
        ctx.shadowColor = palette.accent;
        ctx.shadowBlur = 14;
      }
      ctx.fillStyle = palette.accent;
      ctx.beginPath();
      ctx.arc(sx, sy, 8, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }

    // Visual mode badge inside canvas corner
    ctx.save();
    ctx.font = '600 10px "JetBrains Mono", monospace';
    ctx.fillStyle = palette.muted;
    ctx.textAlign = "right";
    ctx.fillText(notebook ? "NOTEBOOK SKETCH MODE" : "LABORATORY PRECISION MODE", w - 14, 20);
    ctx.restore();
  }, [size, systemType, parameters, samples, secondarySamples, secondaryLabel, currentIndex, visualMode, theme, overlays, zoom, pan]);

  const handleWheel = (e: React.WheelEvent<HTMLCanvasElement>) => {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.09 : 0.92;
    setZoom((z) => Math.max(0.4, Math.min(3.2, z * factor)));
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const px = e.clientX - rect.left;
    const py = e.clientY - rect.top;

    // Allow direct drag of simple pendulum bob if callback supplied
    if (systemType === "simple_pendulum" && onDragAngle) {
      const originX = size.w / 2 + pan.x;
      const originY = size.h * 0.22 + pan.y;
      const L = parameters.length || 1.5;
      const ppm = (Math.min(size.w, size.h) * 0.34 / Math.max(0.6, L)) * zoom;
      const theta = parameters.initial_angle ?? 0.75;
      const bx = originX + L * Math.sin(theta) * ppm;
      const by = originY + L * Math.cos(theta) * ppm;
      if (Math.hypot(px - bx, py - by) < 34) {
        dragRef.current = { mode: "bob", startX: px, startY: py, origPanX: pan.x, origPanY: pan.y };
        e.currentTarget.setPointerCapture(e.pointerId);
        return;
      }
    }
    dragRef.current = { mode: "pan", startX: px, startY: py, origPanX: pan.x, origPanY: pan.y };
    e.currentTarget.setPointerCapture(e.pointerId);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const st = dragRef.current;
    if (!st.mode) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const px = e.clientX - rect.left;
    const py = e.clientY - rect.top;
    if (st.mode === "bob" && onDragAngle) {
      const originX = size.w / 2 + pan.x;
      const originY = size.h * 0.22 + pan.y;
      const angle = Math.atan2(px - originX, Math.max(20, py - originY));
      onDragAngle(Math.max(-3.0, Math.min(3.0, angle)));
    } else if (st.mode === "pan") {
      setPan({ x: st.origPanX + (px - st.startX), y: st.origPanY + (py - st.startY) });
    }
  };

  const handlePointerUp = () => {
    dragRef.current.mode = null;
  };

  return (
    <div ref={containerRef} className={`relative h-full w-full overflow-hidden select-none ${className}`}>
      <canvas
        ref={canvasRef}
        onWheel={handleWheel}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerCancel={handlePointerUp}
        className="block h-full w-full cursor-grab active:cursor-grabbing touch-none"
      />
      <div className="pointer-events-none absolute left-3 top-3 flex items-center gap-2 font-mono text-[11px] text-lab-muted">
        <span className="rounded-md border border-lab-border bg-lab-panel/80 px-2 py-0.5 backdrop-blur-sm">
          t = {formatNumber(samples[Math.min(currentIndex, Math.max(0, samples.length - 1))]?.t ?? 0, 2)} s
        </span>
        <span className="rounded-md border border-lab-border bg-lab-panel/80 px-2 py-0.5 backdrop-blur-sm">
          {Math.round(zoom * 100)}%
        </span>
      </div>
      {(zoom !== 1 || pan.x !== 0 || pan.y !== 0) && (
        <button
          type="button"
          onClick={() => {
            setZoom(1);
            setPan({ x: 0, y: 0 });
          }}
          className="absolute bottom-3 right-3 rounded-md border border-lab-border-strong bg-lab-panel/90 px-2.5 py-1 font-mono text-[11px] text-lab-text hover:bg-lab-elevated"
        >
          Reset View
        </button>
      )}
    </div>
  );
}
