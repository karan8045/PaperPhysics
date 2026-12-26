"use client";

import { useEffect, useRef, useState } from "react";
import { RotateCcw, Sparkles } from "lucide-react";
import { api } from "@/lib/api";
import { useLabStore } from "@/stores/useLabStore";
import { MathFormula } from "@/components/MathFormula";

interface PendulumState {
  theta: number;
  omega: number;
}

// Local RK4 fallback strictly mirroring the nonlinear equation:
// d²θ/dt² + (b / (m L²)) dθ/dt + (g / L) sin(θ) = 0
function rk4Step(s: PendulumState, dt: number, L: number, g: number, b: number, m: number): PendulumState {
  const deriv = (st: PendulumState) => ({
    dtheta: st.omega,
    domega: -(g / L) * Math.sin(st.theta) - (b / (m * L * L)) * st.omega,
  });
  const k1 = deriv(s);
  const k2 = deriv({ theta: s.theta + 0.5 * dt * k1.dtheta, omega: s.omega + 0.5 * dt * k1.domega });
  const k3 = deriv({ theta: s.theta + 0.5 * dt * k2.dtheta, omega: s.omega + 0.5 * dt * k2.domega });
  const k4 = deriv({ theta: s.theta + dt * k3.dtheta, omega: s.omega + dt * k3.domega });
  return {
    theta: s.theta + (dt / 6) * (k1.dtheta + 2 * k2.dtheta + 2 * k3.dtheta + k4.dtheta),
    omega: s.omega + (dt / 6) * (k1.domega + 2 * k2.domega + 2 * k3.domega + k4.domega),
  };
}

export function HeroPendulum() {
  const theme = useLabStore((s) => s.theme);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [notebook, setNotebook] = useState(false);
  const [sourceLabel, setSourceLabel] = useState<"Backend RK4" | "Local RK4 preview">("Local RK4 preview");
  const [readout, setReadout] = useState({ theta: 0.92, omega: 0, energy: 0 });

  const stateRef = useRef<PendulumState>({ theta: 0.92, omega: 0 });
  const backendSamplesRef = useRef<Array<{ theta: number; omega: number; ke: number; pe: number }> | null>(null);
  const sampleIdxRef = useRef(0);
  const trailRef = useRef<Array<{ x: number; y: number }>>([]);
  const draggingRef = useRef(false);

  const L = 1.45;
  const g = 9.81;
  const m = 1.2;
  const b = 0.04;

  // Attempt to sync trajectory from authoritative backend once mounted
  useEffect(() => {
    let active = true;
    api
      .runSimulation({
        system_type: "simple_pendulum",
        parameters: { length: L, mass: m, gravity: g, initial_angle: 0.92, initial_omega: 0, damping: b },
        solver: { method: "rk4", time_step: 0.002 },
        duration: 18,
        sample_rate: 60,
      })
      .then((res) => {
        if (!active || !res.samples?.length) return;
        const pts = res.samples.map((s) => {
          const st = (s.state || s) as Record<string, number>;
          const en = (s.energy || {}) as Record<string, number>;
          return {
            theta: Number(st.theta ?? st.angle ?? 0),
            omega: Number(st.omega ?? 0),
            ke: Number(en.kinetic ?? st.kinetic_energy ?? st.ke ?? 0),
            pe: Number(en.potential ?? st.potential_energy ?? st.pe ?? 0),
          };
        });
        backendSamplesRef.current = pts;
        sampleIdxRef.current = 0;
        setSourceLabel("Backend RK4");
      })
      .catch(() => {
        if (active) setSourceLabel("Local RK4 preview");
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    let raf = 0;
    let last = performance.now();
    let hudTimer = 0;

    const frame = (now: number) => {
      const dtFrame = Math.min(0.04, (now - last) / 1000);
      last = now;

      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = canvas.clientWidth || 460;
      const h = canvas.clientHeight || 360;
      if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
        canvas.width = Math.round(w * dpr);
        canvas.height = Math.round(h * dpr);
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      let theta = stateRef.current.theta;
      let omega = stateRef.current.omega;
      let energy = 0;

      if (!draggingRef.current) {
        if (backendSamplesRef.current && backendSamplesRef.current.length > 10) {
          sampleIdxRef.current = (sampleIdxRef.current + dtFrame * 60) % backendSamplesRef.current.length;
          const pt = backendSamplesRef.current[Math.floor(sampleIdxRef.current)];
          theta = pt.theta;
          omega = pt.omega;
          energy = pt.ke + pt.pe;
          stateRef.current = { theta, omega };
        } else {
          const sub = 6;
          const hStep = dtFrame / sub;
          let st = stateRef.current;
          for (let i = 0; i < sub; i++) {
            st = rk4Step(st, hStep, L, g, b, m);
          }
          // Gentle re-energize only if almost stopped so hero stays alive
          if (Math.abs(st.theta) < 0.08 && Math.abs(st.omega) < 0.08) {
            st = { theta: 0.92, omega: 0 };
          }
          stateRef.current = st;
          theta = st.theta;
          omega = st.omega;
          energy = 0.5 * m * Math.pow(L * omega, 2) + m * g * L * (1 - Math.cos(theta));
        }
      } else {
        energy = m * g * L * (1 - Math.cos(theta));
      }

      const pivotX = w / 2;
      const pivotY = 58;
      const lenPx = Math.min(w * 0.44, h - 115);
      const bobX = pivotX + lenPx * Math.sin(theta);
      const bobY = pivotY + lenPx * Math.cos(theta);

      trailRef.current.push({ x: bobX, y: bobY });
      if (trailRef.current.length > 90) trailRef.current.shift();

      // Background
      if (notebook) {
        ctx.fillStyle = "#F8F3E6";
        ctx.fillRect(0, 0, w, h);
        ctx.strokeStyle = "rgba(92, 114, 145, 0.14)";
        for (let y = 24; y < h; y += 26) {
          ctx.beginPath();
          ctx.moveTo(0, y);
          ctx.lineTo(w, y);
          ctx.stroke();
        }
        ctx.strokeStyle = "rgba(180, 120, 120, 0.25)";
        ctx.beginPath();
        ctx.moveTo(42, 0);
        ctx.lineTo(42, h);
        ctx.stroke();
      } else {
        ctx.fillStyle = theme === "dark" ? "#0B0F16" : "#FFFFFF";
        ctx.fillRect(0, 0, w, h);
        ctx.fillStyle = theme === "dark" ? "rgba(148,163,184,0.12)" : "rgba(15,23,42,0.08)";
        for (let x = 24; x < w; x += 28) {
          for (let y = 24; y < h; y += 28) {
            ctx.fillRect(x, y, 1.3, 1.3);
          }
        }
      }

      const accent = notebook ? "#0F766E" : theme === "dark" ? "#63E6BE" : "#0D9488";
      const blue = notebook ? "#1D4ED8" : theme === "dark" ? "#60A5FA" : "#2563EB";
      const gold = notebook ? "#B45309" : theme === "dark" ? "#FBBF24" : "#D97706";
      const rodColor = notebook ? "#292524" : theme === "dark" ? "#CBD5E1" : "#334155";
      const muted = notebook ? "#57534E" : theme === "dark" ? "#94A3B8" : "#64748B";

      // Reference arc & vertical dashed line
      ctx.save();
      ctx.strokeStyle = muted;
      ctx.globalAlpha = 0.35;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(pivotX, pivotY);
      ctx.lineTo(pivotX, pivotY + lenPx + 14);
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(pivotX, pivotY, lenPx, Math.PI / 2 - 1.15, Math.PI / 2 + 1.15);
      ctx.stroke();
      ctx.restore();

      // Trail
      if (trailRef.current.length > 2) {
        for (let i = 1; i < trailRef.current.length; i++) {
          const alpha = i / trailRef.current.length;
          ctx.strokeStyle = accent;
          ctx.globalAlpha = alpha * 0.55;
          ctx.lineWidth = 1.5 + alpha * 1.5;
          ctx.beginPath();
          ctx.moveTo(trailRef.current[i - 1].x, trailRef.current[i - 1].y);
          ctx.lineTo(trailRef.current[i].x, trailRef.current[i].y);
          ctx.stroke();
        }
        ctx.globalAlpha = 1;
      }

      // Mount
      ctx.strokeStyle = rodColor;
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      ctx.moveTo(pivotX - 64, pivotY);
      ctx.lineTo(pivotX + 64, pivotY);
      ctx.stroke();
      for (let hx = pivotX - 58; hx <= pivotX + 58; hx += 12) {
        ctx.strokeStyle = muted;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(hx, pivotY);
        ctx.lineTo(hx + 6, pivotY - 8);
        ctx.stroke();
      }

      // Angle arc
      ctx.strokeStyle = gold;
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      const sA = Math.PI / 2;
      const eA = Math.PI / 2 - theta;
      ctx.arc(pivotX, pivotY, 42, Math.min(sA, eA), Math.max(sA, eA));
      ctx.stroke();

      // Rod
      ctx.strokeStyle = rodColor;
      ctx.lineWidth = notebook ? 2.4 : 2;
      ctx.beginPath();
      ctx.moveTo(pivotX, pivotY);
      ctx.lineTo(bobX, bobY);
      ctx.stroke();

      // Pivot
      ctx.fillStyle = notebook ? "#292524" : theme === "dark" ? "#F1F5F9" : "#0F172A";
      ctx.beginPath();
      ctx.arc(pivotX, pivotY, 5, 0, Math.PI * 2);
      ctx.fill();

      // Velocity tangent vector
      const vx = L * omega * Math.cos(theta) * 14;
      const vy = -L * omega * Math.sin(theta) * 14;
      if (Math.hypot(vx, vy) > 4) {
        ctx.strokeStyle = blue;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(bobX, bobY);
        ctx.lineTo(bobX + vx, bobY + vy);
        ctx.stroke();
      }

      // Gravity vector
      ctx.strokeStyle = gold;
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.moveTo(bobX, bobY);
      ctx.lineTo(bobX, bobY + 34);
      ctx.stroke();

      // Bob
      ctx.save();
      if (!notebook && theme === "dark") {
        ctx.shadowColor = accent;
        ctx.shadowBlur = 22;
      }
      ctx.fillStyle = accent;
      ctx.beginPath();
      ctx.arc(bobX, bobY, 17, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = notebook ? "#1F2937" : theme === "dark" ? "#080B10" : "#FFFFFF";
      ctx.lineWidth = 2.5;
      ctx.stroke();
      ctx.restore();

      hudTimer += dtFrame;
      if (hudTimer > 0.08) {
        hudTimer = 0;
        setReadout({ theta, omega, energy });
      }

      raf = requestAnimationFrame(frame);
    };

    raf = requestAnimationFrame(frame);
    return () => cancelAnimationFrame(raf);
  }, [notebook, theme]);

  const setAngleFromPointer = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const px = e.clientX - rect.left;
    const py = e.clientY - rect.top;
    const pivotX = rect.width / 2;
    const pivotY = 58;
    const theta = Math.max(-1.45, Math.min(1.45, Math.atan2(px - pivotX, Math.max(20, py - pivotY))));
    backendSamplesRef.current = null;
    setSourceLabel("Local RK4 preview");
    stateRef.current = { theta, omega: 0 };
    trailRef.current = [];
  };

  return (
    <div className="lab-panel overflow-hidden shadow-panel">
      <div className="flex items-center justify-between gap-2 border-b border-lab-border bg-lab-secondary/80 px-4 py-2.5">
        <div className="flex items-center gap-2 text-xs font-mono text-lab-muted">
          <Sparkles className="h-3.5 w-3.5 text-lab-accent" />
          <span>Interactive Nonlinear Pendulum</span>
          <span className="hidden sm:inline rounded-full border border-lab-border bg-lab-panel px-2 py-0.5 text-[10px]">
            {sourceLabel}
          </span>
        </div>
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => setNotebook((v) => !v)}
            className={`rounded-md px-2.5 py-1 font-mono text-[10px] border transition ${
              notebook
                ? "border-lab-gold/40 bg-lab-gold-soft text-lab-gold"
                : "border-lab-border bg-lab-panel text-lab-muted hover:text-lab-text"
            }`}
          >
            {notebook ? "Notebook" : "Laboratory"}
          </button>
          <button
            type="button"
            aria-label="Reset pendulum"
            onClick={() => {
              stateRef.current = { theta: 0.92, omega: 0 };
              trailRef.current = [];
              sampleIdxRef.current = 0;
            }}
            className="rounded-md border border-lab-border bg-lab-panel p-1 text-lab-muted hover:text-lab-text"
          >
            <RotateCcw className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      <div className="relative h-[340px] w-full">
        <canvas
          ref={canvasRef}
          onPointerDown={(e) => {
            draggingRef.current = true;
            e.currentTarget.setPointerCapture(e.pointerId);
            setAngleFromPointer(e);
          }}
          onPointerMove={(e) => {
            if (draggingRef.current) setAngleFromPointer(e);
          }}
          onPointerUp={() => {
            draggingRef.current = false;
          }}
          className="h-full w-full cursor-grab active:cursor-grabbing touch-none"
        />
        <div className="pointer-events-none absolute left-3 bottom-3 rounded-lg border border-lab-border bg-lab-panel/85 px-3 py-1.5 backdrop-blur-sm">
          <MathFormula latex="\ddot{\theta} + \frac{b}{mL^2}\dot{\theta} + \frac{g}{L}\sin\theta = 0" className="text-xs" />
        </div>
        <div className="pointer-events-none absolute right-3 top-3 text-[10px] font-mono text-lab-muted">
          Drag bob to release
        </div>
      </div>

      <div className="grid grid-cols-3 divide-x divide-lab-border border-t border-lab-border bg-lab-secondary/50 font-mono text-xs">
        <div className="px-3 py-2">
          <div className="text-[10px] text-lab-muted">ANGLE θ</div>
          <div className="text-lab-accent">{readout.theta.toFixed(3)} rad</div>
        </div>
        <div className="px-3 py-2">
          <div className="text-[10px] text-lab-muted">OMEGA ω</div>
          <div className="text-lab-blue">{readout.omega.toFixed(3)} rad/s</div>
        </div>
        <div className="px-3 py-2">
          <div className="text-[10px] text-lab-muted">ENERGY E</div>
          <div className="text-lab-gold">{readout.energy.toFixed(2)} J</div>
        </div>
      </div>
    </div>
  );
}
