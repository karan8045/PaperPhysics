"use client";

import { useState } from "react";
import { CheckCircle2, Moon, RefreshCw, ShieldCheck, Sun, XCircle } from "lucide-react";
import { api, API_BASE_URL } from "@/lib/api";
import { SOLVER_OPTIONS } from "@/lib/systems";
import { useLabStore } from "@/stores/useLabStore";
import type { SolverMethod, VisualMode } from "@/types/paperphysics";

export default function SettingsPage() {
  const {
    theme,
    setTheme,
    visualMode,
    setVisualMode,
    defaultSolver,
    defaultTimeStep,
    setDefaultSolver,
    health,
    backendOnline,
    setHealth,
  } = useLabStore();

  const [checking, setChecking] = useState(false);

  const recheckHealth = async () => {
    setChecking(true);
    try {
      const h = await api.health();
      setHealth(h, true);
    } catch {
      setHealth(null, false);
    } finally {
      setChecking(false);
    }
  };

  return (
    <div className="mx-auto max-w-[980px] px-4 py-8 space-y-6">
      <div>
        <p className="font-mono text-xs uppercase tracking-widest text-lab-accent">
          Configuration &amp; Diagnostics
        </p>
        <h1 className="mt-1 text-3xl font-semibold tracking-tight">Settings</h1>
        <p className="mt-1 text-sm text-lab-muted">
          Manage appearance, default numerical integrator settings, and verify your local backend compute engine.
        </p>
      </div>

      {/* Appearance & Canvas defaults */}
      <div className="lab-panel p-5 space-y-5">
        <h2 className="text-base font-semibold">Appearance &amp; Visualization</h2>

        <div className="flex flex-wrap items-center justify-between gap-4 border-b border-lab-border pb-4">
          <div>
            <div className="text-sm font-medium">Color Theme</div>
            <div className="text-xs text-lab-muted">Choose between precision dark laboratory or bright alabaster light theme.</div>
          </div>
          <div className="inline-flex rounded-lg border border-lab-border bg-lab-secondary p-1 gap-1">
            <button
              type="button"
              onClick={() => setTheme("dark")}
              className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium ${
                theme === "dark" ? "bg-lab-accent-soft text-lab-accent" : "text-lab-muted hover:text-lab-text"
              }`}
            >
              <Moon className="h-3.5 w-3.5" /> Dark
            </button>
            <button
              type="button"
              onClick={() => setTheme("light")}
              className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium ${
                theme === "light" ? "bg-lab-accent-soft text-lab-accent" : "text-lab-muted hover:text-lab-text"
              }`}
            >
              <Sun className="h-3.5 w-3.5" /> Light
            </button>
          </div>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <div className="text-sm font-medium">Default Canvas Rendering Mode</div>
            <div className="text-xs text-lab-muted">Laboratory shows crisp glowing grids; Notebook simulates sketched paper &amp; ink.</div>
          </div>
          <select
            value={visualMode}
            onChange={(e) => setVisualMode(e.target.value as VisualMode)}
            className="lab-input w-auto min-w-[180px] text-xs"
          >
            <option value="laboratory">Laboratory Precision</option>
            <option value="notebook">Notebook Sketch</option>
          </select>
        </div>
      </div>

      {/* Solver Defaults */}
      <div className="lab-panel p-5 space-y-4">
        <h2 className="text-base font-semibold">Default Numerical Integrator</h2>
        <div className="grid gap-4 sm:grid-cols-2">
          <div className="space-y-1.5">
            <label className="text-xs font-medium text-lab-muted">Solver Algorithm</label>
            <select
              value={defaultSolver}
              onChange={(e) => setDefaultSolver(e.target.value as SolverMethod, defaultTimeStep)}
              className="lab-input text-xs"
            >
              {SOLVER_OPTIONS.map((opt) => (
                <option key={opt.id} value={opt.id}>
                  {opt.name}
                </option>
              ))}
            </select>
          </div>
          <div className="space-y-1.5">
            <label className="text-xs font-medium text-lab-muted">Default Timestep dt (s)</label>
            <input
              type="number"
              step={0.0005}
              min={0.0005}
              max={0.1}
              value={defaultTimeStep}
              onChange={(e) => setDefaultSolver(defaultSolver, Math.max(0.0005, parseFloat(e.target.value) || 0.002))}
              className="lab-input font-mono text-xs"
            />
          </div>
        </div>
      </div>

      {/* Backend Health & Diagnostics */}
      <div className="lab-panel p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-semibold">Backend Engine Diagnostics</h2>
            <p className="font-mono text-xs text-lab-muted mt-0.5">Endpoint: {API_BASE_URL}</p>
          </div>
          <button type="button" onClick={recheckHealth} disabled={checking} className="lab-btn-secondary text-xs">
            <RefreshCw className={`h-3.5 w-3.5 ${checking ? "animate-spin" : ""}`} /> Check Status
          </button>
        </div>

        <div className="flex items-center gap-2 font-mono text-xs">
          {backendOnline ? (
            <span className="lab-badge border-lab-accent/40 bg-lab-accent-soft text-lab-accent">
              <CheckCircle2 className="h-3.5 w-3.5" /> Connected
            </span>
          ) : (
            <span className="lab-badge border-lab-gold/40 bg-lab-gold-soft text-lab-gold">
              <XCircle className="h-3.5 w-3.5" /> Backend Unreachable
            </span>
          )}
        </div>

        {health && (
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3 font-mono text-xs">
            <div className="rounded-lg border border-lab-border bg-lab-secondary p-3">
              <div className="text-[10px] text-lab-muted">API VERSION</div>
              <div className="mt-1 text-lab-text">{health.version}</div>
            </div>
            <div className="rounded-lg border border-lab-border bg-lab-secondary p-3">
              <div className="text-[10px] text-lab-muted">PYTHON RUNTIME</div>
              <div className="mt-1 text-lab-text">{health.python_version}</div>
            </div>
            <div className="rounded-lg border border-lab-border bg-lab-secondary p-3">
              <div className="text-[10px] text-lab-muted">SYSTEMS / SOLVERS</div>
              <div className="mt-1 text-lab-accent">
                {health.available_systems?.length || 0} / {health.available_solvers?.length || 0}
              </div>
            </div>
            <div className="rounded-lg border border-lab-border bg-lab-secondary p-3">
              <div className="text-[10px] text-lab-muted">OPTIONAL ML CLASSIFIER</div>
              <div className={`mt-1 ${health.ml_model_available ? "text-lab-accent" : "text-lab-muted"}`}>
                {health.ml_model_available ? "Available" : "Rule-graph only"}
              </div>
            </div>
            <div className="rounded-lg border border-lab-border bg-lab-secondary p-3">
              <div className="text-[10px] text-lab-muted">OPTIONAL LOCAL OLLAMA</div>
              <div className={`mt-1 ${health.ollama_available ? "text-lab-accent" : "text-lab-muted"}`}>
                {health.ollama_available ? "Connected" : "Deterministic SymPy"}
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Privacy & Local-First Guarantee */}
      <div className="lab-panel p-5 flex items-start gap-3">
        <ShieldCheck className="h-5 w-5 shrink-0 text-lab-accent mt-0.5" />
        <div className="space-y-1 text-xs text-lab-muted leading-relaxed">
          <div className="text-sm font-semibold text-lab-text">Local-Only Privacy Controls</div>
          <p>
            PaperPhysics operates entirely on <code className="font-mono text-lab-text">127.0.0.1</code> with zero analytics, zero cloud APIs, and zero user accounts. Webcam frames are never streamed or uploaded; snapshots are processed locally only when you explicitly press Analyze. Saved experiments stay in your local SQLite database.
          </p>
        </div>
      </div>
    </div>
  );
}
