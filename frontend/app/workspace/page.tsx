"use client";

import { Suspense, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useSearchParams } from "next/navigation";
import {
  Activity,
  AlertTriangle,
  BookOpen,
  ChevronDown,
  ChevronRight,
  Download,
  Eye,
  Flame,
  GitCompare,
  Grid3X3,
  Layers,
  Loader2,
  Maximize2,
  Minimize2,
  PanelLeftClose,
  PanelLeftOpen,
  PanelRightClose,
  PanelRightOpen,
  Pause,
  Play,
  Redo2,
  RotateCcw,
  Save,
  SkipForward,
  SlidersHorizontal,
  Sparkles,
  Undo2,
  Zap,
} from "lucide-react";
import { MathFormula } from "@/components/MathFormula";
import { TelemetryCharts } from "@/features/graphs/TelemetryCharts";
import { SimulationCanvas } from "@/features/simulation/SimulationCanvas";
import { api, ApiError } from "@/lib/api";
import { extractSample } from "@/lib/sampleExtractor";
import {
  formatNumber,
  getSystemMeta,
  GRAVITY_PRESETS,
  SOLVER_OPTIONS,
  SYSTEM_LIST,
} from "@/lib/systems";
import { useLabStore } from "@/stores/useLabStore";
import type {
  ActiveSystemType,
  DerivationResponse,
  EquationsResponse,
  ExplanationLevel,
  SolverMethod,
} from "@/types/paperphysics";

type BottomTab = "graphs" | "table" | "diagnostics" | "compare";

function WorkspaceInner() {
  const searchParams = useSearchParams();

  const {
    theme,
    visualMode,
    setVisualMode,
    experimentId,
    title,
    setTitle,
    notes,
    setExperimentMeta,
    systemType,
    setSystemType,
    parameters,
    parameterSources,
    setParameter,
    solver,
    setSolver,
    duration,
    setDuration,
    sampleRate,
    chaosMode,
    setChaosMode,
    chaosDeltaRad,
    setChaosDeltaRad,
    comparisonMode,
    setComparisonMode,
    comparisonParameters,
    setComparisonParameter,
    explanationLevel,
    setExplanationLevel,
    lastRecognition,
    undoStack,
    redoStack,
    undo,
    redo,
    sessionId,
    samples,
    secondarySamples,
    setSecondarySamples,
    divergence,
    lyapunovEstimate,
    summary,
    diagnostics,
    isSimulating,
    simError,
    setSimulating,
    applySimulationResult,
    currentIndex,
    setCurrentIndex,
    isPlaying,
    setPlaying,
    togglePlaying,
    stepForward,
    playbackSpeed,
    setPlaybackSpeed,
    loopPlayback,
    overlays,
    toggleOverlay,
    backendCatalog,
  } = useLabStore();

  const [leftOpen, setLeftOpen] = useState(true);
  const [rightOpen, setRightOpen] = useState(true);
  const [bottomOpen, setBottomOpen] = useState(true);
  const [bottomTab, setBottomTab] = useState<BottomTab>("graphs");
  const [fullscreen, setFullscreen] = useState(false);
  const [exportOpen, setExportOpen] = useState(false);
  const [saveToast, setSaveToast] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [exporting, setExporting] = useState(false);
  const [equationsData, setEquationsData] = useState<EquationsResponse | null>(null);
  const [derivation, setDerivation] = useState<DerivationResponse | null>(null);
  const [showDeriv, setShowDeriv] = useState(false);

  const stageRef = useRef<HTMLDivElement | null>(null);
  const initialHandledRef = useRef(false);

  const meta = getSystemMeta(systemType);
  const catalogItem = backendCatalog[systemType];

  // Merge backend catalog parameter specs if available
  const paramSpecs = useMemo(() => {
    const backendParams = catalogItem?.parameters;
    if (backendParams && Object.keys(backendParams).length > 0) {
      return meta.parameters.map((p) => {
        const bp = backendParams[p.key];
        if (!bp) return p;
        return {
          ...p,
          label: bp.label || p.label,
          unit: bp.unit || p.unit,
          min: typeof bp.min === "number" ? bp.min : p.min,
          max: typeof bp.max === "number" ? bp.max : p.max,
          step: typeof bp.step === "number" ? bp.step : p.step,
        };
      });
    }
    return meta.parameters;
  }, [meta, catalogItem]);

  const runSimulation = useCallback(async () => {
    setSimulating(true, null);
    try {
      const res = await api.runSimulation({
        session_id: null,
        system_type: systemType,
        parameters,
        solver,
        duration,
        sample_rate: sampleRate,
        chaos_mode: systemType === "double_pendulum" && chaosMode,
        chaos_delta_rad: chaosDeltaRad,
      });
      applySimulationResult(res);

      // Optional comparison run overlay
      if (comparisonMode && comparisonParameters && !(systemType === "double_pendulum" && chaosMode)) {
        try {
          const cmp = await api.runSimulation({
            system_type: systemType,
            parameters: comparisonParameters,
            solver,
            duration,
            sample_rate: sampleRate,
            chaos_mode: false,
          });
          setSecondarySamples(cmp.samples || null);
        } catch {
          setSecondarySamples(null);
        }
      }
    } catch (err) {
      const msg = err instanceof ApiError ? err.message : "Simulation failed.";
      setSimulating(false, msg);
    }
  }, [
    systemType,
    parameters,
    solver,
    duration,
    sampleRate,
    chaosMode,
    chaosDeltaRad,
    comparisonMode,
    comparisonParameters,
    setSimulating,
    applySimulationResult,
    setSecondarySamples,
  ]);

  // Handle query param ?system=... or ?autorun=1 once on mount
  useEffect(() => {
    if (initialHandledRef.current) return;
    initialHandledRef.current = true;
    const qpSys = searchParams.get("system") as ActiveSystemType | null;
    if (qpSys && SYSTEM_LIST.some((s) => s.id === qpSys) && qpSys !== systemType) {
      setSystemType(qpSys);
    }
    // Defer slight tick so store reflects query system before running
    const t = window.setTimeout(() => {
      runSimulation();
    }, 80);
    return () => window.clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Fetch authoritative SymPy equations & derivation when system/level/params change
  useEffect(() => {
    let active = true;
    const timer = window.setTimeout(async () => {
      try {
        const eq = await api.generateEquations(systemType, parameters, explanationLevel);
        if (active) setEquationsData(eq);
      } catch {
        // Offline safe
      }
      if (showDeriv) {
        try {
          const drv = await api.deriveEquations(systemType, parameters, explanationLevel);
          if (active) setDerivation(drv);
        } catch {
          // Offline safe
        }
      }
    }, 220);
    return () => {
      active = false;
      window.clearTimeout(timer);
    };
  }, [systemType, parameters, explanationLevel, showDeriv]);

  // 60 FPS playback loop without physics duplication
  useEffect(() => {
    if (!isPlaying || samples.length < 2) return;
    let raf = 0;
    let last = performance.now();
    let acc = currentIndex;

    const tick = (now: number) => {
      const dt = Math.min(0.05, (now - last) / 1000);
      last = now;
      acc += dt * sampleRate * playbackSpeed;
      if (acc >= samples.length - 1) {
        if (loopPlayback) {
          acc = 0;
        } else {
          setCurrentIndex(samples.length - 1);
          setPlaying(false);
          return;
        }
      }
      setCurrentIndex(Math.floor(acc));
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [isPlaying, samples.length, sampleRate, playbackSpeed, loopPlayback]);

  // Keyboard shortcuts: Space (play/pause), R (reset), ArrowRight (step)
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (e.code === "Space") {
        e.preventDefault();
        togglePlaying();
      } else if (e.key === "r" || e.key === "R") {
        setCurrentIndex(0);
        setPlaying(false);
      } else if (e.code === "ArrowRight") {
        e.preventDefault();
        stepForward();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [togglePlaying, setCurrentIndex, setPlaying, stepForward]);

  const currentNorm = useMemo(
    () => extractSample(samples[currentIndex], systemType, parameters),
    [samples, currentIndex, systemType, parameters]
  );

  const handleSave = async () => {
    setSaving(true);
    setSaveToast(null);
    try {
      if (experimentId) {
        const updated = await api.updateExperiment(experimentId, {
          title,
          system_type: systemType,
          parameters,
          parameter_sources: parameterSources,
          solver,
          notes,
        });
        setExperimentMeta(updated.id, updated.title, updated.description, updated.notes);
        setSaveToast("Experiment updated");
      } else {
        const created = await api.createExperiment({
          title: title.trim() || `${meta.name} Experiment`,
          system_type: systemType,
          parameters,
          parameter_sources: parameterSources,
          solver,
          notes,
          tags: [systemType],
        });
        setExperimentMeta(created.id, created.title, created.description, created.notes);
        setSaveToast("Saved to SQLite history");
      }
    } catch (err) {
      setSaveToast(err instanceof ApiError ? err.message : "Could not save experiment");
    } finally {
      setSaving(false);
      window.setTimeout(() => setSaveToast(null), 3200);
    }
  };

  const handleExport = async (kind: "csv" | "json" | "pdf") => {
    setExportOpen(false);
    if (samples.length === 0) {
      setSaveToast("Run simulation before exporting.");
      return;
    }
    setExporting(true);
    const payload = {
      title,
      system_type: systemType,
      parameters,
      parameter_sources: parameterSources,
      solver,
      samples,
      summary,
      diagnostics: (diagnostics || {}) as unknown as Record<string, unknown>,
      equations: (equationsData?.equations || []) as unknown as Array<Record<string, unknown>>,
      notes,
      assumptions: meta.assumptions,
      limitations: meta.limitations,
    };
    try {
      const slug = title.toLowerCase().replace(/[^a-z0-9]+/g, "-").slice(0, 40) || systemType;
      if (kind === "csv") await api.exportCsv(payload, `${slug}.csv`);
      if (kind === "json") await api.exportJson(payload, `${slug}.json`);
      if (kind === "pdf") await api.exportPdf(payload, `${slug}-report.pdf`);
      setSaveToast(`Exported ${kind.toUpperCase()}`);
    } catch (err) {
      setSaveToast(err instanceof ApiError ? err.message : "Export failed");
    } finally {
      setExporting(false);
      window.setTimeout(() => setSaveToast(null), 3200);
    }
  };

  const totalE = Math.max(1e-6, Math.abs(currentNorm.totalEnergy));
  const kePct = Math.max(0, Math.min(100, (Math.max(0, currentNorm.kinetic) / totalE) * 100));
  const pePct = Math.max(0, Math.min(100, (Math.max(0, currentNorm.potential) / totalE) * 100));

  const toggleFullscreenStage = () => {
    if (!document.fullscreenElement && stageRef.current) {
      stageRef.current.requestFullscreen?.().then(() => setFullscreen(true)).catch(() => {});
    } else if (document.fullscreenElement) {
      document.exitFullscreen?.().then(() => setFullscreen(false)).catch(() => {});
    }
  };

  return (
    <div className="flex h-[calc(100vh-3.5rem)] flex-col overflow-hidden bg-lab-bg">
      {/* Workspace Toolbar */}
      <div className="flex shrink-0 flex-wrap items-center justify-between gap-2 border-b border-lab-border bg-lab-secondary px-3 py-2">
        <div className="flex items-center gap-2 min-w-0">
          <button
            type="button"
            onClick={() => setLeftOpen((v) => !v)}
            title="Toggle Parameters Panel"
            className="lab-btn-ghost p-1.5"
          >
            {leftOpen ? <PanelLeftClose className="h-4 w-4" /> : <PanelLeftOpen className="h-4 w-4" />}
          </button>
          <input
            aria-label="Experiment name"
            value={title}
            onChange={(e) => setTitle(e.target.value)}
            className="min-w-[160px] max-w-[280px] rounded-md border border-transparent bg-transparent px-2 py-1 text-sm font-semibold text-lab-text hover:border-lab-border focus:border-lab-accent focus:bg-lab-panel focus:outline-none"
          />
          {saveToast && (
            <span className="hidden md:inline-flex items-center rounded-full border border-lab-accent/30 bg-lab-accent-soft px-2.5 py-0.5 font-mono text-[11px] text-lab-accent">
              {saveToast}
            </span>
          )}
        </div>

        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={undo}
            disabled={undoStack.length === 0}
            title="Undo parameter change"
            className="lab-btn-ghost p-1.5"
          >
            <Undo2 className="h-4 w-4" />
          </button>
          <button
            type="button"
            onClick={redo}
            disabled={redoStack.length === 0}
            title="Redo parameter change"
            className="lab-btn-ghost p-1.5"
          >
            <Redo2 className="h-4 w-4" />
          </button>

          <div className="mx-1 h-4 w-px bg-lab-border" />

          {/* Visual Mode Toggle */}
          <div className="inline-flex rounded-lg border border-lab-border bg-lab-panel p-0.5 text-[11px] font-mono">
            <button
              type="button"
              onClick={() => setVisualMode("laboratory")}
              className={`rounded-md px-2.5 py-1 transition ${
                visualMode === "laboratory"
                  ? "bg-lab-accent-soft text-lab-accent"
                  : "text-lab-muted hover:text-lab-text"
              }`}
            >
              Lab
            </button>
            <button
              type="button"
              onClick={() => setVisualMode("notebook")}
              className={`rounded-md px-2.5 py-1 transition ${
                visualMode === "notebook"
                  ? "bg-lab-gold-soft text-lab-gold"
                  : "text-lab-muted hover:text-lab-text"
              }`}
            >
              Notebook
            </button>
          </div>

          <button
            type="button"
            onClick={handleSave}
            disabled={saving}
            className="lab-btn-secondary py-1.5 px-3 text-xs"
          >
            {saving ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Save className="h-3.5 w-3.5" />}
            <span className="hidden sm:inline">Save</span>
          </button>

          <div className="relative">
            <button
              type="button"
              onClick={() => setExportOpen((v) => !v)}
              disabled={exporting}
              className="lab-btn-secondary py-1.5 px-3 text-xs"
            >
              <Download className="h-3.5 w-3.5" />
              <span className="hidden sm:inline">Export</span>
              <ChevronDown className="h-3 w-3" />
            </button>
            {exportOpen && (
              <div className="absolute right-0 top-full z-30 mt-1 w-44 rounded-lg border border-lab-border-strong bg-lab-panel p-1 shadow-panel">
                <button type="button" onClick={() => handleExport("csv")} className="w-full rounded-md px-3 py-1.5 text-left text-xs hover:bg-lab-elevated">
                  CSV Time Series (.csv)
                </button>
                <button type="button" onClick={() => handleExport("json")} className="w-full rounded-md px-3 py-1.5 text-left text-xs hover:bg-lab-elevated">
                  Full Experiment (.json)
                </button>
                <button type="button" onClick={() => handleExport("pdf")} className="w-full rounded-md px-3 py-1.5 text-left text-xs hover:bg-lab-elevated">
                  Lab Report (.pdf)
                </button>
              </div>
            )}
          </div>

          <button
            type="button"
            onClick={runSimulation}
            disabled={isSimulating}
            className="lab-btn-primary py-1.5 px-3.5 text-xs"
          >
            {isSimulating ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Zap className="h-3.5 w-3.5" />}
            Run
          </button>

          <button
            type="button"
            onClick={() => setRightOpen((v) => !v)}
            title="Toggle Equations Panel"
            className="lab-btn-ghost p-1.5"
          >
            {rightOpen ? <PanelRightClose className="h-4 w-4" /> : <PanelRightOpen className="h-4 w-4" />}
          </button>
        </div>
      </div>

      {/* Main 3-Column Body */}
      <div className="flex flex-1 min-h-0 overflow-hidden">
        {/* Left Sidebar: System & Parameters */}
        {leftOpen && (
          <aside className="w-[290px] shrink-0 overflow-y-auto border-r border-lab-border bg-lab-secondary/50 p-3 space-y-4">
            <div className="space-y-1.5">
              <label className="text-[11px] font-medium uppercase tracking-wider text-lab-muted flex items-center gap-1.5">
                <Layers className="h-3.5 w-3.5 text-lab-accent" /> Physical System
              </label>
              <select
                value={systemType}
                onChange={(e) => setSystemType(e.target.value as ActiveSystemType)}
                className="lab-input text-xs font-medium"
              >
                {SYSTEM_LIST.map((s) => (
                  <option key={s.id} value={s.id}>
                    {s.name}
                  </option>
                ))}
              </select>
            </div>

            {/* Parameters */}
            <div className="space-y-2.5">
              <div className="flex items-center justify-between">
                <span className="text-[11px] font-medium uppercase tracking-wider text-lab-muted flex items-center gap-1.5">
                  <SlidersHorizontal className="h-3.5 w-3.5 text-lab-blue" /> Parameters
                </span>
                <span className="font-mono text-[10px] text-lab-muted">SI units</span>
              </div>

              {paramSpecs.map((p) => {
                const val = parameters[p.key] ?? p.defaultValue;
                const src = parameterSources[p.key] || "default";
                return (
                  <div key={p.key} className="rounded-lg border border-lab-border bg-lab-panel p-2.5 space-y-1.5">
                    <div className="flex items-center justify-between gap-1">
                      <span className="text-[11px] font-medium text-lab-text truncate">{p.label}</span>
                      <span
                        className={`rounded px-1.5 py-0.5 font-mono text-[9px] uppercase ${
                          src === "calibrated" || src === "detected"
                            ? "bg-lab-blue-soft text-lab-blue"
                            : src === "user"
                              ? "bg-lab-accent-soft text-lab-accent"
                              : "bg-lab-secondary text-lab-muted"
                        }`}
                      >
                        {src}
                      </span>
                    </div>
                    <input
                      type="range"
                      className="lab-slider"
                      min={p.min}
                      max={p.max}
                      step={p.step}
                      value={Math.max(p.min, Math.min(p.max, val))}
                      onChange={(e) => setParameter(p.key, parseFloat(e.target.value), "user")}
                    />
                    <div className="flex items-center justify-between gap-2">
                      <input
                        type="number"
                        step={p.step}
                        value={Number(val.toFixed(4))}
                        onChange={(e) => setParameter(p.key, parseFloat(e.target.value) || 0, "user")}
                        className="w-24 rounded border border-lab-border bg-lab-secondary px-2 py-0.5 font-mono text-xs text-lab-text focus:border-lab-accent focus:outline-none"
                      />
                      <span className="font-mono text-[10px] text-lab-muted">{p.unit}</span>
                    </div>
                  </div>
                );
              })}
            </div>

            {/* What-If Gravity Presets */}
            {meta.gravityKey && (
              <div className="space-y-1.5">
                <div className="text-[11px] font-medium uppercase tracking-wider text-lab-muted">
                  What-If Gravity
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {GRAVITY_PRESETS.map((gp) => {
                    const active = Math.abs((parameters[meta.gravityKey!] ?? 9.81) - gp.value) < 0.05;
                    return (
                      <button
                        key={gp.id}
                        type="button"
                        onClick={() => setParameter(meta.gravityKey!, gp.value, "user")}
                        className={`rounded-md border px-2 py-1 font-mono text-[10px] transition ${
                          active
                            ? "border-lab-gold/50 bg-lab-gold-soft text-lab-gold"
                            : "border-lab-border bg-lab-panel text-lab-muted hover:text-lab-text"
                        }`}
                      >
                        {gp.label}
                      </button>
                    );
                  })}
                </div>
              </div>
            )}

            {/* Chaos Mode (Double Pendulum) */}
            {systemType === "double_pendulum" && (
              <div className="rounded-lg border border-lab-gold/30 bg-lab-gold-soft/60 p-3 space-y-2">
                <label className="flex items-center justify-between gap-2 text-xs font-semibold text-lab-gold cursor-pointer">
                  <span className="flex items-center gap-1.5">
                    <Flame className="h-3.5 w-3.5" /> Chaos Twin Mode
                  </span>
                  <input
                    type="checkbox"
                    checked={chaosMode}
                    onChange={(e) => setChaosMode(e.target.checked)}
                    className="accent-amber-500"
                  />
                </label>
                <p className="text-[11px] text-lab-muted">
                  Overlays a second trajectory perturbed by Δθ₁ to reveal exponential sensitivity.
                </p>
                {chaosMode && (
                  <div className="flex items-center gap-2">
                    <span className="font-mono text-[10px] text-lab-muted">Δθ₁ (rad)</span>
                    <input
                      type="number"
                      step={0.0005}
                      min={0.0001}
                      max={0.2}
                      value={chaosDeltaRad}
                      onChange={(e) => setChaosDeltaRad(parseFloat(e.target.value) || 0.001)}
                      className="lab-input py-0.5 font-mono text-xs"
                    />
                  </div>
                )}
              </div>
            )}

            {/* Comparison Mode */}
            {systemType !== "double_pendulum" && (
              <div className="rounded-lg border border-lab-border bg-lab-panel p-2.5 space-y-2">
                <label className="flex items-center justify-between text-xs font-medium cursor-pointer">
                  <span className="flex items-center gap-1.5">
                    <GitCompare className="h-3.5 w-3.5 text-lab-blue" /> Compare Run
                  </span>
                  <input
                    type="checkbox"
                    checked={comparisonMode}
                    onChange={(e) => setComparisonMode(e.target.checked)}
                  />
                </label>
                {comparisonMode && comparisonParameters && paramSpecs[0] && (
                  <div className="space-y-1 text-[11px]">
                    <span className="text-lab-muted">Alt. {paramSpecs[0].label}</span>
                    <input
                      type="number"
                      step={paramSpecs[0].step}
                      value={comparisonParameters[paramSpecs[0].key] ?? paramSpecs[0].defaultValue}
                      onChange={(e) => setComparisonParameter(paramSpecs[0].key, parseFloat(e.target.value) || 0)}
                      className="lab-input py-1 font-mono text-xs"
                    />
                  </div>
                )}
              </div>
            )}

            {/* Solver & Duration */}
            <div className="space-y-2 border-t border-lab-border pt-3">
              <div className="text-[11px] font-medium uppercase tracking-wider text-lab-muted">
                Numerical Solver
              </div>
              <select
                value={solver.method}
                onChange={(e) => setSolver({ method: e.target.value as SolverMethod })}
                className="lab-input text-xs"
              >
                {SOLVER_OPTIONS.map((opt) => (
                  <option key={opt.id} value={opt.id}>
                    {opt.name}
                  </option>
                ))}
              </select>
              <div className="grid grid-cols-2 gap-2">
                <div>
                  <label className="text-[10px] font-mono text-lab-muted">dt (s)</label>
                  <input
                    type="number"
                    step={0.001}
                    min={0.0005}
                    max={0.1}
                    value={solver.time_step}
                    onChange={(e) => setSolver({ time_step: Math.max(0.0005, parseFloat(e.target.value) || 0.002) })}
                    className="lab-input py-1 font-mono text-xs"
                  />
                </div>
                <div>
                  <label className="text-[10px] font-mono text-lab-muted">Duration (s)</label>
                  <input
                    type="number"
                    step={1}
                    min={1}
                    max={60}
                    value={duration}
                    onChange={(e) => setDuration(Math.max(1, Math.min(60, parseFloat(e.target.value) || 10)))}
                    className="lab-input py-1 font-mono text-xs"
                  />
                </div>
              </div>
            </div>
          </aside>
        )}

        {/* Center Stage + Bottom Panel */}
        <div className="flex flex-1 min-w-0 flex-col overflow-hidden">
          <div ref={stageRef} className="relative flex-1 min-h-[240px] bg-lab-bg">
            <SimulationCanvas
              systemType={systemType}
              parameters={parameters}
              samples={samples}
              secondarySamples={secondarySamples}
              secondaryLabel={chaosMode ? "Perturbed" : "Compare"}
              currentIndex={currentIndex}
              visualMode={visualMode}
              theme={theme}
              overlays={overlays}
              onDragAngle={(ang) => {
                if (systemType === "simple_pendulum") {
                  setParameter("initial_angle", Number(ang.toFixed(3)), "user");
                }
              }}
            />

            {/* Canvas Overlay Toolbar */}
            <div className="absolute right-3 bottom-3 flex items-center gap-1 rounded-lg border border-lab-border bg-lab-panel/90 p-1 backdrop-blur-sm">
              {(
                [
                  { key: "grid", label: "Grid", icon: Grid3X3 },
                  { key: "axes", label: "Axes", icon: Activity },
                  { key: "vectors", label: "Vectors", icon: Sparkles },
                  { key: "trails", label: "Trails", icon: Eye },
                  { key: "ghost", label: "Ghost", icon: Layers },
                ] as const
              ).map(({ key, label, icon: Icon }) => (
                <button
                  key={key}
                  type="button"
                  onClick={() => toggleOverlay(key)}
                  title={`Toggle ${label}`}
                  className={`inline-flex items-center gap-1 rounded px-2 py-1 font-mono text-[10px] transition ${
                    overlays[key]
                      ? "bg-lab-accent-soft text-lab-accent"
                      : "text-lab-muted hover:text-lab-text"
                  }`}
                >
                  <Icon className="h-3 w-3" />
                  <span className="hidden xl:inline">{label}</span>
                </button>
              ))}
              <button
                type="button"
                onClick={toggleFullscreenStage}
                title="Fullscreen Canvas"
                className="rounded p-1 text-lab-muted hover:text-lab-text"
              >
                {fullscreen ? <Minimize2 className="h-3.5 w-3.5" /> : <Maximize2 className="h-3.5 w-3.5" />}
              </button>
            </div>

            {simError && (
              <div className="absolute left-1/2 top-12 z-20 -translate-x-1/2 rounded-lg border border-lab-gold/40 bg-lab-panel/95 px-4 py-2.5 text-xs text-lab-gold shadow-panel flex items-center gap-2 max-w-[90%]">
                <AlertTriangle className="h-4 w-4 shrink-0" />
                <span>{simError}</span>
              </div>
            )}
          </div>

          {/* Bottom Playback & Telemetry Panel */}
          <section className="shrink-0 border-t border-lab-border bg-lab-panel">
            {/* Transport Bar */}
            <div className="flex flex-wrap items-center gap-2 border-b border-lab-border px-3 py-2">
              <button
                type="button"
                onClick={togglePlaying}
                disabled={samples.length === 0}
                title="Play / Pause (Space)"
                className="inline-flex h-8 w-8 items-center justify-center rounded-lg bg-lab-accent text-[#061310] hover:brightness-105 disabled:opacity-40"
              >
                {isPlaying ? <Pause className="h-4 w-4" /> : <Play className="h-4 w-4 ml-0.5" />}
              </button>
              <button
                type="button"
                onClick={() => {
                  setCurrentIndex(0);
                  setPlaying(false);
                }}
                disabled={samples.length === 0}
                title="Reset (R)"
                className="lab-btn-ghost p-1.5"
              >
                <RotateCcw className="h-4 w-4" />
              </button>
              <button
                type="button"
                onClick={stepForward}
                disabled={samples.length === 0}
                title="Step Forward (→)"
                className="lab-btn-ghost p-1.5"
              >
                <SkipForward className="h-4 w-4" />
              </button>

              <input
                type="range"
                className="lab-slider flex-1 min-w-[120px]"
                min={0}
                max={Math.max(0, samples.length - 1)}
                value={currentIndex}
                onChange={(e) => {
                  setPlaying(false);
                  setCurrentIndex(Number(e.target.value));
                }}
                aria-label="Timeline scrubber"
              />

              <span className="font-mono text-[11px] text-lab-muted w-24 text-right">
                {formatNumber(currentNorm.t, 2)} / {formatNumber(duration, 1)} s
              </span>

              <select
                aria-label="Playback speed"
                value={playbackSpeed}
                onChange={(e) => setPlaybackSpeed(Number(e.target.value))}
                className="rounded border border-lab-border bg-lab-secondary px-1.5 py-1 font-mono text-[11px] text-lab-text"
              >
                {[0.25, 0.5, 1, 2, 4].map((sp) => (
                  <option key={sp} value={sp}>
                    {sp}×
                  </option>
                ))}
              </select>

              <button
                type="button"
                onClick={() => setBottomOpen((v) => !v)}
                className="lab-btn-ghost py-1 text-xs"
              >
                {bottomOpen ? <ChevronDown className="h-4 w-4" /> : <ChevronRight className="h-4 w-4" />}
              </button>
            </div>

            {bottomOpen && (
              <div className="p-3 space-y-2 max-h-[280px] overflow-y-auto">
                <div className="flex items-center gap-1 border-b border-lab-border pb-2">
                  {(
                    [
                      { id: "graphs", label: "Graphs" },
                      { id: "table", label: "Data Table" },
                      { id: "diagnostics", label: "Solver Diagnostics" },
                      { id: "compare", label: "Compare / Chaos" },
                    ] as Array<{ id: BottomTab; label: string }>
                  ).map((t) => (
                    <button
                      key={t.id}
                      type="button"
                      onClick={() => setBottomTab(t.id)}
                      className={`rounded-md px-2.5 py-1 text-xs font-medium transition ${
                        bottomTab === t.id
                          ? "bg-lab-secondary text-lab-text border border-lab-border-strong"
                          : "text-lab-muted hover:text-lab-text"
                      }`}
                    >
                      {t.label}
                    </button>
                  ))}
                  {sessionId && (
                    <span className="ml-auto font-mono text-[10px] text-lab-muted">
                      session: {sessionId.slice(0, 8)}
                    </span>
                  )}
                </div>

                {bottomTab === "graphs" && (
                  <TelemetryCharts
                    systemType={systemType}
                    parameters={parameters}
                    samples={samples}
                    secondarySamples={secondarySamples}
                    divergence={divergence}
                    currentIndex={currentIndex}
                    theme={theme}
                  />
                )}

                {bottomTab === "table" && (
                  <div className="overflow-x-auto max-h-[200px] border border-lab-border rounded-lg">
                    <table className="w-full text-left font-mono text-[11px]">
                      <thead className="sticky top-0 bg-lab-secondary text-lab-muted">
                        <tr>
                          <th className="px-3 py-1.5">t (s)</th>
                          <th className="px-3 py-1.5">{currentNorm.primaryPosLabel} ({currentNorm.primaryPosUnit})</th>
                          <th className="px-3 py-1.5">{currentNorm.primaryVelLabel} ({currentNorm.primaryVelUnit})</th>
                          <th className="px-3 py-1.5">KE (J)</th>
                          <th className="px-3 py-1.5">PE (J)</th>
                          <th className="px-3 py-1.5">Total E (J)</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-lab-border">
                        {samples.slice(0, 200).map((raw, i) => {
                          const s = extractSample(raw, systemType, parameters);
                          return (
                            <tr
                              key={i}
                              onClick={() => {
                                setPlaying(false);
                                setCurrentIndex(i);
                              }}
                              className={`cursor-pointer hover:bg-lab-elevated ${
                                i === currentIndex ? "bg-lab-accent-soft text-lab-accent" : ""
                              }`}
                            >
                              <td className="px-3 py-1">{formatNumber(s.t, 3)}</td>
                              <td className="px-3 py-1">{formatNumber(s.primaryPosValue, 4)}</td>
                              <td className="px-3 py-1">{formatNumber(s.primaryVelValue, 4)}</td>
                              <td className="px-3 py-1">{formatNumber(s.kinetic, 4)}</td>
                              <td className="px-3 py-1">{formatNumber(s.potential, 4)}</td>
                              <td className="px-3 py-1">{formatNumber(s.totalEnergy, 4)}</td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                )}

                {bottomTab === "diagnostics" && (
                  diagnostics ? (
                    <div className="grid gap-2.5 sm:grid-cols-3 lg:grid-cols-6 font-mono text-xs">
                      <div className="rounded-lg border border-lab-border bg-lab-secondary p-2.5">
                        <div className="text-[10px] text-lab-muted">SOLVER</div>
                        <div className="mt-1 text-lab-text">{diagnostics.solver_used}</div>
                      </div>
                      <div className="rounded-lg border border-lab-border bg-lab-secondary p-2.5">
                        <div className="text-[10px] text-lab-muted">TIMESTEP dt</div>
                        <div className="mt-1 text-lab-text">{diagnostics.time_step_used} s</div>
                      </div>
                      <div className="rounded-lg border border-lab-border bg-lab-secondary p-2.5">
                        <div className="text-[10px] text-lab-muted">STEPS</div>
                        <div className="mt-1 text-lab-text">{diagnostics.steps_taken}</div>
                      </div>
                      <div className="rounded-lg border border-lab-border bg-lab-secondary p-2.5">
                        <div className="text-[10px] text-lab-muted">COMPUTE TIME</div>
                        <div className="mt-1 text-lab-accent">{formatNumber(diagnostics.compute_time_ms, 2)} ms</div>
                      </div>
                      <div className="rounded-lg border border-lab-border bg-lab-secondary p-2.5">
                        <div className="text-[10px] text-lab-muted">MAX E-DRIFT</div>
                        <div className={`mt-1 ${diagnostics.max_relative_energy_drift > 0.02 ? "text-lab-gold" : "text-lab-accent"}`}>
                          {(diagnostics.max_relative_energy_drift * 100).toExponential(2)}%
                        </div>
                      </div>
                      <div className="rounded-lg border border-lab-border bg-lab-secondary p-2.5">
                        <div className="text-[10px] text-lab-muted">NAN CHECK</div>
                        <div className={`mt-1 ${diagnostics.nan_detected ? "text-lab-danger" : "text-lab-accent"}`}>
                          {diagnostics.nan_detected ? "DETECTED" : "CLEAN"}
                        </div>
                      </div>
                      {diagnostics.warnings?.length > 0 && (
                        <div className="sm:col-span-3 lg:col-span-6 rounded-lg border border-lab-gold/30 bg-lab-gold-soft p-2.5 text-[11px] font-sans text-lab-gold">
                          {diagnostics.warnings.join(" · ")}
                        </div>
                      )}
                    </div>
                  ) : (
                    <div className="text-xs text-lab-muted py-6 text-center">No solver diagnostics yet — run a simulation.</div>
                  )
                )}

                {bottomTab === "compare" && (
                  <div className="grid gap-3 sm:grid-cols-2 text-xs">
                    <div className="rounded-lg border border-lab-border bg-lab-secondary p-3 space-y-1">
                      <div className="font-semibold text-lab-text">Chaos &amp; Twin Comparison</div>
                      <p className="text-lab-muted">
                        {systemType === "double_pendulum"
                          ? chaosMode
                            ? `Active twin trajectory perturbed by Δθ₁ = ${chaosDeltaRad} rad.`
                            : "Enable Chaos Twin Mode in the left sidebar to observe exponential divergence."
                          : comparisonMode
                            ? "Overlaying secondary parameter configuration in amber/blue."
                            : "Enable Compare Run in the left sidebar to overlay an alternate parameter set."}
                      </p>
                    </div>
                    {typeof lyapunovEstimate === "number" && (
                      <div className="rounded-lg border border-lab-gold/30 bg-lab-gold-soft p-3 font-mono">
                        <div className="text-[10px] text-lab-gold">EST. LYAPUNOV EXPONENT λ</div>
                        <div className="mt-1 text-lg text-lab-text">{formatNumber(lyapunovEstimate, 3)} s⁻¹</div>
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}
          </section>
        </div>

        {/* Right Sidebar: Equations & Live Readouts */}
        {rightOpen && (
          <aside className="hidden md:flex w-[310px] shrink-0 flex-col overflow-y-auto border-l border-lab-border bg-lab-secondary/50 p-3 space-y-4">
            {/* Live Readouts */}
            <div className="space-y-2">
              <div className="text-[11px] font-medium uppercase tracking-wider text-lab-muted">
                Live State Readout
              </div>
              <div className="grid grid-cols-2 gap-2 font-mono text-xs">
                <div className="rounded-lg border border-lab-border bg-lab-panel p-2.5">
                  <div className="text-[10px] text-lab-muted truncate">{currentNorm.primaryPosLabel}</div>
                  <div className="mt-0.5 text-sm text-lab-accent">
                    {formatNumber(currentNorm.primaryPosValue, 3)} <span className="text-[10px] text-lab-muted">{currentNorm.primaryPosUnit}</span>
                  </div>
                </div>
                <div className="rounded-lg border border-lab-border bg-lab-panel p-2.5">
                  <div className="text-[10px] text-lab-muted truncate">{currentNorm.primaryVelLabel}</div>
                  <div className="mt-0.5 text-sm text-lab-blue">
                    {formatNumber(currentNorm.primaryVelValue, 3)} <span className="text-[10px] text-lab-muted">{currentNorm.primaryVelUnit}</span>
                  </div>
                </div>
              </div>

              {/* Energy breakdown bars */}
              <div className="rounded-lg border border-lab-border bg-lab-panel p-3 space-y-2">
                <div className="flex items-center justify-between font-mono text-[10px]">
                  <span className="text-lab-muted">ENERGY BREAKDOWN</span>
                  <span className="text-lab-accent">{formatNumber(currentNorm.totalEnergy, 3)} J</span>
                </div>
                <div className="space-y-1.5">
                  <div>
                    <div className="flex justify-between font-mono text-[10px] text-lab-muted">
                      <span>Kinetic (KE)</span>
                      <span className="text-lab-blue">{formatNumber(currentNorm.kinetic, 3)} J</span>
                    </div>
                    <div className="mt-0.5 h-1.5 w-full overflow-hidden rounded-full bg-lab-border">
                      <div className="h-full rounded-full bg-lab-blue transition-all duration-75" style={{ width: `${kePct}%` }} />
                    </div>
                  </div>
                  <div>
                    <div className="flex justify-between font-mono text-[10px] text-lab-muted">
                      <span>Potential (PE)</span>
                      <span className="text-lab-gold">{formatNumber(currentNorm.potential, 3)} J</span>
                    </div>
                    <div className="mt-0.5 h-1.5 w-full overflow-hidden rounded-full bg-lab-border">
                      <div className="h-full rounded-full bg-lab-gold transition-all duration-75" style={{ width: `${pePct}%` }} />
                    </div>
                  </div>
                </div>
              </div>
            </div>

            {/* Governing Equations */}
            <div className="space-y-2">
              <div className="flex items-center justify-between">
                <span className="text-[11px] font-medium uppercase tracking-wider text-lab-muted">
                  Governing Equations
                </span>
                <select
                  aria-label="Explanation level"
                  value={explanationLevel}
                  onChange={(e) => setExplanationLevel(e.target.value as ExplanationLevel)}
                  className="rounded border border-lab-border bg-lab-panel px-1.5 py-0.5 text-[10px] text-lab-muted"
                >
                  <option value="beginner">Beginner</option>
                  <option value="undergraduate">Undergrad</option>
                  <option value="advanced">Advanced</option>
                </select>
              </div>

              <div className="rounded-lg border border-lab-border bg-lab-panel p-3 space-y-2.5">
                {equationsData?.equations?.length ? (
                  equationsData.equations.slice(0, 4).map((eq, i) => (
                    <div key={i} className="space-y-1">
                      {(eq.title || eq.name) && (
                        <div className="text-[10px] font-medium text-lab-muted">{eq.title || eq.name}</div>
                      )}
                      <div className="overflow-x-auto text-xs text-lab-text">
                        <MathFormula latex={eq.latex} display />
                      </div>
                    </div>
                  ))
                ) : (
                  <MathFormula latex={meta.governingLatex} display className="text-xs" />
                )}
              </div>
            </div>

            {/* Quick Derivation Accordion */}
            <div className="rounded-lg border border-lab-border bg-lab-panel overflow-hidden">
              <button
                type="button"
                onClick={() => setShowDeriv((v) => !v)}
                className="flex w-full items-center justify-between px-3 py-2 text-xs font-medium hover:bg-lab-elevated"
              >
                <span className="flex items-center gap-1.5">
                  <BookOpen className="h-3.5 w-3.5 text-lab-accent" /> Quick Derivation
                </span>
                {showDeriv ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
              </button>
              {showDeriv && (
                <div className="border-t border-lab-border p-3 space-y-2.5 text-xs">
                  {derivation?.steps?.length ? (
                    derivation.steps.slice(0, 5).map((st, idx) => (
                      <div key={idx} className="space-y-1">
                        <div className="font-medium text-lab-text">{st.title}</div>
                        {st.explanation && <p className="text-[11px] text-lab-muted">{st.explanation}</p>}
                        {(st.latex || st.equation_latex) && (
                          <MathFormula latex={st.latex || st.equation_latex || ""} display className="text-[11px]" />
                        )}
                      </div>
                    ))
                  ) : (
                    <p className="text-[11px] text-lab-muted">Connect backend to load SymPy step-by-step derivations.</p>
                  )}
                </div>
              )}
            </div>

            {/* Assumptions & Recognition confidence */}
            <div className="rounded-lg border border-lab-border bg-lab-panel p-3 space-y-2 text-[11px]">
              <div className="font-semibold text-lab-text">Model Assumptions</div>
              <ul className="list-disc pl-4 space-y-1 text-lab-muted">
                {meta.assumptions.map((a, i) => (
                  <li key={i}>{a}</li>
                ))}
              </ul>
              {lastRecognition && (
                <div className="mt-2 border-t border-lab-border pt-2 font-mono text-[10px] text-lab-accent">
                  Source scan confidence: {Math.round(lastRecognition.confidence * 100)}%
                </div>
              )}
            </div>
          </aside>
        )}
      </div>
    </div>
  );
}

export default function WorkspacePage() {
  return (
    <Suspense
      fallback={
        <div className="flex h-[calc(100vh-3.5rem)] items-center justify-center text-sm text-lab-muted font-mono">
          Initializing laboratory workspace...
        </div>
      }
    >
      <WorkspaceInner />
    </Suspense>
  );
}
