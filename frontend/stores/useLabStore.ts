"use client";

import { create } from "zustand";
import { getDefaultParameters, getSystemMeta } from "@/lib/systems";
import type {
  ActiveSystemType,
  BackendSystemCatalogItem,
  ExplanationLevel,
  HealthResponse,
  ParameterSource,
  RecognizeResponse,
  SimulationDiagnostics,
  SimulationRunResponse,
  SimulationSample,
  SolverConfig,
  SolverMethod,
  ThemeMode,
  VisualMode,
} from "@/types/paperphysics";

export interface OverlayOptions {
  grid: boolean;
  axes: boolean;
  vectors: boolean;
  trails: boolean;
  ghost: boolean;
  labels: boolean;
}

export interface ParameterSnapshot {
  systemType: ActiveSystemType;
  parameters: Record<string, number>;
  parameterSources: Record<string, ParameterSource>;
  solver: SolverConfig;
}

interface LabState {
  // Preferences
  theme: ThemeMode;
  visualMode: VisualMode;
  defaultSolver: SolverMethod;
  defaultTimeStep: number;

  // Backend status
  health: HealthResponse | null;
  backendOnline: boolean | null;
  backendCatalog: Record<string, BackendSystemCatalogItem>;

  // Current experiment
  experimentId: string | null;
  title: string;
  description: string;
  notes: string;
  systemType: ActiveSystemType;
  parameters: Record<string, number>;
  parameterSources: Record<string, ParameterSource>;
  solver: SolverConfig;
  duration: number;
  sampleRate: number;
  chaosMode: boolean;
  chaosDeltaRad: number;
  comparisonMode: boolean;
  comparisonParameters: Record<string, number> | null;
  explanationLevel: ExplanationLevel;

  // Recognition metadata (from scanner/upload/editor)
  lastRecognition: RecognizeResponse | null;

  // Undo/Redo parameter history
  undoStack: ParameterSnapshot[];
  redoStack: ParameterSnapshot[];

  // Simulation outputs (strictly from backend)
  sessionId: string | null;
  time: number[];
  samples: SimulationSample[];
  secondarySamples: SimulationSample[] | null;
  divergence: number[] | null;
  lyapunovEstimate: number | null;
  summary: Record<string, unknown>;
  diagnostics: SimulationDiagnostics | null;
  isSimulating: boolean;
  simError: string | null;

  // Playback state
  currentIndex: number;
  isPlaying: boolean;
  playbackSpeed: number;
  loopPlayback: boolean;

  // Canvas overlays
  overlays: OverlayOptions;

  // Actions
  setTheme: (theme: ThemeMode) => void;
  toggleTheme: () => void;
  setVisualMode: (mode: VisualMode) => void;
  setDefaultSolver: (method: SolverMethod, dt: number) => void;
  setHealth: (health: HealthResponse | null, online: boolean) => void;
  setBackendCatalog: (items: BackendSystemCatalogItem[]) => void;

  setTitle: (title: string) => void;
  setNotes: (notes: string) => void;
  setExperimentMeta: (id: string | null, title: string, description?: string, notes?: string) => void;

  setSystemType: (systemType: ActiveSystemType, preserveParams?: boolean) => void;
  setParameter: (key: string, value: number, source?: ParameterSource) => void;
  setParametersBulk: (params: Record<string, number>, sources?: Record<string, ParameterSource>) => void;
  setSolver: (solver: Partial<SolverConfig>) => void;
  setDuration: (duration: number) => void;
  setSampleRate: (rate: number) => void;
  setChaosMode: (enabled: boolean) => void;
  setChaosDeltaRad: (delta: number) => void;
  setComparisonMode: (enabled: boolean) => void;
  setComparisonParameter: (key: string, value: number) => void;
  setExplanationLevel: (level: ExplanationLevel) => void;
  setLastRecognition: (rec: RecognizeResponse | null) => void;

  loadExperimentPayload: (payload: {
    id?: string | null;
    title?: string;
    description?: string;
    notes?: string;
    systemType: ActiveSystemType;
    parameters?: Record<string, number>;
    parameterSources?: Record<string, ParameterSource>;
    solver?: Partial<SolverConfig>;
    duration?: number;
    chaosMode?: boolean;
    recognition?: RecognizeResponse | null;
  }) => void;

  applySimulationResult: (res: SimulationRunResponse) => void;
  setSecondarySamples: (samples: SimulationSample[] | null) => void;
  setSimulating: (busy: boolean, error?: string | null) => void;
  clearSimulation: () => void;

  setCurrentIndex: (idx: number) => void;
  stepForward: () => void;
  setPlaying: (playing: boolean) => void;
  togglePlaying: () => void;
  setPlaybackSpeed: (speed: number) => void;
  setLoopPlayback: (loop: boolean) => void;

  toggleOverlay: (key: keyof OverlayOptions) => void;

  undo: () => void;
  redo: () => void;
}

const initialSystem: ActiveSystemType = "simple_pendulum";
const initialMeta = getSystemMeta(initialSystem);

function makeSnapshot(state: LabState): ParameterSnapshot {
  return {
    systemType: state.systemType,
    parameters: { ...state.parameters },
    parameterSources: { ...state.parameterSources },
    solver: { ...state.solver },
  };
}

function buildDefaultSources(params: Record<string, number>, src: ParameterSource = "default"): Record<string, ParameterSource> {
  const out: Record<string, ParameterSource> = {};
  for (const k of Object.keys(params)) out[k] = src;
  return out;
}

const initialParams = getDefaultParameters(initialSystem);

export const useLabStore = create<LabState>((set, get) => ({
  theme: "dark",
  visualMode: "laboratory",
  defaultSolver: "rk4",
  defaultTimeStep: 0.002,

  health: null,
  backendOnline: null,
  backendCatalog: {},

  experimentId: null,
  title: "Simple Pendulum Study",
  description: "",
  notes: "",
  systemType: initialSystem,
  parameters: initialParams,
  parameterSources: buildDefaultSources(initialParams, "default"),
  solver: { method: initialMeta.recommendedSolver, time_step: initialMeta.recommendedDt },
  duration: initialMeta.defaultDuration,
  sampleRate: 60,
  chaosMode: false,
  chaosDeltaRad: 0.001,
  comparisonMode: false,
  comparisonParameters: null,
  explanationLevel: "undergraduate",

  lastRecognition: null,

  undoStack: [],
  redoStack: [],

  sessionId: null,
  time: [],
  samples: [],
  secondarySamples: null,
  divergence: null,
  lyapunovEstimate: null,
  summary: {},
  diagnostics: null,
  isSimulating: false,
  simError: null,

  currentIndex: 0,
  isPlaying: false,
  playbackSpeed: 1,
  loopPlayback: true,

  overlays: {
    grid: true,
    axes: true,
    vectors: true,
    trails: true,
    ghost: false,
    labels: true,
  },

  setTheme: (theme) => {
    if (typeof window !== "undefined") {
      document.documentElement.classList.toggle("dark", theme === "dark");
      try {
        localStorage.setItem("pp_theme", theme);
      } catch {
        // Ignore storage restrictions
      }
    }
    set({ theme });
  },

  toggleTheme: () => {
    const next = get().theme === "dark" ? "light" : "dark";
    get().setTheme(next);
  },

  setVisualMode: (visualMode) => {
    if (typeof window !== "undefined") {
      try {
        localStorage.setItem("pp_visual_mode", visualMode);
      } catch {
        // Ignore
      }
    }
    set({ visualMode });
  },

  setDefaultSolver: (defaultSolver, defaultTimeStep) => {
    if (typeof window !== "undefined") {
      try {
        localStorage.setItem("pp_default_solver", defaultSolver);
        localStorage.setItem("pp_default_dt", String(defaultTimeStep));
      } catch {
        // Ignore
      }
    }
    set({ defaultSolver, defaultTimeStep });
  },

  setHealth: (health, backendOnline) => set({ health, backendOnline }),

  setBackendCatalog: (items) => {
    const map: Record<string, BackendSystemCatalogItem> = {};
    for (const item of items) {
      if (item?.system_type) map[item.system_type] = item;
    }
    set({ backendCatalog: map });
  },

  setTitle: (title) => set({ title }),
  setNotes: (notes) => set({ notes }),
  setExperimentMeta: (experimentId, title, description = "", notes = "") =>
    set({ experimentId, title, description, notes }),

  setSystemType: (systemType, preserveParams = false) => {
    const cur = get();
    const meta = getSystemMeta(systemType);
    const catalogItem = cur.backendCatalog[systemType];
    const nextParams = preserveParams
      ? { ...cur.parameters }
      : {
          ...getDefaultParameters(systemType),
          ...(catalogItem?.default_parameters || {}),
        };
    const nextSources = preserveParams
      ? { ...cur.parameterSources }
      : buildDefaultSources(nextParams, "default");

    set({
      undoStack: [...cur.undoStack.slice(-24), makeSnapshot(cur)],
      redoStack: [],
      systemType,
      title: `${meta.name} Experiment`,
      experimentId: null,
      parameters: nextParams,
      parameterSources: nextSources,
      solver: {
        method: catalogItem?.recommended_solver || meta.recommendedSolver,
        time_step: catalogItem?.recommended_dt || meta.recommendedDt,
      },
      duration: catalogItem?.default_duration || meta.defaultDuration,
      chaosMode: systemType === "double_pendulum" ? cur.chaosMode : false,
      comparisonParameters: null,
      comparisonMode: false,
      samples: [],
      secondarySamples: null,
      time: [],
      divergence: null,
      lyapunovEstimate: null,
      diagnostics: null,
      summary: {},
      currentIndex: 0,
      isPlaying: false,
      simError: null,
    });
  },

  setParameter: (key, value, source = "user") => {
    const cur = get();
    set({
      undoStack: [...cur.undoStack.slice(-24), makeSnapshot(cur)],
      redoStack: [],
      parameters: { ...cur.parameters, [key]: value },
      parameterSources: { ...cur.parameterSources, [key]: source },
    });
  },

  setParametersBulk: (params, sources) => {
    const cur = get();
    const nextParams = { ...cur.parameters, ...params };
    const nextSources = { ...cur.parameterSources };
    for (const k of Object.keys(params)) {
      nextSources[k] = sources?.[k] || "user";
    }
    set({
      undoStack: [...cur.undoStack.slice(-24), makeSnapshot(cur)],
      redoStack: [],
      parameters: nextParams,
      parameterSources: nextSources,
    });
  },

  setSolver: (solverPatch) => {
    const cur = get();
    set({
      undoStack: [...cur.undoStack.slice(-24), makeSnapshot(cur)],
      redoStack: [],
      solver: { ...cur.solver, ...solverPatch },
    });
  },

  setDuration: (duration) => set({ duration }),
  setSampleRate: (sampleRate) => set({ sampleRate }),
  setChaosMode: (chaosMode) => set({ chaosMode }),
  setChaosDeltaRad: (chaosDeltaRad) => set({ chaosDeltaRad }),

  setComparisonMode: (enabled) => {
    const cur = get();
    set({
      comparisonMode: enabled,
      comparisonParameters:
        enabled && !cur.comparisonParameters ? { ...cur.parameters } : cur.comparisonParameters,
    });
  },

  setComparisonParameter: (key, value) => {
    const cur = get();
    const base = cur.comparisonParameters || { ...cur.parameters };
    set({ comparisonParameters: { ...base, [key]: value } });
  },

  setExplanationLevel: (explanationLevel) => set({ explanationLevel }),
  setLastRecognition: (lastRecognition) => set({ lastRecognition }),

  loadExperimentPayload: (payload) => {
    const cur = get();
    const meta = getSystemMeta(payload.systemType);
    const catalogItem = cur.backendCatalog[payload.systemType];
    const defaults = {
      ...getDefaultParameters(payload.systemType),
      ...(catalogItem?.default_parameters || {}),
    };
    const mergedParams = { ...defaults, ...(payload.parameters || {}) };
    const sources = buildDefaultSources(mergedParams, "default");
    if (payload.parameterSources) {
      for (const [k, v] of Object.entries(payload.parameterSources)) {
        sources[k] = v;
      }
    } else if (payload.parameters) {
      for (const k of Object.keys(payload.parameters)) {
        sources[k] = "user";
      }
    }

    set({
      undoStack: [...cur.undoStack.slice(-24), makeSnapshot(cur)],
      redoStack: [],
      experimentId: payload.id ?? null,
      title: payload.title || `${meta.name} Experiment`,
      description: payload.description || "",
      notes: payload.notes || "",
      systemType: payload.systemType,
      parameters: mergedParams,
      parameterSources: sources,
      solver: {
        method: payload.solver?.method || catalogItem?.recommended_solver || meta.recommendedSolver,
        time_step: payload.solver?.time_step || catalogItem?.recommended_dt || meta.recommendedDt,
      },
      duration: payload.duration || catalogItem?.default_duration || meta.defaultDuration,
      chaosMode: Boolean(payload.chaosMode),
      comparisonMode: false,
      comparisonParameters: null,
      lastRecognition: payload.recognition ?? cur.lastRecognition,
      samples: [],
      secondarySamples: null,
      time: [],
      diagnostics: null,
      summary: {},
      currentIndex: 0,
      isPlaying: false,
      simError: null,
    });
  },

  applySimulationResult: (res) =>
    set({
      sessionId: res.session_id,
      time: res.time || [],
      samples: res.samples || [],
      secondarySamples: res.secondary_samples ?? null,
      divergence: res.divergence ?? null,
      lyapunovEstimate: res.lyapunov_estimate ?? null,
      summary: res.summary || {},
      diagnostics: res.diagnostics,
      isSimulating: false,
      simError: null,
      currentIndex: 0,
      isPlaying: true,
    }),

  setSecondarySamples: (secondarySamples) => set({ secondarySamples }),

  setSimulating: (isSimulating, simError = null) => set({ isSimulating, simError }),

  clearSimulation: () =>
    set({
      sessionId: null,
      time: [],
      samples: [],
      secondarySamples: null,
      divergence: null,
      lyapunovEstimate: null,
      summary: {},
      diagnostics: null,
      currentIndex: 0,
      isPlaying: false,
    }),

  setCurrentIndex: (idx) => {
    const len = get().samples.length;
    if (len === 0) return set({ currentIndex: 0 });
    set({ currentIndex: Math.max(0, Math.min(len - 1, Math.round(idx))) });
  },

  stepForward: () => {
    const cur = get();
    if (cur.samples.length === 0) return;
    set({ isPlaying: false, currentIndex: (cur.currentIndex + 1) % cur.samples.length });
  },

  setPlaying: (isPlaying) => set({ isPlaying }),
  togglePlaying: () => {
    const cur = get();
    if (cur.samples.length === 0) return;
    if (!cur.isPlaying && cur.currentIndex >= cur.samples.length - 1) {
      set({ currentIndex: 0, isPlaying: true });
    } else {
      set({ isPlaying: !cur.isPlaying });
    }
  },
  setPlaybackSpeed: (playbackSpeed) => set({ playbackSpeed }),
  setLoopPlayback: (loopPlayback) => set({ loopPlayback }),

  toggleOverlay: (key) => {
    const cur = get();
    set({ overlays: { ...cur.overlays, [key]: !cur.overlays[key] } });
  },

  undo: () => {
    const cur = get();
    if (cur.undoStack.length === 0) return;
    const prev = cur.undoStack[cur.undoStack.length - 1];
    set({
      undoStack: cur.undoStack.slice(0, -1),
      redoStack: [...cur.redoStack.slice(-24), makeSnapshot(cur)],
      systemType: prev.systemType,
      parameters: prev.parameters,
      parameterSources: prev.parameterSources,
      solver: prev.solver,
    });
  },

  redo: () => {
    const cur = get();
    if (cur.redoStack.length === 0) return;
    const next = cur.redoStack[cur.redoStack.length - 1];
    set({
      redoStack: cur.redoStack.slice(0, -1),
      undoStack: [...cur.undoStack.slice(-24), makeSnapshot(cur)],
      systemType: next.systemType,
      parameters: next.parameters,
      parameterSources: next.parameterSources,
      solver: next.solver,
    });
  },
}));
