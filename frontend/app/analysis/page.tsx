"use client";

import { useEffect, useState } from "react";
import {
  AlertTriangle,
  Bot,
  CheckCircle2,
  FlaskConical,
  Loader2,
  Send,
  Sigma,
  Sparkles,
  TrendingUp,
} from "lucide-react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { MathFormula } from "@/components/MathFormula";
import { api, ApiError } from "@/lib/api";
import { formatNumber, getDefaultParameters, getSystemMeta, SYSTEM_LIST } from "@/lib/systems";
import { useLabStore } from "@/stores/useLabStore";
import type {
  ActiveSystemType,
  DerivationResponse,
  EquationDiscoveryResponse,
  ExplanationLevel,
  ReversePhysicsResponse,
  TutorResponse,
} from "@/types/paperphysics";

type AnalysisTab = "derivation" | "reverse" | "discovery" | "tutor";

const SAMPLE_REVERSE_CSV = `0.00, 0.500
0.10, 0.480
0.20, 0.422
0.30, 0.330
0.40, 0.212
0.50, 0.078
0.60, -0.062
0.70, -0.197
0.80, -0.317
0.90, -0.412
1.00, -0.474
1.10, -0.499
1.20, -0.485
1.30, -0.433
1.40, -0.347
1.50, -0.233`;

const SAMPLE_DISCOVERY_CSV = `0.00, 1.000, 0.000
0.10, 0.980, -0.397
0.20, 0.921, -0.779
0.30, 0.825, -1.129
0.40, 0.697, -1.435
0.50, 0.540, -1.683
0.60, 0.362, -1.864
0.70, 0.170, -1.971
0.80, -0.029, -1.999
0.90, -0.227, -1.948
1.00, -0.416, -1.819
1.10, -0.588, -1.617
1.20, -0.737, -1.351
1.30, -0.857, -1.031
1.40, -0.942, -0.669`;

const QUICK_QUESTIONS = [
  "What is the physical meaning of the restoring force?",
  "How does changing gravity affect the period?",
  "Why does mechanical energy stay conserved here?",
  "When does the small-angle approximation break down?",
];

export default function AnalysisPage() {
  const storeSystem = useLabStore((s) => s.systemType);
  const storeParams = useLabStore((s) => s.parameters);
  const theme = useLabStore((s) => s.theme);

  const [tab, setTab] = useState<AnalysisTab>("derivation");
  const [systemType, setSystemType] = useState<ActiveSystemType>(storeSystem);
  const [params, setParams] = useState<Record<string, number>>(storeParams);
  const [level, setLevel] = useState<ExplanationLevel>("undergraduate");

  const [derivation, setDerivation] = useState<DerivationResponse | null>(null);
  const [derivLoading, setDerivLoading] = useState(false);
  const [derivError, setDerivError] = useState<string | null>(null);

  // Reverse physics
  const [revSystem, setRevSystem] = useState<"simple_pendulum" | "spring_mass" | "projectile" | "free_fall">("simple_pendulum");
  const [revInput, setRevInput] = useState(SAMPLE_REVERSE_CSV);
  const [revResult, setRevResult] = useState<ReversePhysicsResponse | null>(null);
  const [revLoading, setRevLoading] = useState(false);
  const [revError, setRevError] = useState<string | null>(null);

  // Equation discovery
  const [discInput, setDiscInput] = useState(SAMPLE_DISCOVERY_CSV);
  const [discResult, setDiscResult] = useState<EquationDiscoveryResponse | null>(null);
  const [discLoading, setDiscLoading] = useState(false);
  const [discError, setDiscError] = useState<string | null>(null);

  // Physics Tutor
  const [question, setQuestion] = useState("");
  const [tutorReply, setTutorReply] = useState<TutorResponse | null>(null);
  const [tutorLoading, setTutorLoading] = useState(false);
  const [tutorError, setTutorError] = useState<string | null>(null);

  const meta = getSystemMeta(systemType);

  useEffect(() => {
    let active = true;
    setDerivLoading(true);
    setDerivError(null);
    api
      .deriveEquations(systemType, params, level)
      .then((res) => {
        if (active) setDerivation(res);
      })
      .catch((err) => {
        if (active) setDerivError(err instanceof ApiError ? err.message : "Failed to load derivation.");
      })
      .finally(() => {
        if (active) setDerivLoading(false);
      });
    return () => {
      active = false;
    };
  }, [systemType, params, level]);

  const handleSystemChange = (next: ActiveSystemType) => {
    setSystemType(next);
    setParams(getDefaultParameters(next));
    setTutorReply(null);
  };

  const runReversePhysics = async () => {
    setRevLoading(true);
    setRevError(null);
    setRevResult(null);
    try {
      const rows = revInput
        .split(/\r?\n/)
        .map((l) => l.trim())
        .filter(Boolean)
        .map((l) => l.split(/[,\s]+/).map(Number))
        .filter((pair) => pair.length >= 2 && Number.isFinite(pair[0]) && Number.isFinite(pair[1]));
      if (rows.length < 4) {
        throw new Error("Provide at least 4 valid 'time, observation' rows.");
      }
      const res = await api.fitReversePhysics({
        system_type: revSystem,
        times: rows.map((r) => r[0]),
        observations: rows.map((r) => r[1]),
        known_parameters: revSystem === "simple_pendulum" ? { length: 1.0 } : {},
      });
      setRevResult(res);
    } catch (err) {
      setRevError(err instanceof Error ? err.message : "Curve fit failed.");
    } finally {
      setRevLoading(false);
    }
  };

  const runDiscovery = async () => {
    setDiscLoading(true);
    setDiscError(null);
    setDiscResult(null);
    try {
      const rows = discInput
        .split(/\r?\n/)
        .map((l) => l.trim())
        .filter(Boolean)
        .map((l) => l.split(/[,\s]+/).map(Number))
        .filter((r) => r.length >= 2 && Number.isFinite(r[0]) && Number.isFinite(r[1]));
      if (rows.length < 6) {
        throw new Error("Provide at least 6 valid 't, x[, v]' rows.");
      }
      const hasVel = rows.every((r) => r.length >= 3 && Number.isFinite(r[2]));
      const res = await api.discoverEquations({
        times: rows.map((r) => r[0]),
        positions: rows.map((r) => r[1]),
        velocities: hasVel ? rows.map((r) => r[2]) : null,
        poly_degree: 3,
        sparsity_threshold: 0.05,
      });
      setDiscResult(res);
    } catch (err) {
      setDiscError(err instanceof Error ? err.message : "Equation discovery failed.");
    } finally {
      setDiscLoading(false);
    }
  };

  const askTutor = async (qOverride?: string) => {
    const q = (qOverride ?? question).trim();
    if (!q) return;
    if (qOverride) setQuestion(qOverride);
    setTutorLoading(true);
    setTutorError(null);
    try {
      const res = await api.askTutor({
        system_type: systemType,
        parameters: params,
        question: q,
        level,
      });
      setTutorReply(res);
    } catch (err) {
      setTutorError(err instanceof ApiError ? err.message : "Tutor request failed.");
    } finally {
      setTutorLoading(false);
    }
  };

  const reverseChartData = (() => {
    if (!revResult) return [];
    const predicted = revResult.predicted_curve || revResult.predicted || [];
    const obs = revResult.observations || [];
    const ts = revResult.times || [];
    if (ts.length > 0) {
      return ts.map((t, i) => ({ t, obs: obs[i], pred: predicted[i] }));
    }
    const parsed = revInput
      .split(/\r?\n/)
      .map((l) => l.trim().split(/[,\s]+/).map(Number))
      .filter((r) => r.length >= 2 && Number.isFinite(r[0]) && Number.isFinite(r[1]));
    return parsed.map((r, i) => ({ t: r[0], obs: r[1], pred: predicted[i] }));
  })();

  const lagrangianLatex =
    typeof derivation?.lagrangian === "string"
      ? derivation.lagrangian
      : (derivation?.lagrangian as Record<string, unknown> | undefined)?.lagrangian_latex as string ||
        (derivation?.lagrangian as Record<string, unknown> | undefined)?.latex as string ||
        "";
  const matrixLatex =
    typeof derivation?.matrix_form === "string"
      ? derivation.matrix_form
      : (derivation?.matrix_form as Record<string, unknown> | undefined)?.equation_latex as string ||
        (derivation?.matrix_form as Record<string, unknown> | undefined)?.latex as string ||
        "";
  const avnSummary =
    typeof derivation?.analytical_vs_numerical === "string"
      ? derivation.analytical_vs_numerical
      : (derivation?.analytical_vs_numerical as Record<string, unknown> | undefined)?.summary as string || "";
  const avnExact =
    typeof derivation?.analytical_vs_numerical === "object" && derivation?.analytical_vs_numerical !== null
      ? String((derivation.analytical_vs_numerical as Record<string, unknown>).exact_method || "")
      : "";
  const dimValid =
    derivation?.dimensional_check && !Array.isArray(derivation.dimensional_check)
      ? derivation.dimensional_check.verified ?? derivation.dimensional_check.valid ?? derivation.dimensional_check.consistent ?? false
      : false;

  return (
    <div className="mx-auto max-w-[1360px] px-4 py-8 space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <p className="font-mono text-xs uppercase tracking-widest text-lab-accent">
            SymPy Symbolic &amp; Research Suite
          </p>
          <h1 className="mt-1 text-3xl font-semibold tracking-tight">Mathematical Analysis</h1>
          <p className="mt-1 text-sm text-lab-muted">
            Inspect 3-level symbolic derivations, Lagrangian mechanics, curve-fit experimental parameters, and ask the grounded physics tutor.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <select
            aria-label="Select system"
            value={systemType}
            onChange={(e) => handleSystemChange(e.target.value as ActiveSystemType)}
            className="lab-input w-auto text-xs font-medium"
          >
            {SYSTEM_LIST.map((s) => (
              <option key={s.id} value={s.id}>
                {s.name}
              </option>
            ))}
          </select>

          <div className="inline-flex rounded-lg border border-lab-border bg-lab-secondary p-0.5 text-xs">
            {(["beginner", "undergraduate", "advanced"] as ExplanationLevel[]).map((lv) => (
              <button
                key={lv}
                type="button"
                onClick={() => setLevel(lv)}
                className={`rounded-md px-3 py-1 capitalize transition ${
                  level === lv
                    ? "bg-lab-accent-soft text-lab-accent font-medium"
                    : "text-lab-muted hover:text-lab-text"
                }`}
              >
                {lv}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Tabs */}
      <div className="flex flex-wrap gap-2 border-b border-lab-border pb-3">
        {(
          [
            { id: "derivation", label: "Symbolic Derivation", icon: Sigma },
            { id: "reverse", label: "Reverse Physics Fit", icon: TrendingUp },
            { id: "discovery", label: "Equation Discovery (Exp.)", icon: FlaskConical },
            { id: "tutor", label: "Physics Tutor Q&A", icon: Bot },
          ] as const
        ).map(({ id, label, icon: Icon }) => (
          <button
            key={id}
            type="button"
            onClick={() => setTab(id)}
            className={`inline-flex items-center gap-2 rounded-lg px-3.5 py-2 text-sm font-medium transition ${
              tab === id
                ? "bg-lab-accent-soft text-lab-accent border border-lab-accent/30"
                : "text-lab-muted border border-transparent hover:bg-lab-elevated hover:text-lab-text"
            }`}
          >
            <Icon className="h-4 w-4" />
            {label}
          </button>
        ))}
      </div>

      {/* TAB 1: Symbolic Derivation */}
      {tab === "derivation" && (
        <div className="space-y-5">
          {derivLoading && (
            <div className="lab-panel p-8 flex items-center justify-center gap-2 text-sm text-lab-muted font-mono">
              <Loader2 className="h-4 w-4 animate-spin text-lab-accent" /> Computing SymPy derivation...
            </div>
          )}

          {derivError && (
            <div className="rounded-xl border border-lab-gold/40 bg-lab-gold-soft p-4 text-sm text-lab-gold flex items-start gap-2">
              <AlertTriangle className="h-4 w-4 mt-0.5 shrink-0" />
              <span>{derivError}</span>
            </div>
          )}

          {!derivLoading && (
            <>
              <div className="grid gap-5 lg:grid-cols-3">
                <div className="lg:col-span-2 lab-panel p-5 space-y-4">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <h2 className="text-base font-semibold">
                      {meta.name} — Governing Law ({level})
                    </h2>
                    <span
                      className={`lab-badge font-mono text-[10px] ${
                        dimValid
                          ? "border-lab-accent/40 bg-lab-accent-soft text-lab-accent"
                          : "border-lab-gold/40 bg-lab-gold-soft text-lab-gold"
                      }`}
                    >
                      <CheckCircle2 className="h-3 w-3" />
                      {dimValid ? "Dimensionally Consistent" : "Check Dimensions"}
                    </span>
                  </div>
                  <div className="rounded-lg border border-lab-border bg-lab-bg/70 p-4 overflow-x-auto">
                    <MathFormula latex={meta.governingLatex} display />
                  </div>

                  {/* Step-by-step derivation */}
                  <div className="space-y-3">
                    {(derivation?.steps || []).map((st, idx) => (
                      <div key={idx} className="rounded-lg border border-lab-border bg-lab-secondary p-4 space-y-1.5">
                        <div className="flex items-center gap-2">
                          <span className="font-mono text-xs text-lab-accent">
                            {String(st.step ?? idx + 1).padStart(2, "0")}
                          </span>
                          <span className="text-sm font-semibold text-lab-text">{st.title}</span>
                        </div>
                        {(st.explanation || st.detail) && (
                          <p className="text-xs leading-relaxed text-lab-muted">
                            {st.explanation || st.detail}
                          </p>
                        )}
                        {(st.latex || st.equation_latex) && (
                          <div className="pt-1 overflow-x-auto">
                            <MathFormula latex={st.latex || st.equation_latex || ""} display className="text-xs" />
                          </div>
                        )}
                      </div>
                    ))}
                  </div>
                </div>

                {/* Lagrangian, Matrix, Symbols */}
                <div className="space-y-4">
                  {lagrangianLatex && (
                    <div className="lab-panel p-4 space-y-2">
                      <h3 className="text-xs font-semibold uppercase tracking-wider text-lab-muted">
                        Lagrangian Formulation
                      </h3>
                      <div className="overflow-x-auto text-xs">
                        <MathFormula latex={lagrangianLatex} display />
                      </div>
                    </div>
                  )}

                  {matrixLatex && (
                    <div className="lab-panel p-4 space-y-2">
                      <h3 className="text-xs font-semibold uppercase tracking-wider text-lab-muted">
                        State-Space Form
                      </h3>
                      <div className="overflow-x-auto text-xs">
                        <MathFormula latex={matrixLatex} display />
                      </div>
                    </div>
                  )}

                  <div className="lab-panel p-4 space-y-2">
                    <h3 className="text-xs font-semibold uppercase tracking-wider text-lab-muted">
                      Active Parameters &amp; Units
                    </h3>
                    <div className="divide-y divide-lab-border font-mono text-xs">
                      {meta.parameters.map((p) => (
                        <div key={p.key} className="flex items-center justify-between py-1.5 gap-2">
                          <span className="text-lab-muted font-sans truncate">{p.label}</span>
                          <span className="text-lab-text shrink-0">
                            {formatNumber(params[p.key] ?? p.defaultValue, 3)}{" "}
                            <span className="text-lab-accent text-[10px]">{p.unit}</span>
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>

                  {avnSummary && (
                    <div className="lab-panel p-4 space-y-1.5">
                      <h3 className="text-xs font-semibold uppercase tracking-wider text-lab-blue">
                        Analytical vs Numerical
                      </h3>
                      <p className="text-xs leading-relaxed text-lab-muted">{avnSummary}</p>
                      {avnExact && (
                        <p className="text-[11px] leading-relaxed text-lab-accent/90 pt-1">{avnExact}</p>
                      )}
                    </div>
                  )}
                </div>
              </div>
            </>
          )}
        </div>
      )}

      {/* TAB 2: Reverse Physics */}
      {tab === "reverse" && (
        <div className="grid gap-6 lg:grid-cols-12">
          <div className="lg:col-span-5 lab-panel p-5 space-y-4">
            <div>
              <h2 className="text-base font-semibold">Reverse Physics Parameter Fitting</h2>
              <p className="mt-1 text-xs text-lab-muted">
                Paste experimental <code className="font-mono">time, value</code> pairs to infer physical constants via nonlinear least-squares fitting.
              </p>
            </div>
            <div className="space-y-2">
              <label className="text-xs font-medium text-lab-muted">Model Family</label>
              <select
                value={revSystem}
                onChange={(e) => setRevSystem(e.target.value as typeof revSystem)}
                className="lab-input text-xs"
              >
                <option value="simple_pendulum">Simple Pendulum (fit g, θ₀)</option>
                <option value="spring_mass">Spring–Mass (fit ω₀, x₀)</option>
                <option value="projectile">Projectile Trajectory</option>
                <option value="free_fall">Free Fall (fit g)</option>
              </select>
            </div>
            <div className="space-y-2">
              <div className="flex items-center justify-between text-xs">
                <label className="font-medium text-lab-muted">Observed Data (CSV)</label>
                <button
                  type="button"
                  onClick={() => setRevInput(SAMPLE_REVERSE_CSV)}
                  className="text-lab-accent hover:underline"
                >
                  Load Sample
                </button>
              </div>
              <textarea
                rows={10}
                value={revInput}
                onChange={(e) => setRevInput(e.target.value)}
                className="lab-input font-mono text-xs"
              />
            </div>
            <button type="button" onClick={runReversePhysics} disabled={revLoading} className="lab-btn-primary w-full">
              {revLoading ? <Loader2 className="h-4 w-4 animate-spin" /> : <TrendingUp className="h-4 w-4" />}
              Fit Parameters
            </button>
            {revError && <p className="text-xs text-lab-danger">{revError}</p>}
          </div>

          <div className="lg:col-span-7 lab-panel p-5 space-y-4">
            <h2 className="text-base font-semibold">Fit Results &amp; Residual Comparison</h2>
            {revResult ? (
              <>
                <div className="grid gap-3 sm:grid-cols-3 font-mono text-xs">
                  {Object.entries(revResult.fitted_parameters || {}).map(([k, v]) => (
                    <div key={k} className="rounded-lg border border-lab-border bg-lab-secondary p-3">
                      <div className="text-[10px] uppercase text-lab-muted">{k}</div>
                      <div className="mt-1 text-base text-lab-accent">{formatNumber(v, 4)}</div>
                      {revResult.uncertainties?.[k] !== undefined && (
                        <div className="text-[10px] text-lab-muted">± {formatNumber(revResult.uncertainties[k], 4)}</div>
                      )}
                    </div>
                  ))}
                  {typeof revResult.r_squared === "number" && (
                    <div className="rounded-lg border border-lab-border bg-lab-secondary p-3">
                      <div className="text-[10px] uppercase text-lab-muted">R² Goodness</div>
                      <div className="mt-1 text-base text-lab-blue">{formatNumber(revResult.r_squared, 5)}</div>
                    </div>
                  )}
                </div>

                {reverseChartData.length > 0 && (
                  <div className="h-[280px] w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={reverseChartData}>
                        <CartesianGrid stroke={theme === "dark" ? "rgba(255,255,255,0.08)" : "rgba(15,23,42,0.08)"} strokeDasharray="3 3" />
                        <XAxis dataKey="t" tick={{ fontSize: 10, fill: "#94A3B8" }} />
                        <YAxis tick={{ fontSize: 10, fill: "#94A3B8" }} />
                        <Tooltip />
                        <Legend wrapperStyle={{ fontSize: "11px" }} />
                        <Line type="monotone" dataKey="obs" name="Observed" stroke="#FBBF24" dot={{ r: 3 }} strokeWidth={1} />
                        <Line type="monotone" dataKey="pred" name="Fitted Model" stroke="#63E6BE" dot={false} strokeWidth={2} />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                )}
              </>
            ) : (
              <div className="flex h-[260px] items-center justify-center rounded-lg border border-dashed border-lab-border-strong text-xs text-lab-muted">
                Run a curve fit to inspect inferred parameters and observed-vs-predicted curves.
              </div>
            )}
          </div>
        </div>
      )}

      {/* TAB 3: Equation Discovery (Experimental) */}
      {tab === "discovery" && (
        <div className="grid gap-6 lg:grid-cols-12">
          <div className="lg:col-span-5 lab-panel p-5 space-y-4">
            <div className="space-y-1">
              <span className="lab-badge border-lab-gold/40 bg-lab-gold-soft text-lab-gold font-mono text-[10px]">
                Experimental · Sparse Regression (SINDy)
              </span>
              <h2 className="text-base font-semibold pt-1">Data-Driven Equation Discovery</h2>
              <p className="text-xs text-lab-muted">
                Provide <code className="font-mono">t, x, v</code> time series to discover candidate governing ODEs using sparse thresholding regression.
              </p>
            </div>
            <div className="space-y-2">
              <div className="flex justify-between text-xs">
                <label className="text-lab-muted font-medium">Time Series (t, x, v)</label>
                <button type="button" onClick={() => setDiscInput(SAMPLE_DISCOVERY_CSV)} className="text-lab-accent hover:underline">
                  Load Oscillator Sample
                </button>
              </div>
              <textarea
                rows={10}
                value={discInput}
                onChange={(e) => setDiscInput(e.target.value)}
                className="lab-input font-mono text-xs"
              />
            </div>
            <button type="button" onClick={runDiscovery} disabled={discLoading} className="lab-btn-primary w-full">
              {discLoading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Sparkles className="h-4 w-4" />}
              Discover Equations
            </button>
            {discError && <p className="text-xs text-lab-danger">{discError}</p>}
          </div>

          <div className="lg:col-span-7 lab-panel p-5 space-y-4">
            <h2 className="text-base font-semibold">Candidate Sparse ODEs</h2>
            {discResult ? (
              <div className="space-y-4">
                {(discResult.discovered_latex || discResult.discovered_equation) && (
                  <div className="rounded-lg border border-lab-accent/30 bg-lab-accent-soft p-4 space-y-2">
                    <div className="font-mono text-[10px] uppercase text-lab-accent">Top Discovered Equation</div>
                    {discResult.discovered_latex ? (
                      <MathFormula latex={discResult.discovered_latex} display />
                    ) : (
                      <code className="font-mono text-sm text-lab-text">{discResult.discovered_equation}</code>
                    )}
                    {typeof discResult.r_squared === "number" && (
                      <div className="font-mono text-xs text-lab-muted">R² = {formatNumber(discResult.r_squared, 5)}</div>
                    )}
                  </div>
                )}

                {discResult.candidates?.map((c, idx) => (
                  <div key={idx} className="rounded-lg border border-lab-border bg-lab-secondary p-3 space-y-1">
                    <div className="flex justify-between font-mono text-[11px]">
                      <span className="text-lab-blue">Candidate {idx + 1}</span>
                      <span className="text-lab-muted">
                        R²={formatNumber(c.r_squared, 4)} · complexity={c.complexity ?? "—"}
                      </span>
                    </div>
                    {c.latex ? (
                      <MathFormula latex={c.latex} display className="text-xs" />
                    ) : (
                      <code className="font-mono text-xs">{c.equation}</code>
                    )}
                  </div>
                ))}

                {discResult.warnings && discResult.warnings.length > 0 && (
                  <div className="rounded-lg border border-lab-gold/30 bg-lab-gold-soft p-3 text-xs text-lab-gold">
                    {discResult.warnings.join(" · ")}
                  </div>
                )}
              </div>
            ) : (
              <div className="flex h-[260px] items-center justify-center rounded-lg border border-dashed border-lab-border-strong text-xs text-lab-muted">
                Run analysis to inspect sparse polynomial candidate equations.
              </div>
            )}
          </div>
        </div>
      )}

      {/* TAB 4: Physics Tutor */}
      {tab === "tutor" && (
        <div className="lab-panel p-5 space-y-5 max-w-4xl">
          <div>
            <h2 className="text-base font-semibold">Grounded Physics Tutor — {meta.name}</h2>
            <p className="mt-1 text-xs text-lab-muted">
              Answers are deterministically grounded in the active SymPy equations and SI parameters (optionally enriched by local Ollama if installed).
            </p>
          </div>

          <div className="flex flex-wrap gap-2">
            {QUICK_QUESTIONS.map((qq) => (
              <button
                key={qq}
                type="button"
                onClick={() => askTutor(qq)}
                className="rounded-full border border-lab-border bg-lab-secondary px-3 py-1.5 text-xs text-lab-muted hover:border-lab-accent/50 hover:text-lab-text transition"
              >
                {qq}
              </button>
            ))}
          </div>

          <form
            onSubmit={(e) => {
              e.preventDefault();
              askTutor();
            }}
            className="flex gap-2"
          >
            <input
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              placeholder={`Ask about ${meta.name}...`}
              className="lab-input flex-1"
            />
            <button type="submit" disabled={tutorLoading || !question.trim()} className="lab-btn-primary">
              {tutorLoading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Send className="h-4 w-4" />}
              Ask
            </button>
          </form>

          {tutorError && <p className="text-xs text-lab-danger">{tutorError}</p>}

          {tutorReply && (
            <div className="rounded-xl border border-lab-border-strong bg-lab-secondary p-5 space-y-3">
              <div className="flex items-center justify-between text-xs font-mono text-lab-muted">
                <span className="flex items-center gap-1.5 text-lab-accent">
                  <Bot className="h-4 w-4" /> Grounded Response
                </span>
                <span>{tutorReply.ollama_used ? "SymPy + Local Ollama" : "Deterministic SymPy Engine"}</span>
              </div>
              <p className="whitespace-pre-line text-sm leading-relaxed text-lab-text">
                {tutorReply.answer}
              </p>
              {tutorReply.referenced_equations && tutorReply.referenced_equations.length > 0 && (
                <div className="border-t border-lab-border pt-3 space-y-2">
                  <div className="text-[11px] font-medium uppercase tracking-wider text-lab-muted">
                    Referenced Equations
                  </div>
                  <div className="flex flex-wrap gap-3">
                    {tutorReply.referenced_equations.map((eq, i) => {
                      const latex = typeof eq === "string" ? eq : eq.latex;
                      return (
                        <div key={i} className="rounded-lg border border-lab-border bg-lab-panel px-3 py-2 text-xs">
                          <MathFormula latex={latex} />
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
