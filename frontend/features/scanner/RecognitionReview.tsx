"use client";

import { useState } from "react";
import { useRouter } from "next/navigation";
import {
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  Ruler,
  ShieldAlert,
  Sparkles,
} from "lucide-react";
import { getDefaultParameters, getSystemMeta, SYSTEM_LIST } from "@/lib/systems";
import { useLabStore } from "@/stores/useLabStore";
import type { ActiveSystemType, ParameterSource, RecognizeResponse } from "@/types/paperphysics";

interface RecognitionReviewProps {
  recognition: RecognizeResponse;
  onReset?: () => void;
}

export function RecognitionReview({ recognition, onReset }: RecognitionReviewProps) {
  const router = useRouter();
  const loadExperimentPayload = useLabStore((s) => s.loadExperimentPayload);

  const initialType: ActiveSystemType =
    recognition.system_type !== "unknown" &&
    SYSTEM_LIST.some((s) => s.id === recognition.system_type)
      ? recognition.system_type
      : "simple_pendulum";

  const [selectedSystem, setSelectedSystem] = useState<ActiveSystemType>(initialType);
  const meta = getSystemMeta(selectedSystem);

  const [params, setParams] = useState<Record<string, number>>(() => ({
    ...getDefaultParameters(initialType),
    ...(recognition.parameters || {}),
  }));

  const [sources, setSources] = useState<Record<string, ParameterSource>>(() => {
    const out: Record<string, ParameterSource> = {};
    for (const p of meta.parameters) {
      out[p.key] = recognition.parameter_sources?.[p.key] || "default";
    }
    return out;
  });

  const handleSystemChange = (next: ActiveSystemType) => {
    setSelectedSystem(next);
    const nextMeta = getSystemMeta(next);
    const nextParams = { ...getDefaultParameters(next) };
    const nextSources: Record<string, ParameterSource> = {};
    for (const p of nextMeta.parameters) {
      if (typeof recognition.parameters?.[p.key] === "number" && next === recognition.system_type) {
        nextParams[p.key] = recognition.parameters[p.key];
        nextSources[p.key] = recognition.parameter_sources?.[p.key] || "detected";
      } else {
        nextSources[p.key] = "default";
      }
    }
    setParams(nextParams);
    setSources(nextSources);
  };

  const handleParamChange = (key: string, value: number) => {
    setParams((prev) => ({ ...prev, [key]: value }));
    setSources((prev) => ({ ...prev, [key]: "calibrated" }));
  };

  const handleLaunch = () => {
    loadExperimentPayload({
      title: `Scanned ${meta.name}`,
      description: `Recognized with ${(recognition.confidence * 100).toFixed(0)}% confidence.`,
      systemType: selectedSystem,
      parameters: params,
      parameterSources: sources,
      solver: { method: meta.recommendedSolver, time_step: meta.recommendedDt },
      duration: meta.defaultDuration,
      recognition,
    });
    router.push("/workspace?autorun=1");
  };

  const confPct = Math.round((recognition.confidence || 0) * 100);

  return (
    <div className="lab-panel p-5 space-y-5">
      {/* Header status */}
      <div className="flex flex-wrap items-start justify-between gap-3 border-b border-lab-border pb-4">
        <div className="space-y-1">
          <div className="flex items-center gap-2">
            {recognition.is_rejected ? (
              <span className="lab-badge border-lab-danger/40 bg-lab-danger/10 text-lab-danger">
                <ShieldAlert className="h-3 w-3" /> Rejected / Unrecognized
              </span>
            ) : recognition.ambiguous ? (
              <span className="lab-badge border-lab-gold/40 bg-lab-gold-soft text-lab-gold">
                <AlertTriangle className="h-3 w-3" /> Ambiguous Match
              </span>
            ) : (
              <span className="lab-badge border-lab-accent/40 bg-lab-accent-soft text-lab-accent">
                <CheckCircle2 className="h-3 w-3" /> Recognized
              </span>
            )}
            <span className="font-mono text-xs text-lab-muted">
              Confidence: <strong className="text-lab-text">{confPct}%</strong>
            </span>
          </div>
          <h3 className="text-lg font-semibold tracking-tight">
            {recognition.is_rejected
              ? "Please confirm or choose the physical system"
              : `${meta.name} detected`}
          </h3>
          {recognition.rejection_reason && (
            <p className="text-sm text-lab-gold">{recognition.rejection_reason}</p>
          )}
        </div>
        {onReset && (
          <button type="button" onClick={onReset} className="lab-btn-secondary text-xs">
            Scan Another
          </button>
        )}
      </div>

      {/* Warnings */}
      {recognition.warnings?.length > 0 && (
        <div className="rounded-lg border border-lab-gold/30 bg-lab-gold-soft p-3 text-xs text-lab-text space-y-1">
          <div className="flex items-center gap-1.5 font-semibold text-lab-gold">
            <AlertTriangle className="h-3.5 w-3.5" /> Review Notes
          </div>
          <ul className="list-disc pl-5 space-y-0.5 text-lab-muted">
            {recognition.warnings.map((w, i) => (
              <li key={i}>{w}</li>
            ))}
          </ul>
        </div>
      )}

      {/* Candidate interpretations */}
      {recognition.candidates?.length > 0 && (
        <div className="space-y-2">
          <div className="text-xs font-medium uppercase tracking-wider text-lab-muted">
            Candidate Interpretations
          </div>
          <div className="grid gap-2 sm:grid-cols-2">
            {recognition.candidates.slice(0, 4).map((cand, i) => {
              const isValid = SYSTEM_LIST.some((s) => s.id === cand.system_type);
              const candMeta = isValid ? getSystemMeta(cand.system_type) : null;
              const isActive = cand.system_type === selectedSystem;
              return (
                <button
                  key={`${cand.system_type}-${i}`}
                  type="button"
                  disabled={!isValid}
                  onClick={() => isValid && handleSystemChange(cand.system_type as ActiveSystemType)}
                  className={`rounded-lg border p-3 text-left transition ${
                    isActive
                      ? "border-lab-accent bg-lab-accent-soft"
                      : "border-lab-border bg-lab-secondary hover:border-lab-border-strong"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-sm font-medium text-lab-text">
                      {candMeta?.name || cand.system_type}
                    </span>
                    <span className="font-mono text-xs text-lab-accent">
                      {Math.round(cand.confidence * 100)}%
                    </span>
                  </div>
                  <p className="mt-1 text-xs text-lab-muted line-clamp-2">{cand.rationale}</p>
                  <div className="mt-2 h-1 w-full overflow-hidden rounded-full bg-lab-border">
                    <div
                      className="h-full rounded-full bg-lab-accent"
                      style={{ width: `${Math.min(100, Math.round(cand.confidence * 100))}%` }}
                    />
                  </div>
                </button>
              );
            })}
          </div>
        </div>
      )}

      {/* Objects & Graph summary */}
      {(recognition.objects?.length > 0 || recognition.graph?.nodes?.length > 0) && (
        <div className="grid gap-3 sm:grid-cols-2">
          <div className="rounded-lg border border-lab-border bg-lab-secondary p-3">
            <div className="text-[11px] font-medium uppercase tracking-wider text-lab-muted mb-2">
              Detected Semantic Objects ({recognition.objects?.length || 0})
            </div>
            <div className="flex flex-wrap gap-1.5">
              {(recognition.objects || []).slice(0, 12).map((obj) => (
                <span key={obj.id} className="lab-badge bg-lab-panel text-lab-text font-mono">
                  {obj.label || obj.type}
                </span>
              ))}
            </div>
          </div>
          <div className="rounded-lg border border-lab-border bg-lab-secondary p-3">
            <div className="text-[11px] font-medium uppercase tracking-wider text-lab-muted mb-2">
              Diagram Graph Relations ({recognition.graph?.edges?.length || 0})
            </div>
            <div className="space-y-1 font-mono text-[11px] text-lab-muted max-h-24 overflow-y-auto">
              {(recognition.graph?.edges || []).length === 0 ? (
                <span>{recognition.graph?.nodes?.length || 0} nodes extracted.</span>
              ) : (
                recognition.graph.edges.slice(0, 8).map((edge, idx) => (
                  <div key={idx}>
                    {edge.source} <span className="text-lab-accent">→ {edge.relation} →</span> {edge.target}
                  </div>
                ))
              )}
            </div>
          </div>
        </div>
      )}

      {/* Override & Scale Calibration */}
      <div className="space-y-3 border-t border-lab-border pt-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2 text-sm font-semibold">
            <Ruler className="h-4 w-4 text-lab-accent" />
            System Confirmation &amp; Calibration (SI Units)
          </div>
          <select
            aria-label="Override physical system"
            value={selectedSystem}
            onChange={(e) => handleSystemChange(e.target.value as ActiveSystemType)}
            className="lab-input w-auto min-w-[200px] py-1 text-xs"
          >
            {SYSTEM_LIST.map((s) => (
              <option key={s.id} value={s.id}>
                {s.name}
              </option>
            ))}
          </select>
        </div>

        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
          {meta.parameters.map((p) => {
            const src = sources[p.key] || "default";
            return (
              <div key={p.key} className="rounded-lg border border-lab-border bg-lab-secondary p-2.5 space-y-1.5">
                <div className="flex items-center justify-between gap-1">
                  <label className="text-xs font-medium text-lab-text truncate">{p.label}</label>
                  <span
                    className={`rounded px-1.5 py-0.5 font-mono text-[9px] uppercase ${
                      src === "calibrated"
                        ? "bg-lab-accent-soft text-lab-accent"
                        : src === "detected"
                          ? "bg-lab-blue-soft text-lab-blue"
                          : "bg-lab-panel text-lab-muted"
                    }`}
                  >
                    {src}
                  </span>
                </div>
                <div className="flex items-center gap-2">
                  <input
                    type="number"
                    step={p.step}
                    min={p.min}
                    max={p.max}
                    value={params[p.key] ?? p.defaultValue}
                    onChange={(e) => handleParamChange(p.key, parseFloat(e.target.value) || 0)}
                    className="lab-input font-mono text-xs py-1"
                  />
                  <span className="shrink-0 font-mono text-[11px] text-lab-muted">{p.unit}</span>
                </div>
              </div>
            );
          })}
        </div>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-3 pt-2">
        <span className="flex items-center gap-1.5 text-xs text-lab-muted">
          <Sparkles className="h-3.5 w-3.5 text-lab-accent" />
          Default values are explicitly labeled until you calibrate real-world dimensions.
        </span>
        <button type="button" onClick={handleLaunch} className="lab-btn-primary">
          Launch Simulation <ArrowRight className="h-4 w-4" />
        </button>
      </div>
    </div>
  );
}
