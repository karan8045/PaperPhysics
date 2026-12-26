"use client";

import { useRouter } from "next/navigation";
import { ArrowRight, Layers } from "lucide-react";
import { MathFormula } from "@/components/MathFormula";
import { getDefaultParameters, SYSTEM_LIST } from "@/lib/systems";
import { useLabStore } from "@/stores/useLabStore";
import type { SystemMetadata, SystemPreset } from "@/lib/systems";

export default function LibraryPage() {
  const router = useRouter();
  const loadExperimentPayload = useLabStore((s) => s.loadExperimentPayload);

  const launchPreset = (sys: SystemMetadata, preset?: SystemPreset) => {
    loadExperimentPayload({
      title: preset ? preset.name : `${sys.name} Experiment`,
      description: preset ? preset.subtitle : sys.summary,
      systemType: sys.id,
      parameters: preset ? preset.parameters : getDefaultParameters(sys.id),
      solver: {
        method: preset?.solver || sys.recommendedSolver,
        time_step: preset?.timeStep || sys.recommendedDt,
      },
      duration: preset?.duration || sys.defaultDuration,
      chaosMode: preset?.chaosMode || false,
    });
    router.push("/workspace");
  };

  return (
    <div className="mx-auto max-w-[1400px] px-4 py-8 space-y-8">
      <div>
        <p className="font-mono text-xs uppercase tracking-widest text-lab-accent">
          Curated Mechanics Collection
        </p>
        <h1 className="mt-1 text-3xl font-semibold tracking-tight">Simulation Library</h1>
        <p className="mt-1 max-w-2xl text-sm text-lab-muted">
          Explore all eight classical mechanics models with calibrated SI presets demonstrating nonlinear period lengthening, resonance, deterministic chaos, friction regimes, and orbital conservation.
        </p>
      </div>

      <div className="grid gap-5 lg:grid-cols-2">
        {SYSTEM_LIST.map((sys) => (
          <div key={sys.id} className="lab-panel p-5 flex flex-col gap-4">
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div className="space-y-1">
                <div className="flex items-center gap-2">
                  <span className="lab-badge bg-lab-secondary font-mono text-[10px] text-lab-muted">
                    {sys.category}
                  </span>
                  <span className="font-mono text-[10px] text-lab-blue">
                    Default: {sys.recommendedSolver}
                  </span>
                </div>
                <h2 className="text-xl font-semibold tracking-tight">{sys.name}</h2>
              </div>
              <button
                type="button"
                onClick={() => launchPreset(sys)}
                className="lab-btn-primary text-xs py-1.5 px-3"
              >
                Open in Workspace <ArrowRight className="h-3.5 w-3.5" />
              </button>
            </div>

            <p className="text-sm text-lab-muted leading-relaxed">{sys.summary}</p>

            <div className="rounded-lg border border-lab-border bg-lab-bg/70 px-4 py-3 overflow-x-auto text-xs">
              <MathFormula latex={sys.governingLatex} display />
            </div>

            <div className="space-y-2">
              <div className="flex items-center gap-1.5 text-[11px] font-medium uppercase tracking-wider text-lab-muted">
                <Layers className="h-3.5 w-3.5 text-lab-accent" /> Presets
              </div>
              <div className="grid gap-2 sm:grid-cols-2">
                {sys.presets.map((preset) => (
                  <button
                    key={preset.id}
                    type="button"
                    onClick={() => launchPreset(sys, preset)}
                    className="rounded-lg border border-lab-border bg-lab-secondary p-3 text-left transition hover:border-lab-accent/50 hover:bg-lab-elevated"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-xs font-semibold text-lab-text">{preset.name}</span>
                      <ArrowRight className="h-3 w-3 text-lab-accent shrink-0" />
                    </div>
                    <p className="mt-1 text-[11px] text-lab-muted line-clamp-2">{preset.subtitle}</p>
                  </button>
                ))}
              </div>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
