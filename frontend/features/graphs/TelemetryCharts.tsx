"use client";

import { useMemo, useState } from "react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { extractSample } from "@/lib/sampleExtractor";
import { formatNumber } from "@/lib/systems";
import type { ActiveSystemType, SimulationSample, ThemeMode } from "@/types/paperphysics";

interface TelemetryChartsProps {
  systemType: ActiveSystemType;
  parameters: Record<string, number>;
  samples: SimulationSample[];
  secondarySamples?: SimulationSample[] | null;
  divergence?: number[] | null;
  currentIndex: number;
  theme: ThemeMode;
}

type ChartTab = "position" | "velocity" | "energy" | "phase" | "divergence";

export function TelemetryCharts({
  systemType,
  parameters,
  samples,
  secondarySamples,
  divergence,
  currentIndex,
  theme,
}: TelemetryChartsProps) {
  const [tab, setTab] = useState<ChartTab>("energy");

  const { rows, posLabel, posUnit, velLabel, velUnit, hasDivergence } = useMemo(() => {
    const stride = Math.max(1, Math.floor(samples.length / 280));
    let pLabel = "Position";
    let pUnit = "m";
    let vLabel = "Velocity";
    let vUnit = "m/s";

    const data: Array<Record<string, number>> = [];
    for (let i = 0; i < samples.length; i += stride) {
      const s = extractSample(samples[i], systemType, parameters);
      if (i === 0) {
        pLabel = s.primaryPosLabel;
        pUnit = s.primaryPosUnit;
        vLabel = s.primaryVelLabel;
        vUnit = s.primaryVelUnit;
      }
      const row: Record<string, number> = {
        t: Number(s.t.toFixed(3)),
        pos: Number(s.primaryPosValue.toFixed(5)),
        vel: Number(s.primaryVelValue.toFixed(5)),
        ke: Number(s.kinetic.toFixed(5)),
        pe: Number(s.potential.toFixed(5)),
        etotal: Number(s.totalEnergy.toFixed(5)),
      };
      if (secondarySamples && secondarySamples[i]) {
        const sec = extractSample(secondarySamples[i], systemType, parameters);
        row.pos2 = Number(sec.primaryPosValue.toFixed(5));
        row.vel2 = Number(sec.primaryVelValue.toFixed(5));
      }
      if (divergence && typeof divergence[i] === "number" && Number.isFinite(divergence[i])) {
        row.div = Number(divergence[i].toFixed(6));
      }
      data.push(row);
    }

    return {
      rows: data,
      posLabel: pLabel,
      posUnit: pUnit,
      velLabel: vLabel,
      velUnit: vUnit,
      hasDivergence: Boolean(divergence && divergence.length > 0),
    };
  }, [samples, secondarySamples, divergence, systemType, parameters]);

  const currentT = samples[Math.min(currentIndex, Math.max(0, samples.length - 1))]?.t ?? 0;

  const gridColor = theme === "dark" ? "rgba(255,255,255,0.07)" : "rgba(15,23,42,0.08)";
  const tickColor = theme === "dark" ? "#94A3B8" : "#475569";
  const accent = theme === "dark" ? "#63E6BE" : "#0D9488";
  const blue = theme === "dark" ? "#60A5FA" : "#2563EB";
  const gold = theme === "dark" ? "#FBBF24" : "#D97706";
  const tooltipStyle = {
    backgroundColor: theme === "dark" ? "#151B24" : "#FFFFFF",
    borderColor: theme === "dark" ? "rgba(255,255,255,0.12)" : "rgba(15,23,42,0.15)",
    borderRadius: "8px",
    fontSize: "11px",
    fontFamily: "var(--font-mono), monospace",
    color: theme === "dark" ? "#F1F5F9" : "#0F172A",
  };

  if (samples.length === 0) {
    return (
      <div className="flex h-full min-h-[160px] items-center justify-center rounded-lg border border-dashed border-lab-border-strong text-xs text-lab-muted">
        Run the simulation to plot real backend telemetry.
      </div>
    );
  }

  return (
    <div className="flex h-full flex-col gap-2">
      <div className="flex flex-wrap items-center gap-1">
        {(
          [
            { id: "energy", label: "Energy (J)" },
            { id: "position", label: `${posLabel} (${posUnit})` },
            { id: "velocity", label: `${velLabel} (${velUnit})` },
            { id: "phase", label: "Phase Space" },
            ...(hasDivergence ? [{ id: "divergence", label: "Chaos Divergence" }] : []),
          ] as Array<{ id: ChartTab; label: string }>
        ).map((item) => (
          <button
            key={item.id}
            type="button"
            onClick={() => setTab(item.id)}
            className={`rounded-md px-2.5 py-1 font-mono text-[11px] transition ${
              tab === item.id
                ? "bg-lab-accent-soft text-lab-accent border border-lab-accent/30"
                : "text-lab-muted border border-transparent hover:bg-lab-elevated hover:text-lab-text"
            }`}
          >
            {item.label}
          </button>
        ))}
      </div>

      <div className="h-[190px] w-full min-w-0">
        <ResponsiveContainer width="100%" height="100%">
          {tab === "phase" ? (
            <ScatterChart margin={{ top: 8, right: 16, left: 4, bottom: 8 }}>
              <CartesianGrid stroke={gridColor} strokeDasharray="3 3" />
              <XAxis
                type="number"
                dataKey="pos"
                name={posLabel}
                unit={` ${posUnit}`}
                tick={{ fill: tickColor, fontSize: 10 }}
              />
              <YAxis
                type="number"
                dataKey="vel"
                name={velLabel}
                unit={` ${velUnit}`}
                tick={{ fill: tickColor, fontSize: 10 }}
                width={52}
              />
              <Tooltip contentStyle={tooltipStyle} formatter={(v) => formatNumber(Number(v), 3)} />
              <Scatter name="Trajectory" data={rows} fill={accent} line={{ stroke: accent, strokeWidth: 1.5 }} shape={() => <></>} />
            </ScatterChart>
          ) : (
            <LineChart data={rows} margin={{ top: 8, right: 16, left: 4, bottom: 4 }}>
              <CartesianGrid stroke={gridColor} strokeDasharray="3 3" />
              <XAxis
                dataKey="t"
                tick={{ fill: tickColor, fontSize: 10 }}
                tickFormatter={(v) => `${Number(v).toFixed(1)}s`}
              />
              <YAxis tick={{ fill: tickColor, fontSize: 10 }} width={54} tickFormatter={(v) => formatNumber(Number(v), 2)} />
              <Tooltip
                contentStyle={tooltipStyle}
                labelFormatter={(l) => `t = ${Number(l).toFixed(3)} s`}
                formatter={(v, name) => [formatNumber(Number(v), 4), String(name)]}
              />
              <Legend wrapperStyle={{ fontSize: "11px" }} />
              <ReferenceLine x={Number(currentT.toFixed(3))} stroke={gold} strokeDasharray="3 3" />

              {tab === "energy" ? (
                <Line type="monotone" dataKey="ke" name="Kinetic (J)" stroke={blue} dot={false} strokeWidth={1.8} isAnimationActive={false} />
              ) : null}
              {tab === "energy" ? (
                <Line type="monotone" dataKey="pe" name="Potential (J)" stroke={gold} dot={false} strokeWidth={1.8} isAnimationActive={false} />
              ) : null}
              {tab === "energy" ? (
                <Line type="monotone" dataKey="etotal" name="Total (J)" stroke={accent} dot={false} strokeWidth={2} isAnimationActive={false} />
              ) : null}

              {tab === "position" ? (
                <Line type="monotone" dataKey="pos" name={`${posLabel} (${posUnit})`} stroke={accent} dot={false} strokeWidth={2} isAnimationActive={false} />
              ) : null}
              {tab === "position" && secondarySamples ? (
                <Line type="monotone" dataKey="pos2" name="Comparison / Twin" stroke={gold} dot={false} strokeWidth={1.6} strokeDasharray="4 2" isAnimationActive={false} />
              ) : null}

              {tab === "velocity" ? (
                <Line type="monotone" dataKey="vel" name={`${velLabel} (${velUnit})`} stroke={blue} dot={false} strokeWidth={2} isAnimationActive={false} />
              ) : null}
              {tab === "velocity" && secondarySamples ? (
                <Line type="monotone" dataKey="vel2" name="Comparison / Twin" stroke={gold} dot={false} strokeWidth={1.6} strokeDasharray="4 2" isAnimationActive={false} />
              ) : null}

              {tab === "divergence" ? (
                <Line type="monotone" dataKey="div" name="|Δθ| (rad)" stroke={gold} dot={false} strokeWidth={2} isAnimationActive={false} />
              ) : null}
            </LineChart>
          )}
        </ResponsiveContainer>
      </div>
    </div>
  );
}
