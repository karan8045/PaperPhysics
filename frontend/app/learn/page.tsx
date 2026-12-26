"use client";

import Link from "next/link";
import { AlertTriangle, ArrowRight, BookOpen, Cpu, Flame } from "lucide-react";
import { MathFormula } from "@/components/MathFormula";
import { SOLVER_OPTIONS, SYSTEM_LIST } from "@/lib/systems";

export default function LearnPage() {
  return (
    <div className="mx-auto max-w-[1320px] px-4 py-8 space-y-10">
      <div>
        <p className="font-mono text-xs uppercase tracking-widest text-lab-accent">
          Interactive Physics Reference
        </p>
        <h1 className="mt-1 text-3xl font-semibold tracking-tight">Learning Centre</h1>
        <p className="mt-1 max-w-2xl text-sm text-lab-muted">
          Understand the physical modeling assumptions, numerical integration tradeoffs, deterministic chaos, and the real-world limits of hand-drawn diagram recognition.
        </p>
      </div>

      {/* Key Concepts */}
      <div className="grid gap-5 md:grid-cols-3">
        <div className="lab-panel p-5 space-y-2.5">
          <div className="flex items-center gap-2 text-lab-gold">
            <Flame className="h-4 w-4" />
            <h2 className="text-base font-semibold text-lab-text">Chaos vs Randomness</h2>
          </div>
          <p className="text-xs leading-relaxed text-lab-muted">
            A double pendulum obeys completely deterministic Lagrangian equations with zero noise. Yet two initial conditions separated by just <span className="font-mono text-lab-text">0.001 rad</span> diverge exponentially due to a positive Lyapunov exponent.
          </p>
          <Link href="/workspace?system=double_pendulum" className="inline-flex items-center gap-1 text-xs font-medium text-lab-accent hover:underline">
            Test Chaos Twin Mode <ArrowRight className="h-3.5 w-3.5" />
          </Link>
        </div>

        <div className="lab-panel p-5 space-y-2.5">
          <div className="flex items-center gap-2 text-lab-blue">
            <BookOpen className="h-4 w-4" />
            <h2 className="text-base font-semibold text-lab-text">Small-Angle Limits</h2>
          </div>
          <div className="py-1 text-xs">
            <MathFormula latex="\sin(\theta) \approx \theta \quad (\theta \lesssim 15^\circ)" />
          </div>
          <p className="text-xs leading-relaxed text-lab-muted">
            Textbook formulas replace <span className="font-mono">sin(θ)</span> with <span className="font-mono">θ</span> to yield a constant period. PaperPhysics always integrates the exact nonlinear equation so you can observe period lengthening at large swings.
          </p>
        </div>

        <div className="lab-panel p-5 space-y-2.5">
          <div className="flex items-center gap-2 text-lab-accent">
            <AlertTriangle className="h-4 w-4" />
            <h2 className="text-base font-semibold text-lab-text">Recognition Limitations</h2>
          </div>
          <p className="text-xs leading-relaxed text-lab-muted">
            Hand-drawn sketches lack true physical scale (meters), mass (kg), and friction coefficients. PaperPhysics always flags ambiguous drawings, avoids silently inventing physics, and asks you to calibrate real units before simulating.
          </p>
        </div>
      </div>

      {/* Numerical Solvers Table */}
      <section className="space-y-3">
        <div className="flex items-center gap-2">
          <Cpu className="h-5 w-5 text-lab-accent" />
          <h2 className="text-xl font-semibold tracking-tight">Numerical Solvers &amp; Energy Conservation</h2>
        </div>
        <div className="lab-panel overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-lab-border bg-lab-secondary font-mono text-[11px] uppercase text-lab-muted">
              <tr>
                <th className="px-4 py-3">Solver</th>
                <th className="px-4 py-3">Order</th>
                <th className="px-4 py-3">Symplectic</th>
                <th className="px-4 py-3">Adaptive</th>
                <th className="px-4 py-3">Scientific Behavior</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-lab-border">
              {SOLVER_OPTIONS.map((s) => (
                <tr key={s.id} className="hover:bg-lab-elevated/50">
                  <td className="px-4 py-3 font-medium text-lab-text">{s.name}</td>
                  <td className="px-4 py-3 font-mono text-lab-blue">{s.order}</td>
                  <td className="px-4 py-3 font-mono">
                    {s.symplectic ? (
                      <span className="text-lab-accent">Yes</span>
                    ) : (
                      <span className="text-lab-muted">No</span>
                    )}
                  </td>
                  <td className="px-4 py-3 font-mono">
                    {s.adaptive ? (
                      <span className="text-lab-gold">Yes</span>
                    ) : (
                      <span className="text-lab-muted">Fixed dt</span>
                    )}
                  </td>
                  <td className="px-4 py-3 text-lab-muted">{s.note}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* All 8 Systems Guide */}
      <section className="space-y-4">
        <h2 className="text-xl font-semibold tracking-tight">System Reference Guide</h2>
        <div className="grid gap-4 md:grid-cols-2">
          {SYSTEM_LIST.map((sys) => (
            <div key={sys.id} className="lab-panel p-5 space-y-3">
              <div className="flex items-start justify-between gap-2">
                <div>
                  <span className="font-mono text-[10px] uppercase text-lab-blue">{sys.category}</span>
                  <h3 className="text-base font-semibold">{sys.name}</h3>
                </div>
                <Link href={`/workspace?system=${sys.id}`} className="lab-btn-secondary py-1 px-2.5 text-[11px]">
                  Simulate <ArrowRight className="h-3 w-3" />
                </Link>
              </div>
              <p className="text-xs text-lab-muted leading-relaxed">{sys.summary}</p>
              <div className="rounded-lg border border-lab-border bg-lab-bg/70 px-3 py-2 text-xs overflow-x-auto">
                <MathFormula latex={sys.governingLatex} />
              </div>
              <div className="grid gap-3 sm:grid-cols-2 text-[11px]">
                <div>
                  <div className="font-semibold text-lab-text mb-1">Assumptions</div>
                  <ul className="list-disc pl-4 space-y-0.5 text-lab-muted">
                    {sys.assumptions.map((a, i) => (
                      <li key={i}>{a}</li>
                    ))}
                  </ul>
                </div>
                <div>
                  <div className="font-semibold text-lab-gold mb-1">Limitations</div>
                  <ul className="list-disc pl-4 space-y-0.5 text-lab-muted">
                    {sys.limitations.map((l, i) => (
                      <li key={i}>{l}</li>
                    ))}
                  </ul>
                </div>
              </div>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
