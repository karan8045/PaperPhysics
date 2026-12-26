"use client";

import Link from "next/link";
import { motion } from "framer-motion";
import {
  Activity,
  ArrowRight,
  Camera,
  CheckCircle2,
  Cpu,
  PenTool,
  ShieldCheck,
  Sigma,
  Upload,
} from "lucide-react";
import { HeroPendulum } from "@/components/HeroPendulum";
import { MathFormula } from "@/components/MathFormula";
import { SYSTEM_LIST } from "@/lib/systems";

const STEPS = [
  {
    num: "01",
    title: "Draw",
    desc: "Sketch a pendulum, spring, incline, projectile, or pulley on plain paper — or directly in the canvas editor.",
    icon: PenTool,
  },
  {
    num: "02",
    title: "Scan",
    desc: "Local OpenCV preprocessing cleans lighting, extracts geometry, and maps components into a semantic diagram graph.",
    icon: Camera,
  },
  {
    num: "03",
    title: "Derive",
    desc: "SymPy generates exact governing ODEs, Lagrangians, units, and 3-level explanations calibrated to your parameters.",
    icon: Sigma,
  },
  {
    num: "04",
    title: "Simulate",
    desc: "Run authoritative RK4, Velocity Verlet, or adaptive RK45 solvers with synchronized energy and phase-space plots.",
    icon: Activity,
  },
];

export default function LandingPage() {
  return (
    <div className="lab-dot-grid min-h-[calc(100vh-3.5rem)]">
      {/* Hero */}
      <section className="mx-auto max-w-[1400px] px-4 pt-12 pb-16 lg:pt-20 lg:pb-24">
        <div className="grid items-center gap-12 lg:grid-cols-12">
          <motion.div
            initial={{ opacity: 0, y: 16 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.45 }}
            className="space-y-6 lg:col-span-6"
          >
            <div className="inline-flex items-center gap-2 rounded-full border border-lab-accent/30 bg-lab-accent-soft px-3 py-1 font-mono text-[11px] font-medium text-lab-accent">
              <span className="h-1.5 w-1.5 rounded-full bg-lab-accent" />
              Local-First Scientific Computing · Zero Cloud Required
            </div>

            <h1 className="text-4xl font-semibold tracking-tight text-lab-text sm:text-5xl lg:text-[3.4rem] lg:leading-[1.08]">
              Turn your drawings into{" "}
              <span className="text-lab-accent">physics.</span>
            </h1>

            <p className="max-w-xl text-base leading-relaxed text-lab-muted sm:text-lg">
              Sketch a physical system, capture it, and explore the mathematics behind its motion.
              Real OpenCV vision, SymPy derivations, and SciPy numerical solvers running strictly on your machine.
            </p>

            <div className="flex flex-wrap items-center gap-3 pt-1">
              <Link href="/scanner" className="lab-btn-primary px-5 py-2.5 text-sm">
                <Camera className="h-4 w-4" />
                Scan a Drawing
              </Link>
              <Link href="/upload" className="lab-btn-secondary px-5 py-2.5 text-sm">
                <Upload className="h-4 w-4" />
                Upload Image
              </Link>
              <Link
                href="/workspace"
                className="inline-flex items-center gap-2 rounded-lg px-4 py-2.5 text-sm font-medium text-lab-accent transition hover:bg-lab-accent-soft"
              >
                Try a Simulation
                <ArrowRight className="h-4 w-4" />
              </Link>
            </div>

            <div className="flex flex-wrap items-center gap-x-6 gap-y-2 pt-3 text-xs text-lab-muted">
              <span className="inline-flex items-center gap-1.5">
                <CheckCircle2 className="h-3.5 w-3.5 text-lab-accent" /> 8 Classical Mechanics Systems
              </span>
              <span className="inline-flex items-center gap-1.5">
                <Cpu className="h-3.5 w-3.5 text-lab-blue" /> 5 Numerical Integrators
              </span>
              <span className="inline-flex items-center gap-1.5">
                <ShieldCheck className="h-3.5 w-3.5 text-lab-gold" /> 100% Local &amp; Private
              </span>
            </div>
          </motion.div>

          <motion.div
            initial={{ opacity: 0, scale: 0.98 }}
            animate={{ opacity: 1, scale: 1 }}
            transition={{ duration: 0.5, delay: 0.08 }}
            className="lg:col-span-6"
          >
            <HeroPendulum />
          </motion.div>
        </div>
      </section>

      {/* 4-Step Workflow */}
      <section className="border-y border-lab-border bg-lab-secondary/50 py-14">
        <div className="mx-auto max-w-[1400px] px-4">
          <div className="mb-8 flex flex-wrap items-end justify-between gap-4">
            <div>
              <p className="font-mono text-xs uppercase tracking-widest text-lab-accent">
                Pipeline
              </p>
              <h2 className="mt-1 text-2xl font-semibold tracking-tight">
                From pencil sketch to live differential equations
              </h2>
            </div>
            <Link href="/editor" className="lab-btn-secondary text-xs">
              Open Interactive Diagram Editor <ArrowRight className="h-3.5 w-3.5" />
            </Link>
          </div>

          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            {STEPS.map((step) => {
              const Icon = step.icon;
              return (
                <div key={step.num} className="lab-panel p-5 flex flex-col gap-3">
                  <div className="flex items-center justify-between">
                    <span className="font-mono text-xs text-lab-accent">{step.num}</span>
                    <div className="rounded-lg border border-lab-border bg-lab-secondary p-2 text-lab-text">
                      <Icon className="h-4 w-4" />
                    </div>
                  </div>
                  <h3 className="text-base font-semibold">{step.title}</h3>
                  <p className="text-sm leading-relaxed text-lab-muted">{step.desc}</p>
                </div>
              );
            })}
          </div>
        </div>
      </section>

      {/* 8-System Showcase */}
      <section className="mx-auto max-w-[1400px] px-4 py-16">
        <div className="mb-8 flex flex-wrap items-end justify-between gap-4">
          <div>
            <p className="font-mono text-xs uppercase tracking-widest text-lab-blue">
              Authoritative Physics Engine
            </p>
            <h2 className="mt-1 text-2xl font-semibold tracking-tight">
              Eight physical systems, ready to explore
            </h2>
          </div>
          <Link href="/library" className="inline-flex items-center gap-1.5 text-sm font-medium text-lab-accent hover:underline">
            Browse full preset library <ArrowRight className="h-4 w-4" />
          </Link>
        </div>

        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {SYSTEM_LIST.map((sys) => (
            <Link
              key={sys.id}
              href={`/workspace?system=${sys.id}`}
              className="group lab-panel p-5 flex flex-col gap-3 transition hover:border-lab-accent/50 hover:bg-lab-elevated"
            >
              <div className="flex items-center justify-between gap-2">
                <span className="lab-badge bg-lab-secondary text-lab-muted font-mono text-[10px]">
                  {sys.category}
                </span>
                <ArrowRight className="h-3.5 w-3.5 text-lab-muted transition group-hover:translate-x-0.5 group-hover:text-lab-accent" />
              </div>
              <div>
                <h3 className="text-base font-semibold text-lab-text">{sys.name}</h3>
                <p className="mt-1 text-xs leading-relaxed text-lab-muted line-clamp-2">
                  {sys.summary}
                </p>
              </div>
              <div className="mt-auto rounded-lg border border-lab-border bg-lab-bg/70 px-3 py-2 text-xs text-lab-text overflow-x-auto">
                <MathFormula latex={sys.governingLatex} />
              </div>
            </Link>
          ))}
        </div>
      </section>

      {/* Footer */}
      <footer className="border-t border-lab-border bg-lab-secondary/40 py-8">
        <div className="mx-auto flex max-w-[1400px] flex-wrap items-center justify-between gap-4 px-4 text-xs text-lab-muted">
          <div>
            <span className="font-semibold text-lab-text">PaperPhysics</span> · Draw it. Scan it. Simulate it.
          </div>
          <div className="flex flex-wrap items-center gap-4">
            <Link href="/analysis" className="hover:text-lab-text">Math Analysis</Link>
            <Link href="/history" className="hover:text-lab-text">History</Link>
            <Link href="/learn" className="hover:text-lab-text">Learning Centre</Link>
            <Link href="/settings" className="hover:text-lab-text">Settings &amp; Privacy</Link>
          </div>
        </div>
      </footer>
    </div>
  );
}
