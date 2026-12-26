"use client";

import { useEffect } from "react";
import { api } from "@/lib/api";
import { useLabStore } from "@/stores/useLabStore";
import type { SolverMethod, ThemeMode, VisualMode } from "@/types/paperphysics";

export function ThemeProvider({ children }: { children: React.ReactNode }) {
  const setTheme = useLabStore((s) => s.setTheme);
  const setVisualMode = useLabStore((s) => s.setVisualMode);
  const setDefaultSolver = useLabStore((s) => s.setDefaultSolver);
  const setHealth = useLabStore((s) => s.setHealth);
  const setBackendCatalog = useLabStore((s) => s.setBackendCatalog);

  useEffect(() => {
    try {
      const savedTheme = localStorage.getItem("pp_theme") as ThemeMode | null;
      setTheme(savedTheme === "light" ? "light" : "dark");

      const savedMode = localStorage.getItem("pp_visual_mode") as VisualMode | null;
      if (savedMode === "notebook" || savedMode === "laboratory") {
        setVisualMode(savedMode);
      }

      const savedSolver = localStorage.getItem("pp_default_solver") as SolverMethod | null;
      const savedDt = Number(localStorage.getItem("pp_default_dt"));
      if (savedSolver && Number.isFinite(savedDt) && savedDt > 0) {
        setDefaultSolver(savedSolver, savedDt);
      }
    } catch {
      setTheme("dark");
    }
  }, [setTheme, setVisualMode, setDefaultSolver]);

  useEffect(() => {
    let active = true;
    const probe = async () => {
      try {
        const health = await api.health();
        if (!active) return;
        setHealth(health, true);
        try {
          const catalog = await api.listSystems();
          if (active && catalog.length > 0) setBackendCatalog(catalog);
        } catch {
          // Optional metadata enhancement
        }
      } catch {
        if (!active) return;
        setHealth(null, false);
      }
    };
    probe();
    const timer = window.setInterval(probe, 20000);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, [setHealth, setBackendCatalog]);

  return <>{children}</>;
}
