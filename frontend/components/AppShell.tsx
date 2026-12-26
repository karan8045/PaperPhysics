"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import {
  Activity,
  BookOpen,
  Camera,
  History,
  Layers,
  Menu,
  Moon,
  PenTool,
  Settings,
  Sigma,
  Sun,
  Upload,
  X,
} from "lucide-react";
import { useState } from "react";
import { useLabStore } from "@/stores/useLabStore";

const NAV_ITEMS = [
  { href: "/workspace", label: "Workspace", icon: Activity },
  { href: "/scanner", label: "Scanner", icon: Camera },
  { href: "/upload", label: "Upload", icon: Upload },
  { href: "/editor", label: "Editor", icon: PenTool },
  { href: "/library", label: "Library", icon: Layers },
  { href: "/analysis", label: "Analysis", icon: Sigma },
  { href: "/history", label: "History", icon: History },
  { href: "/learn", label: "Learn", icon: BookOpen },
  { href: "/settings", label: "Settings", icon: Settings },
];

export function PaperPhysicsLogo() {
  return (
    <svg width="24" height="24" viewBox="0 0 28 28" fill="none" aria-hidden="true">
      <rect
        x="1.5"
        y="1.5"
        width="25"
        height="25"
        rx="7"
        className="stroke-lab-border-strong fill-lab-secondary"
        strokeWidth="1.2"
      />
      <line x1="7" y1="6.5" x2="21" y2="6.5" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" className="text-lab-muted" />
      <line x1="14" y1="6.5" x2="19.5" y2="18.5" stroke="var(--pp-accent)" strokeWidth="1.8" strokeLinecap="round" />
      <circle cx="14" cy="6.5" r="1.8" fill="var(--pp-text)" />
      <circle cx="19.5" cy="18.5" r="3.4" fill="var(--pp-accent)" />
      <path
        d="M8 17 A 10 10 0 0 0 18.5 21.5"
        stroke="var(--pp-blue)"
        strokeWidth="1.3"
        strokeDasharray="2 2"
        strokeLinecap="round"
        fill="none"
      />
    </svg>
  );
}

export function AppShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const theme = useLabStore((s) => s.theme);
  const toggleTheme = useLabStore((s) => s.toggleTheme);
  const backendOnline = useLabStore((s) => s.backendOnline);
  const [mobileOpen, setMobileOpen] = useState(false);

  const isWorkspace = pathname === "/workspace";

  return (
    <div className="min-h-screen flex flex-col bg-lab-bg text-lab-text">
      <header className="sticky top-0 z-40 h-14 border-b border-lab-border bg-lab-bg/85 backdrop-blur-md">
        <div className="mx-auto flex h-full max-w-[1680px] items-center justify-between gap-4 px-4">
          <Link
            href="/"
            className="flex shrink-0 items-center gap-2.5 text-sm font-semibold tracking-tight text-lab-text"
          >
            <PaperPhysicsLogo />
            <span>
              Paper<span className="text-lab-accent">Physics</span>
            </span>
          </Link>

          <nav className="hidden lg:flex items-center gap-0.5" aria-label="Primary navigation">
            {NAV_ITEMS.map(({ href, label, icon: Icon }) => {
              const active = pathname === href || pathname.startsWith(`${href}/`);
              return (
                <Link
                  key={href}
                  href={href}
                  className={`flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-[13px] font-medium transition ${
                    active
                      ? "bg-lab-accent-soft text-lab-accent"
                      : "text-lab-muted hover:bg-lab-elevated hover:text-lab-text"
                  }`}
                >
                  <Icon className="h-3.5 w-3.5" />
                  <span>{label}</span>
                </Link>
              );
            })}
          </nav>

          <div className="flex shrink-0 items-center gap-2">
            <Link
              href="/settings"
              title={
                backendOnline === true
                  ? "Local physics backend connected"
                  : backendOnline === false
                    ? "Local physics backend offline"
                    : "Checking backend status"
              }
              className="hidden sm:inline-flex items-center gap-1.5 rounded-full border border-lab-border bg-lab-secondary px-2.5 py-1 font-mono text-[11px] text-lab-muted hover:text-lab-text transition"
            >
              <span
                className={`h-2 w-2 rounded-full ${
                  backendOnline === true
                    ? "bg-lab-accent shadow-[0_0_8px_var(--pp-accent)]"
                    : backendOnline === false
                      ? "bg-lab-gold"
                      : "bg-lab-muted animate-pulse"
                }`}
              />
              <span>{backendOnline === true ? "Engine Ready" : backendOnline === false ? "Offline" : "Connecting"}</span>
            </Link>

            <button
              type="button"
              onClick={toggleTheme}
              aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} mode`}
              className="inline-flex h-8 w-8 items-center justify-center rounded-lg border border-lab-border bg-lab-secondary text-lab-muted transition hover:text-lab-text hover:bg-lab-elevated"
            >
              {theme === "dark" ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
            </button>

            <button
              type="button"
              onClick={() => setMobileOpen((v) => !v)}
              aria-label="Toggle navigation menu"
              className="inline-flex lg:hidden h-8 w-8 items-center justify-center rounded-lg border border-lab-border bg-lab-secondary text-lab-muted hover:text-lab-text"
            >
              {mobileOpen ? <X className="h-4 w-4" /> : <Menu className="h-4 w-4" />}
            </button>
          </div>
        </div>

        {mobileOpen && (
          <div className="lg:hidden border-b border-lab-border bg-lab-panel px-4 py-3 shadow-panel">
            <div className="grid grid-cols-2 gap-1.5 sm:grid-cols-3">
              {NAV_ITEMS.map(({ href, label, icon: Icon }) => {
                const active = pathname === href;
                return (
                  <Link
                    key={href}
                    href={href}
                    onClick={() => setMobileOpen(false)}
                    className={`flex items-center gap-2 rounded-lg px-3 py-2 text-sm font-medium ${
                      active
                        ? "bg-lab-accent-soft text-lab-accent"
                        : "text-lab-muted hover:bg-lab-elevated hover:text-lab-text"
                    }`}
                  >
                    <Icon className="h-4 w-4" />
                    <span>{label}</span>
                  </Link>
                );
              })}
            </div>
          </div>
        )}
      </header>

      <main className={isWorkspace ? "flex-1 flex flex-col min-h-0" : "flex-1"}>
        {children}
      </main>
    </div>
  );
}
