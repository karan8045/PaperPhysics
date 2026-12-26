import type { Config } from "tailwindcss";

const config: Config = {
  darkMode: "class",
  content: [
    "./app/**/*.{js,ts,jsx,tsx,mdx}",
    "./components/**/*.{js,ts,jsx,tsx,mdx}",
    "./features/**/*.{js,ts,jsx,tsx,mdx}",
    "./lib/**/*.{js,ts,jsx,tsx,mdx}",
  ],
  theme: {
    extend: {
      colors: {
        lab: {
          bg: "rgb(var(--pp-bg-rgb) / <alpha-value>)",
          secondary: "rgb(var(--pp-bg-secondary-rgb) / <alpha-value>)",
          panel: "rgb(var(--pp-panel-rgb) / <alpha-value>)",
          elevated: "rgb(var(--pp-elevated-rgb) / <alpha-value>)",
          border: "var(--pp-border)",
          "border-strong": "var(--pp-border-strong)",
          text: "rgb(var(--pp-text-rgb) / <alpha-value>)",
          muted: "rgb(var(--pp-muted-rgb) / <alpha-value>)",
          accent: "rgb(var(--pp-accent-rgb) / <alpha-value>)",
          "accent-soft": "var(--pp-accent-soft)",
          blue: "rgb(var(--pp-blue-rgb) / <alpha-value>)",
          "blue-soft": "var(--pp-blue-soft)",
          gold: "rgb(var(--pp-gold-rgb) / <alpha-value>)",
          "gold-soft": "var(--pp-gold-soft)",
          danger: "rgb(var(--pp-danger-rgb) / <alpha-value>)",
        },
      },
      fontFamily: {
        sans: ["var(--font-inter)", "Inter", "system-ui", "-apple-system", "sans-serif"],
        mono: ["var(--font-mono)", "JetBrains Mono", "ui-monospace", "SFMono-Regular", "monospace"],
      },
      boxShadow: {
        panel: "0 1px 0 0 rgba(255,255,255,0.03) inset, 0 12px 32px -12px rgba(0,0,0,0.45)",
        "panel-light": "0 1px 3px rgba(15,23,42,0.06), 0 8px 24px -12px rgba(15,23,42,0.08)",
        glow: "0 0 0 1px rgba(99,230,190,0.28), 0 0 24px -6px rgba(99,230,190,0.35)",
      },
    },
  },
  plugins: [],
};

export default config;
