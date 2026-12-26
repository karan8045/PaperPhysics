"use client";

import katex from "katex";
import { useMemo } from "react";

interface MathFormulaProps {
  latex: string;
  display?: boolean;
  className?: string;
}

export function MathFormula({ latex, display = false, className = "" }: MathFormulaProps) {
  const html = useMemo(() => {
    try {
      return katex.renderToString(latex || "", {
        displayMode: display,
        throwOnError: false,
        strict: "ignore",
        trust: false,
      });
    } catch {
      return "";
    }
  }, [latex, display]);

  if (!html) {
    return <code className={`font-mono text-xs ${className}`}>{latex}</code>;
  }

  return (
    <span
      className={`${display ? "block overflow-x-auto" : "inline"} ${className}`}
      dangerouslySetInnerHTML={{ __html: html }}
    />
  );
}
