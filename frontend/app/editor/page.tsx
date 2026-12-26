"use client";

import { useEffect, useRef, useState } from "react";
import {
  ArrowRight,
  ArrowUpRight,
  Circle,
  Download,
  Eraser,
  Grid3X3,
  Loader2,
  Minus,
  MousePointer2,
  Pencil,
  Pin,
  Redo2,
  Square,
  Trash2,
  Triangle,
  Undo2,
  Waves,
} from "lucide-react";
import { RecognitionReview } from "@/features/scanner/RecognitionReview";
import { api, ApiError } from "@/lib/api";
import type { RecognizeResponse } from "@/types/paperphysics";

type Tool =
  | "select"
  | "pencil"
  | "string"
  | "rod"
  | "circle"
  | "rect"
  | "triangle"
  | "spring"
  | "pivot"
  | "arrow"
  | "ground"
  | "eraser";

interface EditorShape {
  id: string;
  tool: Exclude<Tool, "select" | "eraser">;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  points?: Array<{ x: number; y: number }>;
}

const TOOLS: Array<{ id: Tool; label: string; icon: React.ComponentType<{ className?: string }> }> = [
  { id: "select", label: "Select", icon: MousePointer2 },
  { id: "pencil", label: "Pencil", icon: Pencil },
  { id: "string", label: "String", icon: Minus },
  { id: "rod", label: "Rigid Rod", icon: Minus },
  { id: "circle", label: "Mass (○)", icon: Circle },
  { id: "rect", label: "Block (□)", icon: Square },
  { id: "triangle", label: "Ramp (△)", icon: Triangle },
  { id: "spring", label: "Spring", icon: Waves },
  { id: "pivot", label: "Pivot", icon: Pin },
  { id: "arrow", label: "Force Arrow", icon: ArrowUpRight },
  { id: "ground", label: "Ground", icon: Minus },
  { id: "eraser", label: "Eraser", icon: Eraser },
];

function drawShape(ctx: CanvasRenderingContext2D, s: EditorShape, selected: boolean, exportMode = false) {
  ctx.save();
  ctx.strokeStyle = exportMode ? "#111827" : selected ? "#63E6BE" : "#E2E8F0";
  ctx.fillStyle = exportMode ? "#111827" : selected ? "#63E6BE" : "#E2E8F0";
  ctx.lineWidth = s.tool === "rod" ? 4.5 : s.tool === "ground" ? 4 : 3.2;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";

  if (s.tool === "pencil" && s.points && s.points.length > 1) {
    ctx.beginPath();
    ctx.moveTo(s.points[0].x, s.points[0].y);
    for (let i = 1; i < s.points.length; i++) ctx.lineTo(s.points[i].x, s.points[i].y);
    ctx.stroke();
  } else if (s.tool === "string" || s.tool === "rod") {
    if (s.tool === "string" && !exportMode) ctx.setLineDash([6, 4]);
    ctx.beginPath();
    ctx.moveTo(s.x1, s.y1);
    ctx.lineTo(s.x2, s.y2);
    ctx.stroke();
  } else if (s.tool === "circle") {
    const r = Math.max(12, Math.hypot(s.x2 - s.x1, s.y2 - s.y1));
    ctx.beginPath();
    ctx.arc(s.x1, s.y1, r, 0, Math.PI * 2);
    ctx.stroke();
  } else if (s.tool === "rect") {
    ctx.strokeRect(
      Math.min(s.x1, s.x2),
      Math.min(s.y1, s.y2),
      Math.abs(s.x2 - s.x1),
      Math.abs(s.y2 - s.y1)
    );
  } else if (s.tool === "triangle") {
    ctx.beginPath();
    ctx.moveTo(s.x1, s.y2);
    ctx.lineTo(s.x2, s.y2);
    ctx.lineTo(s.x1, s.y1);
    ctx.closePath();
    ctx.stroke();
  } else if (s.tool === "spring") {
    const dx = s.x2 - s.x1;
    const dy = s.y2 - s.y1;
    const len = Math.hypot(dx, dy) || 1;
    const ux = dx / len;
    const uy = dy / len;
    const nx = -uy;
    const ny = ux;
    const coils = Math.max(5, Math.floor(len / 28));
    const segs = coils * 2;
    const lead = Math.min(24, len * 0.14);
    const body = Math.max(10, len - 2 * lead);
    ctx.beginPath();
    ctx.moveTo(s.x1, s.y1);
    ctx.lineTo(s.x1 + ux * lead, s.y1 + uy * lead);
    for (let i = 1; i < segs; i++) {
      const along = lead + (body * i) / segs;
      const sign = i % 2 === 1 ? 1 : -1;
      ctx.lineTo(s.x1 + ux * along + nx * sign * 18, s.y1 + uy * along + ny * sign * 18);
    }
    ctx.lineTo(s.x2 - ux * lead, s.y2 - uy * lead);
    ctx.lineTo(s.x2, s.y2);
    ctx.stroke();
  } else if (s.tool === "pivot") {
    ctx.beginPath();
    ctx.arc(s.x1, s.y1, 7, 0, Math.PI * 2);
    ctx.fill();
  } else if (s.tool === "arrow") {
    const ang = Math.atan2(s.y2 - s.y1, s.x2 - s.x1);
    ctx.beginPath();
    ctx.moveTo(s.x1, s.y1);
    ctx.lineTo(s.x2, s.y2);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(s.x2, s.y2);
    ctx.lineTo(s.x2 - 14 * Math.cos(ang - 0.4), s.y2 - 14 * Math.sin(ang - 0.4));
    ctx.lineTo(s.x2 - 14 * Math.cos(ang + 0.4), s.y2 - 14 * Math.sin(ang + 0.4));
    ctx.closePath();
    ctx.fill();
  } else if (s.tool === "ground") {
    ctx.beginPath();
    ctx.moveTo(s.x1, s.y1);
    ctx.lineTo(s.x2, s.y2);
    ctx.stroke();
    const dx = s.x2 - s.x1;
    const dy = s.y2 - s.y1;
    const len = Math.hypot(dx, dy) || 1;
    const ux = dx / len;
    const uy = dy / len;
    ctx.lineWidth = 2;
    for (let d = 8; d < len; d += 18) {
      const px = s.x1 + ux * d;
      const py = s.y1 + uy * d;
      ctx.beginPath();
      ctx.moveTo(px, py);
      ctx.lineTo(px - ux * 8 - uy * 12, py - uy * 8 + ux * 12);
      ctx.stroke();
    }
  }
  ctx.restore();
}

function shapeDistance(s: EditorShape, x: number, y: number): number {
  if (s.tool === "pivot") return Math.hypot(x - s.x1, y - s.y1);
  if (s.tool === "circle") return Math.abs(Math.hypot(x - s.x1, y - s.y1) - Math.max(12, Math.hypot(s.x2 - s.x1, s.y2 - s.y1)));
  if (s.tool === "pencil" && s.points) {
    let min = Infinity;
    for (const p of s.points) min = Math.min(min, Math.hypot(x - p.x, y - p.y));
    return min;
  }
  const cx = (s.x1 + s.x2) / 2;
  const cy = (s.y1 + s.y2) / 2;
  return Math.min(
    Math.hypot(x - s.x1, y - s.y1),
    Math.hypot(x - s.x2, y - s.y2),
    Math.hypot(x - cx, y - cy)
  );
}

const STARTERS: Record<string, EditorShape[]> = {
  pendulum: [
    { id: "g1", tool: "ground", x1: 280, y1: 90, x2: 520, y2: 90 },
    { id: "p1", tool: "pivot", x1: 400, y1: 90, x2: 400, y2: 90 },
    { id: "r1", tool: "rod", x1: 400, y1: 90, x2: 520, y2: 310 },
    { id: "c1", tool: "circle", x1: 530, y1: 332, x2: 558, y2: 332 },
  ],
  spring: [
    { id: "g1", tool: "ground", x1: 120, y1: 310, x2: 650, y2: 310 },
    { id: "w1", tool: "rod", x1: 140, y1: 150, x2: 140, y2: 310 },
    { id: "s1", tool: "spring", x1: 140, y1: 260, x2: 460, y2: 260 },
    { id: "b1", tool: "rect", x1: 460, y1: 210, x2: 560, y2: 310 },
  ],
  incline: [
    { id: "t1", tool: "triangle", x1: 160, y1: 160, x2: 620, y2: 380 },
    { id: "b1", tool: "rect", x1: 320, y1: 210, x2: 390, y2: 265 },
    { id: "a1", tool: "arrow", x1: 355, y1: 238, x2: 425, y2: 272 },
  ],
};

export default function EditorPage() {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [tool, setTool] = useState<Tool>("rod");
  const [snap, setSnap] = useState(true);
  const [shapes, setShapes] = useState<EditorShape[]>(STARTERS.pendulum);
  const [draft, setDraft] = useState<EditorShape | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [undoStack, setUndoStack] = useState<EditorShape[][]>([]);
  const [redoStack, setRedoStack] = useState<EditorShape[][]>([]);

  const [processing, setProcessing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [recognition, setRecognition] = useState<RecognizeResponse | null>(null);

  const pushHistory = (prev: EditorShape[]) => {
    setUndoStack((st) => [...st.slice(-24), prev]);
    setRedoStack([]);
  };

  const snapVal = (v: number) => (snap ? Math.round(v / 20) * 20 : v);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    ctx.fillStyle = "#0B0F16";
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    // Grid
    ctx.strokeStyle = snap ? "rgba(148,163,184,0.12)" : "rgba(148,163,184,0.05)";
    ctx.lineWidth = 1;
    for (let x = 0; x <= canvas.width; x += 20) {
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, canvas.height);
      ctx.stroke();
    }
    for (let y = 0; y <= canvas.height; y += 20) {
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(canvas.width, y);
      ctx.stroke();
    }

    for (const s of shapes) drawShape(ctx, s, s.id === selectedId, false);
    if (draft) drawShape(ctx, draft, true, false);
  }, [shapes, draft, selectedId, snap]);

  const getCoords = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const sx = e.currentTarget.width / rect.width;
    const sy = e.currentTarget.height / rect.height;
    return {
      x: snapVal((e.clientX - rect.left) * sx),
      y: snapVal((e.clientY - rect.top) * sy),
    };
  };

  const onPointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const { x, y } = getCoords(e);
    if (tool === "select") {
      const hit = shapes.find((s) => shapeDistance(s, x, y) < 28);
      setSelectedId(hit ? hit.id : null);
      return;
    }
    if (tool === "eraser") {
      const hit = shapes.find((s) => shapeDistance(s, x, y) < 28);
      if (hit) {
        pushHistory(shapes);
        setShapes((prev) => prev.filter((s) => s.id !== hit.id));
        if (selectedId === hit.id) setSelectedId(null);
      }
      return;
    }
    if (tool === "pivot") {
      pushHistory(shapes);
      setShapes((prev) => [
        ...prev,
        { id: `sh-${Date.now()}`, tool: "pivot", x1: x, y1: y, x2: x, y2: y },
      ]);
      return;
    }
    setDraft({
      id: `sh-${Date.now()}`,
      tool,
      x1: x,
      y1: y,
      x2: x,
      y2: y,
      points: tool === "pencil" ? [{ x, y }] : undefined,
    });
    e.currentTarget.setPointerCapture(e.pointerId);
  };

  const onPointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!draft) return;
    const { x, y } = getCoords(e);
    if (draft.tool === "pencil") {
      setDraft({ ...draft, x2: x, y2: y, points: [...(draft.points || []), { x, y }] });
    } else {
      setDraft({ ...draft, x2: x, y2: y });
    }
  };

  const onPointerUp = () => {
    if (!draft) return;
    pushHistory(shapes);
    setShapes((prev) => [...prev, draft]);
    setDraft(null);
  };

  const exportCleanPng = (): Promise<Blob> => {
    const off = document.createElement("canvas");
    off.width = 800;
    off.height = 500;
    const ctx = off.getContext("2d")!;
    ctx.fillStyle = "#FFFFFF";
    ctx.fillRect(0, 0, off.width, off.height);
    for (const s of shapes) drawShape(ctx, s, false, true);
    return new Promise((resolve, reject) => {
      off.toBlob((b) => (b ? resolve(b) : reject(new Error("Export failed"))), "image/png");
    });
  };

  const handleExportPng = async () => {
    const blob = await exportCleanPng();
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "paperphysics-sketch.png";
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1500);
  };

  const handleRecognize = async () => {
    if (shapes.length === 0) {
      setError("Draw at least one shape before running recognition.");
      return;
    }
    setProcessing(true);
    setError(null);
    setRecognition(null);
    try {
      const blob = await exportCleanPng();
      const scan = await api.scanImage(blob, { filename: "editor-diagram.png" });
      const rec = await api.recognize({
        primitives: scan.primitives || [],
        image_size: scan.corrected_size || [800, 500],
        is_blank: scan.is_blank,
      });
      setRecognition(rec);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Could not recognize diagram.");
    } finally {
      setProcessing(false);
    }
  };

  const handleUndo = () => {
    if (undoStack.length === 0) return;
    const prev = undoStack[undoStack.length - 1];
    setRedoStack((r) => [...r, shapes]);
    setUndoStack((u) => u.slice(0, -1));
    setShapes(prev);
  };

  const handleRedo = () => {
    if (redoStack.length === 0) return;
    const next = redoStack[redoStack.length - 1];
    setUndoStack((u) => [...u, shapes]);
    setRedoStack((r) => r.slice(0, -1));
    setShapes(next);
  };

  return (
    <div className="mx-auto max-w-[1400px] px-4 py-8 space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <p className="font-mono text-xs uppercase tracking-widest text-lab-accent">
            Built-in Sketch Studio
          </p>
          <h1 className="mt-1 text-3xl font-semibold tracking-tight">Interactive Diagram Editor</h1>
          <p className="mt-1 text-sm text-lab-muted">
            Compose clean mechanical schematics with snap-to-grid primitives, then run live recognition to launch a simulation.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button type="button" onClick={handleExportPng} className="lab-btn-secondary text-xs">
            <Download className="h-3.5 w-3.5" /> Export PNG
          </button>
          <button type="button" onClick={handleRecognize} disabled={processing} className="lab-btn-primary text-xs">
            {processing ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <ArrowRight className="h-3.5 w-3.5" />}
            Recognize &amp; Simulate
          </button>
        </div>
      </div>

      {/* Toolbar */}
      <div className="lab-panel p-2 flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-1">
          {TOOLS.map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              type="button"
              onClick={() => setTool(id)}
              className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-medium transition ${
                tool === id
                  ? "bg-lab-accent-soft text-lab-accent border border-lab-accent/30"
                  : "text-lab-muted border border-transparent hover:bg-lab-elevated hover:text-lab-text"
              }`}
            >
              <Icon className="h-3.5 w-3.5" />
              <span className="hidden sm:inline">{label}</span>
            </button>
          ))}
        </div>

        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => setSnap((v) => !v)}
            className={`lab-btn-ghost text-xs ${snap ? "text-lab-accent bg-lab-accent-soft" : ""}`}
            title="Toggle Grid Snap"
          >
            <Grid3X3 className="h-3.5 w-3.5" /> Snap
          </button>
          <button type="button" onClick={handleUndo} disabled={undoStack.length === 0} className="lab-btn-ghost p-1.5" title="Undo">
            <Undo2 className="h-4 w-4" />
          </button>
          <button type="button" onClick={handleRedo} disabled={redoStack.length === 0} className="lab-btn-ghost p-1.5" title="Redo">
            <Redo2 className="h-4 w-4" />
          </button>
          {selectedId && (
            <button
              type="button"
              onClick={() => {
                pushHistory(shapes);
                setShapes((p) => p.filter((s) => s.id !== selectedId));
                setSelectedId(null);
              }}
              className="lab-btn-ghost text-xs text-lab-danger"
            >
              Delete Selected
            </button>
          )}
          <button
            type="button"
            onClick={() => {
              pushHistory(shapes);
              setShapes([]);
              setSelectedId(null);
              setRecognition(null);
            }}
            className="lab-btn-ghost p-1.5 text-lab-muted hover:text-lab-danger"
            title="Clear Canvas"
          >
            <Trash2 className="h-4 w-4" />
          </button>
        </div>
      </div>

      {/* Starter presets */}
      <div className="flex flex-wrap items-center gap-2 text-xs">
        <span className="text-lab-muted font-mono">Load starter sketch:</span>
        {Object.entries(STARTERS).map(([key, list]) => (
          <button
            key={key}
            type="button"
            onClick={() => {
              pushHistory(shapes);
              setShapes(list);
              setRecognition(null);
            }}
            className="rounded-md border border-lab-border bg-lab-secondary px-2.5 py-1 capitalize text-lab-text hover:border-lab-accent/50"
          >
            {key}
          </button>
        ))}
        <span className="ml-auto font-mono text-[11px] text-lab-muted">{shapes.length} shapes</span>
      </div>

      {/* Drawing Canvas */}
      <div className="lab-panel overflow-hidden">
        <canvas
          ref={canvasRef}
          width={800}
          height={500}
          onPointerDown={onPointerDown}
          onPointerMove={onPointerMove}
          onPointerUp={onPointerUp}
          onPointerCancel={onPointerUp}
          className="block w-full h-auto max-h-[540px] cursor-crosshair touch-none"
        />
      </div>

      {error && (
        <div className="rounded-xl border border-lab-danger/40 bg-lab-danger/10 p-4 text-sm text-lab-danger">
          {error}
        </div>
      )}

      {recognition && (
        <RecognitionReview recognition={recognition} onReset={() => setRecognition(null)} />
      )}
    </div>
  );
}
