"use client";

import { useCallback, useRef, useState } from "react";
import {
  AlertTriangle,
  FileImage,
  Loader2,
  ScanLine,
  Sparkles,
  Trash2,
  Upload,
} from "lucide-react";
import { RecognitionReview } from "@/features/scanner/RecognitionReview";
import { api, ApiError } from "@/lib/api";
import type { RecognizeResponse, ScanResponse } from "@/types/paperphysics";

const SAMPLE_SKETCHES = [
  { id: "simple_pendulum", label: "Simple Pendulum", desc: "Ceiling mount, angled rod, bob" },
  { id: "spring_mass", label: "Spring–Mass", desc: "Wall, zigzag coil spring, block" },
  { id: "inclined_plane", label: "Inclined Plane", desc: "Right triangle ramp & sliding block" },
  { id: "projectile", label: "Projectile Launch", desc: "Ground plane, arc, velocity arrow" },
  { id: "double_pendulum", label: "Double Pendulum", desc: "Pivot, two linked rods, two bobs" },
  { id: "pulley", label: "Atwood Pulley", desc: "Wheel, vertical ropes, hanging masses" },
] as const;

// Generates clean black-on-white physics diagram PNGs client-side so users can test
// the REAL OpenCV /api/scan + NetworkX /api/recognize backend pipeline with one click.
function renderSampleSketchBlob(kind: (typeof SAMPLE_SKETCHES)[number]["id"]): Promise<Blob> {
  const c = document.createElement("canvas");
  c.width = 720;
  c.height = 500;
  const ctx = c.getContext("2d")!;
  ctx.fillStyle = "#FFFFFF";
  ctx.fillRect(0, 0, c.width, c.height);
  ctx.strokeStyle = "#111827";
  ctx.fillStyle = "#111827";
  ctx.lineWidth = 4.5;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";

  if (kind === "simple_pendulum") {
    // Support line
    ctx.beginPath();
    ctx.moveTo(240, 90);
    ctx.lineTo(480, 90);
    ctx.stroke();
    // Hatch marks
    for (let x = 250; x <= 470; x += 22) {
      ctx.beginPath();
      ctx.moveTo(x, 90);
      ctx.lineTo(x + 12, 72);
      ctx.stroke();
    }
    // Pivot dot
    ctx.beginPath();
    ctx.arc(360, 90, 8, 0, Math.PI * 2);
    ctx.fill();
    // Rod
    ctx.beginPath();
    ctx.moveTo(360, 90);
    ctx.lineTo(470, 320);
    ctx.stroke();
    // Bob circle
    ctx.beginPath();
    ctx.arc(470, 345, 28, 0, Math.PI * 2);
    ctx.stroke();
  } else if (kind === "spring_mass") {
    // Wall
    ctx.beginPath();
    ctx.moveTo(120, 140);
    ctx.lineTo(120, 330);
    ctx.stroke();
    // Floor
    ctx.beginPath();
    ctx.moveTo(120, 310);
    ctx.lineTo(610, 310);
    ctx.stroke();
    // Zigzag spring
    ctx.beginPath();
    ctx.moveTo(120, 260);
    ctx.lineTo(165, 260);
    for (let i = 0; i < 8; i++) {
      ctx.lineTo(185 + i * 28, i % 2 === 0 ? 228 : 292);
    }
    ctx.lineTo(410, 260);
    ctx.lineTo(445, 260);
    ctx.stroke();
    // Mass block
    ctx.strokeRect(445, 210, 100, 100);
  } else if (kind === "inclined_plane") {
    // Ramp triangle
    ctx.beginPath();
    ctx.moveTo(130, 390);
    ctx.lineTo(590, 390);
    ctx.lineTo(130, 160);
    ctx.closePath();
    ctx.stroke();
    // Block resting on hypotenuse
    ctx.save();
    ctx.translate(310, 250);
    ctx.rotate(Math.atan2(230, 460));
    ctx.strokeRect(-42, -56, 84, 56);
    ctx.restore();
  } else if (kind === "projectile") {
    // Ground line
    ctx.beginPath();
    ctx.moveTo(80, 390);
    ctx.lineTo(640, 390);
    ctx.stroke();
    // Projectile circle
    ctx.beginPath();
    ctx.arc(145, 345, 22, 0, Math.PI * 2);
    ctx.stroke();
    // Launch arrow
    ctx.beginPath();
    ctx.moveTo(165, 330);
    ctx.lineTo(250, 240);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(250, 240);
    ctx.lineTo(230, 244);
    ctx.lineTo(246, 260);
    ctx.closePath();
    ctx.fill();
    // Parabolic arc
    ctx.beginPath();
    ctx.moveTo(145, 345);
    ctx.quadraticCurveTo(360, 70, 585, 385);
    ctx.stroke();
  } else if (kind === "double_pendulum") {
    ctx.beginPath();
    ctx.moveTo(260, 70);
    ctx.lineTo(460, 70);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(360, 70, 7, 0, Math.PI * 2);
    ctx.fill();
    ctx.beginPath();
    ctx.moveTo(360, 70);
    ctx.lineTo(425, 200);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(434, 218, 22, 0, Math.PI * 2);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(444, 238);
    ctx.lineTo(525, 360);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(536, 378, 24, 0, Math.PI * 2);
    ctx.stroke();
  } else if (kind === "pulley") {
    // Support
    ctx.beginPath();
    ctx.moveTo(290, 60);
    ctx.lineTo(430, 60);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(360, 60);
    ctx.lineTo(360, 120);
    ctx.stroke();
    // Pulley wheel
    ctx.beginPath();
    ctx.arc(360, 160, 44, 0, Math.PI * 2);
    ctx.stroke();
    // Left rope & mass
    ctx.beginPath();
    ctx.moveTo(316, 160);
    ctx.lineTo(316, 300);
    ctx.stroke();
    ctx.strokeRect(280, 300, 72, 68);
    // Right rope & mass
    ctx.beginPath();
    ctx.moveTo(404, 160);
    ctx.lineTo(404, 345);
    ctx.stroke();
    ctx.strokeRect(368, 345, 72, 68);
  }

  return new Promise((resolve, reject) => {
    c.toBlob((blob) => (blob ? resolve(blob) : reject(new Error("Canvas export failed"))), "image/png");
  });
}

export default function UploadPage() {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [dragging, setDragging] = useState(false);
  const [file, setFile] = useState<Blob | null>(null);
  const [fileName, setFileName] = useState<string>("");
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [showBefore, setShowBefore] = useState(false);

  const [processing, setProcessing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [scanResult, setScanResult] = useState<ScanResponse | null>(null);
  const [recognition, setRecognition] = useState<RecognizeResponse | null>(null);

  const processBlob = useCallback(async (blob: Blob, name: string) => {
    setError(null);
    setScanResult(null);
    setRecognition(null);
    setProcessing(true);
    try {
      const scan = await api.scanImage(blob, { filename: name });
      setScanResult(scan);
      const rec = await api.recognize({
        primitives: scan.primitives || [],
        image_size: scan.corrected_size || scan.original_size || [800, 600],
        is_blank: scan.is_blank,
      });
      setRecognition(rec);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to analyze uploaded image.");
    } finally {
      setProcessing(false);
    }
  }, []);

  const handleFileSelected = (selected: File | null) => {
    if (!selected) return;
    if (!["image/png", "image/jpeg", "image/webp"].includes(selected.type)) {
      setError("Unsupported file type. Upload a PNG, JPG, or WebP image.");
      return;
    }
    if (selected.size > 10 * 1024 * 1024) {
      setError("File exceeds 10 MB limit.");
      return;
    }
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setFile(selected);
    setFileName(selected.name);
    setPreviewUrl(URL.createObjectURL(selected));
    processBlob(selected, selected.name);
  };

  const handleSampleClick = async (sampleId: (typeof SAMPLE_SKETCHES)[number]["id"], label: string) => {
    const blob = await renderSampleSketchBlob(sampleId);
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    const fname = `${sampleId}.png`;
    setFile(blob);
    setFileName(`${label} (sample sketch)`);
    setPreviewUrl(URL.createObjectURL(blob));
    processBlob(blob, fname);
  };

  const reset = () => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setFile(null);
    setFileName("");
    setPreviewUrl(null);
    setScanResult(null);
    setRecognition(null);
    setError(null);
  };

  const processedSrc = scanResult
    ? `data:image/png;base64,${scanResult.annotated_image_b64 || scanResult.processed_image_b64}`
    : null;

  return (
    <div className="mx-auto max-w-[1320px] px-4 py-8 space-y-6">
      <div>
        <p className="font-mono text-xs uppercase tracking-widest text-lab-accent">
          Image Recognition Pipeline
        </p>
        <h1 className="mt-1 text-3xl font-semibold tracking-tight">Upload a Drawing</h1>
        <p className="mt-1 text-sm text-lab-muted">
          Upload a photo or screenshot of a physics diagram (PNG, JPG, WebP up to 10 MB). Everything runs locally through OpenCV and NetworkX.
        </p>
      </div>

      {/* Drag and drop zone */}
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          const f = e.dataTransfer.files?.[0] || null;
          handleFileSelected(f);
        }}
        onClick={() => inputRef.current?.click()}
        className={`cursor-pointer rounded-xl border-2 border-dashed p-10 text-center transition ${
          dragging
            ? "border-lab-accent bg-lab-accent-soft"
            : "border-lab-border-strong bg-lab-panel hover:border-lab-accent/60 hover:bg-lab-elevated"
        }`}
      >
        <input
          ref={inputRef}
          type="file"
          accept="image/png,image/jpeg,image/webp"
          className="hidden"
          onChange={(e) => handleFileSelected(e.target.files?.[0] || null)}
        />
        <div className="mx-auto mb-3 flex h-12 w-12 items-center justify-center rounded-full border border-lab-border-strong bg-lab-secondary text-lab-accent">
          <Upload className="h-5 w-5" />
        </div>
        <p className="text-sm font-medium text-lab-text">
          Drop your diagram image here, or <span className="text-lab-accent">browse files</span>
        </p>
        <p className="mt-1 text-xs text-lab-muted">Supports PNG, JPG, WebP · Maximum 10 MB</p>
      </div>

      {/* Sample Drawing Quick-Loaders */}
      <div className="space-y-3">
        <div className="flex items-center gap-2 text-xs font-medium uppercase tracking-wider text-lab-muted">
          <Sparkles className="h-3.5 w-3.5 text-lab-accent" />
          Quick-Load Clean Test Sketches (sent directly to live OpenCV backend)
        </div>
        <div className="grid gap-2.5 sm:grid-cols-2 lg:grid-cols-3">
          {SAMPLE_SKETCHES.map((sample) => (
            <button
              key={sample.id}
              type="button"
              disabled={processing}
              onClick={() => handleSampleClick(sample.id, sample.label)}
              className="lab-panel p-3.5 text-left transition hover:border-lab-accent/50 hover:bg-lab-elevated disabled:opacity-50"
            >
              <div className="flex items-center gap-2">
                <FileImage className="h-4 w-4 text-lab-blue shrink-0" />
                <span className="text-sm font-medium text-lab-text">{sample.label}</span>
              </div>
              <p className="mt-1 text-xs text-lab-muted">{sample.desc}</p>
            </button>
          ))}
        </div>
      </div>

      {/* Error */}
      {error && (
        <div className="rounded-xl border border-lab-danger/40 bg-lab-danger/10 p-4 text-sm text-lab-danger flex items-start gap-2.5">
          <AlertTriangle className="h-4 w-4 shrink-0 mt-0.5" />
          <span>{error}</span>
        </div>
      )}

      {/* Results preview */}
      {(file || processing) && (
        <div className="grid gap-6 lg:grid-cols-12">
          <div className="lg:col-span-7 lab-panel overflow-hidden">
            <div className="flex items-center justify-between gap-2 border-b border-lab-border bg-lab-secondary px-4 py-2.5">
              <div className="flex items-center gap-2 text-xs font-mono truncate">
                <ScanLine className="h-4 w-4 text-lab-accent shrink-0" />
                <span className="truncate">{fileName}</span>
              </div>
              <div className="flex items-center gap-2">
                {processedSrc && (
                  <button
                    type="button"
                    onClick={() => setShowBefore((v) => !v)}
                    className="lab-btn-secondary py-1 px-2.5 text-xs"
                  >
                    {showBefore ? "View Processed" : "View Original"}
                  </button>
                )}
                <button type="button" onClick={reset} className="lab-btn-ghost p-1" aria-label="Clear image">
                  <Trash2 className="h-4 w-4" />
                </button>
              </div>
            </div>

            <div className="relative flex min-h-[300px] items-center justify-center bg-[#06080C] p-3">
              {processing && (
                <div className="flex flex-col items-center gap-2 text-lab-accent font-mono text-xs">
                  <Loader2 className="h-6 w-6 animate-spin" />
                  <span>Running OpenCV preprocessing &amp; graph recognition...</span>
                </div>
              )}
              {!processing && previewUrl && (
                // eslint-disable-next-line @next/next/no-img-element
                <img
                  src={!showBefore && processedSrc ? processedSrc : previewUrl}
                  alt="Diagram preview"
                  className="max-h-[420px] w-auto rounded object-contain"
                />
              )}
            </div>
          </div>

          <div className="lg:col-span-5 space-y-4">
            {scanResult && (
              <div className="lab-panel p-4 space-y-3">
                <div className="flex items-center justify-between">
                  <h2 className="text-sm font-semibold">Preprocessing Diagnostics</h2>
                  <span className="font-mono text-[11px] text-lab-accent">
                    {Math.round(scanResult.processing_time_ms)} ms
                  </span>
                </div>
                {scanResult.is_blank && (
                  <div className="rounded-lg border border-lab-gold/40 bg-lab-gold-soft p-2.5 text-xs text-lab-gold">
                    Image appears blank or lacks sufficient ink contrast.
                  </div>
                )}
                <div className="flex flex-wrap gap-1.5">
                  {Object.entries(scanResult.primitive_counts || {}).map(([kind, count]) => (
                    <span key={kind} className="lab-badge bg-lab-secondary font-mono text-[10px]">
                      {kind}: <strong className="text-lab-accent">{count}</strong>
                    </span>
                  ))}
                  {Object.keys(scanResult.primitive_counts || {}).length === 0 && (
                    <span className="text-xs text-lab-muted">No geometric primitives detected.</span>
                  )}
                </div>
                {scanResult.guidance_messages?.length > 0 && (
                  <ul className="space-y-1 text-xs text-lab-muted border-t border-lab-border pt-2">
                    {scanResult.guidance_messages.map((m, i) => (
                      <li key={i}>• {m}</li>
                    ))}
                  </ul>
                )}
                <div className="grid grid-cols-2 gap-2 border-t border-lab-border pt-2 font-mono text-[11px]">
                  {Object.entries(scanResult.quality_metrics || {}).slice(0, 6).map(([k, v]) => (
                    <div key={k} className="flex justify-between gap-2 text-lab-muted">
                      <span className="truncate">{k}</span>
                      <span className="text-lab-text">{typeof v === "number" ? v.toFixed(2) : String(v)}</span>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        </div>
      )}

      {/* Recognition confirmation & calibration */}
      {recognition && (
        <RecognitionReview recognition={recognition} onReset={reset} />
      )}
    </div>
  );
}
