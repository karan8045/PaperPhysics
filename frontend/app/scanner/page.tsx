"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  Camera,
  CameraOff,
  Loader2,
  RefreshCw,
  RotateCw,
  ScanLine,
  ShieldCheck,
} from "lucide-react";
import { RecognitionReview } from "@/features/scanner/RecognitionReview";
import { api, ApiError } from "@/lib/api";
import type { RecognizeResponse, ScanResponse } from "@/types/paperphysics";

export default function ScannerPage() {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const captureCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const [cameras, setCameras] = useState<MediaDeviceInfo[]>([]);
  const [selectedCameraId, setSelectedCameraId] = useState<string>("");
  const [cameraActive, setCameraActive] = useState(false);
  const [cameraError, setCameraError] = useState<string | null>(null);

  const [capturedBlob, setCapturedBlob] = useState<Blob | null>(null);
  const [capturedUrl, setCapturedUrl] = useState<string | null>(null);
  const [rotation, setRotation] = useState(0);
  const [threshold, setThreshold] = useState(128);
  const [showBefore, setShowBefore] = useState(false);

  const [processing, setProcessing] = useState(false);
  const [apiError, setApiError] = useState<string | null>(null);
  const [scanResult, setScanResult] = useState<ScanResponse | null>(null);
  const [recognition, setRecognition] = useState<RecognizeResponse | null>(null);

  const stopCamera = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setCameraActive(false);
  }, []);

  useEffect(() => {
    return () => {
      stopCamera();
      if (capturedUrl) URL.revokeObjectURL(capturedUrl);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [stopCamera]);

  const startCamera = async (deviceId?: string) => {
    setCameraError(null);
    if (!navigator.mediaDevices?.getUserMedia) {
      setCameraError("Camera access is unavailable in this browser. Use the Upload page instead.");
      return;
    }
    stopCamera();
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: deviceId
          ? { deviceId: { exact: deviceId }, width: { ideal: 1280 }, height: { ideal: 720 } }
          : { facingMode: "environment", width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false,
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
      setCameraActive(true);
      const devices = await navigator.mediaDevices.enumerateDevices();
      const videoInputs = devices.filter((d) => d.kind === "videoinput");
      setCameras(videoInputs);
      if (!deviceId && videoInputs[0]?.deviceId) {
        setSelectedCameraId(videoInputs[0].deviceId);
      }
    } catch (err) {
      const msg =
        err instanceof DOMException && err.name === "NotAllowedError"
          ? "Camera permission denied. Allow access in browser settings or upload an image."
          : "Could not access webcam. Ensure no other app is using it.";
      setCameraError(msg);
      setCameraActive(false);
    }
  };

  const handleCapture = () => {
    const video = videoRef.current;
    const canvas = captureCanvasRef.current;
    if (!video || !canvas || !cameraActive) return;
    canvas.width = video.videoWidth || 1280;
    canvas.height = video.videoHeight || 720;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    canvas.toBlob(
      (blob) => {
        if (!blob) return;
        if (capturedUrl) URL.revokeObjectURL(capturedUrl);
        setCapturedBlob(blob);
        setCapturedUrl(URL.createObjectURL(blob));
        setScanResult(null);
        setRecognition(null);
        setApiError(null);
        stopCamera();
      },
      "image/png",
      0.95
    );
  };

  const handleAnalyze = async () => {
    if (!capturedBlob) return;
    setProcessing(true);
    setApiError(null);
    try {
      const scan = await api.scanImage(capturedBlob, {
        rotation,
        threshold,
        filename: "webcam-capture.png",
      });
      setScanResult(scan);
      const rec = await api.recognize({
        primitives: scan.primitives || [],
        image_size: scan.corrected_size || scan.original_size || [800, 600],
        is_blank: scan.is_blank,
      });
      setRecognition(rec);
    } catch (err) {
      setApiError(err instanceof ApiError ? err.message : "Scan pipeline failed.");
    } finally {
      setProcessing(false);
    }
  };

  const resetAll = () => {
    if (capturedUrl) URL.revokeObjectURL(capturedUrl);
    setCapturedBlob(null);
    setCapturedUrl(null);
    setScanResult(null);
    setRecognition(null);
    setApiError(null);
  };

  const processedSrc = scanResult
    ? `data:image/png;base64,${scanResult.annotated_image_b64 || scanResult.processed_image_b64}`
    : null;

  return (
    <div className="mx-auto max-w-[1320px] px-4 py-8 space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <p className="font-mono text-xs uppercase tracking-widest text-lab-accent">
            Local Camera Capture
          </p>
          <h1 className="mt-1 text-3xl font-semibold tracking-tight">Paper Scanner</h1>
          <p className="mt-1 text-sm text-lab-muted">
            Hold your physics sketch flat inside the guide frame. Zero background frame uploads — images are only processed when you click Analyze.
          </p>
        </div>
        <div className="inline-flex items-center gap-1.5 rounded-full border border-lab-border bg-lab-secondary px-3 py-1.5 text-xs text-lab-muted">
          <ShieldCheck className="h-3.5 w-3.5 text-lab-accent" />
          Stream stops automatically on exit
        </div>
      </div>

      {/* Camera & Preview Area */}
      <div className="grid gap-6 lg:grid-cols-12">
        <div className="lg:col-span-8 lab-panel overflow-hidden">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-lab-border bg-lab-secondary px-4 py-2.5">
            <div className="flex items-center gap-2">
              <ScanLine className="h-4 w-4 text-lab-accent" />
              <span className="font-mono text-xs text-lab-text">
                {capturedBlob ? (showBefore ? "Original Capture" : "Processed & Detected") : "Live Viewfinder"}
              </span>
            </div>

            <div className="flex items-center gap-2">
              {cameras.length > 1 && cameraActive && (
                <select
                  aria-label="Select camera"
                  value={selectedCameraId}
                  onChange={(e) => {
                    setSelectedCameraId(e.target.value);
                    startCamera(e.target.value);
                  }}
                  className="rounded-md border border-lab-border bg-lab-panel px-2 py-1 text-xs"
                >
                  {cameras.map((cam, idx) => (
                    <option key={cam.deviceId} value={cam.deviceId}>
                      {cam.label || `Camera ${idx + 1}`}
                    </option>
                  ))}
                </select>
              )}
              {processedSrc && (
                <button
                  type="button"
                  onClick={() => setShowBefore((v) => !v)}
                  className="lab-btn-secondary py-1 px-2.5 text-xs"
                >
                  {showBefore ? "Show Processed" : "Show Original"}
                </button>
              )}
            </div>
          </div>

          <div className="relative aspect-[16/10] w-full bg-[#06080C] flex items-center justify-center overflow-hidden">
            {/* Live Video */}
            <video
              ref={videoRef}
              playsInline
              muted
              className={`h-full w-full object-contain ${cameraActive && !capturedBlob ? "block" : "hidden"}`}
            />

            {/* Framing Guide Overlay */}
            {cameraActive && !capturedBlob && (
              <div className="pointer-events-none absolute inset-8 rounded-xl border-2 border-dashed border-lab-accent/60">
                <div className="absolute left-3 top-3 rounded bg-lab-bg/80 px-2 py-0.5 font-mono text-[10px] text-lab-accent">
                  Align paper corners inside frame
                </div>
              </div>
            )}

            {/* Captured / Processed Preview */}
            {capturedUrl && !showBefore && processedSrc && (
              // eslint-disable-next-line @next/next/no-img-element
              <img src={processedSrc} alt="Processed physics sketch" className="h-full w-full object-contain" />
            )}
            {capturedUrl && (!processedSrc || showBefore) && (
              // eslint-disable-next-line @next/next/no-img-element
              <img
                src={capturedUrl}
                alt="Captured physics sketch"
                className="h-full w-full object-contain transition-transform"
                style={{ transform: `rotate(${rotation}deg)` }}
              />
            )}

            {/* Idle state */}
            {!cameraActive && !capturedBlob && (
              <div className="text-center space-y-3 px-6">
                <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-full border border-lab-border-strong bg-lab-panel text-lab-accent">
                  <Camera className="h-5 w-5" />
                </div>
                <p className="text-sm text-lab-muted max-w-sm">
                  Click <strong className="text-lab-text">Start Camera</strong> to request webcam access.
                  No frames are transmitted until you capture and analyze.
                </p>
                <button type="button" onClick={() => startCamera(selectedCameraId || undefined)} className="lab-btn-primary">
                  <Camera className="h-4 w-4" /> Start Camera
                </button>
              </div>
            )}
          </div>

          <canvas ref={captureCanvasRef} className="hidden" />

          {/* Action Bar */}
          <div className="flex flex-wrap items-center justify-between gap-3 border-t border-lab-border bg-lab-secondary px-4 py-3">
            <div className="flex flex-wrap items-center gap-2">
              {cameraActive && (
                <>
                  <button type="button" onClick={handleCapture} className="lab-btn-primary">
                    <Camera className="h-4 w-4" /> Capture Frame
                  </button>
                  <button type="button" onClick={stopCamera} className="lab-btn-secondary">
                    <CameraOff className="h-4 w-4" /> Stop
                  </button>
                </>
              )}
              {capturedBlob && (
                <>
                  <button type="button" onClick={handleAnalyze} disabled={processing} className="lab-btn-primary">
                    {processing ? <Loader2 className="h-4 w-4 animate-spin" /> : <ScanLine className="h-4 w-4" />}
                    Analyze Sketch
                  </button>
                  <button type="button" onClick={() => { resetAll(); startCamera(selectedCameraId || undefined); }} className="lab-btn-secondary">
                    <RefreshCw className="h-4 w-4" /> Retake
                  </button>
                </>
              )}
            </div>

            {capturedBlob && (
              <div className="flex items-center gap-3 text-xs font-mono text-lab-muted">
                <button
                  type="button"
                  onClick={() => setRotation((r) => (r + 90) % 360)}
                  className="inline-flex items-center gap-1 rounded-md border border-lab-border bg-lab-panel px-2.5 py-1 hover:text-lab-text"
                >
                  <RotateCw className="h-3.5 w-3.5" /> {rotation}°
                </button>
                <label className="flex items-center gap-2">
                  <span>Contrast</span>
                  <input
                    type="range"
                    min={60}
                    max={220}
                    value={threshold}
                    onChange={(e) => setThreshold(Number(e.target.value))}
                    className="lab-slider w-24"
                  />
                </label>
              </div>
            )}
          </div>
        </div>

        {/* Guidance & Quality Sidebar */}
        <div className="lg:col-span-4 space-y-4">
          {cameraError && (
            <div className="rounded-xl border border-lab-gold/40 bg-lab-gold-soft p-4 text-xs text-lab-text space-y-1">
              <div className="flex items-center gap-1.5 font-semibold text-lab-gold">
                <AlertCircle className="h-4 w-4" /> Camera Unavailable
              </div>
              <p className="text-lab-muted">{cameraError}</p>
            </div>
          )}

          {apiError && (
            <div className="rounded-xl border border-lab-danger/40 bg-lab-danger/10 p-4 text-xs text-lab-danger">
              {apiError}
            </div>
          )}

          <div className="lab-panel p-4 space-y-3">
            <h2 className="text-sm font-semibold">Capture Guidance</h2>
            <ul className="space-y-2 text-xs text-lab-muted">
              {(scanResult?.guidance_messages?.length
                ? scanResult.guidance_messages
                : [
                    "Use dark ink or thick pencil on plain white paper.",
                    "Ensure even lighting without heavy phone shadows.",
                    "Keep the page flat and parallel to the camera lens.",
                    "Draw clear pivot dots, zigzag springs, circles, and blocks.",
                  ]
              ).map((msg, i) => (
                <li key={i} className="flex items-start gap-2">
                  <span className="mt-1 h-1.5 w-1.5 shrink-0 rounded-full bg-lab-accent" />
                  <span>{msg}</span>
                </li>
              ))}
            </ul>
          </div>

          {scanResult && (
            <div className="lab-panel p-4 space-y-3">
              <div className="flex items-center justify-between">
                <h2 className="text-sm font-semibold">Extracted Primitives</h2>
                <span className="font-mono text-[10px] text-lab-accent">
                  {Math.round(scanResult.processing_time_ms)} ms
                </span>
              </div>
              <div className="flex flex-wrap gap-1.5">
                {Object.entries(scanResult.primitive_counts || {}).map(([kind, count]) => (
                  <span key={kind} className="lab-badge bg-lab-secondary font-mono text-[10px]">
                    {kind}: <strong className="text-lab-accent">{count}</strong>
                  </span>
                ))}
              </div>
              <div className="grid grid-cols-2 gap-2 pt-2 border-t border-lab-border font-mono text-[11px]">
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

      {/* Recognition Confirmation & Calibration */}
      {recognition && (
        <RecognitionReview recognition={recognition} onReset={resetAll} />
      )}
    </div>
  );
}
