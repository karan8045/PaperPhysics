import type {
  BackendSystemCatalogItem,
  DerivationResponse,
  DiagramValidateResponse,
  EquationDiscoveryRequest,
  EquationDiscoveryResponse,
  EquationsResponse,
  ExperimentCreate,
  ExperimentRecord,
  ExperimentUpdate,
  ExplanationLevel,
  ExportRequest,
  HealthResponse,
  RecognizeRequest,
  RecognizeResponse,
  ReversePhysicsRequest,
  ReversePhysicsResponse,
  ScanAndRecognizeResponse,
  ScanResponse,
  SimulationConfig,
  SimulationCreateResponse,
  SimulationRunRequest,
  SimulationRunResponse,
  SystemType,
  TutorResponse,
} from "@/types/paperphysics";

export const API_BASE_URL = (
  process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000"
).replace(/\/$/, "");

export class ApiError extends Error {
  status: number;
  isOffline: boolean;
  detail: unknown;

  constructor(message: string, status = 0, isOffline = false, detail: unknown = null) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.isOffline = isOffline;
    this.detail = detail;
  }
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const url = `${API_BASE_URL}${path}`;
  let response: Response;
  try {
    response = await fetch(url, {
      ...init,
      headers: {
        ...(init.body instanceof FormData ? {} : { "Content-Type": "application/json" }),
        ...(init.headers || {}),
      },
      cache: "no-store",
    });
  } catch (err) {
    throw new ApiError(
      `PaperPhysics backend unreachable at ${API_BASE_URL}. Start the FastAPI server to run live computations.`,
      0,
      true,
      err
    );
  }

  if (!response.ok) {
    let message = `Request failed (${response.status})`;
    let detail: unknown = null;
    try {
      const data = await response.json();
      detail = data;
      if (typeof data?.detail === "string") {
        message = data.detail;
      } else if (typeof data?.message === "string") {
        message = data.message;
      } else if (Array.isArray(data?.detail) && data.detail[0]?.msg) {
        message = `${data.detail[0].loc?.slice(-1)[0] || "field"}: ${data.detail[0].msg}`;
      }
    } catch {
      try {
        const text = await response.text();
        if (text) message = text.slice(0, 240);
      } catch {
        // Ignore body parse failure
      }
    }
    throw new ApiError(message, response.status, false, detail);
  }

  if (response.status === 204) {
    return undefined as T;
  }
  return (await response.json()) as T;
}

async function downloadBlob(path: string, payload: unknown, fallbackFilename: string): Promise<void> {
  const url = `${API_BASE_URL}${path}`;
  let response: Response;
  try {
    response = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  } catch (err) {
    throw new ApiError(
      `Cannot reach backend at ${API_BASE_URL} to export file.`,
      0,
      true,
      err
    );
  }

  if (!response.ok) {
    let msg = `Export failed (${response.status})`;
    try {
      const errBody = await response.json();
      if (errBody?.detail) msg = String(errBody.detail);
    } catch {
      // Ignore
    }
    throw new ApiError(msg, response.status, false);
  }

  const blob = await response.blob();
  const disposition = response.headers.get("content-disposition");
  let filename = fallbackFilename;
  if (disposition) {
    const match = disposition.match(/filename="?([^"]+)"?/i);
    if (match?.[1]) filename = match[1];
  }

  const objUrl = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = objUrl;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(objUrl), 2500);
}

export const api = {
  baseUrl: API_BASE_URL,

  health: () => request<HealthResponse>("/api/health"),

  listSystems: async () => {
    const res = await request<BackendSystemCatalogItem[] | { systems: BackendSystemCatalogItem[] }>("/api/systems");
    return Array.isArray(res) ? res : res.systems || [];
  },

  scanImage: (
    file: File | Blob,
    options?: { rotation?: number; threshold?: number; filename?: string }
  ) => {
    const form = new FormData();
    form.append("file", file, options?.filename || (file instanceof File ? file.name : "scan.png"));
    if (typeof options?.rotation === "number") form.append("rotation", String(options.rotation));
    if (typeof options?.threshold === "number") form.append("threshold", String(options.threshold));
    return request<ScanResponse>("/api/scan", { method: "POST", body: form });
  },

  recognize: (payload: RecognizeRequest) =>
    request<RecognizeResponse>("/api/recognize", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  scanAndRecognize: async (
    file: File | Blob,
    options?: { rotation?: number; threshold?: number; filename?: string }
  ): Promise<ScanAndRecognizeResponse> => {
    const form = new FormData();
    form.append("file", file, options?.filename || (file instanceof File ? file.name : "scan.png"));
    if (typeof options?.rotation === "number") form.append("rotation", String(options.rotation));
    if (typeof options?.threshold === "number") form.append("threshold", String(options.threshold));
    const raw = await request<
      ScanAndRecognizeResponse & Partial<ScanResponse & { recognition?: RecognizeResponse; scan?: ScanResponse }>
    >("/api/scan-and-recognize", { method: "POST", body: form });
    if (raw.scan && raw.recognition) {
      return { scan: raw.scan, recognition: raw.recognition };
    }
    if (raw.primitives && raw.recognition) {
      return { scan: raw as unknown as ScanResponse, recognition: raw.recognition };
    }
    return raw;
  },

  validateDiagram: (diagram: Record<string, unknown>) =>
    request<DiagramValidateResponse>("/api/diagram/validate", {
      method: "POST",
      body: JSON.stringify(diagram),
    }),

  convertDiagram: (diagram: Record<string, unknown>) =>
    request<SimulationConfig>("/api/diagram/convert", {
      method: "POST",
      body: JSON.stringify(diagram),
    }),

  createSimulation: (config: SimulationConfig) =>
    request<SimulationCreateResponse>("/api/simulation/create", {
      method: "POST",
      body: JSON.stringify(config),
    }),

  runSimulation: (payload: SimulationRunRequest) =>
    request<SimulationRunResponse>("/api/simulation/run", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  resetSimulation: (sessionId: string) =>
    request<{ session_id: string; state: Record<string, unknown>; t: number }>(
      "/api/simulation/reset",
      {
        method: "POST",
        body: JSON.stringify({ session_id: sessionId }),
      }
    ),

  generateEquations: (system_type: SystemType, parameters: Record<string, number>, level: ExplanationLevel = "undergraduate") =>
    request<EquationsResponse>("/api/equations/generate", {
      method: "POST",
      body: JSON.stringify({ system_type, parameters, level }),
    }),

  deriveEquations: (system_type: SystemType, parameters: Record<string, number>, level: ExplanationLevel) =>
    request<DerivationResponse>("/api/equations/derive", {
      method: "POST",
      body: JSON.stringify({ system_type, parameters, level }),
    }),

  askTutor: (payload: {
    system_type: SystemType;
    parameters: Record<string, number>;
    question: string;
    simulation_summary?: Record<string, unknown> | null;
    level?: ExplanationLevel;
  }) =>
    request<TutorResponse>("/api/tutor/ask", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  fitReversePhysics: (payload: ReversePhysicsRequest) =>
    request<ReversePhysicsResponse>("/api/reverse-physics/fit", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  discoverEquations: (payload: EquationDiscoveryRequest) =>
    request<EquationDiscoveryResponse>("/api/equation-discovery/analyze", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  listExperiments: async () => {
    const res = await request<ExperimentRecord[] | { experiments: ExperimentRecord[] }>("/api/experiments");
    return Array.isArray(res) ? res : res.experiments || [];
  },

  getExperiment: (id: string) => request<ExperimentRecord>(`/api/experiments/${encodeURIComponent(id)}`),

  createExperiment: (payload: ExperimentCreate) =>
    request<ExperimentRecord>("/api/experiments", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  updateExperiment: (id: string, payload: ExperimentUpdate) =>
    request<ExperimentRecord>(`/api/experiments/${encodeURIComponent(id)}`, {
      method: "PUT",
      body: JSON.stringify(payload),
    }),

  deleteExperiment: (id: string) =>
    request<{ deleted?: boolean; status?: string }>(`/api/experiments/${encodeURIComponent(id)}`, {
      method: "DELETE",
    }),

  exportCsv: (payload: ExportRequest, filename = "paperphysics-data.csv") =>
    downloadBlob("/api/export/csv", payload, filename),

  exportJson: (payload: ExportRequest, filename = "paperphysics-experiment.json") =>
    downloadBlob("/api/export/json", payload, filename),

  exportPdf: (payload: ExportRequest, filename = "paperphysics-report.pdf") =>
    downloadBlob("/api/export/report", payload, filename),
};
