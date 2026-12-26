export type SystemType =
  | "simple_pendulum"
  | "double_pendulum"
  | "spring_mass"
  | "projectile"
  | "inclined_plane"
  | "pulley"
  | "collision"
  | "orbital"
  | "unknown";

export type ActiveSystemType = Exclude<SystemType, "unknown">;

export type SolverMethod =
  | "explicit_euler"
  | "semi_implicit_euler"
  | "rk4"
  | "velocity_verlet"
  | "adaptive_rk45";

export type ParameterSource =
  | "default"
  | "user"
  | "calibrated"
  | "detected"
  | "estimated";

export type ExplanationLevel = "beginner" | "undergraduate" | "advanced";

export type VisualMode = "laboratory" | "notebook";

export type ThemeMode = "dark" | "light";

export type PrimitiveKind =
  | "line"
  | "curved_line"
  | "circle"
  | "rectangle"
  | "triangle"
  | "spring"
  | "string"
  | "arrow"
  | "pivot"
  | "wheel"
  | "ground"
  | "inclined_surface"
  | "support"
  | "mass";

export interface CoordinateSystem {
  origin: string;
  positive_y: "up" | "down";
  distance_unit: "m";
  angle_unit: "rad";
}

export interface DetectedPrimitive {
  id: string;
  kind: PrimitiveKind;
  bbox: number[];
  center: number[];
  points: number[][];
  radius?: number | null;
  angle_rad?: number | null;
  length_px?: number | null;
  confidence: number;
  metadata?: Record<string, unknown>;
}

export interface ScanResponse {
  scan_id: string;
  quality_metrics: Record<string, number>;
  guidance_messages: string[];
  paper_quad?: number[][] | null;
  processed_image_b64: string;
  annotated_image_b64?: string | null;
  original_size: number[];
  corrected_size: number[];
  primitives: DetectedPrimitive[];
  primitive_counts: Record<string, number>;
  is_blank: boolean;
  processing_time_ms: number;
}

export interface GraphNode {
  id: string;
  type: string;
  label: string;
  position: number[];
  confidence: number;
  properties: Record<string, unknown>;
}

export interface GraphEdge {
  source: string;
  target: string;
  relation:
    | "attached_to"
    | "connected_to"
    | "resting_on"
    | "rotates_around"
    | "suspended_from"
    | "collides_with"
    | "acts_on";
  confidence: number;
  properties: Record<string, unknown>;
}

export interface DiagramGraph {
  nodes: GraphNode[];
  edges: GraphEdge[];
}

export interface RecognitionCandidate {
  system_type: SystemType;
  confidence: number;
  rationale: string;
  matched_primitives: string[];
}

export interface SemanticObject {
  id: string;
  type: string;
  label?: string | null;
  position: number[];
  mass?: number | null;
  radius?: number | null;
  confidence: number;
  source_primitive_id?: string | null;
  properties: Record<string, unknown>;
}

export interface ConstraintSpec {
  type: string;
  from: string;
  to: string;
  length?: number | null;
  properties: Record<string, unknown>;
}

export interface SolverConfig {
  method: SolverMethod;
  time_step: number;
}

export interface CanonicalDiagram {
  schema_version: string;
  experiment_id?: string | null;
  system_type: SystemType;
  confidence: number;
  coordinate_system: CoordinateSystem;
  objects: SemanticObject[];
  constraints: ConstraintSpec[];
  parameters: Record<string, number | string | boolean>;
  parameter_sources: Record<string, ParameterSource>;
  solver: SolverConfig;
}

export interface RecognizeRequest {
  primitives: DetectedPrimitive[];
  image_size: number[];
  is_blank?: boolean;
  user_hints?: Record<string, unknown>;
}

export interface RecognizeResponse {
  schema_version: string;
  system_type: SystemType;
  confidence: number;
  is_rejected: boolean;
  rejection_reason?: string | null;
  ambiguous: boolean;
  candidates: RecognitionCandidate[];
  graph: DiagramGraph;
  objects: SemanticObject[];
  constraints: ConstraintSpec[];
  parameters: Record<string, number>;
  parameter_sources: Record<string, ParameterSource>;
  warnings: string[];
  calibration_required: boolean;
  suggested_actions: string[];
}

export interface ScanAndRecognizeResponse {
  scan: ScanResponse;
  recognition: RecognizeResponse;
}

export interface DiagramValidateResponse {
  valid: boolean;
  errors: string[];
  warnings: string[];
  missing_calibration: string[];
}

export interface HealthResponse {
  status: string;
  version: string;
  python_version: string;
  available_systems: string[];
  available_solvers: string[];
  ml_model_available: boolean;
  ollama_available: boolean;
}

export interface SimulationConfig {
  system_type: ActiveSystemType;
  parameters: Record<string, number>;
  solver: SolverConfig;
  name?: string;
}

export interface SimulationCreateResponse {
  session_id: string;
  system_type: SystemType;
  config: SimulationConfig;
  initial_state: Record<string, unknown>;
  status: string;
}

export interface SimulationRunRequest {
  session_id?: string | null;
  system_type?: ActiveSystemType;
  parameters?: Record<string, number>;
  solver?: SolverConfig;
  duration: number;
  sample_rate: number;
  chaos_mode?: boolean;
  chaos_delta_rad?: number;
}

export interface SimulationSample {
  t: number;
  state?: Record<string, number>;
  positions?: Record<string, number[]>;
  velocities?: Record<string, number[]>;
  accelerations?: Record<string, number[]>;
  forces?: Record<string, number[]>;
  energy?: {
    kinetic: number;
    potential: number;
    total: number;
    [key: string]: number;
  };
  [key: string]: unknown;
}

export interface SimulationDiagnostics {
  energy_initial: number;
  energy_final: number;
  max_relative_energy_drift: number;
  steps_taken: number;
  compute_time_ms: number;
  nan_detected: boolean;
  warnings: string[];
  solver_used: string;
  time_step_used: number;
}

export interface SimulationRunResponse {
  session_id: string;
  system_type: ActiveSystemType;
  solver: SolverConfig;
  time: number[];
  samples: SimulationSample[];
  secondary_samples?: SimulationSample[] | null;
  divergence?: number[] | null;
  lyapunov_estimate?: number | null;
  summary: Record<string, unknown>;
  diagnostics: SimulationDiagnostics;
}

export interface EquationEntry {
  name?: string;
  title?: string;
  latex: string;
  plain?: string;
  plain_text?: string;
  description?: string;
}

export interface SymbolDefinition {
  symbol: string;
  name: string;
  unit: string;
  description?: string;
  value?: number | string;
}

export interface EquationsResponse {
  system_type: string;
  level?: string;
  equations: EquationEntry[];
  symbols?: SymbolDefinition[];
  symbol_definitions?: SymbolDefinition[];
  assumptions?: string[];
  analytical_summary?: string | Record<string, unknown>;
}

export interface DerivationStep {
  step?: number;
  title: string;
  explanation?: string;
  latex?: string;
  equation_latex?: string;
  detail?: string;
}

export interface DerivationResponse {
  system_type: string;
  level: ExplanationLevel;
  steps: DerivationStep[];
  lagrangian?: string | { latex?: string; kinetic?: string; potential?: string; euler_lagrange?: string[] };
  matrix_form?: string | { latex?: string; description?: string; state_vector?: string };
  dimensional_check?:
    | { verified?: boolean; valid?: boolean; consistent?: boolean; checks?: Array<{ term: string; dimension: string; status?: string }>; note?: string; details?: string }
    | Array<{ term?: string; dimension?: string; valid?: boolean }>;
  analytical_vs_numerical?: string;
  equations?: EquationEntry[];
  symbols?: SymbolDefinition[];
}

export interface TutorResponse {
  answer: string;
  referenced_equations?: Array<string | EquationEntry>;
  referenced_values?: Record<string, unknown>;
  source?: string;
  ollama_used?: boolean;
  warnings?: string[];
}

export interface ExperimentRecord {
  id: string;
  title: string;
  description: string;
  system_type: SystemType;
  diagram: Record<string, unknown>;
  parameters: Record<string, number>;
  parameter_sources: Record<string, string>;
  solver: SolverConfig;
  notes: string;
  tags: string[];
  created_at: string;
  updated_at: string;
}

export interface ExperimentCreate {
  title: string;
  description?: string;
  system_type: SystemType;
  diagram?: Record<string, unknown>;
  parameters: Record<string, number>;
  parameter_sources?: Record<string, ParameterSource>;
  solver: SolverConfig;
  notes?: string;
  tags?: string[];
}

export interface ExperimentUpdate {
  title?: string;
  description?: string;
  system_type?: SystemType;
  diagram?: Record<string, unknown>;
  parameters?: Record<string, number>;
  parameter_sources?: Record<string, ParameterSource>;
  solver?: SolverConfig;
  notes?: string;
  tags?: string[];
}

export interface ReversePhysicsRequest {
  system_type: "simple_pendulum" | "spring_mass" | "projectile" | "free_fall";
  times: number[];
  observations: number[];
  secondary_observations?: number[] | null;
  known_parameters?: Record<string, number>;
}

export interface ReversePhysicsResponse {
  system_type: string;
  fitted_parameters: Record<string, number>;
  uncertainties?: Record<string, number>;
  r_squared?: number;
  rmse?: number;
  residuals?: number[];
  predicted?: number[];
  predicted_curve?: number[];
  times?: number[];
  observations?: number[];
  warnings?: string[];
}

export interface EquationDiscoveryRequest {
  times: number[];
  positions: number[];
  velocities?: number[] | null;
  poly_degree?: number;
  sparsity_threshold?: number;
}

export interface DiscoveryCandidate {
  equation?: string;
  latex?: string;
  r_squared?: number;
  complexity?: number;
  coefficients?: Record<string, number>;
}

export interface EquationDiscoveryResponse {
  experimental?: boolean;
  label?: string;
  discovered_equation?: string;
  discovered_latex?: string;
  r_squared?: number;
  complexity?: number;
  candidates?: DiscoveryCandidate[];
  coefficients?: Record<string, number>;
  warnings?: string[];
}

export interface ExportRequest {
  title: string;
  system_type: SystemType;
  parameters: Record<string, number>;
  parameter_sources?: Record<string, string>;
  solver?: Partial<SolverConfig>;
  samples: SimulationSample[];
  summary?: Record<string, unknown>;
  diagnostics?: Record<string, unknown>;
  equations?: Array<Record<string, unknown>>;
  notes?: string;
  assumptions?: string[];
  limitations?: string[];
}

export interface BackendSystemCatalogItem {
  system_type: ActiveSystemType;
  name?: string;
  title?: string;
  description?: string;
  default_parameters?: Record<string, number>;
  parameters?: Record<string, {
    label?: string;
    unit?: string;
    default?: number;
    min?: number;
    max?: number;
    step?: number;
    description?: string;
  }>;
  recommended_solver?: SolverMethod;
  recommended_dt?: number;
  default_duration?: number;
  [key: string]: unknown;
}
