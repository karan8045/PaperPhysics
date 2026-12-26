from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field

SystemType = Literal[
    "simple_pendulum",
    "double_pendulum",
    "spring_mass",
    "projectile",
    "inclined_plane",
    "pulley",
    "collision",
    "orbital",
    "unknown",
]

SolverMethod = Literal[
    "explicit_euler",
    "semi_implicit_euler",
    "rk4",
    "velocity_verlet",
    "adaptive_rk45",
]

ParameterSource = Literal["default", "user", "calibrated", "detected", "estimated"]
ExplanationLevel = Literal["beginner", "undergraduate", "advanced"]


class CoordinateSystem(BaseModel):
    origin: str = "world"
    positive_y: Literal["up", "down"] = "up"
    distance_unit: Literal["m"] = "m"
    angle_unit: Literal["rad"] = "rad"


class DetectedPrimitive(BaseModel):
    id: str
    kind: Literal[
        "line",
        "curved_line",
        "circle",
        "rectangle",
        "triangle",
        "spring",
        "string",
        "arrow",
        "pivot",
        "wheel",
        "ground",
        "inclined_surface",
        "support",
        "mass",
    ]
    bbox: list[float] = Field(default_factory=list, description="[x, y, w, h] in image pixels")
    center: list[float] = Field(default_factory=list, description="[x, y] in image pixels")
    points: list[list[float]] = Field(default_factory=list)
    radius: float | None = None
    angle_rad: float | None = None
    length_px: float | None = None
    confidence: float = Field(ge=0.0, le=1.0, default=0.5)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ScanResponse(BaseModel):
    scan_id: str
    quality_metrics: dict[str, float]
    guidance_messages: list[str]
    paper_quad: list[list[float]] | None = None
    processed_image_b64: str
    annotated_image_b64: str | None = None
    original_size: list[int]
    corrected_size: list[int]
    primitives: list[DetectedPrimitive]
    primitive_counts: dict[str, int]
    is_blank: bool = False
    processing_time_ms: float = 0.0


class GraphNode(BaseModel):
    id: str
    type: str
    label: str
    position: list[float] = Field(default_factory=lambda: [0.0, 0.0])
    confidence: float = 1.0
    properties: dict[str, Any] = Field(default_factory=dict)


class GraphEdge(BaseModel):
    source: str
    target: str
    relation: Literal[
        "attached_to",
        "connected_to",
        "resting_on",
        "rotates_around",
        "suspended_from",
        "collides_with",
        "acts_on",
    ]
    confidence: float = 1.0
    properties: dict[str, Any] = Field(default_factory=dict)


class DiagramGraph(BaseModel):
    nodes: list[GraphNode] = Field(default_factory=list)
    edges: list[GraphEdge] = Field(default_factory=list)


class RecognitionCandidate(BaseModel):
    system_type: SystemType
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str
    matched_primitives: list[str] = Field(default_factory=list)


class SemanticObject(BaseModel):
    id: str
    type: str
    label: str | None = None
    position: list[float] = Field(default_factory=lambda: [0.0, 0.0])
    mass: float | None = None
    radius: float | None = None
    confidence: float = 1.0
    source_primitive_id: str | None = None
    properties: dict[str, Any] = Field(default_factory=dict)


class ConstraintSpec(BaseModel):
    type: str
    from_id: str = Field(alias="from")
    to_id: str = Field(alias="to")
    length: float | None = None
    properties: dict[str, Any] = Field(default_factory=dict)

    model_config = {"populate_by_name": True}


class SolverConfig(BaseModel):
    method: SolverMethod = "rk4"
    time_step: float = Field(default=0.002, gt=0.0, le=0.2)


class CanonicalDiagram(BaseModel):
    schema_version: str = "1.0"
    experiment_id: str | None = None
    system_type: SystemType = "unknown"
    confidence: float = Field(ge=0.0, le=1.0, default=0.0)
    coordinate_system: CoordinateSystem = Field(default_factory=CoordinateSystem)
    objects: list[SemanticObject] = Field(default_factory=list)
    constraints: list[ConstraintSpec] = Field(default_factory=list)
    parameters: dict[str, Any] = Field(default_factory=dict)
    parameter_sources: dict[str, ParameterSource] = Field(default_factory=dict)
    solver: SolverConfig = Field(default_factory=SolverConfig)


class RecognizeRequest(BaseModel):
    primitives: list[DetectedPrimitive]
    image_size: list[int] = Field(default_factory=lambda: [800, 600])
    is_blank: bool = False
    user_hints: dict[str, Any] = Field(default_factory=dict)


class RecognizeResponse(BaseModel):
    schema_version: str = "1.0"
    system_type: SystemType
    confidence: float = Field(ge=0.0, le=1.0)
    is_rejected: bool = False
    rejection_reason: str | None = None
    ambiguous: bool = False
    candidates: list[RecognitionCandidate] = Field(default_factory=list)
    graph: DiagramGraph = Field(default_factory=DiagramGraph)
    objects: list[SemanticObject] = Field(default_factory=list)
    constraints: list[ConstraintSpec] = Field(default_factory=list)
    parameters: dict[str, Any] = Field(default_factory=dict)
    parameter_sources: dict[str, ParameterSource] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    calibration_required: bool = True
    suggested_actions: list[str] = Field(default_factory=list)


class SimulationConfig(BaseModel):
    system_type: SystemType
    parameters: dict[str, Any] = Field(default_factory=dict)
    solver: SolverConfig = Field(default_factory=SolverConfig)
    name: str | None = None


class SimulationRunRequest(BaseModel):
    session_id: str | None = None
    system_type: SystemType | None = None
    parameters: dict[str, Any] | None = None
    solver: SolverConfig | None = None
    duration: float = Field(default=10.0, gt=0.0, le=120.0)
    sample_rate: float = Field(default=60.0, ge=5.0, le=240.0)
    chaos_mode: bool = False
    chaos_delta_rad: float = Field(default=0.001, gt=0.0, le=0.5)


class SimulationDiagnostics(BaseModel):
    energy_initial: float
    energy_final: float
    max_relative_energy_drift: float
    steps_taken: int
    compute_time_ms: float
    nan_detected: bool = False
    warnings: list[str] = Field(default_factory=list)
    solver_used: str = "rk4"
    time_step_used: float = 0.002


class SimulationRunResponse(BaseModel):
    session_id: str
    system_type: SystemType
    solver: SolverConfig
    time: list[float]
    samples: list[dict[str, Any]]
    secondary_samples: list[dict[str, Any]] | None = None
    divergence: list[float] | None = None
    lyapunov_estimate: float | None = None
    summary: dict[str, Any]
    diagnostics: SimulationDiagnostics


class SimulationStepRequest(BaseModel):
    session_id: str
    dt: float | None = Field(default=None, gt=0.0, le=0.5)


class SimulationParameterUpdateRequest(BaseModel):
    session_id: str
    parameters: dict[str, Any]
    solver: SolverConfig | None = None


class EquationsRequest(BaseModel):
    system_type: SystemType
    parameters: dict[str, Any] = Field(default_factory=dict)
    level: ExplanationLevel = "undergraduate"


class TutorRequest(BaseModel):
    system_type: SystemType
    parameters: dict[str, Any] = Field(default_factory=dict)
    question: str = Field(min_length=1, max_length=1000)
    simulation_summary: dict[str, Any] | None = None
    level: ExplanationLevel = "undergraduate"


class ExperimentCreate(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    description: str = ""
    system_type: SystemType
    diagram: dict[str, Any] = Field(default_factory=dict)
    parameters: dict[str, Any] = Field(default_factory=dict)
    parameter_sources: dict[str, ParameterSource] = Field(default_factory=dict)
    solver: SolverConfig = Field(default_factory=SolverConfig)
    notes: str = ""
    tags: list[str] = Field(default_factory=list)


class ExperimentUpdate(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=200)
    description: str | None = None
    system_type: SystemType | None = None
    diagram: dict[str, Any] | None = None
    parameters: dict[str, Any] | None = None
    parameter_sources: dict[str, ParameterSource] | None = None
    solver: SolverConfig | None = None
    notes: str | None = None
    tags: list[str] | None = None


class ExperimentRecord(BaseModel):
    id: str
    title: str
    description: str
    system_type: SystemType
    diagram: dict[str, Any]
    parameters: dict[str, Any]
    parameter_sources: dict[str, str]
    solver: dict[str, Any]
    notes: str
    tags: list[str]
    created_at: str
    updated_at: str


class ExportRequest(BaseModel):
    title: str = "PaperPhysics Experiment"
    system_type: SystemType
    parameters: dict[str, Any] = Field(default_factory=dict)
    parameter_sources: dict[str, str] = Field(default_factory=dict)
    solver: dict[str, Any] = Field(default_factory=dict)
    samples: list[dict[str, Any]] = Field(default_factory=list)
    summary: dict[str, Any] = Field(default_factory=dict)
    diagnostics: dict[str, Any] = Field(default_factory=dict)
    equations: list[dict[str, Any]] = Field(default_factory=list)
    notes: str = ""
    assumptions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class ReversePhysicsRequest(BaseModel):
    system_type: Literal["simple_pendulum", "spring_mass", "projectile", "free_fall"]
    times: list[float]
    observations: list[float]
    secondary_observations: list[float] | None = None
    known_parameters: dict[str, float] = Field(default_factory=dict)


class EquationDiscoveryRequest(BaseModel):
    times: list[float]
    positions: list[float]
    velocities: list[float] | None = None
    poly_degree: int = Field(default=3, ge=1, le=4)
    sparsity_threshold: float = Field(default=0.05, ge=0.001, le=1.0)
