from __future__ import annotations

import base64
import json
import sys
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from sqlalchemy.orm import Session

from app.core.config import BASE_DIR, settings
from app.database.db import (
    create_experiment,
    delete_experiment,
    get_db,
    get_experiment,
    list_experiments,
    update_experiment,
)
from app.exports.exporter import export_csv, export_json, export_pdf_report
from app.mathematics import ask_tutor, derive_system, generate_equations
from app.physics import (
    SUPPORTED_SOLVERS,
    SimulationNumericalError,
    SimulationSessionManager,
    list_systems_metadata,
    run_simulation,
)
from app.recognition import (
    convert_diagram_to_simulation,
    recognize_diagram,
    validate_diagram,
)
from app.schemas.models import (
    EquationDiscoveryRequest,
    EquationsRequest,
    ExperimentCreate,
    ExperimentUpdate,
    ExportRequest,
    RecognizeRequest,
    ReversePhysicsRequest,
    SimulationConfig,
    SimulationParameterUpdateRequest,
    SimulationRunRequest,
    SimulationStepRequest,
    TutorRequest,
)
from app.tracking import discover_equation, fit_reverse_physics
from app.vision import scan_image

router = APIRouter()
session_manager = SimulationSessionManager()

EXAMPLES_DIR = BASE_DIR.parent / "examples" / "drawings"
ALLOWED_IMAGE_TYPES = {"image/png", "image/jpeg", "image/jpg", "image/webp"}


def _check_ml_available() -> bool:
    try:
        ml_path = BASE_DIR.parent / "machine-learning"
        if str(ml_path) not in sys.path:
            sys.path.insert(0, str(ml_path))
        from inference.classifier import DiagramClassifier

        return DiagramClassifier().is_available()
    except Exception:
        return False


def _check_ollama_available() -> bool:
    if not settings.ollama_model:
        return False
    try:
        import httpx

        with httpx.Client(timeout=0.35) as client:
            r = client.get(f"{settings.ollama_base_url.rstrip('/')}/api/tags")
            return r.status_code == 200
    except Exception:
        return False


def _read_and_validate_image(upload_bytes: bytes, content_type: str | None) -> bytes:
    if not upload_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")
    if len(upload_bytes) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"Image exceeds maximum allowed size ({settings.max_upload_bytes // (1024 * 1024)} MB).",
        )
    if content_type and content_type.lower() not in ALLOWED_IMAGE_TYPES:
        # Still inspect magic bytes as a safeguard for browser/client quirks
        is_png = upload_bytes.startswith(b"\x89PNG\r\n\x1a\n")
        is_jpg = upload_bytes.startswith(b"\xff\xd8\xff")
        is_webp = len(upload_bytes) > 12 and upload_bytes[:4] == b"RIFF" and upload_bytes[8:12] == b"WEBP"
        if not (is_png or is_jpg or is_webp):
            raise HTTPException(status_code=415, detail="Unsupported image format. Use PNG, JPEG, or WebP.")
    return upload_bytes


# ── Health & Catalog ──────────────────────────────────────────────────────────

@router.get("/api/health")
def health_check() -> dict[str, Any]:
    return {
        "status": "ok",
        "app": settings.app_name,
        "version": settings.app_version,
        "schema_version": settings.schema_version,
        "python_version": sys.version.split()[0],
        "available_systems": [m["system_type"] for m in list_systems_metadata()],
        "available_solvers": list(SUPPORTED_SOLVERS),
        "ml_model_available": _check_ml_available(),
        "ollama_available": _check_ollama_available(),
    }


@router.get("/api/systems")
def get_systems() -> dict[str, Any]:
    return {"schema_version": settings.schema_version, "systems": list_systems_metadata()}


@router.get("/api/examples")
def list_example_drawings() -> dict[str, Any]:
    if not EXAMPLES_DIR.exists():
        return {"examples": []}
    files = sorted(p.name for p in EXAMPLES_DIR.glob("*.png"))
    return {
        "examples": [
            {
                "filename": name,
                "label": name.replace(".png", "").replace("_", " ").title(),
                "url": f"/api/examples/{name}",
            }
            for name in files
        ]
    }


@router.get("/api/examples/{filename}")
def get_example_drawing(filename: str):
    if "/" in filename or "\\" in filename or ".." in filename or not filename.endswith(".png"):
        raise HTTPException(status_code=400, detail="Invalid example filename.")
    target = (EXAMPLES_DIR / filename).resolve()
    if not target.exists() or target.parent != EXAMPLES_DIR.resolve():
        raise HTTPException(status_code=404, detail="Example drawing not found.")
    return FileResponse(target, media_type="image/png")


# ── Vision & Recognition ──────────────────────────────────────────────────────

@router.post("/api/scan")
async def api_scan(
    file: UploadFile = File(...),
    rotation_deg: float = Form(default=0.0),
    auto_deskew: bool = Form(default=True),
    block_size: int = Form(default=31),
    threshold_c: int = Form(default=10),
    crop: str | None = Form(default=None),
) -> dict[str, Any]:
    raw = await file.read()
    img_bytes = _read_and_validate_image(raw, file.content_type)
    options: dict[str, Any] = {
        "rotation_deg": rotation_deg,
        "auto_deskew": auto_deskew,
        "block_size": block_size,
        "threshold_c": threshold_c,
    }
    if crop:
        try:
            options["crop"] = json.loads(crop)
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail="Invalid crop JSON.") from exc
    try:
        return scan_image(img_bytes, options=options)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/api/recognize")
def api_recognize(req: RecognizeRequest) -> dict[str, Any]:
    try:
        primitives = [p.model_dump() for p in req.primitives]
        return recognize_diagram(
            primitives=primitives,
            image_size=req.image_size,
            is_blank=req.is_blank,
            user_hints=req.user_hints,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/api/scan-and-recognize")
async def api_scan_and_recognize(
    file: UploadFile = File(...),
    rotation_deg: float = Form(default=0.0),
    auto_deskew: bool = Form(default=True),
    threshold_c: int = Form(default=10),
) -> dict[str, Any]:
    raw = await file.read()
    img_bytes = _read_and_validate_image(raw, file.content_type)
    try:
        scan_result = scan_image(
            img_bytes,
            options={"rotation_deg": rotation_deg, "auto_deskew": auto_deskew, "threshold_c": threshold_c},
        )
        recognition = recognize_diagram(
            primitives=scan_result["primitives"],
            image_size=scan_result["corrected_size"],
            is_blank=scan_result["is_blank"],
        )
        return {"scan": scan_result, "recognition": recognition}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/api/diagram/validate")
def api_diagram_validate(diagram: dict[str, Any]) -> dict[str, Any]:
    return validate_diagram(diagram)


@router.post("/api/diagram/convert")
def api_diagram_convert(diagram: dict[str, Any]) -> dict[str, Any]:
    try:
        return convert_diagram_to_simulation(diagram)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# ── Simulation ────────────────────────────────────────────────────────────────

@router.post("/api/simulation/create")
def api_simulation_create(cfg: SimulationConfig) -> dict[str, Any]:
    try:
        return session_manager.create(
            system_type=cfg.system_type,
            parameters=cfg.parameters,
            solver_method=cfg.solver.method,
            time_step=cfg.solver.time_step,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/api/simulation/run")
def api_simulation_run(req: SimulationRunRequest) -> dict[str, Any]:
    try:
        system_type = req.system_type
        parameters = req.parameters
        solver_method = req.solver.method if req.solver else None
        time_step = req.solver.time_step if req.solver else None

        if req.session_id and (system_type is None or parameters is None):
            try:
                sess = session_manager.get(req.session_id)
                system_type = system_type or sess.system_type
                parameters = parameters if parameters is not None else sess.parameters
                solver_method = solver_method or sess.solver_method
                time_step = time_step if time_step is not None else sess.time_step
            except KeyError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc

        if not system_type:
            raise HTTPException(status_code=400, detail="Either system_type or an existing session_id is required.")

        return run_simulation(
            system_type=system_type,
            parameters=parameters,
            solver_method=solver_method,
            time_step=time_step,
            duration=min(req.duration, settings.max_simulation_duration),
            sample_rate=req.sample_rate,
            chaos_mode=req.chaos_mode,
            chaos_delta_rad=req.chaos_delta_rad,
            session_id=req.session_id,
        )
    except SimulationNumericalError as exc:
        raise HTTPException(status_code=422, detail=f"Numerical instability: {exc}") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/api/simulation/step")
def api_simulation_step(req: SimulationStepRequest) -> dict[str, Any]:
    try:
        return session_manager.step(req.session_id, dt=req.dt)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except SimulationNumericalError as exc:
        raise HTTPException(status_code=422, detail=f"Numerical instability: {exc}") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/api/simulation/reset")
def api_simulation_reset(payload: dict[str, Any]) -> dict[str, Any]:
    sid = payload.get("session_id")
    if not sid:
        raise HTTPException(status_code=400, detail="session_id is required.")
    try:
        return session_manager.reset(sid)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/api/simulation/parameters")
def api_simulation_parameters(req: SimulationParameterUpdateRequest) -> dict[str, Any]:
    try:
        return session_manager.update_parameters(
            session_id=req.session_id,
            parameters=req.parameters,
            solver_method=req.solver.method if req.solver else None,
            time_step=req.solver.time_step if req.solver else None,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.websocket("/ws/simulation/{session_id}")
async def ws_simulation(websocket: WebSocket, session_id: str) -> None:
    await websocket.accept()
    try:
        while True:
            msg = await websocket.receive_json()
            action = msg.get("action")
            try:
                if action == "create":
                    res = session_manager.create(
                        system_type=msg["system_type"],
                        parameters=msg.get("parameters", {}),
                        solver_method=msg.get("solver", {}).get("method"),
                        time_step=msg.get("solver", {}).get("time_step"),
                        session_id=session_id,
                    )
                    await websocket.send_json({"type": "created", **res})
                elif action == "step":
                    res = session_manager.step(session_id, dt=msg.get("dt"))
                    await websocket.send_json({"type": "frame", **res})
                elif action == "rewind":
                    res = session_manager.rewind(session_id, steps=int(msg.get("steps", 1)))
                    await websocket.send_json({"type": "rewind", **res})
                elif action == "reset":
                    res = session_manager.reset(session_id)
                    await websocket.send_json({"type": "reset", **res})
                elif action == "update_params":
                    res = session_manager.update_parameters(
                        session_id=session_id,
                        parameters=msg.get("parameters", {}),
                        solver_method=msg.get("solver", {}).get("method") if msg.get("solver") else None,
                        time_step=msg.get("solver", {}).get("time_step") if msg.get("solver") else None,
                    )
                    await websocket.send_json({"type": "updated", **res})
                elif action == "ping":
                    await websocket.send_json({"type": "pong"})
                else:
                    await websocket.send_json({"type": "error", "detail": f"Unknown action: {action}"})
            except (KeyError, ValueError, SimulationNumericalError) as exc:
                await websocket.send_json({"type": "error", "detail": str(exc)})
    except WebSocketDisconnect:
        return


# ── Mathematics & Tutor ───────────────────────────────────────────────────────

@router.post("/api/equations/generate")
def api_equations_generate(req: EquationsRequest) -> dict[str, Any]:
    try:
        return generate_equations(req.system_type, req.parameters, level=req.level)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/api/equations/derive")
def api_equations_derive(req: EquationsRequest) -> dict[str, Any]:
    try:
        return derive_system(req.system_type, req.parameters, level=req.level)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/api/tutor/ask")
def api_tutor_ask(req: TutorRequest) -> dict[str, Any]:
    try:
        return ask_tutor(
            system_type=req.system_type,
            parameters=req.parameters,
            question=req.question,
            simulation_summary=req.simulation_summary,
            level=req.level,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# ── Research Tools (Experimental) ─────────────────────────────────────────────

@router.post("/api/reverse-physics/fit")
def api_reverse_physics_fit(req: ReversePhysicsRequest) -> dict[str, Any]:
    try:
        return fit_reverse_physics(
            system_type=req.system_type,
            times=req.times,
            observations=req.observations,
            known_parameters=req.known_parameters,
            secondary_observations=req.secondary_observations,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/api/equation-discovery/analyze")
def api_equation_discovery(req: EquationDiscoveryRequest) -> dict[str, Any]:
    try:
        return discover_equation(
            times=req.times,
            positions=req.positions,
            velocities=req.velocities,
            poly_degree=req.poly_degree,
            sparsity_threshold=req.sparsity_threshold,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# ── Experiments CRUD (SQLite) ─────────────────────────────────────────────────

@router.get("/api/experiments")
def api_list_experiments(
    system_type: str | None = Query(default=None),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    return {"experiments": list_experiments(db, system_type=system_type)}


@router.get("/api/experiments/{exp_id}")
def api_get_experiment(exp_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    rec = get_experiment(db, exp_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Experiment not found.")
    return rec


@router.post("/api/experiments", status_code=201)
def api_create_experiment(req: ExperimentCreate, db: Session = Depends(get_db)) -> dict[str, Any]:
    return create_experiment(db, req.model_dump())


@router.put("/api/experiments/{exp_id}")
def api_update_experiment(exp_id: str, req: ExperimentUpdate, db: Session = Depends(get_db)) -> dict[str, Any]:
    updated = update_experiment(db, exp_id, req.model_dump(exclude_unset=True))
    if not updated:
        raise HTTPException(status_code=404, detail="Experiment not found.")
    return updated


@router.delete("/api/experiments/{exp_id}")
def api_delete_experiment(exp_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    deleted = delete_experiment(db, exp_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Experiment not found.")
    return {"deleted": True, "id": exp_id}


# ── Exports ───────────────────────────────────────────────────────────────────

@router.post("/api/export/csv")
def api_export_csv(req: ExportRequest) -> Response:
    data = export_csv(req.samples)
    slug = req.system_type or "experiment"
    return Response(
        content=data,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="paperphysics_{slug}.csv"'},
    )


@router.post("/api/export/json")
def api_export_json(req: ExportRequest) -> Response:
    data = export_json(req.model_dump())
    slug = req.system_type or "experiment"
    return Response(
        content=data,
        media_type="application/json; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="paperphysics_{slug}.json"'},
    )


@router.post("/api/export/report")
def api_export_report(req: ExportRequest) -> Response:
    pdf_bytes = export_pdf_report(req.model_dump())
    slug = req.system_type or "experiment"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="paperphysics_{slug}_report.pdf"'},
    )
