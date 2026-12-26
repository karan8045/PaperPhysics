from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import Column, DateTime, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import settings


class Base(DeclarativeBase):
    pass


class ExperimentORM(Base):
    __tablename__ = "experiments"

    id = Column(String(64), primary_key=True, index=True)
    title = Column(String(200), nullable=False)
    description = Column(Text, default="", nullable=False)
    system_type = Column(String(64), nullable=False, index=True)
    diagram_json = Column(Text, default="{}", nullable=False)
    parameters_json = Column(Text, default="{}", nullable=False)
    parameter_sources_json = Column(Text, default="{}", nullable=False)
    solver_json = Column(Text, default="{}", nullable=False)
    notes = Column(Text, default="", nullable=False)
    tags_json = Column(Text, default="[]", nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False)
    updated_at = Column(DateTime(timezone=True), nullable=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "description": self.description,
            "system_type": self.system_type,
            "diagram": json.loads(self.diagram_json or "{}"),
            "parameters": json.loads(self.parameters_json or "{}"),
            "parameter_sources": json.loads(self.parameter_sources_json or "{}"),
            "solver": json.loads(self.solver_json or "{}"),
            "notes": self.notes,
            "tags": json.loads(self.tags_json or "[]"),
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
        }


connect_args = {"check_same_thread": False} if settings.database_url.startswith("sqlite") else {}
engine = create_engine(settings.database_url, connect_args=connect_args, future=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def init_db() -> None:
    Base.metadata.create_all(bind=engine)


def get_db():
    db: Session = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def create_experiment(db: Session, payload: dict[str, Any]) -> dict[str, Any]:
    now = datetime.now(timezone.utc)
    rec = ExperimentORM(
        id=str(uuid.uuid4()),
        title=payload["title"],
        description=payload.get("description", ""),
        system_type=payload["system_type"],
        diagram_json=json.dumps(payload.get("diagram", {})),
        parameters_json=json.dumps(payload.get("parameters", {})),
        parameter_sources_json=json.dumps(payload.get("parameter_sources", {})),
        solver_json=json.dumps(payload.get("solver", {"method": "rk4", "time_step": 0.002})),
        notes=payload.get("notes", ""),
        tags_json=json.dumps(payload.get("tags", [])),
        created_at=now,
        updated_at=now,
    )
    db.add(rec)
    db.commit()
    db.refresh(rec)
    return rec.to_dict()


def list_experiments(db: Session, system_type: str | None = None) -> list[dict[str, Any]]:
    query = db.query(ExperimentORM)
    if system_type:
        query = query.filter(ExperimentORM.system_type == system_type)
    rows = query.order_by(ExperimentORM.updated_at.desc()).all()
    return [r.to_dict() for r in rows]


def get_experiment(db: Session, exp_id: str) -> dict[str, Any] | None:
    rec = db.query(ExperimentORM).filter(ExperimentORM.id == exp_id).first()
    return rec.to_dict() if rec else None


def update_experiment(db: Session, exp_id: str, updates: dict[str, Any]) -> dict[str, Any] | None:
    rec = db.query(ExperimentORM).filter(ExperimentORM.id == exp_id).first()
    if not rec:
        return None
    if updates.get("title") is not None:
        rec.title = updates["title"]
    if updates.get("description") is not None:
        rec.description = updates["description"]
    if updates.get("system_type") is not None:
        rec.system_type = updates["system_type"]
    if updates.get("diagram") is not None:
        rec.diagram_json = json.dumps(updates["diagram"])
    if updates.get("parameters") is not None:
        rec.parameters_json = json.dumps(updates["parameters"])
    if updates.get("parameter_sources") is not None:
        rec.parameter_sources_json = json.dumps(updates["parameter_sources"])
    if updates.get("solver") is not None:
        rec.solver_json = json.dumps(updates["solver"])
    if updates.get("notes") is not None:
        rec.notes = updates["notes"]
    if updates.get("tags") is not None:
        rec.tags_json = json.dumps(updates["tags"])
    rec.updated_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(rec)
    return rec.to_dict()


def delete_experiment(db: Session, exp_id: str) -> bool:
    rec = db.query(ExperimentORM).filter(ExperimentORM.id == exp_id).first()
    if not rec:
        return False
    db.delete(rec)
    db.commit()
    return True
