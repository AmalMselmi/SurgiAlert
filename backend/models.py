"""Database tables. All times are UTC."""
from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import JSON, ForeignKey, String, Text, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(primary_key=True)
    username: Mapped[str] = mapped_column(String(64), unique=True)
    password_hash: Mapped[str] = mapped_column(String(200))
    role: Mapped[str] = mapped_column(String(16))  # clinician | viewer


class AuthToken(Base):
    __tablename__ = "auth_tokens"
    token_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"))
    expires_at: Mapped[datetime]


class Patient(Base):
    """Synthetic demonstration patients only."""

    __tablename__ = "patients"
    id: Mapped[int] = mapped_column(primary_key=True)
    reference: Mapped[str] = mapped_column(String(64), unique=True)
    clinical: Mapped[dict] = mapped_column(JSON)
    synthetic: Mapped[bool] = mapped_column(default=True)
    created_at: Mapped[datetime] = mapped_column(default=utc_now)
    labs: Mapped[list[LabRecord]] = relationship(
        order_by="LabRecord.time_h, LabRecord.id", cascade="all, delete-orphan")


class LabRecord(Base):
    __tablename__ = "lab_results"
    id: Mapped[int] = mapped_column(primary_key=True)
    patient_id: Mapped[int] = mapped_column(ForeignKey("patients.id"), index=True)
    name: Mapped[str] = mapped_column(String(16))
    result: Mapped[float]
    time_h: Mapped[float]
    created_at: Mapped[datetime] = mapped_column(default=utc_now)


class ModelVersion(Base):
    __tablename__ = "model_versions"
    version: Mapped[str] = mapped_column(String(64), primary_key=True)
    info: Mapped[dict] = mapped_column(JSON)
    first_used_at: Mapped[datetime] = mapped_column(default=utc_now)


class AgentRun(Base):
    """One monitoring request: its input snapshot, outcome and trace."""

    __tablename__ = "agent_runs"
    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    patient_id: Mapped[int] = mapped_column(ForeignKey("patients.id"), index=True)
    requested_by: Mapped[int] = mapped_column(ForeignKey("users.id"))
    checkpoint_h: Mapped[int]
    use_llm: Mapped[bool]
    status: Mapped[str] = mapped_column(String(24))
    created_at: Mapped[datetime] = mapped_column(default=utc_now)
    finished_at: Mapped[datetime | None]
    input_data: Mapped[dict] = mapped_column(JSON)  # exactly what the agent received
    snapshot: Mapped[dict | None] = mapped_column(JSON)
    errors: Mapped[list] = mapped_column(JSON, default=list)
    model_version: Mapped[str | None] = mapped_column(ForeignKey("model_versions.version"))


class PredictionRecord(Base):
    __tablename__ = "predictions"
    __table_args__ = (UniqueConstraint("run_id", "target"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("agent_runs.id"), index=True)
    target: Mapped[str] = mapped_column(String(32))
    state: Mapped[str] = mapped_column(String(32))
    probability: Mapped[float | None]
    threshold: Mapped[float]
    above_threshold: Mapped[bool | None]
    model: Mapped[str] = mapped_column(String(32))


class ReportRecord(Base):
    __tablename__ = "reports"
    run_id: Mapped[str] = mapped_column(ForeignKey("agent_runs.id"), primary_key=True)
    body: Mapped[dict] = mapped_column(JSON)  # never edited after creation


class EvidenceReference(Base):
    __tablename__ = "evidence_references"
    id: Mapped[int] = mapped_column(primary_key=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("agent_runs.id"), index=True)
    target: Mapped[str] = mapped_column(String(32))
    ref: Mapped[int]
    pmcid: Mapped[str] = mapped_column(String(24))
    title: Mapped[str] = mapped_column(Text)
    url: Mapped[str] = mapped_column(Text)
    published: Mapped[str] = mapped_column(String(24))
    score: Mapped[float]


class Review(Base):
    __tablename__ = "reviews"
    run_id: Mapped[str] = mapped_column(ForeignKey("agent_runs.id"), primary_key=True)
    reviewer_id: Mapped[int] = mapped_column(ForeignKey("users.id"))
    decision: Mapped[str] = mapped_column(String(16))
    comment: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(default=utc_now)


class ToolLog(Base):
    __tablename__ = "tool_logs"
    id: Mapped[int] = mapped_column(primary_key=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("agent_runs.id"), index=True)
    position: Mapped[int]
    tool: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(16))
    attempts: Mapped[int]
    duration_ms: Mapped[int]


class AuditEvent(Base):
    """Who did what, and when. Holds identifiers, never patient values."""

    __tablename__ = "audit_events"
    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int | None] = mapped_column(ForeignKey("users.id"))
    action: Mapped[str] = mapped_column(String(32))
    entity: Mapped[str] = mapped_column(String(80), default="")
    at: Mapped[datetime] = mapped_column(default=utc_now)