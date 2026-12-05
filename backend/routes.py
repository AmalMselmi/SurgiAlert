"""Endpoints for login, patients, agent runs, reviews, dashboard and audit."""
from __future__ import annotations

import uuid

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from agent.questions import answer_report_question
from backend import auth, records
from backend.db_schemas import (
    LabsCreate, LoginRequest, PatientCreate, QuestionCreate, ReviewCreate, RunCreate,
)
from backend.models import AgentRun, AuditEvent, LabRecord, Patient, ReportRecord, User

router = APIRouter(prefix="/api/v1")
MAX_LABS = 5000


def _found(session: Session, table, key):
    row = session.get(table, key)
    if row is None:
        raise HTTPException(404, "Not found.")
    return row


@router.post("/auth/login")
def login(body: LoginRequest, request: Request,
          session: Session = Depends(auth.get_session)) -> dict:
    return auth.login(session, request.app.state.guard, body.username, body.password)


@router.post("/auth/logout")
def logout(credentials: HTTPAuthorizationCredentials = Depends(auth.bearer),
           user: User = Depends(auth.current_user),
           session: Session = Depends(auth.get_session)) -> dict:
    auth.logout(session, credentials.credentials)
    auth.audit(session, user.id, "logout")
    session.commit()
    return {"status": "logged_out"}


@router.get("/auth/me")
def me(user: User = Depends(auth.current_user)) -> dict:
    return {"username": user.username, "role": user.role}


@router.get("/patients")
def list_patients(limit: int = 50, offset: int = 0,
                  user: User = Depends(auth.current_user),
                  session: Session = Depends(auth.get_session)) -> list[dict]:
    query = select(Patient).order_by(Patient.id).limit(min(max(limit, 1), 200))
    rows = session.scalars(query.offset(max(offset, 0)))
    return [records.patient_view(p, with_labs=False) for p in rows]


@router.post("/patients", status_code=201)
def create_patient(body: PatientCreate, user: User = Depends(auth.clinician),
                   session: Session = Depends(auth.get_session)) -> dict:
    patient = Patient(
        reference=body.reference, clinical=body.patient.model_dump(exclude_none=True),
        labs=[LabRecord(**lab.model_dump()) for lab in body.labs])
    session.add(patient)
    try:
        session.flush()
    except IntegrityError:
        raise HTTPException(409, "This reference already exists.") from None
    auth.audit(session, user.id, "patient_created", str(patient.id))
    session.commit()
    return records.patient_view(patient)


@router.get("/patients/{patient_id}")
def get_patient(patient_id: int, user: User = Depends(auth.current_user),
                session: Session = Depends(auth.get_session)) -> dict:
    patient = _found(session, Patient, patient_id)
    auth.audit(session, user.id, "patient_viewed", str(patient_id))
    session.commit()
    return records.patient_view(patient)


@router.post("/patients/{patient_id}/labs", status_code=201)
def add_labs(patient_id: int, body: LabsCreate, user: User = Depends(auth.clinician),
             session: Session = Depends(auth.get_session)) -> dict:
    patient = _found(session, Patient, patient_id)
    if len(patient.labs) + len(body.labs) > MAX_LABS:
        raise HTTPException(422, f"A patient is limited to {MAX_LABS} results.")
    patient.labs.extend(LabRecord(**lab.model_dump()) for lab in body.labs)
    auth.audit(session, user.id, "labs_added", str(patient_id))
    session.commit()
    return {"added": len(body.labs)}


@router.post("/patients/{patient_id}/runs", status_code=202)
def start_run(patient_id: int, body: RunCreate, request: Request, jobs: BackgroundTasks,
              user: User = Depends(auth.clinician),
              session: Session = Depends(auth.get_session)) -> dict:
    """Starts the agent in the background. Poll GET /runs/{id} for the result."""
    service = request.app.state.service
    if service is None:
        raise HTTPException(503, "Prediction models are not loaded.")
    patient = _found(session, Patient, patient_id)
    busy = session.scalar(select(AgentRun.id).where(
        AgentRun.patient_id == patient_id, AgentRun.status.in_(records.UNFINISHED)).limit(1))
    if busy:
        raise HTTPException(409, f"Run {busy} is still in progress for this patient.")
    run = AgentRun(
        id=uuid.uuid4().hex, patient_id=patient_id, requested_by=user.id,
        checkpoint_h=body.checkpoint_h, use_llm=body.use_llm, status="queued",
        input_data=records.agent_request(patient, body.checkpoint_h))
    session.add(run)
    auth.audit(session, user.id, "run_started", run.id)
    session.commit()
    jobs.add_task(
        records.execute_run, request.app.state.sessions, run.id,
        records.ServicePredictor(service), service.info(), request.app.state.search_factory)
    return {"id": run.id, "status": "queued"}


@router.get("/patients/{patient_id}/runs")
def history(patient_id: int, user: User = Depends(auth.current_user),
            session: Session = Depends(auth.get_session)) -> list[dict]:
    _found(session, Patient, patient_id)
    rows = session.scalars(select(AgentRun).where(AgentRun.patient_id == patient_id)
                           .order_by(AgentRun.created_at.desc()).limit(200))
    return [records.run_view(session, run, full=False) for run in rows]


@router.get("/runs/{run_id}")
def get_run(run_id: str, user: User = Depends(auth.current_user),
            session: Session = Depends(auth.get_session)) -> dict:
    return records.run_view(session, _found(session, AgentRun, run_id))


@router.post("/runs/{run_id}/review")
def review(run_id: str, body: ReviewCreate, user: User = Depends(auth.clinician),
           session: Session = Depends(auth.get_session)) -> dict:
    _found(session, AgentRun, run_id)
    if not records.review_run(session, run_id, user, body.decision, body.comment):
        raise HTTPException(409, "This run is not waiting for a review.")
    session.expire_all()
    return records.run_view(session, session.get(AgentRun, run_id))


@router.post("/runs/{run_id}/questions")
def ask(run_id: str, body: QuestionCreate, request: Request,
        user: User = Depends(auth.current_user),
        session: Session = Depends(auth.get_session)) -> dict:
    report = _found(session, ReportRecord, run_id)
    auth.audit(session, user.id, "question_asked", run_id)
    session.commit()
    try:
        store, llm, _ = request.app.state.search_factory(True)
        return answer_report_question(report.body, body.question, store, llm)
    except Exception:
        raise HTTPException(503, "The search or the language model is unavailable.") from None


@router.get("/dashboard")
def dashboard(user: User = Depends(auth.current_user),
              session: Session = Depends(auth.get_session)) -> dict:
    counts = dict(session.execute(
        select(AgentRun.status, func.count()).group_by(AgentRun.status)).all())
    rows = []
    for patient in session.scalars(select(Patient).order_by(Patient.id).limit(200)):
        run = session.scalar(select(AgentRun).where(AgentRun.patient_id == patient.id)
                             .order_by(AgentRun.created_at.desc()).limit(1))
        latest = None if run is None else records.run_view(session, run, full=False)
        rows.append({"id": patient.id, "reference": patient.reference, "latest_run": latest})
    return {"patients": len(rows), "runs_by_status": counts, "monitoring": rows}


@router.get("/audit")
def audit_log(limit: int = 100, user: User = Depends(auth.clinician),
              session: Session = Depends(auth.get_session)) -> list[dict]:
    query = (select(AuditEvent, User.username).outerjoin(User, User.id == AuditEvent.user_id)
             .order_by(AuditEvent.id.desc()).limit(min(max(limit, 1), 500)))
    return [{"at": records._time(event.at), "user": name, "action": event.action,
             "entity": event.entity} for event, name in session.execute(query)]