"""Turns database rows into agent requests, runs the agent and saves the result."""
from __future__ import annotations

import logging
import threading

from sqlalchemy import select, update
from sqlalchemy.orm import Session, sessionmaker

from agent.graph import build_graph, run_settings
from backend.auth import audit
from backend.models import (
    AgentRun, EvidenceReference, LabRecord, ModelVersion, Patient, PredictionRecord,
    ReportRecord, Review, ToolLog, User, utc_now,
)

LOGGER = logging.getLogger("surgialert.records")
UNFINISHED = ("queued", "running")
REVIEW_STATUS = {"approve": "approved", "reject": "rejected", "needs_changes": "needs_changes"}
RUN_LOCK = threading.Lock()  # one agent run at a time: the GPU is small


class ServicePredictor:
    """Lets the agent use the models that the API has already loaded."""

    def __init__(self, service):
        self.service = service

    def turnaround_min(self) -> float:
        return self.service.info()["lab_turnaround_min"]

    def predict(self, data: dict, explain: bool = True) -> dict:
        return self.service.predict(
            data["patient"], data["labs"], data["checkpoint_h"], explain)


def _time(value) -> str | None:
    return None if value is None else value.isoformat(timespec="seconds") + "Z"


def _lab(lab: LabRecord) -> dict:
    return {"name": lab.name, "result": lab.result, "time_h": lab.time_h}


def patient_view(patient: Patient, with_labs: bool = True) -> dict:
    view = {"id": patient.id, "reference": patient.reference, "synthetic": patient.synthetic,
            "created_at": _time(patient.created_at), "patient": patient.clinical}
    if with_labs:
        view["labs"] = [_lab(x) for x in patient.labs]
    return view


def agent_request(patient: Patient, checkpoint_h: int) -> dict:
    return {"patient_reference": patient.reference, "checkpoint_h": checkpoint_h,
            "patient": patient.clinical, "labs": [_lab(x) for x in patient.labs]}


def _rows(session: Session, table, run_id: str, order) -> list:
    return list(session.scalars(select(table).where(table.run_id == run_id).order_by(order)))


def _columns(row, *names) -> dict:
    return {name: getattr(row, name) for name in names}


def run_view(session: Session, run: AgentRun, full: bool = True) -> dict:
    newer = session.scalar(select(LabRecord.id).where(
        LabRecord.patient_id == run.patient_id, LabRecord.created_at > run.created_at).limit(1))
    view = {
        **_columns(run, "id", "patient_id", "checkpoint_h", "use_llm", "status", "errors",
                   "model_version"),
        "created_at": _time(run.created_at), "finished_at": _time(run.finished_at),
        "newer_data_available": newer is not None,
        "predictions": [
            _columns(p, "target", "state", "probability", "threshold", "above_threshold",
                     "model")
            for p in _rows(session, PredictionRecord, run.id, PredictionRecord.id)],
    }
    if not full:
        return view
    report = session.get(ReportRecord, run.id)
    review = session.get(Review, run.id)
    view.update(
        snapshot=run.snapshot,
        # The stored report is never edited; the current status is added on reading.
        report={**report.body, "status": run.status} if report else None,
        evidence=[_columns(e, "target", "ref", "pmcid", "title", "url", "published", "score")
                  for e in _rows(session, EvidenceReference, run.id, EvidenceReference.id)],
        trace=[_columns(t, "tool", "status", "attempts", "duration_ms")
               for t in _rows(session, ToolLog, run.id, ToolLog.position)],
        review=None if review is None else {
            "decision": review.decision, "comment": review.comment,
            "reviewer": session.get(User, review.reviewer_id).username,
            "created_at": _time(review.created_at)},
    )
    return view


def _save_result(session: Session, run: AgentRun, state: dict, model_info: dict) -> None:
    run.status = state.get("status", "failed")
    run.errors = state.get("errors", [])
    run.snapshot = state.get("snapshot")
    for position, entry in enumerate(state.get("log", [])):
        session.add(ToolLog(run_id=run.id, position=position, **{
            k: entry[k] for k in ("tool", "status", "attempts", "duration_ms")}))
    prediction = state.get("prediction")
    if prediction:
        version = prediction["model_version"]
        if session.get(ModelVersion, version) is None:
            session.add(ModelVersion(version=version, info=model_info))
            session.flush()
        run.model_version = version
        for result in prediction["results"]:
            session.add(PredictionRecord(run_id=run.id, **{k: result[k] for k in (
                "target", "state", "probability", "threshold", "above_threshold", "model")}))
    report = state.get("report")
    if report:
        session.add(ReportRecord(run_id=run.id, body=report))
        for finding in report["findings"]:
            for p in (finding["evidence"] or {}).get("passages", []):
                session.add(EvidenceReference(
                    run_id=run.id, target=finding["target"],
                    **{k: p[k] for k in ("ref", "pmcid", "title", "url", "published", "score")}))


def execute_run(sessions: sessionmaker, run_id: str, predictor, model_info: dict,
                search_factory) -> None:
    """Background job: run the agent and store everything it produced."""
    with RUN_LOCK:
        with sessions() as session:
            run = session.get(AgentRun, run_id)
            run.status = "running"
            session.commit()
            request, use_llm = run.input_data, run.use_llm
        try:
            store, llm, approved_ids = search_factory(use_llm)
            graph = build_graph(predictor, store, llm, approved_ids)
            settings = run_settings(run_id)
            graph.invoke({"request": request}, settings)
            state = graph.get_state(settings).values
            with sessions() as session:
                run = session.get(AgentRun, run_id)
                _save_result(session, run, state, model_info)
                run.finished_at = utc_now()
                audit(session, run.requested_by, "run_finished", run_id)
                session.commit()
        except Exception as error:  # the run must never stay "running"
            LOGGER.exception("Agent run %s failed", run_id)
            with sessions() as session:
                run = session.get(AgentRun, run_id)
                run.status, run.finished_at = "failed", utc_now()
                run.errors = [f"Run failed ({type(error).__name__}). See the server log."]
                session.commit()


def close_interrupted_runs(sessions: sessionmaker) -> None:
    """Runs left unfinished by a server stop cannot continue."""
    with sessions() as session:
        session.execute(update(AgentRun).where(AgentRun.status.in_(UNFINISHED)).values(
            status="failed", finished_at=utc_now(),
            errors=["The server stopped during this run. Start a new run."]))
        session.commit()


def review_run(session: Session, run_id: str, user: User, decision: str, comment: str) -> bool:
    """Record one decision. False when the run is not waiting for a review."""
    changed = session.execute(
        update(AgentRun)
        .where(AgentRun.id == run_id, AgentRun.status == "pending_review")
        .values(status=REVIEW_STATUS[decision])).rowcount
    if changed != 1:
        session.rollback()
        return False
    session.add(Review(run_id=run_id, reviewer_id=user.id, decision=decision, comment=comment))
    audit(session, user.id, f"review_{decision}", run_id)
    session.commit()
    return True