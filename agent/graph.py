"""The LangGraph workflow: explicit state, fixed routes, logs and human review."""
from __future__ import annotations

import logging
import operator
import time
from typing import Annotated, Any, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from agent import config, tools
from agent.security import find_injection
from rag.ollama import OllamaError

LOGGER = logging.getLogger("surgialert.agent")
DECISIONS = ("approve", "reject", "needs_changes")


class AgentState(TypedDict, total=False):
    request: dict
    started: float
    status: str
    errors: Annotated[list, operator.add]  # new entries are appended
    log: Annotated[list, operator.add]
    validation: dict
    snapshot: dict
    prediction: dict
    explanations: dict
    evidence: dict
    verification: dict
    report: dict
    review: dict


class TimedModel:
    """Refuses to START a model call after the deadline. A running call is not cut."""

    def __init__(self, model, deadline: float):
        self.model, self.deadline = model, deadline

    def chat(self, *args):
        if time.monotonic() >= self.deadline:
            raise OllamaError("time limit reached")
        return self.model.chat(*args)


def call_tool(name: str, function, *args) -> tuple[Any, dict, str | None]:
    """Run a tool with limited retries. Logs hold no patient values."""
    start = time.perf_counter()
    error = None
    for attempt in range(1, config.MAX_TOOL_ATTEMPTS + 1):
        try:
            value = function(*args)
            error = None
            break
        except Exception as problem:  # a failing tool must not crash the agent
            value, error = None, f"{name} failed ({type(problem).__name__})"
            LOGGER.warning("%s, attempt %d", error, attempt)
    entry = {"tool": name, "status": "error" if error else "ok", "attempts": attempt,
             "duration_ms": round((time.perf_counter() - start) * 1000)}
    return value, entry, error


def build_graph(predictor, store=None, llm=None, approved_ids: set[str] | None = None,
                time_limit_s: float = config.TIME_LIMIT_S):
    """store and llm are optional: the agent still works and says what is missing."""
    approved_ids = approved_ids or set()

    def model_if_time(state):
        deadline = state["started"] + time_limit_s
        if llm is None or time.monotonic() >= deadline:
            return None
        return TimedModel(llm, deadline)

    def step(state_key, name, function, *args, fatal=True):
        value, entry, error = call_tool(name, function, *args)
        update = {"log": [entry]}
        if error:
            update["errors"] = [error]
            if fatal:
                update["status"] = "failed"
        else:
            update[state_key] = value
        return update

    def screen_input(state):
        hits = find_injection(state["request"])
        entry = {"tool": "detect_prompt_injection", "status": "blocked" if hits else "ok",
                 "attempts": 1, "duration_ms": 0}
        update = {"log": [entry], "started": time.monotonic()}
        if hits:
            update.update(status="blocked",
                          errors=[f"Suspicious instructions in: {', '.join(hits)}"])
        return update

    def validate(state):
        update = step("validation", "validate_patient_data",
                      tools.validate_patient_data, state["request"])
        result = update.get("validation")
        if result and not result["valid"]:
            update.update(status="invalid_data", errors=result["problems"])
        return update

    def snapshot(state):
        data = state["validation"]["data"]
        return step("snapshot", "get_patient_snapshot",
                    lambda: tools.get_patient_snapshot(data, predictor.turnaround_min()))

    def predict(state):
        return step("prediction", "predict_postoperative_risk",
                    tools.predict_postoperative_risk, predictor, state["validation"]["data"])

    def explain(state):
        return step("explanations", "explain_prediction",
                    tools.explain_prediction, state["prediction"])

    def retrieve(state):
        targets = tools.flagged(state["prediction"])
        if store is None:
            return {"errors": ["Medical evidence is unavailable (no search index)."],
                    "evidence": {},
                    "log": [{"tool": "retrieve_medical_guidance", "status": "skipped",
                             "attempts": 0, "duration_ms": 0}]}
        model = model_if_time(state)
        update = step("evidence", "retrieve_medical_guidance",
                      tools.retrieve_evidence, targets, store, model, fatal=False)
        update.setdefault("evidence", {})
        if llm is not None and model is None:
            update["errors"] = ["Time limit reached: passages shown without summaries."]
        return update

    def verify(state):
        data = state["validation"]["data"]
        return step(
            "verification", "verify_report_evidence",
            lambda: tools.verify_report_evidence(
                state["prediction"], predictor.predict(data, explain=False),
                state.get("evidence", {}), approved_ids))

    def report(state):
        if not state["verification"]["numbers_reproduced"]:
            return {"status": "failed",
                    "errors": ["The predictions could not be reproduced. No report."]}
        update = step(
            "report", "generate_monitoring_report", tools.generate_monitoring_report,
            state["validation"]["data"], state["snapshot"], state["prediction"],
            state["explanations"], state["verification"],
            state["validation"]["conflicts"], model_if_time(state))
        if "report" in update:
            update["status"] = "pending_review"
        return update

    def human_review(state):
        # The run pauses here until a person answers.
        answer = interrupt({"question": "Review the draft report", "decisions": DECISIONS})
        decision = str(answer.get("decision", ""))
        if decision not in DECISIONS or not str(answer.get("reviewer", "")).strip():
            return {"errors": ["Invalid review: the report stays pending."]}
        review = {"decision": decision, "reviewer": str(answer["reviewer"]).strip()[:64],
                  "comment": str(answer.get("comment", ""))[:1000]}
        status = {"approve": "approved", "reject": "rejected",
                  "needs_changes": "needs_changes"}[decision]
        return {"review": review, "status": status,
                "report": {**state["report"], "status": status}}

    def go_on(next_node):
        """Continue unless an earlier step stopped the run."""
        stopped = ("blocked", "invalid_data", "failed")
        return lambda state: END if state.get("status") in stopped else next_node

    def after_explain(state):
        if state.get("status") == "failed":
            return END
        return "retrieve" if tools.flagged(state["prediction"]) else "verify"

    graph = StateGraph(AgentState)
    for name, node in (("screen_input", screen_input), ("validate", validate),
                       ("snapshot", snapshot), ("predict", predict), ("explain", explain),
                       ("retrieve", retrieve), ("verify", verify), ("report", report),
                       ("human_review", human_review)):
        graph.add_node(name, node)
    graph.add_edge(START, "screen_input")
    for source, target in (("screen_input", "validate"), ("validate", "snapshot"),
                           ("snapshot", "predict"), ("predict", "explain"),
                           ("verify", "report"), ("report", "human_review")):
        graph.add_conditional_edges(source, go_on(target), [target, END])
    graph.add_conditional_edges("explain", after_explain, ["retrieve", "verify", END])
    graph.add_edge("retrieve", "verify")
    graph.add_edge("human_review", END)
    return graph.compile(checkpointer=InMemorySaver())


def run_settings(run_id: str) -> dict:
    return {"configurable": {"thread_id": run_id}, "recursion_limit": config.MAX_GRAPH_STEPS}