"""Command line of the agent.

    python -m agent.cli run examples/demo_patient.json [--no-llm] [--api URL] [--no-review]
    python -m agent.cli ask "What about the kidney?"
    python -m agent.cli graph
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

from langgraph.types import Command

from agent import config
from agent.graph import DECISIONS, build_graph, run_settings
from agent.predictors import ApiPredictor, LocalPredictor
from agent.questions import answer_report_question
from agent.tools import to_markdown
from rag import config as rag_config
from rag import corpus
from rag.ollama import Ollama, OllamaError
from rag.store import VectorStore


def _search_tools(use_llm: bool):
    """Return (store, llm, approved ids). The store is None if there is no index."""
    ollama = Ollama()
    try:
        store = VectorStore(rag_config.INDEX_DIR, ollama)
        ids = set(corpus.approved(corpus.read_sources())["pmcid"])
    except (FileNotFoundError, ValueError) as error:
        print(f"Warning: {error}")
        store, ids = None, set()
    return store, ollama if use_llm else None, ids


def save_run(run_id: str, state: dict) -> Path:
    config.RUNS_DIR.mkdir(parents=True, exist_ok=True)
    keep = ("status", "errors", "log", "report", "review")
    record = {"run_id": run_id, "saved_utc": datetime.now(timezone.utc).isoformat(),
              **{k: state[k] for k in keep if k in state}}
    path = config.RUNS_DIR / f"{run_id}.json"
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    if "report" in state:
        path.with_suffix(".md").write_text(to_markdown(state["report"]), encoding="utf-8")
    return path


def do_run(args) -> None:
    request = json.loads(Path(args.request).read_text(encoding="utf-8-sig"))
    predictor = ApiPredictor(args.api) if args.api else LocalPredictor()
    store, llm, ids = _search_tools(not args.no_llm)
    app = build_graph(predictor, store, llm, ids)
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    settings = run_settings(run_id)
    print("Agent running. With the language model this can take several minutes.")
    for update in app.stream({"request": request}, settings, stream_mode="updates"):
        for node, change in update.items():
            for entry in (change or {}).get("log", []) if isinstance(change, dict) else []:
                print(f"  {entry['tool']:<28} {entry['status']:<8} {entry['duration_ms']} ms")
    state = app.get_state(settings).values
    path = save_run(run_id, state)
    print(f"\nSTATUS: {state.get('status')}")
    for error in state.get("errors", []):
        print(f"  ! {error}")
    if state.get("status") != "pending_review":
        sys.exit(1)
    print("\n" + to_markdown(state["report"]))
    if not args.no_review:
        decision = input(f"Decision ({' / '.join(DECISIONS)}, empty to skip): ").strip()
        if decision:
            answer = {"decision": decision, "reviewer": input("Reviewer name: "),
                      "comment": input("Comment: ")}
            state = app.invoke(Command(resume=answer), settings)
            path = save_run(run_id, state)
            print(f"STATUS: {state['status']}")
    print(f"Saved: {path}")


def do_ask(args) -> None:
    runs = sorted(config.RUNS_DIR.glob("*.json"))
    reports = [r for r in (json.loads(p.read_text(encoding="utf-8")) for p in runs)
               if "report" in r]
    if not reports:
        sys.exit("No report yet. Run: python -m agent.cli run examples/demo_patient.json")
    store, llm, _ = _search_tools(True)
    result = answer_report_question(reports[-1]["report"], args.question, store, llm)
    print(f"Report: {reports[-1]['run_id']}\nAnswer from: {result['origin']}\n{result['answer']}")


def do_graph(_args) -> None:
    print(build_graph(predictor=None).get_graph().draw_mermaid())


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="SurgiAlert agent")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("request")
    run.add_argument("--no-llm", action="store_true")
    run.add_argument("--api", help="for example http://127.0.0.1:8000")
    run.add_argument("--no-review", action="store_true")
    run.set_defaults(function=do_run)
    ask = commands.add_parser("ask")
    ask.add_argument("question")
    ask.set_defaults(function=do_ask)
    commands.add_parser("graph").set_defaults(function=do_graph)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    try:
        args.function(args)
    except (FileNotFoundError, ValueError, OllamaError) as error:
        sys.exit(f"ERROR: {error}")


if __name__ == "__main__":
    main()