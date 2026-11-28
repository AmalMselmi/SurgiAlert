"""Retrieval evaluation: semantic search against the keyword baseline.

A passage counts as relevant when its document has the expected topic. This is a
coarse measure, so also read the retrieved passages yourself.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ml.audit.run_audit import md_table
from rag import config
from rag.store import KeywordStore


def load_questions(path: Path = config.QUESTIONS_FILE) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def run_search(store, questions: list[dict]) -> list[dict]:
    results = []
    for q in questions:
        hits = store.search(q["question"], config.TOP_K)
        ranks = [i for i, h in enumerate(hits, start=1) if h["topic"] == q["topic"]]
        results.append({**q, "rank": ranks[0] if ranks else None,
                        "top_score": hits[0]["score"] if hits else 0.0})
    return results


def ranking_scores(results: list[dict]) -> dict:
    inside = [r for r in results if r["topic"]]
    if not inside:
        return {"questions": 0}
    return {
        "questions": len(inside),
        "hit@1": round(float(np.mean([r["rank"] == 1 for r in inside])), 3),
        f"hit@{config.TOP_K}": round(float(np.mean([r["rank"] is not None for r in inside])), 3),
        "mrr": round(float(np.mean([1 / r["rank"] if r["rank"] else 0 for r in inside])), 3),
    }


def threshold_accuracy(results: list[dict], threshold: float) -> dict:
    """How well the score separates answerable from out-of-scope questions."""
    inside = [r["top_score"] >= threshold for r in results if r["topic"]]
    outside = [r["top_score"] < threshold for r in results if not r["topic"]]
    answered = float(np.mean(inside)) if inside else 0.0
    refused = float(np.mean(outside)) if outside else 0.0
    return {"in_scope_answered": round(answered, 3), "out_of_scope_refused": round(refused, 3),
            "balanced_accuracy": round((answered + refused) / 2, 3)}


def best_threshold(results: list[dict]) -> float:
    """A midpoint between two neighbouring scores. Use development questions only."""
    scores = sorted({r["top_score"] for r in results})
    candidates = [(a + b) / 2 for a, b in zip(scores, scores[1:])] or scores
    return float(max(candidates,
                     key=lambda t: threshold_accuracy(results, t)["balanced_accuracy"]))


def evaluate(store, questions: list[dict], report: Path = config.EVAL_REPORT) -> dict:
    stores = {"semantic": store, "keyword baseline": KeywordStore(store.chunks)}
    ranking, thresholds, details = [], [], []
    summary = {}
    for name, current in stores.items():
        results = run_search(current, questions)
        dev = [r for r in results if r["split"] == "dev"]
        test = [r for r in results if r["split"] == "test"]
        threshold = best_threshold(dev)
        ranking.append({"method": name, **ranking_scores(test)})
        thresholds.append({"method": name, "threshold_from_dev": round(threshold, 3),
                           **threshold_accuracy(test, threshold)})
        summary[name] = {"threshold": threshold, **ranking[-1], **thresholds[-1]}
        details += [{"method": name, "split": r["split"], "question": r["question"],
                     "expected": r["topic"] or "out of scope", "rank": r["rank"] or "-",
                     "top_score": round(r["top_score"], 3)} for r in results]
    text = f"""# Retrieval evaluation (generated)

Corpus: {len({c['pmcid'] for c in store.chunks})} documents, {len(store.chunks)} passages.
Relevance is judged by document topic. The question set is small and written by the team.

## Ranking on test questions
{md_table(ranking)}
## Refusing out-of-scope questions (threshold chosen on dev, measured on test)
{md_table(thresholds)}
## Every question
{md_table(details)}
"""
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(text, encoding="utf-8")
    return summary