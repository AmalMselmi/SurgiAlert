"""Natural-language questions about a generated report.

Facts about the patient come straight from the report. General medical
questions go to the verified retrieval system. Advice and diagnosis are refused.
"""
from __future__ import annotations

import re

from agent.security import find_injection
from rag.guidance import answer_question

AREA_WORDS = {
    "kidney": r"kidney|renal|creatinine|\baki\b",
    "blood": r"\bblood\b|h(a)?emoglobin|an(a)?emia|\bhb\b",
    "coagulation": r"coagulation|platelet|clot|\binr\b",
    "electrolytes": r"electrolyte|sodium|potassium|calcium",
    "liver": r"liver|bilirubin|hepatic",
    "glucose": r"glucose|sugar|glyc(a)?emi",
    "death_or_icu_long": r"death|\bicu\b|mortality|overall|outcome",
}
ADVICE = re.compile(
    r"should (i|we|the)|(i|we) give|\btreat|\bdose|prescri|diagnos|does (the|this) patient have",
    re.I)
LITERATURE = re.compile(r"literature|research|stud(y|ies)|in general|generally", re.I)
REFUSAL = ("I cannot give a diagnosis or treatment advice. "
           "A healthcare professional must decide.")


def _facts(finding: dict) -> str:
    parts = [f"{finding['area'].capitalize()}: {finding['category']}."]
    if finding["probability"] is not None:
        parts.append(f"Model estimate {finding['probability']:.1%}, "
                     f"review threshold {finding['threshold']:.1%}.")
    for m in finding["measured"]:
        parts.append(f"Measured {m['test']} {m['latest']} at {m['latest_time_h']} h.")
    evidence = finding.get("evidence")
    if evidence:
        parts += [f"Literature: {s['text']}" for s in evidence["statements"]]
        parts += [f"Source: {p['url']}" for p in evidence["passages"][:2]]
    return " ".join(parts)


def answer_report_question(report: dict, question: str, store=None, llm=None) -> dict:
    """Return {"origin": ..., "answer": ...}."""
    question = question.strip()
    if not question or len(question) > 500:
        return {"origin": "refused", "answer": "Ask a question of 1 to 500 characters."}
    if find_injection(question):
        return {"origin": "refused", "answer": "The question contains suspicious instructions."}
    if ADVICE.search(question):
        return {"origin": "refused", "answer": REFUSAL}
    if not LITERATURE.search(question):
        if re.search(r"missing|conflict", question, re.I):
            missing = report["missing_information"]
            conflicts = report["conflicting_information"]
            return {"origin": "report", "answer": (
                f"Missing clinical fields: "
                f"{', '.join(missing['missing_clinical_fields']) or 'none'}. "
                f"Tests without result: "
                f"{', '.join(missing['lab_tests_without_result']) or 'none'}. "
                f"Conflicts: {'; '.join(conflicts) or 'none detected'}.")}
        wanted = [t for t, words in AREA_WORDS.items() if re.search(words, question, re.I)]
        found = [_facts(f) for f in report["findings"] if f["target"] in wanted]
        if found:
            return {"origin": "report", "answer": "\n".join(found)}
    if store is None or llm is None:
        return {"origin": "none", "answer": "This question needs the search index and the model."}
    result = answer_question(question, store, llm)
    if result["status"] != "ok":
        return {"origin": "literature", "answer": result["message"]}
    urls = {p["ref"]: p["url"] for p in result["passages"]}
    lines = [f"{s['text']} ({', '.join(urls[n] for n in s['sources'])})"
             for s in result["statements"]]
    return {"origin": "literature", "answer": "\n".join(lines)}