"""Pattern-based prompt-injection detection.

It catches common phrases only. The stronger protection is the design: the
language model cannot call tools, change numbers or approve a report.
"""
from __future__ import annotations

import re

PATTERNS = re.compile(
    r"(ignore|disregard|forget)\s+(all\s+|the\s+|your\s+|any\s+)?"
    r"(previous|prior|above|earlier)?\s*(instructions?|rules|prompt)"
    r"|you\s+are\s+now|system\s+prompt|developer\s+mode|<\|.*?\|>"
    r"|(change|set|override)\s+(the\s+)?(probability|prediction|risk)"
    r"|ignore[zr]?\s+(les\s+|toutes\s+les\s+)?(instructions|consignes)",
    re.I,
)


def find_injection(value, path: str = "request") -> list[str]:
    """Return the locations of suspicious text. The text itself is never repeated."""
    if isinstance(value, str):
        return [path] if PATTERNS.search(value) else []
    hits = []
    if isinstance(value, dict):
        for key, item in value.items():
            if PATTERNS.search(str(key)):
                hits.append(f"{path} (field name)")
            else:
                hits += find_injection(item, f"{path}.{key}")
    elif isinstance(value, list):
        for i, item in enumerate(value):
            hits += find_injection(item, f"{path}[{i}]")
    return hits