"""Lab turnaround sensitivity: compares VALIDATION results of several runs.

    python -m ml.compare_runs
"""
from __future__ import annotations

import json
from pathlib import Path

from ml.audit.run_audit import md_table
from ml.config import MODELS_DIR


def compare(models_dir: Path) -> list[dict]:
    rows: dict[str, dict] = {}
    for path in sorted(models_dir.glob("*/validation_metrics.json")):
        results = json.loads(path.read_text(encoding="utf-8"))
        run = path.parent.name
        for target, entry in results["binary"].items():
            m = entry["models"]["selected"]["validation"]
            row = rows.setdefault(target, {"target": target})
            row[run] = f"ROC {m['roc_auc']:.3f} / PR {m['pr_auc']:.3f}"
    runs = sorted({k for r in rows.values() for k in r if k != "target"})
    return [{"target": t, **{run: r.get(run, "n/a") for run in runs}} for t, r in rows.items()]


def main() -> None:
    rows = compare(MODELS_DIR)
    if not rows:
        raise SystemExit("No runs found. Train at least one model folder first.")
    text = "# Lab turnaround sensitivity (validation set)\n\n" + md_table(rows)
    (MODELS_DIR / "sensitivity.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()