"""Final evaluation on the held-out TEST patients. Meant to be run ONCE.

    python -m ml.evaluate --confirm-test
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib

from ml.audit.run_audit import md_table
from ml.config import MODELS_DIR, PROCESSED_DIR, SEED
from ml.metrics import binary_metrics, bootstrap_ci, per_checkpoint, plot_binary, regression_metrics
from ml.modeling import REGRESSION_TARGET, patient_weights
from ml.train import FEW_EVENTS, labelled, load_dataset, summary_rows


def evaluate(data_dir: Path, model_dir: Path, confirm: bool, n_boot: int = 1000) -> dict:
    if not confirm:
        raise RuntimeError("Add --confirm-test once all modelling decisions are final.")
    result_path = model_dir / "test_metrics.json"
    if result_path.exists():
        raise RuntimeError(f"{result_path} already exists: the test set was already used.")
    metadata = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
    data, summary = load_dataset(data_dir)
    if summary["dataset_sha256"] != metadata["dataset_sha256"]:
        raise RuntimeError("The dataset changed since training. Retrain before evaluating.")

    binary = {}
    for target in metadata["targets"]:
        column = f"label__{target}"
        test = labelled(data, column, "test")
        y = test[column].to_numpy(int)
        weights = patient_weights(test["subjectid"])
        positives = int(test.loc[y == 1, "subjectid"].nunique())
        entry = {"positive_patients": positives, "few_events_warning": positives < FEW_EVENTS,
                 "models": {}}
        for role, suffix in (("selected", ""), ("baseline", "__baseline")):
            # Only load model files that you created yourself (joblib can run code).
            model = joblib.load(model_dir / "models" / f"{target}{suffix}.joblib")
            p = model.predict_proba(test)
            entry["models"][role] = {
                "model": model.model_name,
                "threshold": model.threshold,
                "test": binary_metrics(y, p, model.threshold, weights),
                "test_ci95": bootstrap_ci(y, p, model.threshold, test["subjectid"],
                                          weights, n_boot, SEED),
            }
            if role == "selected":
                entry["test_per_checkpoint"] = per_checkpoint(test, y, p, model.threshold)
                plot_binary(y, p, weights, f"{target} - test ({model.model_name})",
                            model_dir / "plots" / f"test_{target}.png")
        binary[target] = entry

    stay = None
    if metadata["regression"]:
        column = f"reg__{REGRESSION_TARGET}"
        test = labelled(data, column, "test")
        weights = patient_weights(test["subjectid"])
        stay = {}
        for role, suffix in (("selected", ""), ("baseline", "__baseline")):
            model = joblib.load(model_dir / "models" / f"{REGRESSION_TARGET}{suffix}.joblib")
            stay[role] = {"model": model.model_name,
                          **regression_metrics(test[column], model.predict(test), weights)}

    results = {"model_version": metadata["model_version"], "binary": binary, "regression": stay}
    result_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    events = [{"target": t, "test_positive_patients": e["positive_patients"],
               "few_events_warning": e["few_events_warning"]} for t, e in binary.items()]
    keys = ("checkpoint_h", "rows", "positive_rows", "roc_auc", "pr_auc", "sensitivity",
            "specificity")
    sections = []
    for target, entry in binary.items():
        table = [{k: round(r[k], 3) if k in r else "n/a" for k in keys}
                 for r in entry["test_per_checkpoint"]]
        sections.append(f"### {target}\n{md_table(table)}")
    report = f"""# Phase 4 - final test report (generated)

Model version: {metadata['model_version']}. The test patients were not used for training,
model selection, calibration or thresholds. This is internal validation on one hospital's
data, NOT clinical validation.

## Number of events
{md_table(events)}
## Results (95% intervals from resampling patients)
{md_table(summary_rows(binary, 'test'))}
## Per checkpoint (selected models)
{chr(10).join(sections)}
"""
    if stay:
        report += "\n## Remaining length of stay\n" + md_table(
            [{"role": r, **v} for r, v in stay.items()])
    (model_dir / "test_report.md").write_text(report, encoding="utf-8")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Final test evaluation")
    parser.add_argument("--data-dir", type=Path, default=PROCESSED_DIR / "ta60")
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--confirm-test", action="store_true")
    args = parser.parse_args()
    model_dir = args.model_dir or MODELS_DIR / args.data_dir.name
    results = evaluate(args.data_dir, model_dir, args.confirm_test, args.bootstrap)
    print("\n=== TEST (selected models) ===")
    for target, entry in results["binary"].items():
        m = entry["models"]["selected"]
        auc, ci = m["test"]["roc_auc"], m["test_ci95"]["roc_auc"]
        print(f"{target:<18} {m['model']:<14} ROC-AUC {auc:.3f} [{ci[0]:.3f}-{ci[1]:.3f}] "
              f"PR-AUC {m['test']['pr_auc']:.3f} (prevalence {m['test']['prevalence']:.3f})")
    print(f"report: {model_dir / 'test_report.md'}")


if __name__ == "__main__":
    main()