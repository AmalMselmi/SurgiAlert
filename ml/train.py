"""Phase 4 training. The test set is NEVER read here.

    train patients -> grouped cross-validation chooses the model, then it is fitted
    val patients   -> probability calibration, threshold and a first report

Run from the repository root:
    python -m ml.train
"""
from __future__ import annotations

import argparse
import json
import logging
import platform
import warnings
from pathlib import Path

import joblib
import lightgbm
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

from ml.audit.run_audit import md_table
from ml.config import MODELS_DIR, PROCESSED_DIR, SEED
from ml.features import FEATURE_COLUMNS
from ml.metrics import (
    best_threshold,
    binary_metrics,
    bootstrap_ci,
    per_checkpoint,
    plot_binary,
    regression_metrics,
)
from ml.modeling import (
    BASELINE_CLASSIFIER,
    BINARY_TARGETS,
    CLASSIFIERS,
    REGRESSION_TARGET,
    REGRESSORS,
    RiskModel,
    StayModel,
    feature_frame,
    fit_calibrator,
    fit_pipeline,
    patient_weights,
)

LOGGER = logging.getLogger("surgialert.train")
FEW_EVENTS = 30


def load_dataset(data_dir: Path) -> tuple[pd.DataFrame, dict]:
    path = data_dir / "snapshots.csv.gz"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python -m ml.build_dataset")
    summary = json.loads((data_dir / "summary.json").read_text(encoding="utf-8"))
    return pd.read_csv(path, low_memory=False), summary


def labelled(data: pd.DataFrame, column: str, split: str) -> pd.DataFrame:
    return data[(data["split"] == split) & data[column].notna()].reset_index(drop=True)


def cross_validate(rows: pd.DataFrame, y: np.ndarray, folds: int) -> tuple[list, str]:
    """Out-of-fold scores on the training patients. Returns (table, best model)."""
    positives = rows.loc[y == 1, "subjectid"].nunique()
    if positives < folds:
        raise ValueError(f"only {positives} positive patients for {folds} folds")
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=SEED)
    parts = list(splitter.split(rows, y, groups=rows["subjectid"]))
    weights = patient_weights(rows["subjectid"])
    table = []
    for name in CLASSIFIERS:
        predicted = np.full(len(rows), np.nan)
        for fit_index, check_index in parts:
            pipeline = fit_pipeline(name, rows.iloc[fit_index], y[fit_index])
            predicted[check_index] = pipeline.predict_proba(
                feature_frame(rows.iloc[check_index]))[:, 1]
        score = binary_metrics(y, predicted, 0.5, weights)
        table.append({"model": name, "cv_roc_auc": round(score["roc_auc"], 4),
                      "cv_pr_auc": round(score["pr_auc"], 4),
                      "cv_brier": round(score["brier"], 5)})
        LOGGER.info("  %-13s CV PR-AUC %.4f | ROC-AUC %.4f",
                    name, score["pr_auc"], score["roc_auc"])
    candidates = [r for r in table if r["model"] != "prevalence"]
    return table, max(candidates, key=lambda r: r["cv_pr_auc"])["model"]


def fit_risk_model(target, name, train, y_train, val, y_val) -> RiskModel:
    pipeline = fit_pipeline(name, train, y_train)
    model = RiskModel(target, name, pipeline)
    weights = patient_weights(val["subjectid"])
    raw = model.raw_proba(val)
    model.calibrator = fit_calibrator(raw, y_val, weights)
    model.threshold = best_threshold(y_val, model.predict_proba(val), weights)
    return model


def train_binary(data, target, folds, n_boot, out_dir) -> dict:
    column = f"label__{target}"
    train, val = labelled(data, column, "train"), labelled(data, column, "val")
    y_train, y_val = train[column].to_numpy(int), val[column].to_numpy(int)
    if len(np.unique(y_val)) < 2:
        raise ValueError(f"validation set of '{target}' has only one class")
    LOGGER.info("Target %s: %d training rows, %d positive", target, len(train), y_train.sum())
    cv_table, selected = cross_validate(train, y_train, folds)

    entry = {
        "target": target,
        "selected_model": selected,
        "positive_patients": {
            "train": int(train.loc[y_train == 1, "subjectid"].nunique()),
            "val": int(val.loc[y_val == 1, "subjectid"].nunique()),
        },
        "cv": cv_table,
        "models": {},
    }
    entry["few_events_warning"] = entry["positive_patients"]["val"] < FEW_EVENTS
    weights = patient_weights(val["subjectid"])
    for role, name in (("selected", selected), ("baseline", BASELINE_CLASSIFIER)):
        model = fit_risk_model(target, name, train, y_train, val, y_val)
        model.info = {"role": role, "calibrated": model.calibrator is not None}
        suffix = "" if role == "selected" else "__baseline"
        joblib.dump(model, out_dir / "models" / f"{target}{suffix}.joblib", compress=3)
        p = model.predict_proba(val)
        entry["models"][role] = {
            "model": name,
            "threshold": model.threshold,
            "calibrated": model.calibrator is not None,
            "validation": binary_metrics(y_val, p, model.threshold, weights),
            "validation_ci95": bootstrap_ci(y_val, p, model.threshold, val["subjectid"],
                                            weights, n_boot, SEED),
        }
        if role == "selected":
            entry["validation_per_checkpoint"] = per_checkpoint(val, y_val, p, model.threshold)
            plot_binary(y_val, p, weights, f"{target} - validation ({name})",
                        out_dir / "plots" / f"val_{target}.png")
    return entry


def train_regression(data, folds, out_dir) -> dict:
    column = f"reg__{REGRESSION_TARGET}"
    train, val = labelled(data, column, "train"), labelled(data, column, "val")
    y_train, y_val = train[column].to_numpy(float), val[column].to_numpy(float)
    LOGGER.info("Target %s: %d training rows", REGRESSION_TARGET, len(train))
    weights = patient_weights(train["subjectid"])
    parts = list(GroupKFold(n_splits=folds).split(train, groups=train["subjectid"]))
    table = []
    for name in REGRESSORS:
        predicted = np.full(len(train), np.nan)
        for fit_index, check_index in parts:
            pipeline = fit_pipeline(name, train.iloc[fit_index], y_train[fit_index], "regression")
            predicted[check_index] = pipeline.predict(feature_frame(train.iloc[check_index]))
        score = regression_metrics(y_train, np.clip(predicted, 0, None), weights)
        table.append({"model": name, "cv_mae": round(score["mae"], 3),
                      "cv_rmse": round(score["rmse"], 3)})
        LOGGER.info("  %-13s CV MAE %.3f | RMSE %.3f", name, score["mae"], score["rmse"])
    selected = min((r for r in table if r["model"] != "median"), key=lambda r: r["cv_mae"])["model"]

    entry = {"selected_model": selected, "cv": table, "models": {}}
    val_weights = patient_weights(val["subjectid"])
    for role, name in (("selected", selected), ("baseline", "median")):
        model = StayModel(name, fit_pipeline(name, train, y_train, "regression"))
        suffix = "" if role == "selected" else "__baseline"
        joblib.dump(model, out_dir / "models" / f"{REGRESSION_TARGET}{suffix}.joblib", compress=3)
        entry["models"][role] = {
            "model": name,
            "validation": regression_metrics(y_val, model.predict(val), val_weights),
        }
    return entry


def summary_rows(results: dict, key: str) -> list[dict]:
    """One report line per target and model. ``key`` is validation or test."""
    rows = []
    for target, entry in results.items():
        for role, info in entry["models"].items():
            m, ci = info[key], info.get(f"{key}_ci95", {})
            row = {"target": target, "role": role, "model": info["model"],
                   "pos_rows": m["positive_rows"], "prevalence": f"{m['prevalence']:.3f}"}
            for name in ("roc_auc", "pr_auc", "sensitivity", "specificity"):
                interval = f" [{ci[name][0]:.2f}-{ci[name][1]:.2f}]" if name in ci else ""
                row[name] = f"{m[name]:.3f}{interval}" if name in m else "n/a"
            for name in ("precision", "balanced_accuracy", "macro_f1", "brier"):
                row[name] = f"{m[name]:.3f}" if name in m else "n/a"
            row["tn/fp/fn/tp"] = f"{m['tn']}/{m['fp']}/{m['fn']}/{m['tp']}"
            rows.append(row)
    return rows


def train(data_dir: Path, out_dir: Path, targets, folds: int = 5, n_boot: int = 500,
          regression: bool = True, force: bool = False) -> dict:
    if (out_dir / "test_metrics.json").exists() and not force:
        raise RuntimeError(
            "This model folder was already evaluated on the test set. Retraining now would "
            "mean tuning against the test set. Use --force only with a written reason."
        )
    data, summary = load_dataset(data_dir)
    (out_dir / "models").mkdir(parents=True, exist_ok=True)
    binary = {t: train_binary(data, t, folds, n_boot, out_dir) for t in targets}
    stay = train_regression(data, folds, out_dir) if regression else None

    metadata = {
        "model_version": f"surgpredict-2.0-{summary['dataset_sha256'][:8]}",
        "created_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "dataset_sha256": summary["dataset_sha256"],
        "turnaround_min": summary["turnaround_min"],
        "alert_horizon_h": summary["alert_horizon_h"],
        "seed": SEED,
        "folds": folds,
        "targets": list(targets),
        "regression": regression,
        "selected_models": {t: e["selected_model"] for t, e in binary.items()},
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
                     "lightgbm": lightgbm.__version__, "joblib": joblib.__version__},
    }
    results = {"binary": binary, "regression": stay}
    for name, content in (("metadata.json", metadata), ("validation_metrics.json", results),
                          ("feature_names.json", list(FEATURE_COLUMNS))):
        (out_dir / name).write_text(json.dumps(content, indent=2), encoding="utf-8")

    cv_rows = [{"target": t, **r} for t, e in binary.items() for r in e["cv"]]
    report = f"""# Phase 4 - training and validation report (generated)

Turnaround {summary['turnaround_min']} min | alert horizon {summary['alert_horizon_h'] or 'day 7'} | seed {SEED}

Metrics are patient-weighted; confusion counts are snapshots. Calibration and thresholds
were fitted on this validation set, so these numbers are optimistic. Brackets are 95%
intervals from resampling patients.

## Cross-validation on training patients (model selection)
{md_table(cv_rows)}
## Validation
{md_table(summary_rows(binary, 'validation'))}
"""
    if stay:
        report += "\n## Remaining length of stay\n" + md_table(stay["cv"]) + "\n" + md_table(
            [{"role": r, "model": i["model"], **i["validation"]}
             for r, i in stay["models"].items()])
    (out_dir / "validation_report.md").write_text(report, encoding="utf-8")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 4 model training")
    parser.add_argument("--data-dir", type=Path, default=PROCESSED_DIR / "ta60")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--targets", nargs="+", default=list(BINARY_TARGETS),
                        choices=list(BINARY_TARGETS))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--bootstrap", type=int, default=500)
    parser.add_argument("--skip-regression", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    warnings.filterwarnings("ignore", message="Found unknown categories")
    out_dir = args.out_dir or MODELS_DIR / args.data_dir.name
    results = train(args.data_dir, out_dir, args.targets, args.folds, args.bootstrap,
                    not args.skip_regression, args.force)

    print("\n=== VALIDATION (selected models) ===")
    for target, entry in results["binary"].items():
        m = entry["models"]["selected"]["validation"]
        flag = "  (few events)" if entry["few_events_warning"] else ""
        print(f"{target:<18} {entry['selected_model']:<14} ROC-AUC {m['roc_auc']:.3f} "
              f"PR-AUC {m['pr_auc']:.3f} (prevalence {m['prevalence']:.3f}){flag}")
    if results["regression"]:
        for role, info in results["regression"]["models"].items():
            v = info["validation"]
            print(f"remaining stay {role:<9} {info['model']:<14} MAE {v['mae']:.2f} d "
                  f"RMSE {v['rmse']:.2f} d")
    print(f"report: {out_dir / 'validation_report.md'}")


if __name__ == "__main__":
    main()