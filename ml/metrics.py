"""Evaluation metrics, patient bootstrap and plots."""
from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CI_METRICS = ("roc_auc", "pr_auc", "sensitivity", "specificity", "balanced_accuracy", "brier")


def best_threshold(y, p, weights) -> float:
    """Threshold with the highest balanced accuracy (chosen on validation only)."""
    fpr, tpr, thresholds = roc_curve(y, p, sample_weight=weights, drop_intermediate=False)
    usable = np.isfinite(thresholds)
    index = np.argmax((tpr - fpr)[usable])
    return float(thresholds[usable][index])


def binary_metrics(y, p, threshold: float, weights=None) -> dict:
    """Patient-weighted metrics. The confusion matrix holds raw snapshot counts."""
    y, p = np.asarray(y).astype(int), np.asarray(p, float)
    w = np.ones(len(y)) if weights is None else np.asarray(weights, float)
    predicted = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    out = {
        "rows": int(len(y)), "positive_rows": int(y.sum()),
        "prevalence": float(np.average(y, weights=w)),
        "mean_predicted": float(np.average(p, weights=w)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "brier": float(brier_score_loss(y, p, sample_weight=w)),
    }
    if len(np.unique(y)) < 2:  # ranking metrics need both classes
        return out
    options = dict(sample_weight=w, zero_division=0)
    out.update(
        roc_auc=float(roc_auc_score(y, p, sample_weight=w)),
        pr_auc=float(average_precision_score(y, p, sample_weight=w)),
        balanced_accuracy=float(balanced_accuracy_score(y, predicted, sample_weight=w)),
        macro_f1=float(f1_score(y, predicted, average="macro", **options)),
        precision=float(precision_score(y, predicted, **options)),
        sensitivity=float(recall_score(y, predicted, **options)),
        specificity=float(recall_score(y, predicted, pos_label=0, **options)),
    )
    return out


def bootstrap_ci(y, p, threshold, subject_ids, weights, n_boot: int, seed: int) -> dict:
    """95% intervals obtained by resampling PATIENTS (not rows) with replacement."""
    y, p = np.asarray(y).astype(int), np.asarray(p, float)
    codes, patients = pd.factorize(np.asarray(subject_ids))
    rng = np.random.default_rng(seed)
    samples = {name: [] for name in CI_METRICS}
    for _ in range(n_boot):
        drawn = rng.integers(0, len(patients), len(patients))
        times = np.bincount(drawn, minlength=len(patients))[codes]
        keep = times > 0
        if len(np.unique(y[keep])) < 2:
            continue
        result = binary_metrics(y[keep], p[keep], threshold, (weights * times)[keep])
        for name in CI_METRICS:
            samples[name].append(result[name])
    return {
        name: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
        for name, v in samples.items() if v
    }


def per_checkpoint(rows: pd.DataFrame, y, p, threshold: float) -> list[dict]:
    y, p = np.asarray(y), np.asarray(p)
    hours = rows["checkpoint_h"].to_numpy()
    out = []
    for hour in sorted(np.unique(hours)):
        mask = hours == hour
        result = binary_metrics(y[mask], p[mask], threshold)
        out.append({"checkpoint_h": int(hour), **result})
    return out


def regression_metrics(y, predicted, weights=None) -> dict:
    return {
        "rows": int(len(y)),
        "mae": float(mean_absolute_error(y, predicted, sample_weight=weights)),
        "rmse": float(np.sqrt(mean_squared_error(y, predicted, sample_weight=weights))),
    }


def plot_binary(y, p, weights, title: str, path: Path, bins: int = 8) -> None:
    """ROC curve, precision-recall curve and calibration plot."""
    y, p, weights = np.asarray(y).astype(int), np.asarray(p), np.asarray(weights)
    figure, (roc, pr, cal) = plt.subplots(1, 3, figsize=(13, 4))
    fpr, tpr, _ = roc_curve(y, p, sample_weight=weights)
    roc.plot(fpr, tpr)
    roc.plot([0, 1], [0, 1], "--", color="grey")
    roc.set(title="ROC", xlabel="1 - specificity", ylabel="sensitivity")
    precision, recall, _ = precision_recall_curve(y, p, sample_weight=weights)
    pr.plot(recall, precision)
    pr.axhline(np.average(y, weights=weights), linestyle="--", color="grey")
    pr.set(title="Precision-recall", xlabel="recall", ylabel="precision")
    groups = pd.qcut(p, bins, labels=False, duplicates="drop")
    points = [
        (np.average(p[groups == g], weights=weights[groups == g]),
         np.average(y[groups == g], weights=weights[groups == g]))
        for g in np.unique(groups[~pd.isna(groups)])
    ]
    if points:
        predicted, observed = zip(*points)
        cal.plot(predicted, observed, marker="o")
        limit = max(max(predicted), max(observed)) * 1.1
        cal.plot([0, limit], [0, limit], "--", color="grey")
    cal.set(title="Calibration", xlabel="predicted risk", ylabel="observed frequency")
    figure.suptitle(title)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=110)
    plt.close(figure)