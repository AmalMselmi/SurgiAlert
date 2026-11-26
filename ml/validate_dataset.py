"""Checks a generated dataset against the temporal and grouping rules.

Run from the repository root:
    python -m ml.validate_dataset
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ml.alerts import ALERT_NAMES, prepare_labs
from ml.audit.run_audit import load_raw
from ml.config import LAB_TESTS, PROCESSED_DIR, RAW_DIR
from ml.features import FEATURE_COLUMNS, build_lab_features, lab_column, prepare_feature_labs
from ml.targets import build_targets
from ml.timeline import CHECKPOINTS_H, is_eligible

FORBIDDEN = {
    "caseid", "subjectid", "split", "dis", "adm", "icu_days", "death_inhosp",
    "discharge_h", "los_postop", "los_icu",
}
FUTURE_CHECK_H = (6, 24, 72)


def validate(
    data: pd.DataFrame, clinical: pd.DataFrame, labs: pd.DataFrame, turnaround_min: float
) -> dict[str, bool]:
    """Return {check name: passed}."""
    results: dict[str, bool] = {}
    ta_h = turnaround_min / 60.0

    results["one row per case and checkpoint"] = not data.duplicated(
        ["caseid", "checkpoint_h"]
    ).any()
    results["all feature columns present"] = set(FEATURE_COLUMNS) <= set(data.columns)
    results["no outcome or identifier used as feature"] = not (
        FORBIDDEN & set(FEATURE_COLUMNS)
        or any(f.startswith(("label__", "state__", "reg__")) for f in FEATURE_COLUMNS)
    )
    results["each patient is in exactly one split"] = bool(
        (data.groupby("subjectid")["split"].nunique() == 1).all()
        and data["split"].isin(["train", "val", "test"]).all()
    )

    targets = build_targets(clinical)
    discharge = data["caseid"].map(targets.set_index("caseid")["discharge_h"])
    expected = {h: int(is_eligible(targets["discharge_h"], h).sum()) for h in CHECKPOINTS_H}
    results["only patients still in hospital"] = bool((discharge > data["checkpoint_h"]).all())
    results["no eligible patient dropped"] = (
        data["checkpoint_h"].value_counts().to_dict() == expected
    )

    labels_ok = True
    for name in ALERT_NAMES:
        label, state = data[f"label__{name}"], data[f"state__{name}"]
        labels_ok &= bool(label.dropna().isin([0, 1]).all())
        labels_ok &= bool(label[state != "at_risk"].isna().all())
    results["alert labels only for at-risk rows"] = labels_ok

    times_ok, zeros_ok = True, True
    for test in LAB_TESTS:
        age = data[lab_column(test, "hours_since_last")].dropna()
        times_ok &= bool((age >= ta_h - 1e-6).all())
        none_after = data[lab_column(test, "n_post")] == 0
        for stat in ("min", "max", "mean", "delta"):
            zeros_ok &= bool(data.loc[none_after, lab_column(test, stat)].isna().all())
        absent = data[lab_column(test, "missing")] == 1
        zeros_ok &= bool(data.loc[absent, lab_column(test, "last")].isna().all())
    results["no result younger than the turnaround"] = times_ok
    results["missing labs are not turned into zero"] = zeros_ok

    # Corrupt every result that is not yet available: features must not move.
    feature_labs = prepare_feature_labs(prepare_labs(clinical, labs))
    future_ok = True
    for hour in FUTURE_CHECK_H:
        poisoned = feature_labs.copy()
        poisoned.loc[poisoned["specimen_h"] + ta_h > hour, "result"] = 999999.0
        rows = data[data["checkpoint_h"] == hour].set_index("caseid")
        rebuilt = build_lab_features(poisoned, rows.index, hour, turnaround_min)
        future_ok &= bool(
            np.allclose(
                rows[rebuilt.columns].to_numpy(float),
                rebuilt.to_numpy(float),
                rtol=1e-5,
                atol=1e-5,
                equal_nan=True,
            )
        )
    results["changing future results changes no feature"] = future_ok
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate the snapshot dataset")
    parser.add_argument("--data-dir", type=Path, default=PROCESSED_DIR / "ta60")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    args = parser.parse_args()
    summary = json.loads((args.data_dir / "summary.json").read_text(encoding="utf-8"))
    data = pd.read_csv(args.data_dir / "snapshots.csv.gz", low_memory=False)
    clinical, labs = load_raw(args.raw_dir)
    results = validate(data, clinical, labs, summary["turnaround_min"])
    for name, passed in results.items():
        print(f"[{'PASS' if passed else 'FAIL'}] {name}")
    if not all(results.values()):
        sys.exit(1)
    print("Dataset is valid.")


if __name__ == "__main__":
    main()