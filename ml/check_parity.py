"""Proves that the API builds the SAME features as the training dataset.

    python -m ml.check_parity
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ml.alerts import ALERT_NAMES
from ml.audit.run_audit import load_raw
from ml.config import LAB_TESTS, PROCESSED_DIR, RAW_DIR, SEED
from ml.features import CATEGORICAL, CLINICAL_NUMERIC, NUMERIC_FEATURES
from ml.prediction import LINE_FIELDS, build_inputs


def to_request(case: pd.Series, labs: pd.DataFrame) -> tuple[dict, list[dict]]:
    """Turn raw VitalDB rows into the input format of the prediction service."""
    patient = {}
    for name in CLINICAL_NUMERIC + CATEGORICAL + LINE_FIELDS + ("preop_ecg",):
        value = case[name]
        patient[name] = None if pd.isna(value) else value
    if patient["age"] == ">89":
        patient["age"] = 90
    patient["operation_duration_min"] = (case["opend"] - case["opstart"]) / 60.0
    patient["anesthesia_start_h"] = (case["anestart"] - case["opend"]) / 3600.0
    patient["anesthesia_end_h"] = (case["aneend"] - case["opend"]) / 3600.0
    rows = labs[labs["name"].isin(LAB_TESTS)]
    results = [
        {"name": n, "result": r, "time_h": (dt - case["opend"]) / 3600.0}
        for dt, n, r in zip(rows["dt"], rows["name"], rows["result"])
    ]
    return patient, results


def check(data, clinical, labs, turnaround_min, horizon_h, samples: int) -> list[str]:
    """Return a list of differences (empty means identical)."""
    rows = data.sample(min(samples, len(data)), random_state=SEED)
    cases = clinical.set_index("caseid")
    grouped = {k: v for k, v in labs[labs["caseid"].isin(rows["caseid"])].groupby("caseid")}
    problems = []
    for _, row in rows.iterrows():
        case_id, hour = int(row["caseid"]), int(row["checkpoint_h"])
        patient, results = to_request(cases.loc[case_id], grouped.get(case_id, labs.iloc[0:0]))
        frame, states, _, _ = build_inputs(patient, results, hour, turnaround_min, horizon_h)
        built = frame.iloc[0]
        expected = row[list(NUMERIC_FEATURES)].to_numpy(float)
        actual = built[list(NUMERIC_FEATURES)].to_numpy(float)
        same = np.isclose(actual, expected, rtol=1e-6, atol=1e-6, equal_nan=True)
        wrong = [f for f, ok in zip(NUMERIC_FEATURES, same) if not ok]
        wrong += [c for c in CATEGORICAL if built[c] != row[c]]
        wrong += [f"state {a}" for a in ALERT_NAMES if states[a] != row[f"state__{a}"]]
        if wrong:
            problems.append(f"case {case_id} hour {hour}: {wrong[:5]}")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description="Training / API feature parity")
    parser.add_argument("--data-dir", type=Path, default=PROCESSED_DIR / "ta60")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--samples", type=int, default=300)
    args = parser.parse_args()
    summary = json.loads((args.data_dir / "summary.json").read_text(encoding="utf-8"))
    data = pd.read_csv(args.data_dir / "snapshots.csv.gz", low_memory=False)
    data = data[data["split"] != "test"]
    clinical, labs = load_raw(args.raw_dir)
    problems = check(data, clinical, labs, summary["turnaround_min"],
                     summary["alert_horizon_h"], args.samples)
    if problems:
        print("\n".join(problems[:20]))
        sys.exit(f"{len(problems)} snapshots differ.")
    print(f"Parity OK: {args.samples} snapshots, identical features and alert states.")


if __name__ == "__main__":
    main()