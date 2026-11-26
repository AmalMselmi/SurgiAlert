"""Generates the snapshot dataset and its report.

Run from the repository root:
    python -m ml.build_dataset
    python -m ml.build_dataset --turnaround-min 0
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path

import pandas as pd

from ml.alerts import ALERT_NAMES
from ml.audit.run_audit import load_raw, md_table
from ml.config import ALERT_HORIZON_H, LAB_TESTS, PROCESSED_DIR, RAW_DIR, SEED
from ml.features import (
    CATEGORICAL,
    CLINICAL_NUMERIC,
    DERIVED_NUMERIC,
    FEATURE_COLUMNS,
    LAB_STAT_MEANING,
    LAB_STATS,
    lab_column,
)
from ml.snapshot_targets import STATES
from ml.snapshots import build_snapshots
from ml.timeline import CHECKPOINTS_H, DEFAULT_LAB_TURNAROUND_MIN

LOGGER = logging.getLogger("surgialert.build")
OUTCOMES = ("death_or_icu_long", "death", "long_stay")
TARGET_TEXT = {
    **{n: f"new {n} laboratory alert after the checkpoint (at-risk rows only)" for n in ALERT_NAMES},
    "death_or_icu_long": "in-hospital death or ICU stay of 7 days or more",
    "death": "in-hospital death (secondary)",
    "long_stay": "stay of 14 days or more after surgery (secondary)",
    "remaining_stay_days": "days from checkpoint to discharge, survivors only (regression)",
}


def feature_list() -> pd.DataFrame:
    rows = [{"feature": "checkpoint_h", "source": "clock", "meaning": "hours since end of surgery"}]
    rows += [{"feature": f, "source": "clinical table", "meaning": "known by end of surgery"}
             for f in CLINICAL_NUMERIC + CATEGORICAL]
    rows += [{"feature": f, "source": "derived from clinical table",
              "meaning": "known by the checkpoint"} for f in DERIVED_NUMERIC]
    rows += [{"feature": lab_column(t, s), "source": f"lab {t}", "meaning": LAB_STAT_MEANING[s]}
             for t in LAB_TESTS for s in LAB_STATS]
    return pd.DataFrame(rows).set_index("feature").loc[list(FEATURE_COLUMNS)].reset_index()


def summarise(data: pd.DataFrame, eligibility: pd.DataFrame) -> dict:
    counts = eligibility.pivot_table(
        index="checkpoint_h", columns="reason", values="caseid", aggfunc="count", fill_value=0
    )
    counts["eligible_without_postop_lab"] = (
        data.set_index("checkpoint_h")[[lab_column(t, "n_post") for t in LAB_TESTS]]
        .sum(axis=1).eq(0).groupby(level=0).sum()
    )
    exclusions = counts.reset_index().to_dict("records")

    states, outcomes = [], []
    for hour, rows in data.groupby("checkpoint_h"):
        for name in ALERT_NAMES:
            state = rows[f"state__{name}"].value_counts()
            label = rows[f"label__{name}"]
            entry = {"checkpoint_h": int(hour), "alert": name}
            entry.update({s: int(state.get(s, 0)) for s in STATES})
            entry["positive"] = int((label == 1).sum())
            entry["negative"] = int((label == 0).sum())
            entry["unobserved"] = entry["at_risk"] - entry["positive"] - entry["negative"]
            states.append(entry)
        entry = {"checkpoint_h": int(hour), "rows": int(len(rows))}
        entry.update({n: int(rows[f"label__{n}"].sum()) for n in OUTCOMES})
        entry["remaining_stay_rows"] = int(rows["reg__remaining_stay_days"].notna().sum())
        outcomes.append(entry)

    splits = []
    for split in ("train", "val", "test"):
        rows = data[data["split"] == split]
        entry = {"split": split, "patients": int(rows["subjectid"].nunique()),
                 "cases": int(rows["caseid"].nunique()), "snapshots": int(len(rows))}
        for name in ALERT_NAMES + OUTCOMES:
            positive = rows[rows[f"label__{name}"] == 1]
            entry[f"{name}_pos_patients"] = int(positive["subjectid"].nunique())
        splits.append(entry)

    lab_missing = []
    for test in LAB_TESTS:
        entry = {"test": test}
        for hour in (6, 24, 72):
            rows = data[data["checkpoint_h"] == hour]
            entry[f"no_value_h{hour}_pct"] = round(100 * rows[lab_column(test, "missing")].mean(), 1)
            entry[f"no_postop_h{hour}_pct"] = round(
                100 * (rows[lab_column(test, "n_post")] == 0).mean(), 1)
        lab_missing.append(entry)

    share = data[list(CLINICAL_NUMERIC + DERIVED_NUMERIC)].isna().mean().mul(100)
    clinical_missing = [{"feature": k, "missing_pct": round(float(v), 1)}
                        for k, v in share[share > 0].sort_values(ascending=False).items()]
    return {
        "n_snapshots": int(len(data)),
        "n_cases": int(data["caseid"].nunique()),
        "n_patients": int(data["subjectid"].nunique()),
        "n_features": len(FEATURE_COLUMNS),
        "exclusions": exclusions,
        "alert_states": states,
        "outcomes": outcomes,
        "splits": splits,
        "lab_missingness": lab_missing,
        "clinical_missingness": clinical_missing,
    }


def write_report(summary: dict, path: Path) -> None:
    horizon = summary["alert_horizon_h"]
    horizon_text = "until hour 168 (day 7)" if horizon is None else f"next {horizon} hours"
    split_rows = summary["splits"]
    sizes = [{k: r[k] for k in ("split", "patients", "cases", "snapshots")} for r in split_rows]
    positives = [{"target": n, **{r["split"]: r[f"{n}_pos_patients"] for r in split_rows}}
                 for n in ALERT_NAMES + OUTCOMES]
    targets = [{"target": k, "definition": v} for k, v in TARGET_TEXT.items()]
    text = f"""# Snapshot dataset (generated by `python -m ml.build_dataset`)

- Snapshots: {summary['n_snapshots']} | cases: {summary['n_cases']} | patients: {summary['n_patients']}
- Features: {summary['n_features']} (full list in `features.csv` next to the dataset)
- Lab turnaround (assumption): {summary['turnaround_min']} minutes
- Alert horizon: {horizon_text}
- Split seed: {summary['seed']}

## Targets
{md_table(targets)}
## Eligibility and exclusions per checkpoint
Patients without a post-operative lab are KEPT and counted in the last column.

{md_table(summary['exclusions'])}
## Alert states and labels
`unobserved` rows have no later measurement and are not used for training that alert.

{md_table(summary['alert_states'])}
## Overall outcomes
{md_table(summary['outcomes'])}
## Splits
{md_table(sizes)}
Patients with at least one positive snapshot:

{md_table(positives)}
## Missing laboratory data (share of eligible snapshots)
{md_table(summary['lab_missingness'])}
## Missing clinical data (all snapshots)
{md_table(summary['clinical_missingness'])}
## Known limits
- Lab result time is assumed (specimen time + turnaround).
- `icu_days` has no start time, so the ICU part of the overall outcome may have begun before t.
- Alert negatives need a later measurement, which favours patients who are tested more often.
- Pre-operative and intra-operative columns are taken as recorded; VitalDB gives no entry time.
- Missing values stay empty here. Imputation is fitted on training data only (Phase 4).
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3 snapshot dataset")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--turnaround-min", type=int, default=DEFAULT_LAB_TURNAROUND_MIN)
    parser.add_argument("--horizon-h", type=int, default=ALERT_HORIZON_H)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out_dir = args.out_dir or PROCESSED_DIR / f"ta{args.turnaround_min}"
    report = args.report or Path(f"docs/snapshot_dataset_ta{args.turnaround_min}.md")

    clinical, labs = load_raw(args.raw_dir)
    data, eligibility = build_snapshots(clinical, labs, args.turnaround_min, args.horizon_h)

    out_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = out_dir / "snapshots.csv.gz"
    LOGGER.info("Writing %s (this takes about a minute)", dataset_path)
    data.to_csv(dataset_path, index=False, float_format="%.10g",
                compression={"method": "gzip", "compresslevel": 4, "mtime": 0})
    eligibility.to_csv(out_dir / "eligibility.csv", index=False)
    feature_list().to_csv(out_dir / "features.csv", index=False)

    summary = summarise(data, eligibility)
    summary.update(turnaround_min=args.turnaround_min, alert_horizon_h=args.horizon_h,
                   seed=SEED, dataset_sha256=file_hash(dataset_path))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_report(summary, report)

    print("\n=== SNAPSHOT DATASET ===")
    print(f"snapshots: {summary['n_snapshots']} | cases: {summary['n_cases']} "
          f"| patients: {summary['n_patients']} | features: {summary['n_features']}")
    per_hour = data["checkpoint_h"].value_counts()
    print("per checkpoint:", {h: int(per_hour.get(h, 0)) for h in CHECKPOINTS_H})
    for row in summary["splits"]:
        print(f"{row['split']:<5} patients {row['patients']:5d} | snapshots {row['snapshots']:6d} "
              f"| death_or_icu_long patients {row['death_or_icu_long_pos_patients']}")
    print(f"sha256: {summary['dataset_sha256'][:16]}...")
    print(f"report: {report}")


if __name__ == "__main__":
    main()