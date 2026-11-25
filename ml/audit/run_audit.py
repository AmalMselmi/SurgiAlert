"""Phase 2 audit of the VitalDB files.

Run from the repository root:
    python -m ml.audit.run_audit

It READS the raw CSV files and WRITES:
    artifacts/audit/phase2_summary.json   (all numbers, machine readable)
    docs/phase2_audit_report.md           (the same numbers, human readable)
It never modifies the raw data.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from ml.alerts import ALERT_NAMES, compute_alerts, prepare_labs
from ml.targets import ICU_LONG_DAYS, LONG_STAY_DAYS, build_targets
from ml.timeline import (
    CHECKPOINTS_H,
    DEFAULT_LAB_TURNAROUND_MIN,
    hours_after,
    is_available,
    is_eligible,
    lab_available_at_hours,
)

LOGGER = logging.getLogger("surgialert.audit")
TURNAROUND_SENSITIVITY_MIN = (0, DEFAULT_LAB_TURNAROUND_MIN, 180)
FUTURE_LEAK_CHECKPOINTS_H = (6, 24, 48, 72)
ALERT_CHECKPOINTS_H = (6, 24, 48, 72)


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_raw(raw_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    clinical_path = raw_dir / "clinical_data.csv"
    lab_path = raw_dir / "lab_data.csv"
    for path in (clinical_path, lab_path):
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Copy the VitalDB CSV files into {raw_dir} first."
            )
    clinical = pd.read_csv(clinical_path, low_memory=False)
    labs = pd.read_csv(lab_path, low_memory=False)
    for col in ("caseid", "dt", "name", "result"):
        if col not in labs.columns:
            raise ValueError(f"lab_data.csv is missing the column '{col}'")
    return clinical, labs


# --------------------------------------------------------------------------- #
# Audit sections (each returns plain Python numbers / lists)
# --------------------------------------------------------------------------- #
def audit_basics(clinical: pd.DataFrame, labs: pd.DataFrame) -> dict:
    per_subject = clinical["subjectid"].value_counts()
    return {
        "n_cases": int(len(clinical)),
        "n_clinical_columns": int(clinical.shape[1]),
        "n_subjects": int(clinical["subjectid"].nunique()),
        "subjects_with_several_cases": int((per_subject > 1).sum()),
        "cases_of_those_subjects": int(per_subject[per_subject > 1].sum()),
        "max_cases_per_subject": int(per_subject.max()),
        "n_lab_rows": int(len(labs)),
        "n_lab_tests": int(labs["name"].nunique()),
    }


def audit_timestamps(clinical: pd.DataFrame, targets: pd.DataFrame) -> dict:
    c = clinical
    return {
        "casestart_not_zero": int((c["casestart"] != 0).sum()),
        "opend_not_after_opstart": int((c["opend"] <= c["opstart"]).sum()),
        "anesthesia_starts_after_op_starts": int((c["opstart"] < c["anestart"]).sum()),
        "anesthesia_ends_before_op_ends": int((c["aneend"] < c["opend"]).sum()),
        "recording_ends_before_op_ends": int((c["caseend"] < c["opend"]).sum()),
        "admission_after_case_start": int((c["adm"] > 0).sum()),
        "admission_over_30_days_before_surgery": int((c["adm"] < -30 * 86400).sum()),
        "discharge_not_after_op_end_(invalid)": int(targets["discharge_h"].isna().sum()),
        "discharge_more_than_1_year_after_surgery": int(
            (targets["discharge_h"] > 365 * 24).sum()
        ),
    }


def audit_outcomes(clinical: pd.DataFrame, targets: pd.DataFrame) -> dict:
    icu = clinical["icu_days"]
    died = targets[targets["death"] == 1]
    death_hours = died["discharge_h"].dropna()
    valid = targets["discharge_h"].notna()
    # Consistency check of the ASSUMED meaning of icu_days (ICU days).
    stay_days = targets.loc[valid, "discharge_h"] / 24.0
    icu_valid = icu[valid]
    inconsistent = (icu_valid > np.ceil(stay_days) + 1) & (icu_valid > 0)
    return {
        "deaths": int(targets["death"].sum()),
        "deaths_with_valid_discharge_time": int(len(death_hours)),
        "death_hour_quantiles_after_surgery_end": {
            "p10": round(float(death_hours.quantile(0.10)), 1),
            "p50": round(float(death_hours.quantile(0.50)), 1),
            "p90": round(float(death_hours.quantile(0.90)), 1),
        },
        "deaths_before_hour_72": int((death_hours <= 72).sum()),
        "icu_days_gt_0": int((icu > 0).sum()),
        "icu_days_gte_3": int((icu >= 3).sum()),
        f"icu_days_gte_{ICU_LONG_DAYS}": int((icu >= ICU_LONG_DAYS).sum()),
        "death_or_icu_long": int(targets["death_or_icu_long"].sum()),
        f"long_stay_gte_{LONG_STAY_DAYS}_days": int(targets["long_stay"].fillna(0).sum()),
        "icu_days_inconsistent_with_stay_length": int(inconsistent.sum()),
        "icu_days_gt_0_among_valid": int((icu_valid > 0).sum()),
    }


def audit_checkpoints(targets: pd.DataFrame) -> list[dict]:
    """For each checkpoint: how many patients are still in hospital and how
    many of them will have each outcome AFTER that checkpoint."""
    rows = []
    for hour in CHECKPOINTS_H:
        eligible = targets[is_eligible(targets["discharge_h"], hour)]
        n = len(eligible)
        rows.append(
            {
                "checkpoint_h": hour,
                "eligible_patients": int(n),
                "death": int(eligible["death"].sum()),
                "death_or_icu_long": int(eligible["death_or_icu_long"].sum()),
                "long_stay": int(eligible["long_stay"].sum()),
                "death_or_icu_long_prevalence_pct": round(
                    100 * eligible["death_or_icu_long"].mean(), 2
                ),
            }
        )
    return rows


def audit_lab_timing(labs_t0: pd.DataFrame) -> dict:
    h = labs_t0["specimen_h"]
    total = len(h)
    known = labs_t0[labs_t0["discharge_h"].notna()]
    after_discharge = (known["specimen_h"] > known["discharge_h"]).mean()
    return {
        "share_lab_rows_before_surgery_end_pct": round(100 * (h < 0).sum() / total, 1),
        "share_lab_rows_0_to_72h_pct": round(100 * ((h >= 0) & (h <= 72)).sum() / total, 1),
        "share_lab_rows_after_72h_pct": round(100 * (h > 72).sum() / total, 1),
        "share_lab_rows_after_discharge_pct": round(100 * float(after_discharge), 2),
    }


def audit_future_leak_of_old_last_value(labs_t0: pd.DataFrame) -> list[dict]:
    """How often would the OLD 'last value over the whole timeline' feature
    have used a result taken AFTER the checkpoint? (That is temporal leakage.)"""
    last_h = labs_t0.groupby(["caseid", "name"])["specimen_h"].max()
    rows = []
    for hour in FUTURE_LEAK_CHECKPOINTS_H:
        rows.append(
            {
                "checkpoint_h": hour,
                "case_lab_pairs": int(len(last_h)),
                "last_value_taken_after_checkpoint_pct": round(
                    100 * float((last_h > hour).mean()), 1
                ),
            }
        )
    return rows


def audit_lab_availability(
    labs_t0: pd.DataFrame, targets: pd.DataFrame
) -> list[dict]:
    """Per checkpoint and assumed turnaround: how many still-hospitalised
    patients have at least one POST-operative lab available."""
    postop = labs_t0[labs_t0["specimen_h"] >= 0]
    rows = []
    for turnaround in TURNAROUND_SENSITIVITY_MIN:
        avail = lab_available_at_hours(postop["dt"], postop["opend"], turnaround)
        for hour in CHECKPOINTS_H:
            eligible_ids = targets.loc[
                is_eligible(targets["discharge_h"], hour), "caseid"
            ]
            usable = postop[is_available(avail, hour)]
            with_lab = usable[usable["caseid"].isin(eligible_ids)]
            n_cases = int(with_lab["caseid"].nunique())
            rows.append(
                {
                    "turnaround_min": turnaround,
                    "checkpoint_h": hour,
                    "eligible_patients": int(len(eligible_ids)),
                    "with_at_least_one_postop_lab": n_cases,
                    "share_pct": round(100 * n_cases / max(len(eligible_ids), 1), 1),
                }
            )
    return rows


def audit_alert_status(alerts: pd.DataFrame) -> list[dict]:
    """Per alert: who can be scored, and how many alert events exist."""
    rows = []
    for name in ALERT_NAMES:
        a = alerts[alerts["alert"] == name]
        scorable = a[a["status"] == "scorable"]
        measured = scorable[scorable["n_post_measurements"] > 0]
        events = scorable[scorable["event_h"].notna()]
        rows.append(
            {
                "alert": name,
                "scorable": int(len(scorable)),
                "abnormal_at_baseline": int((a["status"] == "abnormal_at_baseline").sum()),
                "unknown_baseline": int((a["status"] == "unknown_baseline").sum()),
                "scorable_with_post_op_result": int(len(measured)),
                "events_within_7_days": int(len(events)),
                "events_pct_of_measured": round(100 * len(events) / max(len(measured), 1), 1),
            }
        )
    return rows


def audit_alert_checkpoints(alerts: pd.DataFrame, targets: pd.DataFrame) -> list[dict]:
    """Per alert and checkpoint: how many patients already have the alert
    (detection) and how many will get it later (what we try to predict)."""
    merged = alerts.merge(targets[["caseid", "discharge_h"]], on="caseid")
    rows = []
    for name in ALERT_NAMES:
        a = merged[merged["alert"] == name]
        for hour in ALERT_CHECKPOINTS_H:
            in_hospital = is_eligible(a["discharge_h"], hour) & (a["status"] == "scorable")
            present = in_hospital & (a["event_known_h"] <= hour)
            at_risk = in_hospital & ~present
            future = at_risk & a["event_known_h"].notna()
            rows.append(
                {
                    "alert": name,
                    "checkpoint_h": hour,
                    "in_hospital_scorable": int(in_hospital.sum()),
                    "already_present": int(present.sum()),
                    "at_risk": int(at_risk.sum()),
                    "future_events": int(future.sum()),
                }
            )
    return rows


def audit_missingness(clinical: pd.DataFrame, top: int = 12) -> list[dict]:
    share = (clinical.isna().mean() * 100).sort_values(ascending=False).head(top)
    return [{"column": k, "missing_pct": round(float(v), 1)} for k, v in share.items()]


# --------------------------------------------------------------------------- #
# Report writing
# --------------------------------------------------------------------------- #
def md_table(rows: list[dict]) -> str:
    if not rows:
        return "_(empty)_\n"
    headers = list(rows[0].keys())
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(row[h]) for h in headers) + " |")
    return "\n".join(lines) + "\n"


def md_dict(d: dict) -> str:
    return md_table([{"item": k, "value": v} for k, v in d.items()])


def write_report(summary: dict, path: Path) -> None:
    lab_av = summary["lab_availability"]
    default_rows = [r for r in lab_av if r["turnaround_min"] == DEFAULT_LAB_TURNAROUND_MIN]
    text = f"""# Phase 2 - VitalDB audit report (generated)

Generated by `python -m ml.audit.run_audit`. Do not edit by hand; re-run the script.
Time zero (t0) is the end of surgery (`opend`). Hour 24 means 24 hours after t0.

## 1. Dataset basics
{md_dict(summary["basics"])}
## 2. Timestamp sanity
{md_dict(summary["timestamps"])}
## 3. Outcomes
{md_dict(summary["outcomes"])}
## 4. Patients and outcomes at each checkpoint
Only patients still in hospital at the checkpoint are eligible. Outcome counts are
for events happening AFTER the checkpoint (discharge time is the reference).

{md_table(summary["checkpoints"])}
## 5. When were the labs taken?
{md_dict(summary["lab_timing"])}
## 6. Temporal leakage of the old pipeline
Share of (case, lab test) pairs whose LAST result was taken after the checkpoint.
The old pipeline used that last result for every prediction.

{md_table(summary["old_last_value_leak"])}
## 7. Post-operative labs available at each checkpoint
Assumed turnaround of {DEFAULT_LAB_TURNAROUND_MIN} min (default). Other turnarounds are in the JSON file.

{md_table(default_rows)}
## 8. Highest missingness in the clinical table
{md_table(summary["missingness"])}
## 9. Organ-system alerts: who can be scored
"scorable" = a starting value exists and was not already abnormal
(kidney: any known starting creatinine). Events are first results meeting the
alert rule in the first 7 days after surgery.

{md_table(summary["alert_status"])}
## 10. Organ-system alerts at checkpoints
`already_present` = alert already known to a clinician (detection, not scored as a
prediction). `future_events` = patients who will get the alert after the checkpoint.
`at_risk` still includes patients with no later lab; Phase 3 refines this.

{md_table(summary["alert_checkpoints"])}
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def run(raw_dir: Path, json_path: Path, report_path: Path) -> dict:
    LOGGER.info("Loading raw data from %s", raw_dir)
    clinical, labs = load_raw(raw_dir)
    targets = build_targets(clinical)
    labs_t0 = prepare_labs(clinical, labs)
    alerts = compute_alerts(
        labs_t0, clinical["caseid"], DEFAULT_LAB_TURNAROUND_MIN, clinical=clinical
    )

    summary = {
        "basics": audit_basics(clinical, labs),
        "timestamps": audit_timestamps(clinical, targets),
        "outcomes": audit_outcomes(clinical, targets),
        "checkpoints": audit_checkpoints(targets),
        "lab_timing": audit_lab_timing(labs_t0),
        "old_last_value_leak": audit_future_leak_of_old_last_value(labs_t0),
        "lab_availability": audit_lab_availability(labs_t0, targets),
        "missingness": audit_missingness(clinical),
        "alert_status": audit_alert_status(alerts),
        "alert_checkpoints": audit_alert_checkpoints(alerts, targets),
    }
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_report(summary, report_path)
    LOGGER.info("Wrote %s and %s", json_path, report_path)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2 VitalDB audit")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/vitaldb"))
    parser.add_argument("--json", type=Path, default=Path("artifacts/audit/phase2_summary.json"))
    parser.add_argument("--report", type=Path, default=Path("docs/phase2_audit_report.md"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    summary = run(args.raw_dir, args.json, args.report)

    print("\n=== KEY NUMBERS ===")
    print("cases:", summary["basics"]["n_cases"], "| invalid discharge times:",
          summary["timestamps"]["discharge_not_after_op_end_(invalid)"])
    print("deaths:", summary["outcomes"]["deaths"],
          "| death or ICU>=%d:" % ICU_LONG_DAYS, summary["outcomes"]["death_or_icu_long"])
    for row in summary["checkpoints"]:
        if row["checkpoint_h"] in (6, 24, 72):
            print("hour %2d: eligible %d | death %d | death_or_icu_long %d | long_stay %d" % (
                row["checkpoint_h"], row["eligible_patients"], row["death"],
                row["death_or_icu_long"], row["long_stay"]))
    print("\n=== ORGAN-SYSTEM ALERTS ===")
    for row in summary["alert_status"]:
        print("%-12s scorable %4d | abnormal at baseline %4d | unknown baseline %4d | events %4d" % (
            row["alert"], row["scorable"], row["abnormal_at_baseline"],
            row["unknown_baseline"], row["events_within_7_days"]))
    for row in summary["alert_checkpoints"]:
        if row["checkpoint_h"] == 24:
            print("hour 24 %-12s already present %4d | future events %4d" % (
                row["alert"], row["already_present"], row["future_events"]))
    print("\n=== OLD PIPELINE LEAKAGE ===")
    for row in summary["old_last_value_leak"]:
        print("old 'last lab value' taken after hour %d: %.1f%% of case-lab pairs" % (
            row["checkpoint_h"], row["last_value_taken_after_checkpoint_pct"]))


if __name__ == "__main__":
    main()