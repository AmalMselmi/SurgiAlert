"""Builds one row per (case, checkpoint) by replaying each patient timeline."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ml.alerts import compute_alerts, prepare_labs
from ml.config import ALERT_HORIZON_H, SEED
from ml.features import (
    FEATURE_COLUMNS,
    anesthesia_duration,
    build_lab_features,
    build_static_features,
    prepare_feature_labs,
)
from ml.snapshot_targets import alert_labels, outcome_labels, scored_results
from ml.splits import assign_splits
from ml.targets import build_targets
from ml.timeline import CHECKPOINTS_H, DEFAULT_LAB_TURNAROUND_MIN

LOGGER = logging.getLogger("surgialert.snapshots")


def eligibility_table(clinical: pd.DataFrame, targets: pd.DataFrame) -> pd.DataFrame:
    """Every case at every checkpoint, with the reason when it is excluded."""
    t = targets.merge(clinical[["caseid", "opend"]], on="caseid", validate="one_to_one")
    frames = []
    for hour in CHECKPOINTS_H:
        left = t["discharge_h"] <= hour
        reason = np.select(
            [
                t["opend"].isna(),
                t["discharge_h"].isna(),
                left & (t["death"] == 1),
                left,
            ],
            [
                "missing_operation_time",
                "invalid_discharge_time",
                "died_before_checkpoint",
                "discharged_before_checkpoint",
            ],
            default="eligible",
        )
        frames.append(
            pd.DataFrame({"caseid": t["caseid"], "checkpoint_h": hour, "reason": reason})
        )
    return pd.concat(frames, ignore_index=True)


def build_snapshots(
    clinical: pd.DataFrame,
    labs: pd.DataFrame,
    turnaround_min: float = DEFAULT_LAB_TURNAROUND_MIN,
    horizon_h: float | None = ALERT_HORIZON_H,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (snapshot dataset, eligibility table)."""
    if clinical["caseid"].duplicated().any():
        raise ValueError("clinical data has duplicated caseid values")
    if clinical["subjectid"].isna().any():
        raise ValueError("clinical data has missing subjectid values")
    if turnaround_min < 0:
        raise ValueError("turnaround_min cannot be negative")
    if horizon_h is not None and horizon_h <= 0:
        raise ValueError("horizon_h must be positive")

    targets = build_targets(clinical)
    labs_t0 = prepare_labs(clinical, labs)
    alerts = compute_alerts(labs_t0, clinical["caseid"], turnaround_min, clinical=clinical)
    observations = scored_results(labs_t0, clinical)
    feature_labs = prepare_feature_labs(labs_t0)
    static = build_static_features(clinical)
    splits = assign_splits(clinical, targets, seed)
    subjects = clinical.set_index("caseid")["subjectid"]
    eligibility = eligibility_table(clinical, targets)

    frames = []
    for hour in CHECKPOINTS_H:
        mask = (eligibility["checkpoint_h"] == hour) & (eligibility["reason"] == "eligible")
        ids = pd.Index(sorted(eligibility.loc[mask, "caseid"]), name="caseid")
        LOGGER.info("Checkpoint %2d h: %d snapshots", hour, len(ids))
        head = pd.DataFrame(index=ids)
        head["subjectid"] = subjects.reindex(ids)
        head["checkpoint_h"] = hour
        head["split"] = splits.reindex(head["subjectid"]).to_numpy()
        current = static.reindex(ids)
        current["ane_duration_min"] = anesthesia_duration(clinical, hour).reindex(ids)
        frames.append(
            pd.concat(
                [
                    head,
                    current,
                    build_lab_features(feature_labs, ids, hour, turnaround_min),
                    alert_labels(alerts, observations, ids, hour, turnaround_min, horizon_h),
                    outcome_labels(targets, ids, hour),
                ],
                axis=1,
            )
        )
    data = pd.concat(frames).copy().reset_index()
    id_columns = ["caseid", "subjectid", "checkpoint_h", "split"]
    label_columns = [c for c in data.columns if c.startswith(("state__", "label__", "reg__"))]
    features = [c for c in FEATURE_COLUMNS if c != "checkpoint_h"]
    data = data[id_columns + features + label_columns]
    data = data.sort_values(["caseid", "checkpoint_h"], ignore_index=True)
    return data, eligibility