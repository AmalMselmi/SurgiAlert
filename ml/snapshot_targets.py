"""Labels of one checkpoint. Labels look at the FUTURE; features never do.

Alert states at checkpoint t:
    abnormal_at_baseline      abnormal before the end of surgery
    insufficient_information  no starting value, a new alert cannot be judged
    already_present           the alert was already known at t
    at_risk                   a prediction can be made

Label (only for at_risk rows):
    1    the alert happens inside the horizon and is first known after t
    0    no alert, and at least one later result of a scored test shows it
    NaN  unobserved: nobody measured after t, so we do not know
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# The two underscore helpers are reused so that Phase 3 applies exactly the same
# baseline and time-window rules as the frozen Phase 2 definitions.
from ml.alerts import ABSOLUTE_ALERTS, ALERT_NAMES, ALERT_WINDOW_H, _baseline, _post

STATES = ("abnormal_at_baseline", "insufficient_information", "already_present", "at_risk")


def scored_results(
    labs_t0: pd.DataFrame, clinical: pd.DataFrame
) -> dict[str, pd.DataFrame]:
    """For each alert: post-operative results of the tests that CAN raise it
    (their starting value is known and normal)."""
    out = {}
    for alert in ALERT_NAMES:
        parts = []
        if alert == "kidney":
            base = _baseline(labs_t0, "cr", clinical)
            parts.append(("cr", base.index[base > 0]))
        else:
            for rule in ABSOLUTE_ALERTS[alert]:
                base = _baseline(labs_t0, rule.test, clinical)
                parts.append((rule.test, base.index[~rule.abnormal(base)]))
        frames = []
        for test, eligible in parts:
            post = _post(labs_t0, test)
            frames.append(post.loc[post["caseid"].isin(eligible), ["caseid", "specimen_h"]])
        out[alert] = pd.concat(frames, ignore_index=True)
    return out


def alert_labels(
    alerts: pd.DataFrame,
    observations: dict[str, pd.DataFrame],
    case_ids,
    checkpoint_h: float,
    turnaround_min: float,
    horizon_h: float | None,
) -> pd.DataFrame:
    """state__<alert> and label__<alert> for the given cases at one checkpoint.

    ``alerts`` comes from ``compute_alerts`` with the SAME turnaround.
    """
    index = pd.Index(case_ids, name="caseid")
    end_h = ALERT_WINDOW_H if horizon_h is None else min(ALERT_WINDOW_H, checkpoint_h + horizon_h)
    out = pd.DataFrame(index=index)
    for name in ALERT_NAMES:
        a = alerts[alerts["alert"] == name].set_index("caseid").reindex(index)
        state = np.select(
            [
                a["status"] == "abnormal_at_baseline",
                a["status"] != "scorable",
                a["event_known_h"] <= checkpoint_h,
            ],
            list(STATES[:3]),
            default="at_risk",
        )
        at_risk = state == "at_risk"
        positive = at_risk & (a["event_h"] <= end_h).to_numpy()

        obs = observations[name]
        later = obs[
            (obs["specimen_h"] + turnaround_min / 60.0 > checkpoint_h)
            & (obs["specimen_h"] <= end_h)
        ]
        observed = index.isin(later["caseid"])
        label = np.full(len(index), np.nan)
        label[at_risk & observed] = 0.0
        label[positive] = 1.0
        out[f"state__{name}"] = state
        out[f"label__{name}"] = label
    return out


def outcome_labels(targets: pd.DataFrame, case_ids, checkpoint_h: float) -> pd.DataFrame:
    """Overall outcomes of patients still in hospital at the checkpoint."""
    index = pd.Index(case_ids, name="caseid")
    t = targets.set_index("caseid").reindex(index)
    if not (t["discharge_h"] > checkpoint_h).all():
        raise ValueError("outcome_labels received a patient who is not eligible")
    out = pd.DataFrame(index=index)
    for name in ("death_or_icu_long", "death", "long_stay"):
        out[f"label__{name}"] = t[name].astype(float)
    remaining = (t["discharge_h"] - checkpoint_h) / 24.0
    # Remaining stay is only meaningful for patients who left alive.
    out["reg__remaining_stay_days"] = remaining.where(t["death"] == 0)
    return out