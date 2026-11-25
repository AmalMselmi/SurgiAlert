"""Lab-based organ-system alerts (definitions FROZEN in Phase 2b).

An alert is a laboratory signal, NOT a diagnosis. For each case and alert we
work out:

    status   "scorable"             a normal (or, for kidney, a known) starting
                                    value exists, so a NEW alert can be observed
             "abnormal_at_baseline" the starting value was already abnormal; we
                                    do not score it as a new alert
             "unknown_baseline"     no result before the end of surgery
    event_h        hour (after end of surgery) of the first result meeting the
                   alert rule within the first 7 days (NaN if none)
    event_known_h  event_h + assumed lab turnaround = when a clinician could
                   first know about it

"Baseline" means the last result taken before the end of surgery (time zero).
If the lab table has none, the pre-operative value stored in the clinical table
(``preop_cr``, ``preop_hb``, ...) is used. A patient already abnormal when
monitoring starts is a detection problem, not a prediction problem.

Only results taken during the hospital stay count (results dated after discharge
are ignored).

Timestamps use the specimen time. The checkpoint labels built in Phase 3 will
use ``event_known_h`` so that detection and prediction use ONE clock.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from ml.timeline import DEFAULT_LAB_TURNAROUND_MIN, discharge_hours, hours_after

ALERT_WINDOW_H = 168  # events are looked for during the first 7 days

KIDNEY_ABS_RISE_MG_DL = 0.3
KIDNEY_RISE_WINDOW_H = 48
KIDNEY_RATIO = 1.5

ALERT_NAMES = ("kidney", "blood", "coagulation", "electrolytes", "liver", "glucose")

# Pre-operative values stored in the clinical table, used only when the lab table
# has no result before the end of surgery. (No such column exists for bilirubin,
# ionized calcium or INR, so those baselines come from the lab table only.)
PREOP_FALLBACK = {
    "cr": "preop_cr",
    "hb": "preop_hb",
    "plt": "preop_plt",
    "k": "preop_k",
    "na": "preop_na",
    "gluc": "preop_gluc",
}


@dataclass(frozen=True)
class Rule:
    """One lab test and the range that counts as 'alert'."""

    test: str
    abnormal: Callable[[pd.Series], pd.Series]


ABSOLUTE_ALERTS: dict[str, list[Rule]] = {
    "blood": [Rule("hb", lambda r: r < 8.0)],  # hemoglobin g/dL
    "coagulation": [
        Rule("plt", lambda r: r < 100),  # platelets x1000/mcL
        Rule("ptinr", lambda r: r >= 1.5),  # INR
    ],
    "electrolytes": [
        Rule("k", lambda r: (r >= 5.5) | (r <= 3.0)),  # potassium mmol/L
        Rule("na", lambda r: (r <= 130) | (r >= 150)),  # sodium mmol/L
        Rule("ica", lambda r: r < 1.0),  # ionized calcium mmol/L
    ],
    "liver": [Rule("tbil", lambda r: r >= 3.0)],  # total bilirubin mg/dL
    "glucose": [Rule("gluc", lambda r: r >= 250)],  # glucose mg/dL
}


def prepare_labs(clinical: pd.DataFrame, labs: pd.DataFrame) -> pd.DataFrame:
    """Attach specimen time and discharge time (hours after the end of surgery)
    to every lab row. ``discharge_h`` is NaN for cases with a corrupt discharge time."""
    merged = labs.merge(clinical[["caseid", "opend", "dis"]], on="caseid", how="inner")
    merged["specimen_h"] = hours_after(merged["dt"], merged["opend"])
    merged["discharge_h"] = discharge_hours(merged["dis"], merged["opend"])
    return merged.drop(columns=["dis"])


def _baseline(labs: pd.DataFrame, test: str, clinical: pd.DataFrame | None) -> pd.Series:
    """Last result before the end of surgery (lab table first, then the clinical
    table's pre-operative value). One value per case."""
    pre = labs[(labs["name"] == test) & (labs["specimen_h"] < 0)]
    base = pre.sort_values("specimen_h").groupby("caseid")["result"].last()
    column = PREOP_FALLBACK.get(test)
    if clinical is not None and column is not None and column in clinical.columns:
        fallback = clinical.set_index("caseid")[column].dropna()
        base = base.combine_first(fallback)
    base.index.name = "caseid"
    return base


def _post(labs: pd.DataFrame, test: str) -> pd.DataFrame:
    """Post-operative results of one test inside the 7-day window and the stay."""
    post = labs[
        (labs["name"] == test)
        & (labs["specimen_h"] >= 0)
        & (labs["specimen_h"] <= ALERT_WINDOW_H)
    ]
    if "discharge_h" in post.columns:
        in_stay = post["discharge_h"].isna() | (post["specimen_h"] <= post["discharge_h"])
        post = post[in_stay]
    return post


def _pack(case_ids, eligible, abnormal, hits: pd.Series, n_post: pd.Series) -> pd.DataFrame:
    idx = pd.Index(case_ids)
    out = pd.DataFrame(index=idx)
    out["eligible"] = idx.isin(eligible)
    out["abnormal"] = idx.isin(abnormal)
    out["event_h"] = hits.reindex(idx)
    out["n_post"] = n_post.reindex(idx).fillna(0).astype(int)
    return out


def _absolute_component(
    labs: pd.DataFrame, rule: Rule, case_ids, clinical: pd.DataFrame | None
) -> pd.DataFrame:
    base = _baseline(labs, rule.test, clinical)
    base_abnormal = rule.abnormal(base)
    eligible = base.index[~base_abnormal]
    abnormal = base.index[base_abnormal]
    post = _post(labs, rule.test)
    post = post[post["caseid"].isin(eligible)]
    hits = post[rule.abnormal(post["result"])].groupby("caseid")["specimen_h"].min()
    n_post = post.groupby("caseid").size()
    return _pack(case_ids, eligible, abnormal, hits, n_post)


def _kidney_component(
    labs: pd.DataFrame, case_ids, clinical: pd.DataFrame | None
) -> pd.DataFrame:
    """Creatinine rise: +0.3 mg/dL within 48 h, or >= 1.5 x baseline within 7 days."""
    base = _baseline(labs, "cr", clinical)
    base = base[base > 0]
    post = _post(labs, "cr").merge(base.rename("base").reset_index(), on="caseid")
    # round() avoids floating point errors such as 1.2 - 0.9 = 0.2999999...
    rise = (post["specimen_h"] <= KIDNEY_RISE_WINDOW_H) & (
        (post["result"] - post["base"]).round(6) >= KIDNEY_ABS_RISE_MG_DL
    )
    ratio = post["result"] >= KIDNEY_RATIO * post["base"]
    hits = post[rise | ratio].groupby("caseid")["specimen_h"].min()
    n_post = post.groupby("caseid").size()
    return _pack(case_ids, base.index, pd.Index([]), hits, n_post)


def compute_alerts(
    labs_t0: pd.DataFrame,
    case_ids,
    turnaround_min: float = DEFAULT_LAB_TURNAROUND_MIN,
    clinical: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """One row per (case, alert) with status, event hours and measurement count.

    ``labs_t0`` needs the columns caseid, name, result, specimen_h
    (see ``prepare_labs``; a ``discharge_h`` column is used when present).
    ``clinical`` (optional) supplies pre-operative fallback baselines.
    """
    for col in ("caseid", "name", "result", "specimen_h"):
        if col not in labs_t0.columns:
            raise ValueError(f"labs table is missing the column '{col}'")
    case_ids = list(case_ids)
    frames = []
    for alert in ALERT_NAMES:
        if alert == "kidney":
            parts = [_kidney_component(labs_t0, case_ids, clinical)]
        else:
            parts = [
                _absolute_component(labs_t0, r, case_ids, clinical)
                for r in ABSOLUTE_ALERTS[alert]
            ]
        eligible = np.logical_or.reduce([p["eligible"].to_numpy() for p in parts])
        abnormal = np.logical_or.reduce([p["abnormal"].to_numpy() for p in parts])
        event_h = pd.concat([p["event_h"] for p in parts], axis=1).min(axis=1)
        n_post = sum(p["n_post"] for p in parts)
        status = np.where(
            eligible, "scorable", np.where(abnormal, "abnormal_at_baseline", "unknown_baseline")
        )
        frame = pd.DataFrame(
            {
                "caseid": case_ids,
                "alert": alert,
                "status": status,
                "event_h": event_h.to_numpy(),
                "n_post_measurements": n_post.to_numpy(),
            }
        )
        frame["event_known_h"] = frame["event_h"] + turnaround_min / 60.0
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)