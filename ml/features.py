"""Leakage-safe features of one checkpoint.

Every feature must be known AT the checkpoint. The feature list is an explicit
allow-list: a column that is not named here can never reach a model.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ml.config import LAB_TESTS
from ml.timeline import hours_after, is_available

# Copied from the clinical table: known before or at the end of surgery.
CLINICAL_NUMERIC: tuple[str, ...] = (
    "age", "height", "weight", "bmi", "asa", "emop", "preop_htn", "preop_dm",
    "preop_hb", "preop_plt", "preop_pt", "preop_aptt", "preop_na", "preop_k",
    "preop_gluc", "preop_alb", "preop_ast", "preop_alt", "preop_bun", "preop_cr",
    "preop_ph", "preop_hco3", "preop_be", "preop_pao2", "preop_paco2", "preop_sao2",
    "intraop_ebl", "intraop_uo", "intraop_rbc", "intraop_ffp",
    "intraop_crystalloid", "intraop_colloid", "intraop_ppf", "intraop_mdz",
    "intraop_ftn", "intraop_rocu", "intraop_vecu", "intraop_eph", "intraop_phe",
    "intraop_epi", "intraop_ca",
)
DERIVED_NUMERIC: tuple[str, ...] = (
    "op_duration_min", "ane_duration_min", "has_arterial_line",
    "has_central_line", "preop_ecg_abnormal",
)
CATEGORICAL: tuple[str, ...] = (
    "sex", "department", "optype", "approach", "position", "ane_type",
    "airway", "cormack", "preop_pft",
)
LAB_STATS: tuple[str, ...] = (
    "base", "last", "min", "max", "mean", "delta", "n_post",
    "hours_since_last", "missing",
)
LAB_STAT_MEANING = {
    "base": "last result taken before the end of surgery",
    "last": "latest available result",
    "min": "lowest available result after surgery",
    "max": "highest available result after surgery",
    "mean": "mean of available results after surgery",
    "delta": "latest minus base (only if a post-operative result exists)",
    "n_post": "number of available post-operative results",
    "hours_since_last": "hours between the latest specimen and the checkpoint",
    "missing": "1 if no result at all is available",
}


def lab_column(test: str, stat: str) -> str:
    return f"lab_{test}__{stat}"


LAB_COLUMNS: tuple[str, ...] = tuple(
    lab_column(t, s) for t in LAB_TESTS for s in LAB_STATS
)
NUMERIC_FEATURES: tuple[str, ...] = (
    ("checkpoint_h",) + CLINICAL_NUMERIC + DERIVED_NUMERIC + LAB_COLUMNS
)
FEATURE_COLUMNS: tuple[str, ...] = NUMERIC_FEATURES + CATEGORICAL


def build_static_features(clinical: pd.DataFrame) -> pd.DataFrame:
    """Features that do not change between checkpoints, indexed by caseid.

    Anesthesia duration is NOT here: anesthesia may end after a checkpoint.
    """
    needed = set(CLINICAL_NUMERIC) | set(CATEGORICAL) | {
        "caseid", "opstart", "opend", "aline1", "aline2", "cline1", "cline2",
        "preop_ecg",
    }
    missing = sorted(needed - set(clinical.columns))
    if missing:
        raise ValueError(f"clinical data is missing columns: {missing}")

    c = clinical.set_index("caseid")
    out = pd.DataFrame(index=c.index)
    for col in CLINICAL_NUMERIC:
        values = c[col]
        if col == "age":  # VitalDB hides very old ages as the text ">89"
            values = values.replace(">89", 90)
        out[col] = pd.to_numeric(values, errors="coerce")
    duration = (c["opend"] - c["opstart"]) / 60.0
    out["op_duration_min"] = duration.where(duration > 0)
    out["has_arterial_line"] = c[["aline1", "aline2"]].notna().any(axis=1).astype(int)
    out["has_central_line"] = c[["cline1", "cline2"]].notna().any(axis=1).astype(int)
    abnormal = (c["preop_ecg"] != "Normal Sinus Rhythm").astype(float)
    out["preop_ecg_abnormal"] = abnormal.where(c["preop_ecg"].notna())
    for col in CATEGORICAL:
        out[col] = c[col].astype(object).where(c[col].notna(), "missing").astype(str)
    return out


def anesthesia_duration(clinical: pd.DataFrame, checkpoint_h: float) -> pd.Series:
    """Minutes of anesthesia, only when it had already ended at the checkpoint."""
    c = clinical.set_index("caseid")
    minutes = (c["aneend"] - c["anestart"]) / 60.0
    ended = hours_after(c["aneend"], c["opend"]) <= checkpoint_h
    return minutes.where((minutes > 0) & ended)


def prepare_feature_labs(labs_t0: pd.DataFrame) -> pd.DataFrame:
    """Keep the selected tests. Several results of one test at the same second
    are averaged, so the order of the rows in the file cannot change a feature."""
    labs = labs_t0[labs_t0["name"].isin(LAB_TESTS)].dropna(subset=["result", "specimen_h"])
    labs = labs.groupby(["caseid", "name", "specimen_h"], as_index=False)["result"].mean()
    return labs.sort_values(["caseid", "name", "specimen_h"], ignore_index=True)


def build_lab_features(
    labs: pd.DataFrame, case_ids, checkpoint_h: float, turnaround_min: float
) -> pd.DataFrame:
    """Lab summaries using ONLY results available at the checkpoint.

    ``labs`` must come from ``prepare_feature_labs`` (sorted by time).
    Missing values stay NaN. Only the counters (n_post, missing) use 0.
    """
    available_at = labs["specimen_h"] + turnaround_min / 60.0
    seen = labs[is_available(available_at, checkpoint_h)]
    keys = ["caseid", "name"]

    table = seen.groupby(keys).agg(last=("result", "last"), last_h=("specimen_h", "last"))
    base = seen[seen["specimen_h"] < 0].groupby(keys)["result"].last().rename("base")
    post = (
        seen[seen["specimen_h"] >= 0]
        .groupby(keys)["result"]
        .agg(["min", "max", "mean", "count"])
        .rename(columns={"count": "n_post"})
    )
    table = table.join(base).join(post)
    table["delta"] = (table["last"] - table["base"]).where(table["n_post"] > 0)
    table["hours_since_last"] = checkpoint_h - table["last_h"]

    wide = table.drop(columns="last_h").unstack("name")
    index = pd.Index(case_ids, name="caseid")
    columns = {}
    for test in LAB_TESTS:
        for stat in LAB_STATS:
            if stat != "missing" and (stat, test) in wide.columns:
                values = wide[(stat, test)].reindex(index).astype(float)
            else:
                values = pd.Series(np.nan, index=index)
            if stat == "n_post":
                values = values.fillna(0)
            columns[lab_column(test, stat)] = values
        no_result = columns[lab_column(test, "last")].isna()
        columns[lab_column(test, "missing")] = no_result.astype(int)
    return pd.DataFrame(columns, index=index)