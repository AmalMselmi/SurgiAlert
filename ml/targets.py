"""Definitions of the prediction targets (frozen before any model is trained).

VitalDB has no timestamped complication labels. It only has three outcome
facts per case: ``death_inhosp``, ``icu_days`` and the discharge time ``dis``.

Targets:
    death               in-hospital death.                      (target B)
    death_or_icu_long   death OR ICU stay of >= 7 days.         (target C)
    long_stay           stay of >= 14 days after surgery.       (target D)

Honest limit: ``icu_days`` is a duration without a start time, so for the ICU
part we cannot prove the stay had not already begun at the checkpoint.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ml.timeline import discharge_hours

ICU_LONG_DAYS = 7
LONG_STAY_DAYS = 14


def build_targets(clinical: pd.DataFrame) -> pd.DataFrame:
    """Return one row per case with the outcome targets and the discharge hour."""
    for col in ("caseid", "dis", "opend", "death_inhosp", "icu_days"):
        if col not in clinical.columns:
            raise ValueError(f"clinical data is missing the column '{col}'")
    if clinical[["death_inhosp", "icu_days"]].isna().any().any():
        raise ValueError("death_inhosp / icu_days contain NaN; refusing to guess")

    clinical = clinical.reset_index(drop=True)
    out = pd.DataFrame({"caseid": clinical["caseid"]})
    out["discharge_h"] = discharge_hours(clinical["dis"], clinical["opend"])
    out["death"] = (clinical["death_inhosp"] == 1).astype(int)
    out["icu_long"] = (clinical["icu_days"] >= ICU_LONG_DAYS).astype(int)
    out["death_or_icu_long"] = ((out["death"] == 1) | (out["icu_long"] == 1)).astype(int)
    long_stay = (out["discharge_h"] >= LONG_STAY_DAYS * 24).astype(float)
    out["long_stay"] = long_stay.where(out["discharge_h"].notna(), np.nan)
    return out
