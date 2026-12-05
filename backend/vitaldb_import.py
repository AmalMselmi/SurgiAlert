"""Loads real, de-identified VitalDB cases into the app database (research use only).

    python -m backend.manage import-vitaldb --count 5 --seed 1

Times are converted to hours relative to the end of surgery, like the API expects.
The outcome columns (death, ICU days, discharge) are never copied.
"""
from __future__ import annotations

import math
import random

import pandas as pd
from pydantic import ValidationError
from sqlalchemy import select

from backend.models import LabRecord, Patient
from backend.schemas import LabResult, PatientData
from ml.config import LAB_TESTS, RAW_DIR
from ml.features import CATEGORICAL, CLINICAL_NUMERIC

PREFIX = "VITALDB-"
LINE_FIELDS = ("aline1", "aline2", "cline1", "cline2", "preop_ecg")
MIN_POSTOP_LABS = 5


def _clean(value):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    return value.item() if hasattr(value, "item") else value


def patient_from_row(row: pd.Series) -> dict:
    """Clinical data of one case, in the format of the prediction API."""
    data = {name: _clean(row.get(name)) for name in CLINICAL_NUMERIC + CATEGORICAL + LINE_FIELDS}
    end = row["opend"]
    data["operation_duration_min"] = (end - row["opstart"]) / 60.0
    data["anesthesia_start_h"] = (row["anestart"] - end) / 3600.0
    data["anesthesia_end_h"] = (row["aneend"] - end) / 3600.0
    data = {k: _clean(v) for k, v in data.items() if _clean(v) is not None}
    return PatientData.model_validate(data).model_dump(exclude_none=True)


def labs_for_case(labs: pd.DataFrame, end_s: float) -> list[dict]:
    chosen = labs[labs["name"].isin(LAB_TESTS)].copy()
    chosen["time_h"] = (chosen["dt"] - end_s) / 3600.0
    chosen = chosen[(chosen["time_h"] >= -8760) & (chosen["time_h"] <= 168)
                    & (chosen["result"] >= 0)]
    rows = chosen.sort_values("time_h").head(5000)
    return [LabResult(name=r.name, result=float(r.result), time_h=round(float(r.time_h), 3)
                      ).model_dump() for r in rows.itertuples()]


def import_cases(sessions, count: int = 5, seed: int = 1) -> list[str]:
    """Add up to `count` random cases that have post-operative laboratory results."""
    clinical = pd.read_csv(RAW_DIR / "clinical_data.csv", encoding="utf-8-sig")
    lab_data = pd.read_csv(RAW_DIR / "lab_data.csv")
    ids = clinical["caseid"].tolist()
    random.Random(seed).shuffle(ids)
    added = []
    with sessions() as session:
        known = set(session.scalars(select(Patient.reference)))
        for case in ids:
            if len(added) >= count:
                break
            reference = f"{PREFIX}{case}"
            if reference in known:
                continue
            row = clinical[clinical["caseid"] == case].iloc[0]
            try:
                labs = labs_for_case(lab_data[lab_data["caseid"] == case], row["opend"])
                clinical_data = patient_from_row(row)
            except (ValidationError, KeyError, ValueError):
                continue
            if sum(1 for x in labs if x["time_h"] >= 0) < MIN_POSTOP_LABS:
                continue
            session.add(Patient(reference=reference, clinical=clinical_data, synthetic=False,
                                labs=[LabRecord(**x) for x in labs]))
            added.append(reference)
        session.commit()
    return added