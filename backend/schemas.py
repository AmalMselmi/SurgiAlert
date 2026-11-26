"""Input validation. Unknown fields (for example an outcome column) are refused."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, create_model, field_validator, model_validator

from ml.features import CLINICAL_NUMERIC
from ml.config import LAB_TESTS
from ml.timeline import CHECKPOINTS_H


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


def _optional_number(**limits):
    return (float | None, Field(None, **limits))


# One optional field per numeric training column (VitalDB names and units).
_numbers = {name: _optional_number(ge=0) for name in CLINICAL_NUMERIC}
_numbers.update(
    age=(float, Field(..., ge=0, le=120, description="years")),
    height=_optional_number(gt=0, le=250),
    weight=_optional_number(gt=0, le=400),
    bmi=_optional_number(gt=0, le=150),
    asa=_optional_number(ge=1, le=6),
    emop=(Literal[0, 1] | None, None),
    preop_htn=(Literal[0, 1] | None, None),
    preop_dm=(Literal[0, 1] | None, None),
    preop_be=_optional_number(ge=-50, le=50),  # base excess can be negative
)
_NumericFields = create_model("_NumericFields", __base__=_Strict, **_numbers)


class PatientData(_NumericFields):
    sex: Literal["M", "F"]
    department: str = Field(..., min_length=1, max_length=80)
    optype: str = Field(..., min_length=1, max_length=80)
    approach: str | None = Field(None, min_length=1, max_length=80)
    position: str | None = Field(None, min_length=1, max_length=80)
    ane_type: str | None = Field(None, min_length=1, max_length=80)
    airway: str | None = Field(None, min_length=1, max_length=80)
    cormack: str | None = Field(None, min_length=1, max_length=80)
    preop_pft: str | None = Field(None, min_length=1, max_length=80)
    preop_ecg: str | None = Field(None, min_length=1, max_length=200)
    aline1: str | None = Field(None, min_length=1, max_length=80)
    aline2: str | None = Field(None, min_length=1, max_length=80)
    cline1: str | None = Field(None, min_length=1, max_length=80)
    cline2: str | None = Field(None, min_length=1, max_length=80)
    operation_duration_min: float | None = Field(None, gt=0, le=2880)
    anesthesia_start_h: float | None = Field(
        None, ge=-72, le=0, description="hours relative to the end of surgery")
    anesthesia_end_h: float | None = Field(
        None, ge=-24, le=72, description="hours relative to the end of surgery")

    @model_validator(mode="after")
    def anesthesia_order(self):
        start, end = self.anesthesia_start_h, self.anesthesia_end_h
        if start is not None and end is not None and end <= start:
            raise ValueError("anesthesia_end_h must be after anesthesia_start_h")
        return self


class LabResult(_Strict):
    name: str
    result: float = Field(..., ge=0)
    time_h: float = Field(
        ..., ge=-8760, le=168,
        description="specimen time in hours after the end of surgery (negative = before)")

    @field_validator("name")
    @classmethod
    def known_test(cls, value: str) -> str:
        if value not in LAB_TESTS:
            raise ValueError(f"unknown lab test '{value}'. Allowed: {', '.join(LAB_TESTS)}")
        return value


class PredictionRequest(_Strict):
    patient_reference: str | None = Field(
        None, max_length=64, description="demo identifier only, never a real name")
    checkpoint_h: int
    patient: PatientData
    labs: list[LabResult] = Field(default_factory=list, max_length=5000)
    explain: bool = True

    @field_validator("checkpoint_h")
    @classmethod
    def known_checkpoint(cls, value: int) -> int:
        if value not in CHECKPOINTS_H:
            raise ValueError(f"checkpoint_h must be one of {list(CHECKPOINTS_H)}")
        return value


class Measurement(BaseModel):
    test: str
    baseline_lab: float | None
    latest: float
    latest_time_h: float
    results_available: int


class Contribution(BaseModel):
    feature: str
    latest_value: float | str | None
    effect: Literal["raises", "lowers"]
    relative_weight: float


class TargetResult(BaseModel):
    target: str
    type: Literal["laboratory_alert", "overall_outcome"]
    state: Literal[
        "abnormal_at_baseline", "insufficient_information", "already_present", "at_risk"]
    probability: float | None
    threshold: float
    above_threshold: bool | None
    model: str
    measurements: list[Measurement]
    explanation: list[Contribution]


class DataQuality(BaseModel):
    missing_clinical_fields: list[str]
    lab_tests_without_result: list[str]
    postoperative_results_used: int
    results_not_yet_available: int
    warnings: list[str]


class PredictionResponse(BaseModel):
    patient_reference: str | None = None
    model_version: str
    checkpoint_h: int
    alert_horizon_h: float | None
    results: list[TargetResult]
    data_quality: DataQuality
    disclaimer: str