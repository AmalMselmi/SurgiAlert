"""Request bodies of the Phase 8 endpoints."""
from __future__ import annotations

from typing import Literal

from pydantic import Field

from backend.schemas import LabResult, PatientData, _Strict
from ml.timeline import CHECKPOINTS_H


class LoginRequest(_Strict):
    username: str = Field(..., min_length=1, max_length=64)
    password: str = Field(..., min_length=1, max_length=200)


class PatientCreate(_Strict):
    reference: str = Field(
        ..., pattern=r"^[A-Za-z0-9_-]{3,64}$", description="demo identifier, never a name")
    synthetic: Literal[True] = Field(..., description="this prototype refuses real patients")
    patient: PatientData
    labs: list[LabResult] = Field(default_factory=list, max_length=5000)


class LabsCreate(_Strict):
    labs: list[LabResult] = Field(..., min_length=1, max_length=500)


class RunCreate(_Strict):
    checkpoint_h: Literal[CHECKPOINTS_H]
    use_llm: bool = True


class ReviewCreate(_Strict):
    decision: Literal["approve", "reject", "needs_changes"]
    comment: str = Field("", max_length=1000)


class QuestionCreate(_Strict):
    question: str = Field(..., min_length=1, max_length=500)