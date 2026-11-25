"""Time rules shared by every SurgiAlert component.

All VitalDB times are in SECONDS counted from ``casestart`` of the same case.
We use the end of surgery (``opend``) as time zero ("t0") of the monitoring
window, so "hour 24" means 24 hours after the end of surgery.

Rule that protects us from temporal leakage:
    A piece of information may enter the snapshot of checkpoint ``t`` only if
    it was AVAILABLE at or before ``t``.
"""
from __future__ import annotations

import pandas as pd

SECONDS_PER_HOUR = 3600.0

# 6, 12, ..., 72 hours after the end of surgery.
CHECKPOINTS_H: tuple[int, ...] = tuple(range(6, 73, 6))

# A lab "time" in VitalDB is when the specimen was taken, not when the result
# arrived. We ASSUME a turnaround delay; Phase 4 tests other values
# (sensitivity analysis). This is an assumption, not a measured fact.
DEFAULT_LAB_TURNAROUND_MIN = 60


def hours_after(t_seconds, reference_seconds):
    """Hours between two times given in seconds (works on numbers or Series)."""
    return (t_seconds - reference_seconds) / SECONDS_PER_HOUR


def discharge_hours(dis_seconds: pd.Series, opend_seconds: pd.Series) -> pd.Series:
    """Hours from end of surgery to discharge (or death).

    Cases whose discharge time is NOT after the end of surgery are corrupt
    (about 27 in VitalDB); they get NaN so they can never be used silently.
    """
    hours = hours_after(dis_seconds, opend_seconds)
    return hours.where(hours > 0)


def lab_available_at_hours(
    specimen_seconds,
    opend_seconds,
    turnaround_min: float = DEFAULT_LAB_TURNAROUND_MIN,
):
    """Hour (after end of surgery) at which a lab result is assumed available."""
    return hours_after(specimen_seconds, opend_seconds) + turnaround_min / 60.0


def is_available(available_at_hours, checkpoint_h: float):
    """True when information is available at or before the checkpoint."""
    return available_at_hours <= checkpoint_h


def is_eligible(discharge_h, checkpoint_h: float):
    """True when the patient is still in hospital at the checkpoint.

    Patients already discharged (or dead) cannot be monitored any more, and NaN
    (corrupt discharge time) is never eligible because NaN > x is False.
    """
    return discharge_h > checkpoint_h
