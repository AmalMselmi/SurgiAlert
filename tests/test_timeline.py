"""Tests proving that future information cannot enter an earlier checkpoint."""
import pandas as pd

from ml.timeline import (
    CHECKPOINTS_H,
    discharge_hours,
    hours_after,
    is_available,
    is_eligible,
    lab_available_at_hours,
)


def test_checkpoints_are_every_six_hours_up_to_72():
    assert CHECKPOINTS_H == (6, 12, 18, 24, 30, 36, 42, 48, 54, 60, 66, 72)


def test_hours_after_converts_seconds_to_hours():
    assert hours_after(7200, 0) == 2.0


def test_lab_taken_after_checkpoint_is_not_available():
    # Surgery ends at t=0. A lab taken at hour 25 must NOT be in the hour-24 snapshot.
    available_at = lab_available_at_hours(25 * 3600, 0, turnaround_min=0)
    assert not is_available(available_at, 24)
    assert is_available(available_at, 30)


def test_turnaround_delays_availability():
    # Taken at hour 23.5 with 60 min turnaround -> result known at hour 24.5.
    available_at = lab_available_at_hours(int(23.5 * 3600), 0, turnaround_min=60)
    assert not is_available(available_at, 24)
    assert is_available(available_at, 24.5)


def test_preoperative_lab_is_always_available():
    available_at = lab_available_at_hours(-5 * 3600, 0, turnaround_min=60)
    assert is_available(available_at, 6)


def test_lab_exactly_at_checkpoint_is_available():
    assert is_available(24.0, 24)


def test_discharge_before_surgery_end_is_invalid():
    dis = pd.Series([3600 * 10, 100, -50])
    opend = pd.Series([0, 1000, 0])
    hours = discharge_hours(dis, opend)
    assert hours.iloc[0] == 10.0
    assert pd.isna(hours.iloc[1])  # discharge before end of surgery
    assert pd.isna(hours.iloc[2])  # negative


def test_patient_discharged_before_checkpoint_is_not_eligible():
    hours = pd.Series([5.0, 24.0, 100.0, float("nan")])
    assert list(is_eligible(hours, 24)) == [False, False, True, False]
