"""Tests of the target definitions on a tiny hand-made table."""
import pandas as pd
import pytest

from ml.targets import build_targets


def _clinical():
    return pd.DataFrame(
        {
            "caseid": [1, 2, 3, 4, 5],
            "opend": [0, 0, 0, 0, 0],
            # discharge after 2 days, 20 days, 10 days, 5 days, and a corrupt value
            "dis": [2 * 86400, 20 * 86400, 10 * 86400, 5 * 86400, -100],
            "death_inhosp": [0, 0, 1, 0, 0],
            "icu_days": [0, 8, 0, 6, 0],
        }
    )


def test_targets_follow_the_definitions():
    t = build_targets(_clinical()).set_index("caseid")
    assert t.loc[3, "death"] == 1
    assert t.loc[2, "icu_long"] == 1 and t.loc[4, "icu_long"] == 0  # 8 days yes, 6 days no
    assert t.loc[2, "death_or_icu_long"] == 1  # long ICU
    assert t.loc[3, "death_or_icu_long"] == 1  # death
    assert t.loc[1, "death_or_icu_long"] == 0
    assert t.loc[2, "long_stay"] == 1.0 and t.loc[3, "long_stay"] == 0.0


def test_corrupt_discharge_gives_nan_not_a_guess():
    t = build_targets(_clinical()).set_index("caseid")
    assert pd.isna(t.loc[5, "discharge_h"])
    assert pd.isna(t.loc[5, "long_stay"])


def test_missing_outcome_values_are_refused():
    clinical = _clinical()
    clinical.loc[0, "icu_days"] = float("nan")
    with pytest.raises(ValueError):
        build_targets(clinical)


def test_missing_column_is_refused():
    with pytest.raises(ValueError):
        build_targets(_clinical().drop(columns=["dis"]))
