"""Tests of the Phase 3 temporal rules on small hand-made data."""
import pandas as pd
import pytest

from ml.alerts import compute_alerts
from ml.features import (
    CATEGORICAL,
    CLINICAL_NUMERIC,
    FEATURE_COLUMNS,
    anesthesia_duration,
    build_lab_features,
    prepare_feature_labs,
)
from ml.snapshot_targets import alert_labels, scored_results
from ml.snapshots import build_snapshots, eligibility_table
from ml.targets import build_targets
from ml.validate_dataset import FORBIDDEN, validate

HOUR = 3600


def _clinical(n=30):
    rows = []
    for i in range(1, n + 1):
        row = {c: 1.0 for c in CLINICAL_NUMERIC}
        row.update({c: "x" for c in CATEGORICAL})
        row.update(
            caseid=i, subjectid=(i + 1) // 2, opstart=-HOUR, opend=0, anestart=-2 * HOUR,
            aneend=HOUR, dis=200 * HOUR, death_inhosp=0,
            icu_days=8 if (i + 1) // 2 <= 7 else 0,
            preop_ecg="Normal Sinus Rhythm", aline1=None, aline2=None,
            cline1=None, cline2=None,
        )
        for column in ("preop_hb", "preop_plt", "preop_na", "preop_k", "preop_gluc", "preop_cr"):
            row[column] = float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def _labs(rows):
    """rows: (caseid, test, result, specimen hour after end of surgery)"""
    return pd.DataFrame(
        [(c, int(round(h * HOUR)), n, v) for c, n, v, h in rows],
        columns=["caseid", "dt", "name", "result"],
    )


def _t0(rows):
    return pd.DataFrame(rows, columns=["caseid", "name", "result", "specimen_h"])


def _features(rows, hour, turnaround=60):
    return build_lab_features(prepare_feature_labs(_t0(rows)), [1], hour, turnaround).loc[1]


def _labels(rows, hour, horizon=None):
    labs = _t0(rows)
    clinical = _clinical(1)
    alerts = compute_alerts(labs, [1], 60, clinical=clinical)
    return alert_labels(alerts, scored_results(labs, clinical), [1], hour, 60, horizon).loc[1]


def test_result_at_hour_25_cannot_enter_hour_24():
    f = _features([(1, "hb", 12.0, -1.0), (1, "hb", 7.0, 25.0)], 24, turnaround=0)
    assert f["lab_hb__last"] == 12.0
    assert f["lab_hb__n_post"] == 0


@pytest.mark.parametrize(
    "specimen_h, turnaround, visible",
    [(24.0, 0, True), (24.0, 60, False), (23.0, 60, True), (23.5, 60, False)],
)
def test_hour_24_follows_the_turnaround_assumption(specimen_h, turnaround, visible):
    f = _features([(1, "hb", 9.0, specimen_h)], 24, turnaround)
    assert (f["lab_hb__missing"] == 0) == visible


def test_lab_summaries_are_correct():
    f = _features(
        [(1, "cr", 1.0, -2.0), (1, "cr", 2.0, 4.0), (1, "cr", 1.5, 10.0), (1, "cr", 9.0, 30.0)], 24
    )
    assert (f["lab_cr__base"], f["lab_cr__last"], f["lab_cr__delta"]) == (1.0, 1.5, 0.5)
    assert (f["lab_cr__min"], f["lab_cr__max"], f["lab_cr__mean"]) == (1.5, 2.0, 1.75)
    assert f["lab_cr__n_post"] == 2
    assert f["lab_cr__hours_since_last"] == 14.0


def test_missing_lab_is_not_a_false_zero():
    f = _features([(1, "hb", 12.0, -1.0)], 24)
    assert pd.isna(f["lab_cr__last"]) and pd.isna(f["lab_cr__mean"])
    assert f["lab_cr__missing"] == 1 and f["lab_cr__n_post"] == 0
    assert pd.isna(f["lab_hb__delta"])  # no new result is not "no change"


def test_duplicate_timestamps_do_not_depend_on_row_order():
    rows = [(1, "k", 4.0, 2.0), (1, "k", 5.0, 2.0)]
    assert _features(rows, 24)["lab_k__last"] == _features(rows[::-1], 24)["lab_k__last"] == 4.5


def test_discharge_and_death_remove_eligibility_with_a_reason():
    clinical = _clinical(4)
    clinical.loc[0, "dis"] = 20 * HOUR
    clinical.loc[1, ["dis", "death_inhosp"]] = [20 * HOUR, 1]
    clinical.loc[2, "dis"] = -5
    table = eligibility_table(clinical, build_targets(clinical))
    at_24 = table[table["checkpoint_h"] == 24].set_index("caseid")["reason"]
    assert at_24[1] == "discharged_before_checkpoint"
    assert at_24[2] == "died_before_checkpoint"
    assert at_24[3] == "invalid_discharge_time"
    assert at_24[4] == "eligible"
    assert len(table) == 4 * 12  # nothing is silently dropped


def test_already_present_alert_is_not_a_prediction():
    out = _labels([(1, "hb", 12.0, -1.0), (1, "hb", 7.0, 10.0), (1, "hb", 6.0, 30.0)], 24)
    assert out["state__blood"] == "already_present"
    assert pd.isna(out["label__blood"])


def test_future_event_is_positive_and_unknown_result_is_still_future():
    rows = [(1, "hb", 12.0, -1.0), (1, "hb", 7.0, 23.5)]  # known at hour 24.5
    out = _labels(rows, 24)
    assert out["state__blood"] == "at_risk" and out["label__blood"] == 1


def test_negative_needs_a_later_measurement():
    unobserved = _labels([(1, "hb", 12.0, -1.0), (1, "hb", 11.0, 5.0)], 24)
    assert pd.isna(unobserved["label__blood"])
    observed = _labels([(1, "hb", 12.0, -1.0), (1, "hb", 11.0, 40.0)], 24)
    assert observed["label__blood"] == 0


def test_baseline_states():
    out = _labels([(1, "hb", 7.0, -1.0), (1, "hb", 6.0, 40.0)], 24)
    assert out["state__blood"] == "abnormal_at_baseline"
    assert out["state__liver"] == "insufficient_information"


def test_48_hour_horizon_ignores_later_events():
    rows = [(1, "hb", 12.0, -1.0), (1, "hb", 11.0, 40.0), (1, "hb", 7.0, 100.0)]
    assert _labels(rows, 24, horizon=None)["label__blood"] == 1
    assert _labels(rows, 24, horizon=48)["label__blood"] == 0


def test_anesthesia_duration_hidden_until_anesthesia_has_ended():
    clinical = _clinical(1)
    clinical.loc[0, "aneend"] = 10 * HOUR
    assert pd.isna(anesthesia_duration(clinical, 6)[1])
    assert anesthesia_duration(clinical, 12)[1] == 720.0


def test_forbidden_columns_are_not_features():
    assert not FORBIDDEN & set(FEATURE_COLUMNS)


@pytest.fixture(scope="module")
def built():
    clinical = _clinical()
    rows = []
    for case in clinical["caseid"]:
        rows += [(case, "hb", 12.0, -1.0), (case, "hb", 11.0, 5.0), (case, "hb", 7.0, 50.0)]
    labs = _labs(rows)
    data, _ = build_snapshots(clinical, labs, 60, None)
    return clinical, labs, data


def test_all_snapshots_of_a_patient_stay_together(built):
    _, _, data = built
    assert (data.groupby("subjectid")["split"].nunique() == 1).all()
    assert (data.groupby("caseid").size() == 12).all()
    assert set(data["split"]) == {"train", "val", "test"}


def test_dataset_is_reproducible(built):
    clinical, labs, data = built
    again, _ = build_snapshots(clinical, labs.sample(frac=1, random_state=1), 60, None)
    pd.testing.assert_frame_equal(data, again)


def test_validator_passes_good_data_and_catches_a_leak(built):
    clinical, labs, data = built
    assert all(validate(data, clinical, labs, 60).values())
    leaked = data.copy()
    leaked.loc[leaked["checkpoint_h"] == 6, "lab_hb__last"] = 7.0  # value from hour 50
    results = validate(leaked, clinical, labs, 60)
    assert not results["changing future results changes no feature"]