"""Tests of the alert definitions on tiny hand-made lab tables."""
import pandas as pd
import pytest

from ml.alerts import ALERT_NAMES, compute_alerts


def _labs(rows):
    """rows: (caseid, test, result, specimen_hour_after_end_of_surgery)"""
    return pd.DataFrame(rows, columns=["caseid", "name", "result", "specimen_h"])


def _one(alerts, caseid, alert):
    row = alerts[(alerts["caseid"] == caseid) & (alerts["alert"] == alert)]
    assert len(row) == 1
    return row.iloc[0]


def test_every_case_gets_every_alert():
    alerts = compute_alerts(_labs([(1, "hb", 12.0, -2.0)]), [1, 2])
    assert len(alerts) == 2 * len(ALERT_NAMES)
    assert set(alerts["alert"]) == set(ALERT_NAMES)


def test_case_without_labs_has_unknown_baseline():
    alerts = compute_alerts(_labs([(1, "hb", 12.0, -2.0)]), [1, 2])
    assert _one(alerts, 2, "kidney")["status"] == "unknown_baseline"
    assert _one(alerts, 2, "blood")["status"] == "unknown_baseline"


def test_kidney_rise_of_0_3_within_48h_is_an_event():
    labs = _labs([(1, "cr", 1.0, -3.0), (1, "cr", 1.3, 20.0)])
    row = _one(compute_alerts(labs, [1]), 1, "kidney")
    assert row["status"] == "scorable"
    assert row["event_h"] == 20.0


def test_kidney_float_rounding_does_not_hide_an_event():
    # 1.2 - 0.9 is 0.2999999999999998 in floating point but is a 0.3 rise.
    labs = _labs([(1, "cr", 0.9, -3.0), (1, "cr", 1.2, 10.0)])
    assert _one(compute_alerts(labs, [1]), 1, "kidney")["event_h"] == 10.0


def test_kidney_small_rise_is_not_an_event():
    labs = _labs([(1, "cr", 1.0, -3.0), (1, "cr", 1.2, 20.0)])
    assert pd.isna(_one(compute_alerts(labs, [1]), 1, "kidney")["event_h"])


def test_kidney_rise_after_48h_needs_the_1_5_ratio():
    slow = _labs([(1, "cr", 1.0, -3.0), (1, "cr", 1.4, 100.0)])
    assert pd.isna(_one(compute_alerts(slow, [1]), 1, "kidney")["event_h"])
    ratio = _labs([(1, "cr", 1.0, -3.0), (1, "cr", 1.5, 100.0)])
    assert _one(compute_alerts(ratio, [1]), 1, "kidney")["event_h"] == 100.0


def test_kidney_without_baseline_is_not_scored():
    labs = _labs([(1, "cr", 2.5, 20.0)])
    assert _one(compute_alerts(labs, [1]), 1, "kidney")["status"] == "unknown_baseline"


def test_new_low_hemoglobin_is_an_event_at_the_right_time():
    labs = _labs([(1, "hb", 11.0, -1.0), (1, "hb", 9.0, 5.0), (1, "hb", 7.5, 30.0)])
    row = _one(compute_alerts(labs, [1]), 1, "blood")
    assert row["status"] == "scorable"
    assert row["event_h"] == 30.0


def test_already_abnormal_at_baseline_is_not_scored_as_new():
    labs = _labs([(1, "hb", 7.0, -1.0), (1, "hb", 6.5, 10.0)])
    row = _one(compute_alerts(labs, [1]), 1, "blood")
    assert row["status"] == "abnormal_at_baseline"
    assert pd.isna(row["event_h"])


def test_baseline_is_the_last_result_before_end_of_surgery():
    # An old low value followed by a normal value just before the end of surgery.
    labs = _labs([(1, "hb", 7.0, -20.0), (1, "hb", 11.0, -0.5)])
    assert _one(compute_alerts(labs, [1]), 1, "blood")["status"] == "scorable"


def test_alert_with_two_tests_scores_the_normal_component_only():
    labs = _labs(
        [
            (1, "plt", 60.0, -2.0),  # platelets already low at baseline
            (1, "ptinr", 1.1, -2.0),  # INR normal at baseline
            (1, "ptinr", 1.6, 12.0),  # INR becomes abnormal later
        ]
    )
    row = _one(compute_alerts(labs, [1]), 1, "coagulation")
    assert row["status"] == "scorable"
    assert row["event_h"] == 12.0


def test_result_after_seven_days_is_ignored():
    labs = _labs([(1, "tbil", 1.0, -2.0), (1, "tbil", 5.0, 200.0)])
    assert pd.isna(_one(compute_alerts(labs, [1]), 1, "liver")["event_h"])


def test_event_known_time_adds_the_turnaround():
    labs = _labs([(1, "gluc", 120.0, -1.0), (1, "gluc", 300.0, 10.0)])
    row = _one(compute_alerts(labs, [1], turnaround_min=60), 1, "glucose")
    assert row["event_h"] == 10.0
    assert row["event_known_h"] == 11.0


def test_measurement_count_is_reported():
    labs = _labs([(1, "tbil", 1.0, -1.0), (1, "tbil", 1.2, 5.0), (1, "tbil", 1.1, 30.0)])
    assert _one(compute_alerts(labs, [1]), 1, "liver")["n_post_measurements"] == 2


def test_missing_column_is_refused():
    with pytest.raises(ValueError):
        compute_alerts(pd.DataFrame({"caseid": [1]}), [1])


def test_clinical_preop_value_is_the_fallback_baseline():
    labs = _labs([(1, "cr", 1.5, 20.0)])  # no lab result before surgery
    clinical = pd.DataFrame({"caseid": [1], "preop_cr": [1.0]})
    row = _one(compute_alerts(labs, [1], clinical=clinical), 1, "kidney")
    assert row["status"] == "scorable"
    assert row["event_h"] == 20.0


def test_lab_baseline_has_priority_over_the_clinical_fallback():
    labs = _labs([(1, "hb", 7.0, -1.0), (1, "hb", 6.0, 10.0)])  # abnormal in the lab table
    clinical = pd.DataFrame({"caseid": [1], "preop_hb": [12.0]})  # normal in the clinical table
    row = _one(compute_alerts(labs, [1], clinical=clinical), 1, "blood")
    assert row["status"] == "abnormal_at_baseline"


def test_results_after_discharge_are_ignored():
    labs = _labs([(1, "tbil", 1.0, -1.0), (1, "tbil", 5.0, 60.0)])
    labs["discharge_h"] = 48.0  # discharged at hour 48, the result is from hour 60
    assert pd.isna(_one(compute_alerts(labs, [1]), 1, "liver")["event_h"])
    labs["discharge_h"] = 72.0
    assert _one(compute_alerts(labs, [1]), 1, "liver")["event_h"] == 60.0