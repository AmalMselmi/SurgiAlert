"""Tests of the prediction service and API with small synthetic models."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.main import create_app
from ml.explain import source_feature
from ml.features import CATEGORICAL, FEATURE_COLUMNS, NUMERIC_FEATURES
from ml.modeling import PRIMARY_TARGETS, RiskModel, fit_pipeline
from ml.prediction import SurgPredict, build_inputs

DEMO = json.loads(Path("examples/demo_patient.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    folder = tmp_path_factory.mktemp("models")
    (folder / "models").mkdir()
    rng = np.random.default_rng(0)
    data = pd.DataFrame({f: rng.normal(size=600) for f in NUMERIC_FEATURES})
    for column in CATEGORICAL:
        data[column] = rng.choice(["M", "F"], size=600)
    data["subjectid"] = np.arange(600)
    y = (data["age"] > 0).astype(int).to_numpy()
    for i, target in enumerate(PRIMARY_TARGETS):
        name = "lightgbm" if i % 2 else "random_forest"
        model = RiskModel(target, name, fit_pipeline(name, data, y), threshold=0.5)
        joblib.dump(model, folder / "models" / f"{target}.joblib")
    metadata = {"model_version": "test", "created_utc": "now", "turnaround_min": 60,
                "alert_horizon_h": None}
    (folder / "metadata.json").write_text(json.dumps(metadata))
    (folder / "feature_names.json").write_text(json.dumps(list(FEATURE_COLUMNS)))
    return folder


@pytest.fixture(scope="module")
def service(model_dir):
    return SurgPredict(model_dir)


@pytest.fixture(scope="module")
def client(model_dir):
    with TestClient(create_app(model_dir)) as test_client:
        yield test_client


def _by_target(response):
    return {r["target"]: r for r in response["results"]}


def _predict(service, labs, hour=24, patient=None):
    return service.predict(patient or DEMO["patient"], labs, hour, explain=False)


def test_future_results_change_nothing(service):
    past = [x for x in DEMO["labs"] if x["time_h"] <= 23]
    future = past + [{"name": "hb", "result": 2.0, "time_h": 23.5},
                     {"name": "cr", "result": 9.0, "time_h": 40}]
    first, second = _predict(service, past), _predict(service, future)
    for before, after in zip(first["results"], second["results"]):
        assert before["state"] == after["state"]
        assert before["measurements"] == after["measurements"]
        # approx: parallel random forests can differ in the 16th decimal
        assert before["probability"] == pytest.approx(after["probability"])
    assert second["data_quality"]["results_not_yet_available"] == 2


def test_alert_states_control_the_probability(service):
    results = _by_target(_predict(service, DEMO["labs"]))
    assert results["kidney"]["state"] == "already_present"  # creatinine 1.0 -> 1.4
    assert results["kidney"]["probability"] is None
    assert results["blood"]["state"] == "at_risk"
    assert 0 <= results["blood"]["probability"] <= 1
    assert results["death_or_icu_long"]["probability"] is not None


def test_baseline_abnormal_and_insufficient_information(service):
    results = _by_target(_predict(service, [{"name": "hb", "result": 7.0, "time_h": -3}]))
    assert results["blood"]["state"] == "abnormal_at_baseline"
    assert results["liver"]["state"] == "insufficient_information"
    assert results["liver"]["probability"] is None


def test_no_labs_and_missing_fields_are_reported_not_zeroed(service):
    patient = {"age": 50, "sex": "F", "department": "Urology", "optype": "Others"}
    response = _predict(service, [], patient=patient)
    assert "intraop_ebl" in response["data_quality"]["missing_clinical_fields"]
    assert "cr" in response["data_quality"]["lab_tests_without_result"]
    assert response["data_quality"]["warnings"]
    frame = build_inputs(patient, [], 24, 60)[0]
    assert pd.isna(frame["intraop_ebl"].iloc[0]) and pd.isna(frame["lab_cr__last"].iloc[0])


def test_service_returns_the_saved_model_probability(service, model_dir):
    frame = build_inputs(DEMO["patient"], DEMO["labs"], 24, 60)[0]
    model = joblib.load(model_dir / "models" / "blood.joblib")
    results = _by_target(_predict(service, DEMO["labs"]))
    assert results["blood"]["probability"] == pytest.approx(model.predict_proba(frame)[0])


def test_changed_feature_list_is_refused(model_dir, tmp_path):
    for name in ("metadata.json", "feature_names.json"):
        (tmp_path / name).write_text((model_dir / name).read_text())
    (tmp_path / "feature_names.json").write_text(json.dumps(["age"]))
    with pytest.raises(ValueError):
        SurgPredict(tmp_path)


def test_model_columns_map_back_to_inputs():
    assert source_feature("lab_cr__delta") == "lab_cr"
    assert source_feature("missingindicator_lab_hb__last") == "lab_hb"
    assert source_feature("ane_type_General") == "ane_type"
    assert source_feature("ane_duration_min") == "ane_duration_min"


def test_api_predicts_and_explains(client):
    assert client.get("/health").json()["models_loaded"] is True
    assert client.get("/api/v1/model-info").status_code == 200
    response = client.post("/api/v1/predict", json=DEMO)
    assert response.status_code == 200
    results = _by_target(response.json())
    assert len(results) == 7
    for target in ("blood", "coagulation"):  # one forest and one LightGBM explanation
        assert results[target]["explanation"], target


@pytest.mark.parametrize(
    "change",
    [
        {"checkpoint_h": 25},
        {"labs": [{"name": "xyz", "result": 1, "time_h": 0}]},
        {"labs": [{"name": "hb", "result": -1, "time_h": 0}]},
        {"patient": {**DEMO["patient"], "death_inhosp": 1}},
        {"patient": {**DEMO["patient"], "age": None}},
    ],
)
def test_api_rejects_bad_input(client, change):
    assert client.post("/api/v1/predict", json={**DEMO, **change}).status_code == 422


def test_api_without_models_reports_it(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        assert client.get("/health").json()["models_loaded"] is False
        assert client.post("/api/v1/predict", json=DEMO).status_code == 503