"""Tests of the Phase 4 training rules on synthetic data (no real patients)."""
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from ml.compare_runs import compare
from ml.evaluate import evaluate
from ml.features import CATEGORICAL, FEATURE_COLUMNS, NUMERIC_FEATURES
from ml.modeling import feature_frame, fit_calibrator, fit_pipeline, patient_weights
from ml.train import train


def _data(patients=150, seed=0):
    rng = np.random.default_rng(seed)
    subject = np.repeat(np.arange(patients), 2)
    n = len(subject)
    columns = {f: rng.normal(size=n) for f in NUMERIC_FEATURES}
    columns.update({f: rng.choice(["a", "b"], size=n) for f in CATEGORICAL})
    data = pd.DataFrame(columns)
    data["subjectid"] = subject
    data["split"] = np.where(subject % 5 < 3, "train", np.where(subject % 5 == 3, "val", "test"))
    risk = np.repeat(rng.normal(size=patients), 2)
    data["age"] = risk + rng.normal(scale=0.3, size=n)
    data["label__blood"] = (risk > 0.5).astype(float)
    data["reg__remaining_stay_days"] = np.abs(risk) * 5
    return data


def test_every_patient_has_the_same_total_weight():
    weights = patient_weights([1, 1, 1, 2])
    assert weights[:3].sum() == pytest.approx(weights[3])
    assert weights.mean() == pytest.approx(1.0)


def test_imputation_is_learned_from_training_rows_only():
    data = _data()
    data.loc[data["split"] != "train", "height"] = 1000.0
    rows = data[data["split"] == "train"]
    pipeline = fit_pipeline("logistic", rows, rows["label__blood"].to_numpy(int))
    imputer = pipeline.named_steps["prepare"].named_transformers_["numeric"]["impute"]
    position = list(NUMERIC_FEATURES).index("height")
    assert imputer.statistics_[position] == pytest.approx(rows["height"].median())


def test_unseen_category_and_missing_numbers_are_accepted():
    data = _data()
    rows = data[data["split"] == "train"]
    pipeline = fit_pipeline("lightgbm", rows, rows["label__blood"].to_numpy(int))
    new = data.head(3).copy()
    new["sex"], new["weight"] = "never seen", np.nan
    assert pipeline.predict_proba(feature_frame(new)).shape == (3, 2)


def test_missing_feature_column_is_refused():
    with pytest.raises(ValueError):
        feature_frame(_data().drop(columns=["age"]))


def test_calibrator_that_reverses_the_order_is_rejected():
    raw = np.array([0.1, 0.2, 0.8, 0.9])
    assert fit_calibrator(raw, np.array([1, 1, 0, 0]), np.ones(4)) is None


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("run")
    data_dir, out_dir = root / "data", root / "models" / "ta60"
    data_dir.mkdir()
    data = _data()
    data.to_csv(data_dir / "snapshots.csv.gz", index=False)
    summary = {"dataset_sha256": "a" * 64, "turnaround_min": 60, "alert_horizon_h": None}
    (data_dir / "summary.json").write_text(json.dumps(summary))
    results = train(data_dir, out_dir, ["blood"], folds=3, n_boot=20)
    return data, data_dir, out_dir, results


def test_training_saves_a_reloadable_model(trained):
    data, _, out_dir, results = trained
    model = joblib.load(out_dir / "models" / "blood.joblib")
    p = model.predict_proba(data)
    assert ((p >= 0) & (p <= 1)).all()
    assert model.model_name == results["binary"]["blood"]["selected_model"]
    assert json.loads((out_dir / "feature_names.json").read_text()) == list(FEATURE_COLUMNS)
    assert compare(out_dir.parent)[0]["target"] == "blood"


def test_training_never_uses_test_rows(trained, tmp_path):
    data, data_dir, _, results = trained
    changed = data.copy()
    changed.loc[changed["split"] == "test", "label__blood"] = 1.0
    changed.loc[changed["split"] == "test", "age"] = 99.0
    changed.to_csv(tmp_path / "snapshots.csv.gz", index=False)
    (tmp_path / "summary.json").write_text((data_dir / "summary.json").read_text())
    again = train(tmp_path, tmp_path / "out", ["blood"], folds=3, n_boot=20)
    assert again["binary"]["blood"]["cv"] == results["binary"]["blood"]["cv"]
    first = results["binary"]["blood"]["models"]["selected"]
    assert again["binary"]["blood"]["models"]["selected"]["threshold"] == pytest.approx(
        first["threshold"])


def test_test_set_needs_confirmation_and_is_used_once(trained):
    _, data_dir, out_dir, _ = trained
    with pytest.raises(RuntimeError):
        evaluate(data_dir, out_dir, confirm=False)
    results = evaluate(data_dir, out_dir, confirm=True, n_boot=20)
    assert "blood" in results["binary"]
    with pytest.raises(RuntimeError):
        evaluate(data_dir, out_dir, confirm=True, n_boot=20)
    with pytest.raises(RuntimeError):
        train(data_dir, out_dir, ["blood"], folds=3, n_boot=20)