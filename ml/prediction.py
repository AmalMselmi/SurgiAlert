"""SurgPredict: scores ONE patient at ONE checkpoint.

Plain Python, no web framework. It builds the features with the SAME functions
that built the training dataset and loads the SAME models that were evaluated.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ml.alerts import ABSOLUTE_ALERTS, ALERT_NAMES, compute_alerts
from ml.explain import Explainer
from ml.features import (
    CATEGORICAL,
    CLINICAL_NUMERIC,
    FEATURE_COLUMNS,
    LAB_TESTS,
    anesthesia_duration,
    build_lab_features,
    build_static_features,
    lab_column,
    prepare_feature_labs,
)
from ml.modeling import PRIMARY_TARGETS
from ml.snapshot_targets import alert_labels, scored_results
from ml.timeline import CHECKPOINTS_H

LOGGER = logging.getLogger("surgialert.prediction")
CASE = 0  # internal case number of the single patient being scored
LINE_FIELDS = ("aline1", "aline2", "cline1", "cline2")
DISCLAIMER = (
    "Research prototype, not a medical device and not clinically validated. Alerts are "
    "laboratory signals, not diagnoses. A healthcare professional must review every result."
)


def _alert_tests(alert: str) -> list[str]:
    if alert == "kidney":
        return ["cr"]
    return [rule.test for rule in ABSOLUTE_ALERTS[alert]]


def _clinical_frame(patient: dict) -> pd.DataFrame:
    """One row shaped like clinical_data.csv, with time zero = end of surgery."""
    row = {name: patient.get(name) for name in CLINICAL_NUMERIC}
    row.update({name: patient.get(name) for name in CATEGORICAL})
    row.update({name: patient.get(name) for name in LINE_FIELDS + ("preop_ecg",)})
    duration = patient.get("operation_duration_min")
    start_h = patient.get("anesthesia_start_h")
    end_h = patient.get("anesthesia_end_h")
    row.update(
        caseid=CASE,
        opend=0.0,
        opstart=np.nan if duration is None else -duration * 60.0,
        anestart=np.nan if start_h is None else start_h * 3600.0,
        aneend=np.nan if end_h is None else end_h * 3600.0,
    )
    frame = pd.DataFrame([row])
    for name in CLINICAL_NUMERIC:
        frame[name] = pd.to_numeric(frame[name], errors="coerce").astype(float)
    frame.loc[frame["age"] > 89, "age"] = 90.0  # same rule as the training data
    return frame


def build_inputs(
    patient: dict, labs: list[dict], checkpoint_h: int, turnaround_min: float,
    horizon_h: float | None = None,
) -> tuple[pd.DataFrame, dict[str, str], pd.DataFrame, int]:
    """Return (feature row, alert states, available labs, number of ignored results).

    Results that were not available at the checkpoint are removed FIRST, so they
    cannot influence features or alert states.
    """
    if checkpoint_h not in CHECKPOINTS_H:
        raise ValueError(f"checkpoint_h must be one of {CHECKPOINTS_H}")
    table = pd.DataFrame(
        {
            "caseid": np.full(len(labs), CASE, dtype=int),
            "name": pd.Series([x["name"] for x in labs], dtype=object),
            "result": pd.Series([x["result"] for x in labs], dtype=float),
            "specimen_h": pd.Series([x["time_h"] for x in labs], dtype=float),
        }
    )
    available = table[table["specimen_h"] + turnaround_min / 60.0 <= checkpoint_h]
    ignored = len(table) - len(available)

    clinical = _clinical_frame(patient)
    static = build_static_features(clinical)
    static["ane_duration_min"] = anesthesia_duration(clinical, checkpoint_h)
    lab_features = build_lab_features(
        prepare_feature_labs(available), [CASE], checkpoint_h, turnaround_min
    )
    frame = pd.concat([static, lab_features], axis=1)
    frame["checkpoint_h"] = checkpoint_h

    alerts = compute_alerts(available, [CASE], turnaround_min, clinical=clinical)
    labels = alert_labels(
        alerts, scored_results(available, clinical), [CASE], checkpoint_h,
        turnaround_min, horizon_h,
    )
    states = {name: str(labels.loc[CASE, f"state__{name}"]) for name in ALERT_NAMES}
    return frame[list(FEATURE_COLUMNS)], states, available, ignored


def _measurements(available: pd.DataFrame, tests: list[str]) -> list[dict]:
    """Measured values behind an alert, copied from the input (not predicted)."""
    out = []
    for test in tests:
        rows = available[available["name"] == test].sort_values("specimen_h")
        if rows.empty:
            continue
        before = rows[rows["specimen_h"] < 0]
        out.append(
            {
                "test": test,
                "baseline_lab": None if before.empty else float(before["result"].iloc[-1]),
                "latest": float(rows["result"].iloc[-1]),
                "latest_time_h": float(rows["specimen_h"].iloc[-1]),
                "results_available": int(len(rows)),
            }
        )
    return out


class SurgPredict:
    """Loads a model folder once and scores patients."""

    def __init__(self, model_dir: Path):
        model_dir = Path(model_dir)
        metadata_path = model_dir / "metadata.json"
        if not metadata_path.exists():
            raise FileNotFoundError(f"{metadata_path} not found. Run: python -m ml.train")
        self.metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        saved = json.loads((model_dir / "feature_names.json").read_text(encoding="utf-8"))
        if saved != list(FEATURE_COLUMNS):
            raise ValueError("The models were trained with a different feature list. Retrain.")
        # Only load model files that you created yourself (joblib can run code).
        self.models = {
            t: joblib.load(model_dir / "models" / f"{t}.joblib") for t in PRIMARY_TARGETS
        }
        self.explainer = Explainer()
        LOGGER.info("Loaded %s", self.metadata["model_version"])

    def info(self) -> dict:
        return {
            "model_version": self.metadata["model_version"],
            "trained_utc": self.metadata["created_utc"],
            "lab_turnaround_min": self.metadata["turnaround_min"],
            "alert_horizon_h": self.metadata["alert_horizon_h"],
            "targets": {
                t: {"model": m.model_name, "threshold": m.threshold,
                    "calibrated": m.calibrator is not None}
                for t, m in self.models.items()
            },
            "disclaimer": DISCLAIMER,
        }

    def _warnings(self, frame: pd.DataFrame, available: pd.DataFrame) -> list[str]:
        warnings = []
        if not (available["specimen_h"] >= 0).any():
            warnings.append("No post-operative lab is available: predictions rely on "
                            "pre-operative and intra-operative data only.")
        pipeline = next(iter(self.models.values())).pipeline
        encoder = pipeline.named_steps["prepare"].named_transformers_["categorical"]
        for name, known in zip(CATEGORICAL, encoder.categories_):
            value = frame[name].iloc[0]
            if value != "missing" and value not in set(known):
                warnings.append(f"Value '{value}' of '{name}' was never seen in training.")
        return warnings

    def predict(
        self, patient: dict, labs: list[dict], checkpoint_h: int, explain: bool = True
    ) -> dict:
        frame, states, available, ignored = build_inputs(
            patient, labs, checkpoint_h, self.metadata["turnaround_min"],
            self.metadata["alert_horizon_h"],
        )
        results = []
        for target, model in self.models.items():
            is_alert = target in ALERT_NAMES
            state = states[target] if is_alert else "at_risk"
            entry = {
                "target": target,
                "type": "laboratory_alert" if is_alert else "overall_outcome",
                "state": state,
                "probability": None,
                "threshold": model.threshold,
                "above_threshold": None,
                "model": model.model_name,
                "measurements": _measurements(available, _alert_tests(target)) if is_alert else [],
                "explanation": [],
            }
            # An alert that is present, abnormal at baseline or unknown is NOT predicted.
            if state == "at_risk":
                probability = float(model.predict_proba(frame)[0])
                entry["probability"] = probability
                entry["above_threshold"] = bool(probability >= model.threshold)
                if explain:
                    entry["explanation"] = self.explainer.explain(model, frame)
            results.append(entry)

        missing = [c for c in CLINICAL_NUMERIC if pd.isna(frame[c].iloc[0])]
        missing += [c for c in CATEGORICAL if frame[c].iloc[0] == "missing"]
        postop = available[(available["specimen_h"] >= 0) & available["name"].isin(LAB_TESTS)]
        return {
            "model_version": self.metadata["model_version"],
            "checkpoint_h": checkpoint_h,
            "alert_horizon_h": self.metadata["alert_horizon_h"],
            "results": results,
            "data_quality": {
                "missing_clinical_fields": missing,
                "lab_tests_without_result": [
                    t for t in LAB_TESTS if frame[lab_column(t, "missing")].iloc[0] == 1
                ],
                "postoperative_results_used": int(len(postop)),
                "results_not_yet_available": int(ignored),
                "warnings": self._warnings(frame, available),
            },
            "disclaimer": DISCLAIMER,
        }