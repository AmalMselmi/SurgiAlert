"""Model candidates, preprocessing and the saved model objects.

The preprocessing is INSIDE each scikit-learn Pipeline, so it is always fitted on
the training rows only and travels with the saved model.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ml.alerts import ALERT_NAMES
from ml.config import SEED
from ml.features import CATEGORICAL, FEATURE_COLUMNS, NUMERIC_FEATURES

PRIMARY_TARGETS = ALERT_NAMES + ("death_or_icu_long",)
BINARY_TARGETS = PRIMARY_TARGETS + ("death", "long_stay")
REGRESSION_TARGET = "remaining_stay_days"

CLASSIFIERS = ("prevalence", "logistic", "random_forest", "lightgbm")
REGRESSORS = ("median", "ridge", "random_forest", "lightgbm")
BASELINE_CLASSIFIER = "logistic"


def make_preprocessor(model_name: str) -> ColumnTransformer:
    if model_name == "lightgbm":  # handles missing numbers itself
        numeric = "passthrough"
    else:
        steps = [("impute", SimpleImputer(strategy="median", add_indicator=True,
                                          keep_empty_features=True))]
        if model_name in ("logistic", "ridge"):
            steps.append(("scale", StandardScaler()))
        numeric = Pipeline(steps)
    categorical = OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False)
    return ColumnTransformer(
        [("numeric", numeric, list(NUMERIC_FEATURES)),
         ("categorical", categorical, list(CATEGORICAL))],
        verbose_feature_names_out=False,
    )


def _lgbm_settings() -> dict:
    return dict(n_estimators=300, learning_rate=0.02, num_leaves=15, min_child_samples=100,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0,
                random_state=SEED, deterministic=True, force_col_wise=True,
                n_jobs=-1, verbose=-1)


def make_pipeline(model_name: str, task: str = "classification") -> Pipeline:
    """Fixed, conservative settings. With so few events, heavy tuning would overfit."""
    forest = dict(n_estimators=200, min_samples_leaf=20, max_features="sqrt",
                  random_state=SEED, n_jobs=-1)
    if task == "classification":
        builders = {
            "prevalence": lambda: DummyClassifier(strategy="prior"),
            "logistic": lambda: LogisticRegression(C=0.01, max_iter=3000),
            "random_forest": lambda: RandomForestClassifier(**forest),
            "lightgbm": lambda: LGBMClassifier(**_lgbm_settings()),
        }
    else:
        builders = {
            "median": lambda: DummyRegressor(strategy="median"),
            "ridge": lambda: Ridge(alpha=10.0),
            "random_forest": lambda: RandomForestRegressor(**forest),
            "lightgbm": lambda: LGBMRegressor(objective="mae", **_lgbm_settings()),
        }
    if model_name not in builders:
        raise ValueError(f"unknown model '{model_name}' for {task}")
    pipeline = Pipeline(
        [("prepare", make_preprocessor(model_name)), ("model", builders[model_name]())]
    )
    return pipeline.set_output(transform="pandas")


def patient_weights(subject_ids) -> np.ndarray:
    """Every patient counts the same, however many snapshots they have.
    The weights are scaled to an average of 1."""
    ids = pd.Series(np.asarray(subject_ids))
    weights = 1.0 / ids.map(ids.value_counts())
    return (weights / weights.mean()).to_numpy()


def fit_pipeline(
    name: str, rows: pd.DataFrame, y: np.ndarray, task: str = "classification"
) -> Pipeline:
    pipeline = make_pipeline(name, task)
    weights = patient_weights(rows["subjectid"])
    pipeline.fit(rows[list(FEATURE_COLUMNS)], y, model__sample_weight=weights)
    return pipeline


def feature_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """The model input in the training column order. Missing columns are an error."""
    absent = [c for c in FEATURE_COLUMNS if c not in frame.columns]
    if absent:
        raise ValueError(f"missing feature columns: {absent[:5]} ({len(absent)} in total)")
    return frame[list(FEATURE_COLUMNS)]


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def fit_calibrator(raw: np.ndarray, y: np.ndarray, weights: np.ndarray):
    """Platt scaling on the validation set. Returns None (no calibration) if the
    fitted slope is not positive, because that would reverse the risk order."""
    calibrator = LogisticRegression(C=1e6, max_iter=1000)
    calibrator.fit(_logit(raw), y, sample_weight=weights)
    return calibrator if calibrator.coef_[0, 0] > 0 else None


class RiskModel:
    """Everything needed to score a snapshot. The application loads THIS object,
    so the model it uses is exactly the model that was evaluated."""

    def __init__(self, target, model_name, pipeline, calibrator=None, threshold=0.5, info=None):
        self.target = target
        self.model_name = model_name
        self.pipeline = pipeline
        self.calibrator = calibrator
        self.threshold = threshold
        self.info = info or {}

    def raw_proba(self, frame: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict_proba(feature_frame(frame))[:, 1]

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        """Calibrated probability of the target, one value per row."""
        raw = self.raw_proba(frame)
        if self.calibrator is None:
            return raw
        return self.calibrator.predict_proba(_logit(raw))[:, 1]


class StayModel:
    """Regression model for the remaining length of stay in days."""

    def __init__(self, model_name, pipeline, info=None):
        self.target = REGRESSION_TARGET
        self.model_name = model_name
        self.pipeline = pipeline
        self.info = info or {}

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return np.clip(self.pipeline.predict(feature_frame(frame)), 0, None)