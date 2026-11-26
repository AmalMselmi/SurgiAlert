"""Which inputs pushed one prediction up or down (SHAP values of tree models).

This describes the behaviour of the MODEL. It is not a medical cause.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import shap

from ml.features import CATEGORICAL, FEATURE_COLUMNS, lab_column

TREE_MODELS = ("random_forest", "lightgbm")


def source_feature(name: str) -> str:
    """Map a model column back to the input it comes from."""
    name = name.removeprefix("missingindicator_")
    if name.startswith("lab_"):
        return name.split("__")[0]  # all summaries of one lab test together
    for column in CATEGORICAL:
        if name.startswith(column + "_"):
            return column
    return name


def _value_of(source: str, frame: pd.DataFrame):
    column = source
    if source.startswith("lab_"):
        column = lab_column(source.removeprefix("lab_"), "last")
    value = frame[column].iloc[0]
    if pd.isna(value):
        return None
    return value if isinstance(value, str) else float(value)


class Explainer:
    def __init__(self):
        self._cache = {}

    def explain(self, model, frame: pd.DataFrame, top: int = 5) -> list[dict]:
        """The ``top`` strongest inputs of a one-row frame. Empty for non-tree models."""
        if model.model_name not in TREE_MODELS:
            return []
        if model.target not in self._cache:
            self._cache[model.target] = shap.TreeExplainer(model.pipeline.named_steps["model"])
        prepared = model.pipeline.named_steps["prepare"].transform(frame[list(FEATURE_COLUMNS)])
        with warnings.catch_warnings():  # SHAP notes the LightGBM output shape
            warnings.filterwarnings("ignore", message="LightGBM binary classifier")
            values = self._cache[model.target].shap_values(prepared)
        if isinstance(values, list):  # older SHAP: one array per class
            values = values[-1]
        values = np.asarray(values)
        if values.ndim == 3:  # (rows, features, classes): keep the positive class
            values = values[:, :, -1]
        sources = [source_feature(c) for c in prepared.columns]
        total = pd.Series(values[0], index=sources).groupby(level=0).sum()
        weight = total.abs().sum()
        if weight == 0:
            return []
        strongest = total.abs().sort_values(ascending=False).head(top).index
        return [
            {
                "feature": source,
                "latest_value": _value_of(source, frame),
                "effect": "raises" if total[source] > 0 else "lowers",
                "relative_weight": round(float(abs(total[source]) / weight), 3),
            }
            for source in strongest
        ]