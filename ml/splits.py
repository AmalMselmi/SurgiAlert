"""Patient-grouped train / validation / test split."""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from ml.config import SEED, SPLIT_FRACTIONS


def assign_splits(
    clinical: pd.DataFrame, targets: pd.DataFrame, seed: int = SEED
) -> pd.Series:
    """One split name per patient (index = subjectid).

    Stratified on "this patient ever had death or long ICU stay", so each part
    receives some of the rare events. Uses ALL cases, so the result does not
    depend on the checkpoint or the lab turnaround.
    """
    merged = clinical[["caseid", "subjectid"]].merge(
        targets[["caseid", "death_or_icu_long"]], on="caseid", validate="one_to_one"
    )
    patients = merged.groupby("subjectid")["death_or_icu_long"].max().sort_index()
    train, rest = train_test_split(
        patients, train_size=SPLIT_FRACTIONS["train"], stratify=patients, random_state=seed
    )
    test_share = SPLIT_FRACTIONS["test"] / (SPLIT_FRACTIONS["val"] + SPLIT_FRACTIONS["test"])
    val, test = train_test_split(rest, test_size=test_share, stratify=rest, random_state=seed)
    split = pd.Series("train", index=patients.index, name="split")
    split.loc[val.index] = "val"
    split.loc[test.index] = "test"
    return split