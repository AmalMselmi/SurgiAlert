"""Tests of the data dictionary: structure, safety rules, and (when the raw data
is present) completeness against the real files."""
from pathlib import Path

import pandas as pd
import pytest

DICTIONARY = Path("ml/data_dictionary.csv")
RAW_DIR = Path("data/raw/vitaldb")
VALID_AVAILABILITY = {"identifier", "time_anchor", "preop", "intraop_end", "outcome", "lab_series"}
VALID_USE = {"yes", "no", "derived"}


def _dictionary():
    return pd.read_csv(DICTIONARY).fillna("")


def test_dictionary_has_no_duplicates_per_table():
    d = _dictionary()
    assert not d.duplicated(subset=["table", "name"]).any()


def test_dictionary_values_are_valid():
    d = _dictionary()
    assert set(d["availability"]) <= VALID_AVAILABILITY
    assert set(d["use_as_feature"]) <= VALID_USE


def test_outcomes_and_identifiers_are_never_plain_features():
    d = _dictionary()
    risky = d[d["availability"].isin(["outcome", "identifier"])]
    assert (risky["use_as_feature"] == "no").all()


def test_lab_tests_are_only_usable_through_derived_summaries():
    d = _dictionary()
    labs = d[d["table"] == "lab_test"]
    assert (labs["use_as_feature"] == "derived").all()
    assert (labs["availability"] == "lab_series").all()


def test_every_outcome_column_used_by_targets_is_marked_outcome():
    d = _dictionary().set_index("name")
    for column in ("dis", "icu_days", "death_inhosp"):
        assert d.loc[column, "availability"] == "outcome"


def test_dictionary_covers_every_clinical_column_in_the_raw_data():
    path = RAW_DIR / "clinical_data.csv"
    if not path.exists():
        pytest.skip("raw data not present")
    columns = set(pd.read_csv(path, nrows=1).columns)
    documented = set(_dictionary().query("table == 'clinical'")["name"])
    assert columns - documented == set(), "undocumented columns"


def test_dictionary_covers_every_lab_test_in_the_raw_data():
    path = RAW_DIR / "lab_data.csv"
    if not path.exists():
        pytest.skip("raw data not present")
    names = set(pd.read_csv(path, usecols=["name"])["name"].unique())
    documented = set(_dictionary().query("table == 'lab_test'")["name"])
    assert names - documented == set(), "undocumented lab tests"
