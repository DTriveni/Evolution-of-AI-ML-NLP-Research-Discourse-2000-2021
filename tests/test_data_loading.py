"""Checks for the corpus cleaning functions. Run with ``pytest``."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "notebooks"))

import DataLoading as dl  # noqa: E402


def test_ids_are_standardised():
    assert dl.standardize_id("1706.03762v5") == "1706.03762"
    assert dl.standardize_id("cs/9308102") == "9308.102"
    assert dl.standardize_id("not an id") is None


def test_year_uses_the_right_century():
    assert dl.extract_year("cs/9308102") == 1993
    assert dl.extract_year("cs/0001001") == 2000
    assert dl.extract_year("2112.00001") == 2021
    assert dl.extract_year(None) is None


def test_periods_are_five_years_long():
    assert dl.assign_period(2000) == "2000-2004"
    assert dl.assign_period(2014) == "2010-2014"
    assert dl.assign_period(None) is None


def test_only_single_category_papers_are_kept():
    assert dl.extract_primary_category(["cs.CL"]) == "cs.cl"
    assert dl.extract_primary_category(["cs.CL cs.LG"]) is None
    assert dl.extract_primary_category(["math.CO"]) is None


def test_abstracts_are_cleaned_and_lemmatised():
    cleaned = dl.clean_abstract("Neural\nnetworks, for\u00a0Translation!")
    assert cleaned.split() == ["neural", "networks", "for", "translation"]
    assert dl.tokenize_lemmatize(cleaned) == ["neural", "network", "translation"]
    assert dl.tokenize_lemmatize("") == []
