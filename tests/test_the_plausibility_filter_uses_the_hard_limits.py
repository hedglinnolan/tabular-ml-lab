"""Preprocess "Plausibility filtering" applies the hard limits, not p01-p99.

It used to gate on the NHANES 1st-99th percentile band, which by construction
puts about 2% of genuine values outside: an HbA1c of 12% in a person with
diabetes was clipped to missing or its row removed, which is the "excluding
abnormal values removes the sickest patients" error the code itself warns
about. The filter now uses the impossibility band, so only values outside the
hard limits are set to missing (clip) or have their rows removed (filter).
"""
from __future__ import annotations

import pathlib
import re

import numpy as np
import pandas as pd
import pytest

from ml.physiology_reference import (DEFAULT_NHANES_REFERENCE,
                                     get_impossibility_band,
                                     get_improbability_band)
from ml.pipeline import (apply_plausibility_filter, build_plausibility_bounds,
                         build_preprocessing_pipeline, get_pipeline_recipe)
from ml.preprocess_operators import PlausibilityGate, plausibility_row_mask

ROOT = pathlib.Path(__file__).resolve().parent.parent
REF = DEFAULT_NHANES_REFERENCE
STEP = 0.01


def _hard(key):
    floor, ceiling, _ = get_impossibility_band(REF, key)
    return floor, ceiling


def test_the_bounds_are_the_hard_limits_and_an_unrecognized_column_has_none():
    bounds = build_plausibility_bounds(["hba1c", "age", "bp_sys"], [1.0, 1.0, 1.0])
    assert bounds["lower_bounds"] == [_hard("hba1c")[0], None, _hard("bp_sys")[0]]
    assert bounds["upper_bounds"] == [_hard("hba1c")[1], None, _hard("bp_sys")[1]]
    assert bounds["bounds_by_feature"]["age"] is None
    assert bounds["bounds_by_feature"]["hba1c"]["upper"] == _hard("hba1c")[1]


def test_a_genuine_value_above_p99_is_kept():
    """HbA1c above the NHANES p99 and inside the hard ceiling is a real reading."""
    p99 = get_improbability_band(REF, "hba1c")[1]
    ceiling = _hard("hba1c")[1]
    genuine = (p99 + ceiling) / 2
    assert p99 < genuine < ceiling
    bounds = build_plausibility_bounds(["hba1c"], [1.0])
    gate = PlausibilityGate(bounds["lower_bounds"], bounds["upper_bounds"]).fit(
        np.array([[5.0]]))
    assert gate.transform(np.array([[genuine]]))[0, 0] == genuine
    kept = apply_plausibility_filter(pd.DataFrame({"hba1c": [5.5, genuine]}),
                                     ["hba1c"], bounds)
    assert len(kept) == 2


@pytest.mark.parametrize("key", sorted(REF["variables"]))
def test_clip_keeps_a_value_on_the_limit_and_clears_one_past_it(key):
    floor, ceiling = _hard(key)
    bounds = build_plausibility_bounds([key], [1.0])
    gate = PlausibilityGate(bounds["lower_bounds"], bounds["upper_bounds"]).fit(
        np.array([[floor]]))
    out = gate.transform(np.array([[floor], [ceiling], [floor - STEP],
                                   [ceiling + STEP]]))[:, 0]
    assert out[0] == floor and out[1] == ceiling
    assert np.isnan(out[2]) and np.isnan(out[3])


@pytest.mark.parametrize("key", sorted(REF["variables"]))
def test_filter_keeps_a_row_on_the_limit_and_drops_one_past_it(key):
    floor, ceiling = _hard(key)
    df = pd.DataFrame({key: [floor, ceiling, floor - STEP, ceiling + STEP]},
                      index=[10, 11, 12, 13])
    kept = apply_plausibility_filter(df, [key], build_plausibility_bounds([key], [1.0]))
    assert list(kept.index) == [10, 11]


def test_filter_does_not_remove_a_row_for_a_missing_value():
    """A missing value is not outside any limit; clip leaves it missing too."""
    df = pd.DataFrame({"glucose": [95.0, np.nan, 5000.0],
                       "age": [40.0, 50.0, 60.0]})
    bounds = build_plausibility_bounds(["glucose", "age"], [1.0, 1.0])
    assert list(apply_plausibility_filter(df, ["glucose", "age"], bounds).index) == [0, 1]
    mask = plausibility_row_mask(np.array([[np.nan], [1.0], [9.0]]), [0.0], [5.0])
    assert mask.tolist() == [True, True, False]


def test_the_recipe_names_the_hard_limits():
    bounds = build_plausibility_bounds(["hba1c"], [1.0])
    pipe = build_preprocessing_pipeline(numeric_features=["hba1c"],
                                        categorical_features=[],
                                        plausibility_bounds=bounds)
    pipe.fit(pd.DataFrame({"hba1c": np.linspace(5, 7, 20)}))
    recipe = get_pipeline_recipe(pipe)
    assert "hard limits" in recipe and "NHANES" not in recipe
    filtered = get_pipeline_recipe(pipe, plausibility_mode="filter")
    assert "rows filtered" in filtered and "hard limits" in filtered
    assert "NHANES" not in filtered


def _control_block():
    page = (ROOT / "pages" / "05_Preprocess.py").read_text(encoding="utf-8")
    start = page.index('"Plausibility filtering')
    return page[start:start + 1500]


def test_the_control_says_hard_limits_and_not_the_percentile_band():
    block = _control_block()
    assert "hard limits" in block
    assert not re.search(r"p01|p99|improbability|NHANES", block), block


def test_the_control_keeps_both_modes():
    block = _control_block()
    assert '["clip", "filter"]' in block
