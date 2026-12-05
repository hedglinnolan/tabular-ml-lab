"""The plausibility warning says what it counts, in the right number.

The export's Key Data Warnings listed "1 physiologic flags": the count is of
columns with values outside the NHANES improbability band, and neither the noun
nor the band was named.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from ml.dataset_profile import compute_dataset_profile, generate_warnings  # noqa: E402


def _profile():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"age": rng.normal(50, 10, 300),
                       "y": rng.normal(0, 1, 300)})
    return compute_dataset_profile(df, "y", ["age"], "regression")


def _message(flags):
    profile = _profile()
    profile.physio_plausibility_flags = list(flags)
    return next(w.short_message for w in generate_warnings(profile)
                if w.category == "physiologic_plausibility")


def test_one_column_is_singular_and_names_the_band():
    said = _message(["bmi: 6.0% values outside the NHANES improbability band"])
    assert "physiologic flags" not in said, said
    assert said == "1 column with values outside the NHANES improbability band (p01–p99)"


def test_two_columns_are_plural():
    said = _message(["bmi: x", "sbp: y"])
    assert said.startswith("2 columns with values outside"), said
