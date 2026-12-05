"""Sensitivity Analysis renders for a model trained on a single predictor.

The Feature Dropout tab sized its "Max features to test" slider from 1 up to
the number of predictors, so a model with one predictor (one feature kept on
Upload & Audit, or a Feature Selection that kept one) gave the slider
min = max = 1. Streamlit refused the widget and the whole page stopped on a red
StreamlitAPIException. With no range to choose from, the page now states the
count instead of drawing the slider.
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from tests.integration.conftest import (HARNESS_ONLY_EXCEPTIONS,  # noqa: E402
                                        inject_data_state, inject_trained_state)


def _frame(n_features):
    rng = np.random.RandomState(0)
    n = 150
    df = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(n_features)})
    df["y"] = 2 * df["x0"] + rng.normal(size=n)
    return df


def _run(n_features):
    at = AppTest.from_file(os.path.join(PROJECT_ROOT, "pages", "08_Sensitivity_Analysis.py"),
                           default_timeout=300)
    df = _frame(n_features)
    inject_data_state(at, df, target_col="y", task_type="regression")
    inject_trained_state(at, df, target_col="y")
    at.run()
    return at


def test_one_predictor_renders_without_the_slider():
    at = _run(1)
    errors = [e.value for e in at.exception
              if not any(h in (e.value or "") for h in HARNESS_ONLY_EXCEPTIONS)]
    assert not errors, errors
    assert any("Features to test: 1." in c.value for c in at.caption)


def test_two_predictors_still_get_the_slider():
    at = _run(2)
    assert not at.exception
    assert [s for s in at.slider if s.label == "Max features to test"]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
