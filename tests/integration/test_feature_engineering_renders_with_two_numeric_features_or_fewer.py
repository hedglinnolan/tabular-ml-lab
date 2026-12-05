"""Feature Engineering renders when the predictors hold two numeric columns or fewer.

The PCA tab sized its "Components" slider from 2 up to the number of numeric
predictors, so with exactly two (the built-in "Linear Regression with Outliers"
dataset, or a Feature Selection that kept two numeric columns) the slider got
min = max = 2, and with one it got min > max. Either way Streamlit refused the
widget and the whole page stopped on a red StreamlitAPIException. With no range
to choose from, the page now states the only possible component count instead.
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from tests.integration.conftest import HARNESS_ONLY_EXCEPTIONS, inject_data_state  # noqa: E402


def _frame(n_numeric):
    rng = np.random.RandomState(3)
    n = 120
    df = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(n_numeric)})
    df["group"] = rng.choice(["a", "b"], n)
    df["target"] = rng.normal(size=n)
    return df


@pytest.mark.parametrize("n_numeric", [1, 2])
def test_the_page_renders_with_few_numeric_predictors(n_numeric):
    at = AppTest.from_file(os.path.join(PROJECT_ROOT, "pages", "03_Feature_Engineering.py"),
                           default_timeout=120)
    inject_data_state(at, _frame(n_numeric), target_col="target", task_type="regression")
    at.run()
    errors = [e.value for e in at.exception
              if not any(h in (e.value or "") for h in HARNESS_ONLY_EXCEPTIONS)]
    assert not errors, errors
    assert any(f"Components: {n_numeric}" in c.value for c in at.caption)


def test_three_numeric_predictors_still_get_the_slider():
    at = AppTest.from_file(os.path.join(PROJECT_ROOT, "pages", "03_Feature_Engineering.py"),
                           default_timeout=120)
    inject_data_state(at, _frame(3), target_col="target", task_type="regression")
    at.run()
    assert not at.exception
    assert [s for s in at.slider if s.label == "Components"]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
