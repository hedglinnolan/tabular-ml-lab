"""One normality rule decides Table 1, Hypothesis Testing and the residual check.

Table 1 switched to D'Agostino–Pearson at 5,000 values, while the Hypothesis
Testing page ran Shapiro–Wilk on a random sample of 5,000 rows, and the EDA
residual check on the first 5,000 residuals. One variable could get two
verdicts. The rule now is Shapiro–Wilk up to 5,000 values and D'Agostino–Pearson
above, always on every value:

- Shapiro–Wilk's p-value (Royston's approximation, which scipy and R use) holds
  for 3 to 5,000 values, and R's shapiro.test refuses more;
- D'Agostino–Pearson's K², from the sample skewness and kurtosis, is meant for
  large samples;
- a random subsample throws data away and makes the verdict depend on a seed.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def _skewed(n, seed=0):
    return np.random.default_rng(seed).gamma(8.0, 1.0, n)


def test_shapiro_wilk_up_to_5000_values_dagostino_pearson_above():
    from ml.stats_tests import normality_check
    x = _skewed(5000)
    stat, p, name = normality_check(x)
    assert name == "Shapiro–Wilk"
    assert (stat, p) == tuple(float(v) for v in stats.shapiro(x))
    y = _skewed(5001)
    stat, p, name = normality_check(y)
    assert name == "D'Agostino–Pearson"
    assert (stat, p) == tuple(float(v) for v in stats.normaltest(y))


def test_above_5000_every_value_is_used_and_no_seed_decides():
    from ml.stats_tests import normality_check
    y = _skewed(8000)
    assert normality_check(y) == normality_check(y.copy())
    z = y.copy()
    z[-1] = 1e3                     # one value no 5,000-row sample need contain
    assert normality_check(z)[1] != normality_check(y)[1]


def test_table_one_and_the_hypothesis_page_give_the_same_verdict():
    from ml.stats_tests import normality_check
    from ml.table_one import _is_normal
    for n, seed in ((40, 1), (5000, 2), (6000, 3)):
        for x in (_skewed(n, seed), np.random.default_rng(seed).normal(size=n)):
            assert _is_normal(pd.Series(x)) == (normality_check(x)[1] > 0.05), n


def test_the_residual_check_follows_the_rule():
    from types import SimpleNamespace
    from ml.eda_actions import normality_residuals
    rng = np.random.default_rng(4)
    n = 6000
    df = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)})
    df["y"] = df["a"] + rng.gamma(2.0, 1.0, n)
    signals = SimpleNamespace(task_type_final="regression", numeric_cols=["a", "b", "y"])
    out = normality_residuals(df, "y", ["a", "b"], signals, {})
    assert out["stats"]["normality_test"] == "D'Agostino–Pearson"
    assert any(f.startswith("D'Agostino–Pearson p=") for f in out["findings"])


def test_the_pages_say_the_rule():
    from ml.table_one import Table1Config, generate_table1
    df = pd.DataFrame({"x": _skewed(60), "g": ["a", "b"] * 30})
    _, meta = generate_table1(df, Table1Config(grouping_var="g", continuous_vars=["x"],
                                               categorical_vars=[]))
    note = meta.get("test_rule_note", "")
    assert "Shapiro–Wilk (up to 5,000 values)" in note
    assert "D'Agostino–Pearson (above 5,000 values)" in note
    with open(os.path.join(ROOT, "pages", "09_Hypothesis_Testing.py"), encoding="utf-8") as fh:
        page = fh.read()
    assert "This app tests normality with {NORMALITY_RULE}, here and in Table 1." in page
