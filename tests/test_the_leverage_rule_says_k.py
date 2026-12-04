"""The high-leverage rule is stated the way the code computes it: h > 2k/n.

`influence_diagnostics` cuts at 2k/n with k = p + 1, the number of fitted
coefficients including the intercept (R: `length(coef(lm(...)))`). The
Theory Reference page said 2p/n "where p is the number of features", and
its Cook's distance formula divided by p * MSE under the same definition of
p. Both now say k, and define it.

Numbers printed by base R 4.6.0 (tests/r/leverage_rule_reference.R) on the
12 rows of tests/test_cooks_distance_matches_r.py:

    k=3 n=12, mean(hatvalues) = k/n = 0.25, 2k/n = 0.5, sum(h > 2k/n) = 1
"""
import os
import re
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

ROOT = os.path.join(os.path.dirname(__file__), "..")
THEORY = os.path.join(ROOT, "pages", "11_Theory_Reference.py")

X1 = [1.2, 2.5, 3.1, 4.8, 5.0, 6.3, 7.7, 8.1, 9.4, 10.2, 11.5, 15.0]
X2 = [3.3, 1.9, 4.4, 2.8, 5.1, 3.7, 6.2, 4.0, 5.5, 7.1, 6.6, 2.0]
Y = [5.1, 6.0, 8.2, 9.1, 11.3, 11.9, 15.2, 14.8, 17.9, 20.4, 21.7, 35.0]
R_K, R_N = 3, 12
R_THRESHOLD = 0.5
R_N_ABOVE = 1


def _theory_text():
    return open(THEORY, encoding="utf-8").read()


def _influence(df, features):
    from ml.eda_actions import influence_diagnostics

    signals = SimpleNamespace(task_type_final="regression",
                              numeric_cols=list(features) + ["y"])
    return influence_diagnostics(df, "y", list(features), signals, {})


def test_the_code_cuts_at_2k_over_n_with_the_intercept_counted():
    out = _influence(pd.DataFrame({"x1": X1, "x2": X2, "y": Y}), ["x1", "x2"])
    assert out["stats"]["leverage_threshold"] == pytest.approx(2 * R_K / R_N, rel=1e-12)
    assert out["stats"]["leverage_threshold"] == pytest.approx(R_THRESHOLD, rel=1e-12)
    assert out["stats"]["n_high_leverage"] == R_N_ABOVE


def test_the_theory_page_states_2k_over_n_not_2p_over_n():
    text = _theory_text()
    assert "2p/n" not in text
    assert "hᵢᵢ > 2k/n" in text
    # k is defined as the coefficients, intercept included.
    assert re.search(r"k is the number of fitted coefficients:\s+the features plus the intercept",
                     text), "the leverage rule must define k"


def test_the_theory_cooks_formula_divides_by_k_times_the_residual_variance():
    text = _theory_text()
    assert r"{p \cdot \text{MSE}}" not in text
    assert r"{k \cdot \text{MSE}}" in text
    assert "divided by n − k" in text


def test_the_undefined_rule_warning_names_k():
    rng = np.random.default_rng(0)
    n, p = 20, 10                    # 2k/n = 22/20 > 1: the cut-off cannot be crossed
    df = pd.DataFrame(rng.normal(size=(n, p)), columns=[f"f{i}" for i in range(p)])
    df["y"] = df.sum(axis=1) + rng.normal(size=n)
    out = _influence(df, [f"f{i}" for i in range(p)])
    assert out["stats"]["n_high_leverage"] is None
    warning = next(w for w in out["warnings"] if "not counted" in w)
    assert "k = 11 fitted coefficients (10 predictors plus the intercept)" in warning
    assert "n = 20 observations" in warning


def test_the_ai_interpretation_sees_the_cut_off_it_counted_against():
    from utils.llm_ui import build_eda_full_results_context

    out = _influence(pd.DataFrame({"x1": X1, "x2": X2, "y": Y}), ["x1", "x2"])
    ctx = build_eda_full_results_context(out, "influence_diagnostics")
    assert "leverage_threshold: 0.5000" in ctx
