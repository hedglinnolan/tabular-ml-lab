"""Univariate screening uses a test for a nominal outcome when there are 3+ classes.

Spearman's rho against class codes treats the codes 0 < 1 < 2 as an order the
classes do not have. Here class 1 differs from classes 0 and 2, so the codes
run up and back down: rho = -0.027 (p = 0.80) while the classes differ
strongly. Kruskal-Wallis is used instead; its score is epsilon-squared,
H / (n - 1). Expected values from base R 4.6.0 on the same data:

    kruskal.test(x ~ factor(g))   # H = 45.2082051282052, p = 1.52462482871846e-10
    kruskal.test(z ~ factor(g))   # H = 1.89255189255186,  p = 0.388183952908936

A binary outcome keeps Spearman: with a 0/1 outcome, rho is a fixed multiple of
the rank-biserial correlation, rho = r_rb * sqrt(3 n1 n0 / (n^2 - 1)), so it
ranks features exactly as the rank-biserial association (and Mann-Whitney U)
does. That identity is checked below against scipy's Mann-Whitney U.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def _three_class():
    rng = np.random.RandomState(19)
    n = 90
    g = np.repeat([0, 1, 2], 30)
    x = np.where(g == 1, 0.0, 2.0) + rng.normal(size=n)
    z = rng.normal(size=n)
    return np.column_stack([x, z]), g.astype(float)


def test_three_classes_use_kruskal_wallis_as_r():
    from ml.feature_selection import univariate_screening

    X, y = _three_class()
    res = univariate_screening(X, y, ["x", "z"], task_type="classification")
    d = res.details
    assert d["test_names"]["x"] == "Kruskal-Wallis"
    assert d["raw_p_values"]["x"] == pytest.approx(1.52462482871846e-10, rel=1e-6)
    assert d["raw_p_values"]["z"] == pytest.approx(0.388183952908936, rel=1e-9)
    assert res.scores["x"] == pytest.approx(45.2082051282052 / 89, rel=1e-9)
    assert res.selected_features == ["x"]


def test_binary_keeps_spearman_because_it_is_the_rank_biserial_association():
    from scipy.stats import mannwhitneyu
    from ml.feature_selection import univariate_screening

    rng = np.random.RandomState(4)
    n = 120
    y = (rng.uniform(size=n) < 0.4).astype(float)
    x = rng.normal(size=n) + 0.8 * y
    res = univariate_screening(x.reshape(-1, 1), y, ["x"], task_type="classification")
    assert res.details["test_names"]["x"] == "Spearman ρ"
    n1, n0 = int(y.sum()), int(n - y.sum())
    u1 = mannwhitneyu(x[y == 1], x[y == 0]).statistic
    r_rb = 2 * u1 / (n1 * n0) - 1
    assert res.scores["x"] == pytest.approx(abs(r_rb) * np.sqrt(3 * n1 * n0 / (n ** 2 - 1)),
                                            rel=1e-12)
