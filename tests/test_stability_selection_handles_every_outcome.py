"""The stability-selection screen runs for every outcome type, at one penalty scale.

Three or more classes: scikit-learn's multinomial fit returns one coefficient
row per class, and the screen used to flatten that K x p matrix onto p counts,
which raised on every subsample, so the screen always refused. A feature now
counts as selected on a subsample when any class's coefficient for it is
non-zero.

Two classes: the L1 logistic fit used C = 100, a penalty 30 times lighter than
the lasso's on a 30-row subsample. scikit-learn's L1 logistic minimizes
C * sum(log loss) + ||b||_1; divided by C * n that is the mean log loss plus
(1 / (C n)) ||b||_1, so C = 1 / (alpha * n) puts the lasso's alpha = 0.01 on the
same mean-loss scale (ml/feature_selection.py, `stability_selection`).

The numbers the screen produces are pinned against base R in
tests/test_stability_selection_counts_match_r.py.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import ml.feature_selection as fs  # noqa: E402
from ml.feature_selection import stability_selection  # noqa: E402

# Spelled out, so the tests fail rather than error where the constant is missing.
ALPHA = 0.01


class _ThreeClassStub:
    """A LogisticRegression stand-in with one coefficient row per class.

    Feature a is non-zero only in the third class's row, feature b in none,
    feature c in every row.
    """

    def __init__(self, *args, **kwargs):
        self.C = kwargs.get("C")

    def fit(self, X, y):
        self.coef_ = np.array([[0.0, 0.0, 0.4],
                               [0.0, 0.0, -0.2],
                               [0.7, 0.0, 0.1]])
        self.intercept_ = np.zeros(3)
        return self


def test_three_classes_run_and_a_feature_counts_if_any_class_uses_it(monkeypatch):
    import sklearn.linear_model as sklm

    monkeypatch.setattr(sklm, "LogisticRegression", _ThreeClassStub)
    rng = np.random.RandomState(0)
    X = rng.normal(size=(60, 3))
    y = np.repeat([0, 1, 2], 20)
    res = stability_selection(X, y, ["a", "b", "c"], "classification", n_bootstrap=10)
    assert res.details["n_fits_succeeded"] == 10
    assert res.scores == {"a": 1.0, "b": 0.0, "c": 1.0}
    assert res.selected_features == ["a", "c"]
    assert res.details["selected_if"] == "any class's coefficient is non-zero"


def test_three_classes_run_with_the_real_estimator():
    rng = np.random.RandomState(1)
    X = rng.normal(size=(90, 4))
    y = np.repeat([0, 1, 2], 30)
    X[:, 0] += y
    res = stability_selection(X, y, list("abcd"), "classification", n_bootstrap=10)
    assert res.details["n_fits_succeeded"] == 10
    assert res.scores["a"] == 1.0


@pytest.mark.parametrize("n_rows", [60, 200])
def test_the_logistic_penalty_is_the_lasso_penalty_on_the_mean_loss_scale(monkeypatch, n_rows):
    import sklearn.linear_model as sklm

    seen = []

    class Recording(sklm.LogisticRegression):
        def fit(self, X, y, *a, **k):
            seen.append((self.C, len(y)))
            return super().fit(X, y, *a, **k)

    monkeypatch.setattr(sklm, "LogisticRegression", Recording)
    rng = np.random.RandomState(2)
    X = rng.normal(size=(n_rows, 3))
    y = (X[:, 0] + rng.normal(size=n_rows) > 0).astype(int)
    stability_selection(X, y, list("abc"), "classification", n_bootstrap=5)
    assert getattr(fs, "STABILITY_ALPHA", None) == ALPHA
    assert len(seen) == 5
    for C, n_sub in seen:
        assert n_sub == n_rows // 2
        assert C == pytest.approx(1.0 / (ALPHA * n_sub), rel=1e-12)


def test_the_result_says_it_does_not_control_false_selections():
    rng = np.random.RandomState(3)
    X = rng.normal(size=(60, 3))
    y = X[:, 0] + rng.normal(size=60)
    res = stability_selection(X, y, list("abc"), "regression", n_bootstrap=10)
    assert "does not control false selections" in res.description
    assert "a feature unrelated to the outcome can pass" in res.description
    assert res.details.get("false_selection_control") is False
    assert res.details.get("penalty_alpha") == ALPHA
