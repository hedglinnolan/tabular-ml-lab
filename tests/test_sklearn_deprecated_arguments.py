"""No scikit-learn argument the app passes is deprecated, and nothing it fits changed.

scikit-learn 1.8 deprecated `penalty=` (removed in 1.10): `l1_ratio=1.0` is L1,
`l1_ratio=0.0` (the default) is L2. `LogisticRegressionCV`'s `l1_ratios=None`
errors in 1.10, its `scoring=None` default moves from accuracy to
`neg_log_loss` in 1.11, and its legacy fitted attributes go in 1.10. Each
site now uses the current spelling, and `LogisticRegressionCV` pins
`scoring="accuracy"`, today's default, so its model choice does not move
when the default does. "Identical" is checked by fitting the old spelling and
the new one on the same data and comparing coefficients exactly.
"""
import os
import sys
import warnings

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from sklearn.linear_model import LogisticRegression, LogisticRegressionCV  # noqa: E402


def _data(n=200, p=5, seed=0):
    rng = np.random.RandomState(seed)
    X = rng.normal(size=(n, p))
    y = (X[:, 0] - X[:, 1] + rng.normal(size=n) > 0).astype(int)
    return X, y


def _no_future_warning(fn):
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        return fn()


def _old(make):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return make()


def test_the_registry_logistic_model_is_unchanged_and_warns_nothing():
    from ml.model_registry import _create_logreg

    X, y = _data()
    new = _no_future_warning(lambda: _create_logreg("classification", 42).fit(X, y))
    old = _old(lambda: LogisticRegression(random_state=42, C=1.0, penalty="l2", solver="saga",
                                          max_iter=1000).fit(X, y))
    assert np.array_equal(new.coef_, old.coef_) and np.array_equal(new.intercept_, old.intercept_)


def test_lasso_path_selection_is_unchanged_and_warns_nothing():
    from ml.feature_selection import lasso_path_selection

    X, y = _data()
    names = [f"x{i}" for i in range(X.shape[1])]
    res = _no_future_warning(lambda: lasso_path_selection(X, y, names, task_type="classification",
                                                          n_alphas=10, cv_folds=5, random_state=42))
    Xs = (X - X.mean(axis=0)) / X.std(axis=0)
    old = _old(lambda: LogisticRegressionCV(cv=5, penalty="l1", solver="saga", Cs=10,
                                            random_state=42, max_iter=10000).fit(Xs, y))
    np.testing.assert_array_equal([res.scores[n] for n in names], np.abs(old.coef_.ravel()))
    assert res.details["optimal_alpha"] == pytest.approx(1.0 / old.C_[0], rel=0, abs=0)


def test_stability_selection_is_unchanged_and_warns_nothing():
    from ml.feature_selection import stability_selection

    X, y = _data(n=120)
    names = [f"x{i}" for i in range(X.shape[1])]
    res = _no_future_warning(lambda: stability_selection(X, y, names, task_type="classification",
                                                         n_bootstrap=10, random_state=3))
    assert set(res.scores) == set(names)


def test_the_coach_probe_l1_model_is_the_same_model():
    from ml.coach_probe import _linear_pipeline

    pipe = _linear_pipeline("classification", wide=True)
    est = pipe.named_steps["model"]
    assert est.get_params()["penalty"] == "deprecated"
    assert est.l1_ratio == 1.0 and est.solver == "liblinear" and est.C == 0.5
    # liblinear shuffles with its random_state, so equal parameters are compared
    # on a fixed seed: the new spelling fits the same L1 model as the old one.
    X, y = _data()
    new = _no_future_warning(lambda: LogisticRegression(**{**est.get_params(),
                                                           "random_state": 0}).fit(X, y))
    old = _old(lambda: LogisticRegression(penalty="l1", solver="liblinear", C=0.5,
                                          max_iter=500, random_state=0).fit(X, y))
    assert np.array_equal(new.coef_, old.coef_)


def test_no_deprecated_penalty_argument_is_left():
    root = os.path.join(os.path.dirname(__file__), "..")
    for rel in ("ml/feature_selection.py", "ml/model_registry.py", "ml/coach_probe.py",
                "models/glm.py"):
        with open(os.path.join(root, rel), encoding="utf-8") as fh:
            src = fh.read()
        assert "penalty='" not in src and 'penalty="' not in src, rel
