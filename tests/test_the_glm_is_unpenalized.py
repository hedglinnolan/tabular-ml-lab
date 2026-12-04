"""The GLM's logistic branch is an unpenalized maximum-likelihood fit.

It used scikit-learn's default L2 penalty (C = 1), which made it a near-copy
of the separate "Logistic Regression" model. Expected coefficients from base
R 4.6.0 on the same data (written to CSV from the RandomState below):

    coef(glm(y ~ ., family = binomial, data = d))
    (Intercept) -0.551903692771628, x1 1.122584714015846,
    x2 -0.753752405758734, x3 0.124568633734581

(glm.control(epsilon = 1e-12); the default control agrees to 1e-9.) The old
penalized fit gave x1 = 1.0943. Tolerance 1e-6: scikit-learn's lbfgs stops on a
gradient tolerance, set to 1e-8 for this model.

Under complete separation the maximum-likelihood estimates do not exist and
scikit-learn raises no warning (lbfgs stops when the gradient vanishes, with
coefficients in the hundreds), so the wrapper detects it and says so.
"""
import os
import sys
import warnings

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

R_INTERCEPT = -0.551903692771628
R_COEF = [1.122584714015846, -0.753752405758734, 0.124568633734581]


def _data():
    rng = np.random.RandomState(1101)
    n = 400
    X = rng.normal(size=(n, 3))
    lp = -0.4 + 1.1 * X[:, 0] - 0.7 * X[:, 1] + 0.2 * X[:, 2]
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-lp))).astype(int)
    return X, y


def test_glm_logistic_coefficients_match_r_glm():
    from models.glm import GLMWrapper

    X, y = _data()
    m = GLMWrapper(task_type="classification")
    m.fit(X, y)
    assert m.model.intercept_[0] == pytest.approx(R_INTERCEPT, abs=1e-6)
    np.testing.assert_allclose(m.model.coef_[0], R_COEF, atol=1e-6)


def test_glm_logistic_has_no_penalty_in_a_form_that_survives_sklearn_1_10():
    from models.glm import GLMWrapper

    est = GLMWrapper(task_type="classification").model
    assert est.C == np.inf
    # `penalty=` is deprecated in 1.8 and removed in 1.10; it is not set.
    assert est.get_params()["penalty"] == "deprecated"
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        X, y = _data()
        est.fit(X, y)


def test_a_non_separable_fit_reports_no_warning():
    from models.glm import GLMWrapper

    X, y = _data()
    out = GLMWrapper(task_type="classification").fit(X, y)
    assert out["fit_warnings"] == []


def test_complete_separation_is_said_not_hidden():
    from models.glm import GLMWrapper

    rng = np.random.RandomState(5)
    X = rng.normal(size=(100, 2))
    y = (X[:, 0] > 0).astype(int)
    m = GLMWrapper(task_type="classification")
    out = m.fit(X, y)
    assert out["fit_warnings"], "separation produced no message"
    msg = " ".join(out["fit_warnings"])
    assert "separat" in msg and "do not exist" in msg
    assert m.fit_warnings == out["fit_warnings"]


def test_the_regression_branch_is_still_plain_ols():
    from sklearn.linear_model import LinearRegression
    from models.glm import GLMWrapper

    m = GLMWrapper(task_type="regression")
    assert type(m.model) is LinearRegression


def test_the_train_page_shows_the_fit_warnings():
    with open(os.path.join(ROOT, "pages", "06_Train_and_Compare.py"), encoding="utf-8") as fh:
        src = fh.read()
    assert "'fit_warnings': results.get('fit_warnings'" in src
    # The performance table is built in utils/train_results_ui.py since the
    # Train & Compare redesign; the warnings follow it there.
    with open(os.path.join(ROOT, "utils", "train_results_ui.py"), encoding="utf-8") as fh:
        ui = fh.read()
    start = ui.index("def _render_performance(")
    assert 'res.get("fit_warnings")' in ui[start:ui.index("\ndef ", start + 1)]


def test_the_model_descriptions_say_which_is_penalized():
    with open(os.path.join(ROOT, "pages", "05_Preprocess.py"), encoding="utf-8") as fh:
        src = fh.read()
    assert '"glm": "Unpenalized' in src
    assert '"logreg": "L2-regularized' in src
