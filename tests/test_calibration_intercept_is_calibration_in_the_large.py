"""The calibration intercept the app reports is calibration-in-the-large.

Classification (Van Calster et al. 2016; Steyerberg, ch. 15), base R 4.6.0:

    slope <- coef(glm(y ~ qlogis(p), family = binomial))[2]
    citl  <- coef(glm(y ~ offset(qlogis(p)), family = binomial))[1]

Regression, base R:

    slope <- coef(lm(obs ~ pred))[2]
    citl  <- coef(lm(obs ~ offset(pred)))[1]     # = mean(obs - pred)

The app used to report the intercept of the joint fit (0.266712 for the binary
data below, 22.921788 for the continuous data), which depends on the slope and
does not say whether predictions are too high or too low on average. The data
are regenerated from fixed RandomState seeds; the same arrays were written to
CSV and read by R.

Tolerance: R's glm stops at a relative deviance change of 1e-8, so the
classification coefficients are compared to 1e-6; lm is exact to 1e-9.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

R_CLS_SLOPE = 0.733365002633941
R_CLS_CITL = 0.372828095627826
R_REG_SLOPE = 0.749706588659029
R_REG_CITL = -2.07983437371933
R_REG_R2 = 0.509287213555554


def _binary():
    rng = np.random.RandomState(404)
    n = 300
    lp = rng.normal(-0.5, 1.2, n)
    p = 1 / (1 + np.exp(-lp))
    true_lp = 0.3 + 0.7 * lp
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-true_lp))).astype(int)
    return y, p


def _continuous():
    rng = np.random.RandomState(405)
    pred = rng.normal(100, 15, 200)
    obs = 8 + 0.9 * pred + rng.normal(0, 10, 200)
    return obs, pred


def test_weak_calibration_returns_citl_and_slope_as_r_glm():
    from ml.calibration import weak_calibration

    y, p = _binary()
    citl, slope = weak_calibration(y, p)
    assert slope == pytest.approx(R_CLS_SLOPE, abs=1e-6)
    assert citl == pytest.approx(R_CLS_CITL, abs=1e-6)


def test_classification_result_carries_citl():
    from ml.calibration import calibration_classification

    y, p = _binary()
    cal = calibration_classification(y, p)
    assert cal.weak_slope == pytest.approx(R_CLS_SLOPE, abs=1e-6)
    assert cal.weak_intercept == pytest.approx(R_CLS_CITL, abs=1e-6)


def test_regression_reports_slope_and_mean_bias_as_r_lm():
    from ml.calibration import calibration_regression

    obs, pred = _continuous()
    cal = calibration_regression(obs, pred)
    assert cal.calibration_slope == pytest.approx(R_REG_SLOPE, abs=1e-9)
    assert cal.calibration_intercept == pytest.approx(R_REG_CITL, abs=1e-9)
    assert cal.calibration_r2 == pytest.approx(R_REG_R2, abs=1e-9)


def test_citl_survives_when_separation_breaks_the_slope():
    """Perfectly separated outcomes: the slope diverges and is withheld, but the
    offset model has a finite solution (here 0, by symmetry: mean(y) equals
    mean(p) and the risks are symmetric about 0.5)."""
    from ml.calibration import weak_calibration

    p = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9])
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    citl, slope = weak_calibration(y, p)
    assert slope is None
    assert citl == pytest.approx(0.0, abs=1e-9)


def test_manuscript_and_latex_name_calibration_in_the_large():
    from ml.calibration import CalibrationResult
    from ml.latex_report import _calibration_prose_by_model
    from ml.publication import _calibration_sentence

    cls = CalibrationResult(model_name="RF", task_type="classification",
                            weak_slope=0.87, weak_intercept=-0.05)
    reg = CalibrationResult(model_name="RIDGE", task_type="regression",
                            calibration_slope=0.98, calibration_intercept=0.40)
    assert "calibration-in-the-large = -0.050" in _calibration_sentence("rf", cls)
    assert "calibration-in-the-large = 0.400" in _calibration_sentence("ridge", reg)
    prose = " ".join(_calibration_prose_by_model({
        "rf": {"weak_slope": 0.87, "weak_intercept": -0.05},
        "ridge": {"calibration_slope": 0.98, "calibration_intercept": 0.40},
    }))
    assert "calibration-in-the-large = -0.050" in prose
    assert "calibration-in-the-large = 0.400" in prose
    assert "intercept =" not in prose


def test_the_train_page_names_it_too():
    # Train & Compare's test-set calibration table is built in
    # utils/train_results_ui.py since the Train page redesign.
    src = open(os.path.join(os.path.dirname(__file__), "..", "pages",
                            "06_Train_and_Compare.py"), encoding="utf-8").read()
    ui = open(os.path.join(os.path.dirname(__file__), "..", "utils",
                           "train_results_ui.py"), encoding="utf-8").read()
    assert '"Calibration-in-the-large": f"{c.calibration_intercept:.3f}"' in ui
    assert '"Intercept": f"{c.calibration_intercept' not in ui
    assert "Intercept = {cal.calibration_intercept" not in src
