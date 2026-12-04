"""The validity checks of the Train & Compare redesign match base R.

ml/model_validity.py arrives with feat/the-train-page-separates-performance-
from-validity; this module is skipped until it exists. Expected values are
printed by tests/r/model_validity_reference.R (R 4.6.0, ``Rscript --vanilla``):
lm R^2 for the residual-pattern curve and its straight-line part, Spearman's
rho, the bias-adjusted skewness G1 and excess kurtosis G2 (Joanes & Gill
1998), qnorm((i - 0.5) / n) for the Q-Q points, cooks.distance with the
qf(0.5, k, n - k) cut-off, and sd() of the per-fold RMSE. The calibration fit is
pinned by K7's own tests/r/calibration_reference.R.

The data come from a low-discrepancy sequence that R and Python evaluate with
the same floating-point operations. Tolerance 1e-12 throughout: closed-form
arithmetic, a pseudo-inverse for the hat values, and qnorm against norm.ppf,
which differ in the last bits at most (measured: 5e-16 or less).
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

mv = pytest.importorskip("ml.model_validity",
                         reason="ml/model_validity.py arrives with "
                         "feat/the-train-page-separates-performance-from-validity")

TOL = 1e-12


def _frac(v):
    return v - np.floor(v)


I = np.arange(30, dtype=float)
X = 4 * _frac(I * 0.6180339887498949 + 0.1) - 2
Y = 1 + X + 0.6 * X ** 2 + (_frac(I * 0.8191725133961645 + 0.4) - 0.5)
YHAT = 1.2 + 1.0 * X

R_PATTERN_SHARE = 0.87861621439543869
R_PATTERN_LINEAR_SHARE = 0.0026948481103931683
R_SPREAD_RHO = -0.026918798665183537
R_G1 = 0.55771877071166931
R_G2 = -0.66219798696878163
R_QQ_THEORETICAL_ENDS = (-2.128045234184984, 2.128045234184984)
R_QQ_SAMPLE_ENDS = (-1.4017930320488337, 2.0314377460734283)
R_COOK = [0.023356144338230782, 2.5488749881679752e-05, 0.0017441916318563912,
          0.015747029998822652, 0.00062501039301518838, 0.047977938126282343,
          0.0060985468721695352, 0.0023069581154651518, 0.0043466048750411537,
          0.0070070857509096779, 0.0032591948220768857, 0.0012484199457650268,
          0.0048877600664318571, 0.012806158559652491, 4.1777733488415415e-05,
          7.5255448444582355e-05, 4.6712564592372634e-06, 0.00027775475760517755,
          0.001427964378192111, 0.0015662422483862922, 0.00019542017884742263,
          0.043866463053444167, 0.0091456056028396404, 0.0026997146179318821,
          0.0097865475103647882, 0.0028996066601350151, 0.026160359300046395,
          0.0017510549149407134, 0.0035052321381834109, 1.357087320947719]
R_COOK_CUT = 0.80894686089668255
R_FOLD_RMSE = [0.61124911062233533, 1.2838204552998562, 0.42693960191619029,
               1.2999950272817342, 1.0555090583685005]
R_FOLD_SD = 0.39760478377094005


def test_residual_pattern_matches_lm():
    c = mv.residual_pattern(Y, YHAT)
    assert c.value == pytest.approx(R_PATTERN_SHARE, abs=TOL)
    assert c.plot["linear_share"] == pytest.approx(R_PATTERN_LINEAR_SHARE, abs=TOL)
    assert "p < 0.001" in c.reason            # R: F test p = 4.9e-12


def test_spread_vs_fitted_matches_spearman():
    assert mv.spread_vs_fitted(Y, YHAT).value == pytest.approx(R_SPREAD_RHO, abs=TOL)


def test_residual_qq_matches_r():
    c = mv.residual_qq(Y, YHAT)
    assert c.plot["skew"] == pytest.approx(R_G1, abs=TOL)
    assert c.plot["excess_kurtosis"] == pytest.approx(R_G2, abs=TOL)
    theo, sample = c.plot["theoretical"], c.plot["sample"]
    assert (theo[0], theo[-1]) == pytest.approx(R_QQ_THEORETICAL_ENDS, abs=TOL)
    assert (sample[0], sample[-1]) == pytest.approx(R_QQ_SAMPLE_ENDS, abs=TOL)


def test_cooks_distance_matches_r():
    x2 = 3 * _frac(I * 0.7548776662466927 + 0.3)
    yc = 2 + 1.5 * X - 0.8 * x2 + (_frac(I * 0.5698402909980532 + 0.2) - 0.5)
    yc[29] += 6
    c = mv.cooks_distance(np.column_stack([X, x2]), yc)
    np.testing.assert_allclose(c.plot["cook"], R_COOK, rtol=0, atol=TOL)
    assert c.plot["cut"] == pytest.approx(R_COOK_CUT, abs=TOL)
    assert c.value == pytest.approx(max(R_COOK), abs=TOL)
    assert c.status == mv.WARN                # one row above the F(3, 27) median


def test_fold_stability_observed_spread_matches_r():
    def rmse(a, b):
        return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))

    c = mv.fold_stability(Y, YHAT, (I % 5).astype(int), rmse, "RMSE")
    np.testing.assert_allclose(c.plot["fold_scores"], R_FOLD_RMSE, rtol=0, atol=TOL)
    assert c.value * c.plot["expected_sd"] == pytest.approx(R_FOLD_SD, abs=TOL)


def test_events_per_parameter_and_overfitting_gap_match_r():
    y = np.array([1] * 7 + [0] * 23)
    assert mv.events_per_parameter(y, 4).value == pytest.approx(1.75, abs=TOL)
    gap = mv.overfitting_gap("ridge", "R2", 0.91, 0.78, "validation rows")
    assert gap.value == pytest.approx(0.91 - 0.78, abs=TOL)
