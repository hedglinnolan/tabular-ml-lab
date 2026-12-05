"""Residual statistics match base R.

Expected values are printed by tests/r/residual_statistics_reference.R
(R 4.6.0, ``Rscript --vanilla``): quantile(type = 7), the skewness
g1 = m3 / m2^1.5 (e1071::skewness type 1), cor(), and bins by
cut(right = FALSE) on type-7 quantiles. The residual SD is pinned separately
(fix/standard-deviations-use-n-minus-1) and is not checked here.

Data set A has observed and predicted values in the same rank order, so the
bins drawn on either one hold the same rows: those numbers hold on main, which
bins on the observed value, and after feat/the-train-page-separates-performance-
from-validity, which bins on the prediction. Data set B separates the two; its
prediction-binned numbers are checked once `analyze_residuals_stratified`
takes `by` (that branch), and skipped before.

Tolerance 1e-12: closed-form arithmetic. NumPy's and R's linear-interpolation
quantile formulas differ in their last bit at most.
"""
import inspect
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ml.eval import (  # noqa: E402
    analyze_pred_vs_actual,
    analyze_residuals,
    analyze_residuals_extended,
    analyze_residuals_stratified,
)

TOL = 1e-12

YT = np.array([12.1, 15.3, 9.8, 20.4, 17.6, 11.2, 14.0, 22.9, 18.8, 13.5,
               16.1, 10.4, 19.7, 21.3, 8.9, 15.9, 12.8, 17.0, 23.8, 14.6])
PERT = np.array([0.03, -0.02, 0.01, -0.04, 0.02, 0.05, -0.01, -0.03, 0.04, 0.00,
                 -0.05, 0.02, 0.01, -0.02, 0.03, -0.04, 0.05, -0.01, 0.02, -0.03])
YP_A = 0.8 * YT + 3 + PERT
NOISE = np.array([1.5, -2.0, 0.8, -1.1, 2.3, -0.4, 1.9, -2.6, 0.6, -1.4,
                  2.8, -0.9, 1.2, -1.7, 0.3, 2.1, -2.2, 1.0, -0.6, 1.6])
YP_B = 0.7 * YT + 4 + NOISE

R_A = {
    "mean": 0.15949999999999945, "median": 0.14999999999999858,
    "min": -1.25, "max": 1.7399999999999984,
    "q": (-1.0599999999999989, -0.52000000000000135, 0.77250000000000174, 1.6164999999999994),
    "iqr": 1.2925000000000031, "skew": 0.17875925013635216,
    "corr_resid_pred": 0.9991764750240113, "corr_obs_pred": 0.99996613348076713,
    "mean_error": -0.15949999999999945, "max_over": 1.25, "max_under": -1.7399999999999984,
    "quintile_bias": (1.0124999999999997, 0.39750000000000085, -0.12999999999999901,
                      -0.64000000000000057, -1.4374999999999982),
    "bin_n": (4, 4, 4, 4, 4),
    "bin_mae": (1.0124999999999997, 0.39750000000000085, 0.15499999999999936,
                0.64000000000000057, 1.4374999999999982),
    "bin_rmse": (1.0252682575794489, 0.42962192681472922, 0.18041618552668651,
                 0.67108121714141333, 1.4588094460895142),
    "bin_bias": (1.0124999999999997, 0.39750000000000085, -0.12999999999999901,
                 -0.64000000000000057, -1.4374999999999982),
}
R_B = {
    "q": (-1.8749999999999991, -1.4050000000000002, 2.1775000000000024, 4.1590000000000007),
    "skew": 0.60998297700362314, "corr_resid_pred": 0.24460084420706046,
    "by_predicted": {
        "bin_mae": (0.98250000000000126, 1.9425000000000003, 1.5600000000000005,
                    2.9825000000000004, 1.8600000000000003),
        "bin_rmse": (1.311154071800871, 1.9853903898226166, 1.9207290282598435,
                     3.5177940530963445, 2.2030093054728579),
        "bin_bias": (-0.047500000000000764, -0.077500000000001013, -0.10000000000000142,
                     -2.3175000000000003, -0.3650000000000011),
    },
    "by_observed": {
        "bin_mae": (0.93750000000000044, 1.7650000000000006, 1.7774999999999999,
                    0.71750000000000025, 4.1300000000000017),
        "bin_rmse": (1.2424270602333161, 1.7784122131834346, 1.8605308382287029,
                     0.81180354766408824, 4.2132232316837914),
        "bin_bias": (0.92749999999999977, 0.019999999999998685, 0.48249999999999904,
                     -0.20750000000000046, -4.1300000000000017),
    },
}


def test_residual_summary_matches_r():
    res = analyze_residuals(YT, YP_A)
    assert res["mean_residual"] == pytest.approx(R_A["mean"], abs=TOL)
    assert res["median_residual"] == pytest.approx(R_A["median"], abs=TOL)
    assert res["min_residual"] == pytest.approx(R_A["min"], abs=TOL)
    assert res["max_residual"] == pytest.approx(R_A["max"], abs=TOL)


@pytest.mark.parametrize("yp,ref", [(YP_A, R_A), (YP_B, R_B)], ids=["A", "B"])
def test_extended_residual_statistics_match_r(yp, ref):
    ext = analyze_residuals_extended(YT, yp)
    q = (ext["q5"], ext["q25"], ext["q75"], ext["q95"])
    np.testing.assert_allclose(q, ref["q"], rtol=0, atol=TOL)
    assert ext["skew"] == pytest.approx(ref["skew"], abs=TOL)
    assert ext["residual_vs_predicted_corr"] == pytest.approx(ref["corr_resid_pred"], abs=TOL)


def test_extended_residual_location_and_iqr_match_r():
    ext = analyze_residuals_extended(YT, YP_A)
    assert ext["iqr"] == pytest.approx(R_A["iqr"], abs=TOL)
    assert ext["mean_residual"] == pytest.approx(R_A["mean"], abs=TOL)
    assert ext["median_residual"] == pytest.approx(R_A["median"], abs=TOL)


def test_predicted_vs_actual_matches_r():
    out = analyze_pred_vs_actual(YT, YP_A)
    assert out["correlation"] == pytest.approx(R_A["corr_obs_pred"], abs=TOL)
    np.testing.assert_allclose(out["bias_by_quintile"], R_A["quintile_bias"], rtol=0, atol=TOL)
    assert out["mean_error"] == pytest.approx(R_A["mean_error"], abs=TOL)
    assert out["max_overprediction"] == pytest.approx(R_A["max_over"], abs=TOL)
    assert out["max_underprediction"] == pytest.approx(R_A["max_under"], abs=TOL)


def _check_bins(out, ref, n=(4, 4, 4, 4, 4)):
    bins = out["bins"]
    assert tuple(b["n"] for b in bins) == n
    np.testing.assert_allclose([b["mae"] for b in bins], ref["bin_mae"], rtol=0, atol=TOL)
    np.testing.assert_allclose([b["rmse"] for b in bins], ref["bin_rmse"], rtol=0, atol=TOL)
    np.testing.assert_allclose([b["mean_bias"] for b in bins], ref["bin_bias"], rtol=0, atol=TOL)


def test_stratified_residuals_match_r_when_both_binnings_agree():
    _check_bins(analyze_residuals_stratified(YT, YP_A), R_A)


_TAKES_BY = "by" in inspect.signature(analyze_residuals_stratified).parameters


@pytest.mark.skipif(not _TAKES_BY, reason="binning on the prediction arrives with "
                    "feat/the-train-page-separates-performance-from-validity")
def test_stratified_residuals_binned_on_the_prediction_match_r():
    _check_bins(analyze_residuals_stratified(YT, YP_B), R_B["by_predicted"])
    _check_bins(analyze_residuals_stratified(YT, YP_B, by="actual"), R_B["by_observed"])
