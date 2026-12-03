"""The BCa interval's acceleration comes from the jackknife over every row.

The expected values were computed in base R 4.6.0 from Efron's formulas
(Efron & Tibshirani 1993, ch. 14), not from the app:

    jack   <- sapply(1:n, function(i) rmse(y[-i], p[-i]))
    d      <- mean(jack) - jack
    a      <- sum(d^3) / (6 * sum(d^2)^1.5)
    z0     <- qnorm(sum(t < t0) / length(t))
    adj    <- pnorm(z0 + (z0 + zalpha) / (1 - a * (z0 + zalpha)))
    ci     <- quantile(t, adj, type = 7)

where ``t`` are the app's 1,000 bootstrap replicates (seed 42), exported to
CSV, and ``y``, ``p`` are the data below. ``type = 7`` is the linear
interpolation that ``np.percentile`` uses. ``boot::boot.ci(type = "bca")``
with ``L = (n - 1) * (mean(jack) - jack)`` gives the same ``a`` and
[4.684415, 6.067445]; it interpolates on the normal scale between the
(R + 1) * alpha order statistics, which moves the upper endpoint.

Before the fix the app used only the first 200 jackknife values, which gave
a = 0.0832404 (1.46x the full-jackknife value) and [4.704462, 6.083153].
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ml.bootstrap import _bca_ci, bootstrap_metric


# Printed by R (digits = 15)
R_T0 = 5.16979754054861
R_Z0 = 0.10043372051147
R_A_FULL = 0.0568985076974624
R_CI = (4.68568825836287, 6.02496546569555)
TOL = 1e-9  # double precision; the only differences are summation order


def _data():
    rng = np.random.RandomState(2026)
    n = 600
    y_true = rng.normal(50.0, 10.0, n)
    y_pred = y_true + (rng.exponential(5.0, n) - 5.0)
    return y_true, y_pred


def _rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def _app_replicates(y_true, y_pred):
    """The draw sequence ml.bootstrap.bootstrap_metric uses (seed 42)."""
    rng = np.random.RandomState(42)
    n = len(y_true)
    t = np.empty(1000)
    for i in range(1000):
        idx = rng.randint(0, n, size=n)
        t[i] = _rmse(y_true[idx], y_pred[idx])
    return t


def _full_jackknife(y_true, y_pred):
    e2 = (y_true - y_pred) ** 2
    n = len(e2)
    return np.sqrt((e2.sum() - e2) / (n - 1))


def test_bca_constants_match_r():
    from ml.bootstrap import _bca_constants

    y_true, y_pred = _data()
    t = _app_replicates(y_true, y_pred)
    z0, a = _bca_constants(_rmse(y_true, y_pred), t, _full_jackknife(y_true, y_pred))
    assert z0 == pytest.approx(R_Z0, abs=TOL)
    assert a == pytest.approx(R_A_FULL, abs=TOL)


def test_bca_endpoints_match_r_given_the_same_replicates_and_jackknife():
    y_true, y_pred = _data()
    t = _app_replicates(y_true, y_pred)
    lo, hi = _bca_ci(_rmse(y_true, y_pred), t, _full_jackknife(y_true, y_pred), 0.05)
    assert lo == pytest.approx(R_CI[0], abs=TOL)
    assert hi == pytest.approx(R_CI[1], abs=TOL)


def test_bootstrap_metric_uses_every_row_of_the_jackknife():
    """Fails while the jackknife stops at row 200 (it then gives 4.7045, 6.0832)."""
    y_true, y_pred = _data()
    res = bootstrap_metric(y_true, y_pred, _rmse, n_resamples=1000,
                           random_state=42, metric_name="RMSE")
    assert res.estimate == pytest.approx(R_T0, abs=TOL)
    assert res.ci_lower == pytest.approx(R_CI[0], abs=TOL)
    assert res.ci_upper == pytest.approx(R_CI[1], abs=TOL)


def test_the_interval_does_not_depend_on_which_rows_come_first():
    """With a full jackknife, reordering rows changes the bootstrap draws but not
    the acceleration; with the first-200 cap it changed both."""
    from ml.bootstrap import _bca_constants, _jackknife_values

    y_true, y_pred = _data()
    order = np.argsort(y_true - y_pred)  # largest errors last: the cap never saw them
    j1 = _jackknife_values(y_true, y_pred, _rmse)
    j2 = _jackknife_values(y_true[order], y_pred[order], _rmse)
    t = _app_replicates(y_true, y_pred)
    _, a1 = _bca_constants(_rmse(y_true, y_pred), t, j1)
    _, a2 = _bca_constants(_rmse(y_true, y_pred), t, j2)
    assert a1 == pytest.approx(R_A_FULL, abs=TOL)
    assert a2 == pytest.approx(R_A_FULL, abs=TOL)


def test_identical_rows_share_one_jackknife_value():
    """Deleting either of two identical rows leaves the same sample, so the
    jackknife is computed once per distinct row. Check it against the
    brute-force leave-one-out for a label metric with many ties."""
    from sklearn.metrics import accuracy_score
    from ml.bootstrap import _jackknife_values

    rng = np.random.RandomState(3)
    y = rng.randint(0, 2, 400)
    yhat = np.where(rng.uniform(size=400) < 0.8, y, 1 - y)
    fast = _jackknife_values(y, yhat, accuracy_score)
    brute = np.array([accuracy_score(np.delete(y, i), np.delete(yhat, i)) for i in range(400)])
    np.testing.assert_allclose(fast, brute, rtol=0, atol=1e-12)


def test_matches_scipy_bca_exactly_on_the_same_draws():
    """SciPy 1.18 draws its resample indices from ``RandomState(seed)`` in the
    same order as the app, uses the full jackknife, and reads percentiles
    linearly, so on the same seed the two intervals are the same numbers."""
    from scipy import stats

    def rmse_axis(a, b, axis=-1):
        return np.sqrt(np.mean((a - b) ** 2, axis=axis))

    y_true, y_pred = _data()
    res = bootstrap_metric(y_true, y_pred, _rmse, n_resamples=1000, random_state=42)
    sp = stats.bootstrap((y_true, y_pred), rmse_axis, paired=True, vectorized=True,
                         n_resamples=1000, method="BCa",
                         random_state=np.random.RandomState(42))
    assert res.ci_lower == pytest.approx(sp.confidence_interval.low, abs=TOL)
    assert res.ci_upper == pytest.approx(sp.confidence_interval.high, abs=TOL)


def test_agrees_with_scipy_bca_within_monte_carlo_error():
    """SciPy's BCa (full jackknife, its own resamples) as a second reference.

    The tolerance is three standard deviations of the difference between a
    1,000-resample interval and a 9,999-resample one. Over 20 SciPy seeds on
    this sample the endpoint SD was 0.024 (lower) and 0.038 (upper) at 1,000
    resamples, and 0.007 and 0.012 at 9,999, so 3 * sqrt(sd1^2 + sd2^2) is
    0.08 and 0.12.
    """
    from scipy import stats

    def rmse_axis(a, b, axis=-1):
        return np.sqrt(np.mean((a - b) ** 2, axis=axis))

    y_true, y_pred = _data()
    res = bootstrap_metric(y_true, y_pred, _rmse, n_resamples=1000, random_state=42)
    sp = stats.bootstrap((y_true, y_pred), rmse_axis, paired=True, vectorized=True,
                         n_resamples=9999, method="BCa", random_state=1)
    assert res.ci_lower == pytest.approx(sp.confidence_interval.low, abs=0.08)
    assert res.ci_upper == pytest.approx(sp.confidence_interval.high, abs=0.12)
