"""Every validity check on Train & Compare, tested on data whose answer is known.

Each check in `ml.model_validity` gets two kinds of data built so the correct
verdict is fixed by construction: one where the defect is present and the
check must warn, and one where it is absent and the check must pass. The
calibration numbers come from base R's `glm` (tests/r/calibration_reference.R),
on rows both languages build from the same deterministic sequence.
"""
from __future__ import annotations

import pathlib
import shutil
import subprocess

import numpy as np
import pytest

from ml import model_validity as mv

ROOT = pathlib.Path(__file__).resolve().parent.parent
R_SCRIPT = ROOT / "tests" / "r" / "calibration_reference.R"


def _oof_linear(x, y, folds=5):
    """Out-of-fold predictions of a straight-line fit, the way CV makes them."""
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import KFold, cross_val_predict
    cv = KFold(n_splits=folds, shuffle=True, random_state=0)
    return cross_val_predict(LinearRegression(), x.reshape(-1, 1), y, cv=cv)


# ── residual pattern ────────────────────────────────────────────────────────

def test_a_straight_line_through_a_quadratic_truth_warns_on_pattern():
    rng = np.random.default_rng(1)
    x = rng.uniform(0, 3, 400)
    y = x ** 2 + rng.normal(0, 0.5, 400)
    check = mv.residual_pattern(y, _oof_linear(x, y))
    assert check.status == mv.WARN
    assert check.value >= mv.PATTERN_MIN_SHARE
    assert "curve" in check.cell and "misses a shape" in check.reason


def test_predictions_shrunk_toward_the_mean_warn_as_a_trend_not_a_curve():
    rng = np.random.default_rng(16)
    x = rng.uniform(0, 3, 400)
    y = 2 * x + rng.normal(0, 0.5, 400)
    shrunk = y.mean() + 0.4 * (2 * x - y.mean())      # a heavy penalty's predictions
    check = mv.residual_pattern(y, shrunk)
    assert check.status == mv.WARN
    assert "trend" in check.cell and "squeezed toward the mean" in check.reason
    spread = y.mean() + 1.8 * (2 * x - y.mean())       # predictions spread too far
    assert "spread too far" in mv.residual_pattern(y, spread).reason


def test_a_straight_line_through_a_linear_truth_passes_pattern():
    rng = np.random.default_rng(2)
    x = rng.uniform(0, 3, 400)
    y = 2 * x + rng.normal(0, 0.5, 400)
    check = mv.residual_pattern(y, _oof_linear(x, y))
    assert check.status == mv.PASS
    assert check.value < mv.PATTERN_MIN_SHARE


def test_pattern_is_not_computed_on_too_few_rows():
    check = mv.residual_pattern(np.arange(10.0), np.arange(10.0))
    assert check.status == mv.NOT_COMPUTED
    assert "20" in check.reason


# ── spread vs fitted ────────────────────────────────────────────────────────

def test_noise_that_grows_with_the_mean_warns_on_spread():
    rng = np.random.default_rng(3)
    x = rng.uniform(1, 10, 500)
    y = 3 * x + rng.normal(0, 1, 500) * x          # SD proportional to x
    check = mv.spread_vs_fitted(y, _oof_linear(x, y))
    assert check.status == mv.WARN
    assert check.value > mv.SPREAD_MIN_RHO
    assert "grows" in check.reason


def test_constant_noise_passes_spread():
    rng = np.random.default_rng(4)
    x = rng.uniform(1, 10, 500)
    y = 3 * x + rng.normal(0, 2, 500)
    check = mv.spread_vs_fitted(y, _oof_linear(x, y))
    assert check.status == mv.PASS


# ── residual Q–Q ────────────────────────────────────────────────────────────

def test_normal_errors_pass_qq():
    rng = np.random.default_rng(5)
    yhat = rng.uniform(0, 10, 2000)
    check = mv.residual_qq(yhat + rng.normal(0, 1, 2000), yhat)
    assert check.status == mv.PASS


def test_skewed_errors_warn_on_qq():
    rng = np.random.default_rng(6)
    yhat = rng.uniform(0, 10, 2000)
    check = mv.residual_qq(yhat + rng.exponential(1.0, 2000), yhat)   # skewness 2
    assert check.status == mv.WARN
    assert "skewed" in check.reason


def test_heavy_tailed_errors_warn_on_qq():
    rng = np.random.default_rng(7)
    yhat = rng.uniform(0, 10, 4000)
    check = mv.residual_qq(yhat + rng.standard_t(4, 4000), yhat)       # infinite kurtosis
    assert check.status == mv.WARN
    assert "tails" in check.reason


# ── Cook's distance ─────────────────────────────────────────────────────────

def test_clean_linear_rows_have_no_influential_row():
    rng = np.random.default_rng(8)
    X = rng.normal(size=(300, 3))
    y = X @ np.array([1.0, -2.0, 0.5]) + rng.normal(0, 1, 300)
    check = mv.cooks_distance(X, y)
    assert check.status == mv.PASS


def test_one_planted_high_leverage_outlier_is_named():
    rng = np.random.default_rng(9)
    X = rng.normal(size=(300, 3))
    y = X @ np.array([1.0, -2.0, 0.5]) + rng.normal(0, 1, 300)
    X[17] = [12.0, 12.0, 12.0]          # far from every other row
    y[17] = -80.0                        # and nowhere near the line
    labels = [f"r{i}" for i in range(300)]
    check = mv.cooks_distance(X, y, labels)
    assert check.status == mv.WARN
    assert "r17" in check.reason
    from scipy.stats import f as f_dist
    assert check.plot["cut"] == pytest.approx(f_dist.ppf(0.5, 4, 296))


def test_cooks_distance_matches_statsmodels():
    sm = pytest.importorskip("statsmodels.api")
    rng = np.random.default_rng(10)
    X = rng.normal(size=(120, 2))
    y = X @ np.array([0.7, 1.3]) + rng.normal(0, 1, 120)
    ours = mv.cooks_distance(X, y).plot["cook"]
    theirs = sm.OLS(y, sm.add_constant(X)).fit().get_influence().cooks_distance[0]
    np.testing.assert_allclose(ours, theirs, rtol=1e-8)


# ── overfitting gap ─────────────────────────────────────────────────────────

def test_a_large_r2_gap_warns_and_a_small_one_passes():
    assert mv.overfitting_gap("ridge", "R2", 0.90, 0.70, "out-of-fold rows").status == mv.WARN
    assert mv.overfitting_gap("ridge", "R2", 0.72, 0.70, "out-of-fold rows").status == mv.PASS


def test_the_auc_gap_limit_is_half_the_r2_limit():
    assert mv.GAP_LIMITS["AUC"] == pytest.approx(mv.GAP_LIMITS["R2"] / 2)
    assert mv.overfitting_gap("logreg", "AUC", 0.86, 0.80, "out-of-fold rows").status == mv.WARN
    assert mv.overfitting_gap("logreg", "AUC", 0.83, 0.80, "out-of-fold rows").status == mv.PASS


def test_a_forest_gap_is_not_applicable_rather_than_a_warning():
    check = mv.overfitting_gap("rf", "R2", 0.98, 0.60, "out-of-fold rows")
    assert check.status == mv.NOT_APPLICABLE
    assert "by design" in check.reason
    assert "dropout" not in check.reason.lower()


# ── fold stability ──────────────────────────────────────────────────────────

def _folds(n, k):
    return np.repeat(np.arange(k), n // k)


def test_folds_that_differ_only_by_sampling_pass_stability():
    rng = np.random.default_rng(11)
    n, k = 1000, 5
    y = rng.normal(0, 1, n)
    pred = y + rng.normal(0, 1, n)
    check = mv.fold_stability(y, pred, _folds(n, k), mv._rmse, "RMSE")
    assert check.status == mv.PASS


def test_a_fold_whose_model_broke_warns_on_stability():
    rng = np.random.default_rng(12)
    n, k = 1000, 5
    y = rng.normal(0, 1, n)
    fid = _folds(n, k)
    noise = np.where(fid == 2, 3.0, 1.0)         # one fold's model is three times worse
    pred = y + rng.normal(0, 1, n) * noise
    check = mv.fold_stability(y, pred, fid, mv._rmse, "RMSE")
    assert check.status == mv.WARN
    assert check.value > mv.STABILITY_MAX_RATIO


def test_stability_without_folds_is_not_applicable():
    check = mv.fold_stability(np.zeros(50), np.zeros(50), None, mv._rmse, "RMSE")
    assert check.status == mv.NOT_APPLICABLE


# ── calibration: the numbers are base R's ──────────────────────────────────

def _scenario(n, a, b):
    """The rows tests/r/calibration_reference.R builds, built the same way."""
    i = np.arange(n, dtype=float)
    frac = lambda v: v - np.floor(v)
    lp = -3 + 6 * frac(i * 0.7548776662466927)
    p_true = 1 / (1 + np.exp(-(a + b * lp)))
    u = frac(i * 0.6180339887498949 + 0.5)
    y = (u < p_true).astype(int)
    return y, 1 / (1 + np.exp(-lp))


# From `Rscript --vanilla tests/r/calibration_reference.R` (R 4.6.0).
R_REFERENCE = {
    (0, 1): dict(slope=0.970834024952, slope_se=0.093050440277,
                 joint_intercept=0.058374505326, citl=0.059829411325,
                 citl_se=0.128742676294, events=202),
    (0.4, 0.6): dict(slope=0.594444709027, slope_se=0.072237808771,
                     joint_intercept=0.406329378209, citl=0.542537596014,
                     citl_se=0.129524079647, events=231),
    (-0.5, 1): dict(slope=0.975529570365, slope_se=0.094642656984,
                    joint_intercept=-0.464633652234, citl=-0.472419132351,
                    citl_se=0.129476634198, events=170),
}


@pytest.mark.parametrize("a,b", list(R_REFERENCE))
def test_calibration_slope_and_citl_match_base_r_glm(a, b):
    y, p = _scenario(400, a, b)
    ref = R_REFERENCE[(a, b)]
    assert int(y.sum()) == ref["events"], "the rows differ from R's, so nothing below compares"
    fit = mv.calibration_fit(y, p)
    for key in ("slope", "slope_se", "joint_intercept", "citl", "citl_se"):
        assert fit[key] == pytest.approx(ref[key], abs=1e-8), key


def test_well_calibrated_probabilities_pass_both_calibration_checks():
    y, p = _scenario(400, 0, 1)
    assert mv.calibration_slope_check(y, p, "out-of-fold rows").status == mv.PASS
    assert mv.citl_check(y, p, "out-of-fold rows").status == mv.PASS


def test_too_extreme_probabilities_fail_the_slope():
    y, p = _scenario(400, 0.4, 0.6)
    check = mv.calibration_slope_check(y, p, "out-of-fold rows")
    assert check.status == mv.WARN
    assert "too extreme" in check.reason


def test_probabilities_that_are_too_high_fail_calibration_in_the_large():
    y, p = _scenario(400, -0.5, 1)
    assert mv.calibration_slope_check(y, p, "out-of-fold rows").status == mv.PASS
    check = mv.citl_check(y, p, "out-of-fold rows")
    assert check.status == mv.WARN
    assert "too high" in check.reason


def test_calibration_without_probabilities_is_not_applicable():
    check = mv.calibration_slope_check(np.array([0, 1] * 20), None, "out-of-fold rows")
    assert check.status == mv.NOT_APPLICABLE


def test_the_r_script_still_prints_the_pinned_numbers():
    """Re-derives the reference with R when R is on this machine."""
    rscript = shutil.which("Rscript") or (
        "C:/Program Files/R/R-4.6.0/bin/Rscript.exe"
        if pathlib.Path("C:/Program Files/R/R-4.6.0/bin/Rscript.exe").exists() else None)
    if not rscript:
        pytest.skip("R is not installed here; the pinned numbers above stand.")
    try:
        out = subprocess.run([rscript, "--vanilla", str(R_SCRIPT)], capture_output=True,
                             text=True, encoding="utf-8", timeout=120)
    except Exception as exc:                                 # pragma: no cover
        pytest.skip(f"R could not be run here: {exc}")
    if out.returncode != 0:
        pytest.skip(f"R exited {out.returncode} here; the pinned numbers above stand.")
    lines = [ln for ln in out.stdout.splitlines() if ln.strip()]
    assert len(lines) == len(R_REFERENCE)
    for (a, b), line in zip(R_REFERENCE, lines):
        fields = dict(part.split("=") for part in line.split()[1:])
        for key, value in R_REFERENCE[(a, b)].items():
            assert float(fields[key]) == pytest.approx(value, abs=1e-11), (a, b, key)


# ── events per parameter ────────────────────────────────────────────────────

def test_too_few_events_per_column_warns():
    y = np.array([1] * 15 + [0] * 185)
    check = mv.events_per_parameter(y, 3)
    assert check.status == mv.WARN
    assert check.value == pytest.approx(5.0)


def test_enough_events_per_column_passes():
    y = np.array([1] * 100 + [0] * 100)
    assert mv.events_per_parameter(y, 3).status == mv.PASS


# ── separation ──────────────────────────────────────────────────────────────

def test_a_predictor_that_splits_the_outcome_is_separation():
    rng = np.random.default_rng(13)
    x = rng.normal(size=(200, 2))
    y = (x[:, 0] > 0).astype(int)
    check = mv.separation(x, y)
    assert check.status == mv.WARN
    assert "complete" in check.cell


def test_overlapping_outcomes_are_not_separation():
    rng = np.random.default_rng(14)
    x = rng.normal(size=(200, 2))
    y = (x[:, 0] + rng.normal(0, 1, 200) > 0).astype(int)
    assert mv.separation(x, y).status == mv.PASS


# ── a whole row of the matrix ───────────────────────────────────────────────

def test_every_regression_check_has_a_cell_for_every_model_kind():
    rng = np.random.default_rng(15)
    x = rng.uniform(0, 3, 200)
    y = 2 * x + rng.normal(0, 1, 200)
    pred = _oof_linear(x, y)
    fid = _folds(200, 5)
    for key in ("glm", "ridge", "huber", "rf", "xgb_reg"):
        row = mv.assess_regression(key, y, pred, fid, "out-of-fold rows", 0.8, 0.78,
                                   x.reshape(-1, 1), y)
        assert [k for k, _ in mv.REGRESSION_CHECKS] == list(row)
        assert all(c.status in mv.STATUSES and c.reason for c in row.values())
    assert mv.assess_regression("glm", y, pred, fid, "out-of-fold rows", 0.8, 0.78,
                                x.reshape(-1, 1), y)["influence"].status != mv.NOT_APPLICABLE
    assert mv.assess_regression("rf", y, pred, fid, "out-of-fold rows", 0.8, 0.78)["influence"].status \
        == mv.NOT_APPLICABLE


def test_every_classification_check_has_a_cell_and_none_is_silent():
    y, p = _scenario(400, 0, 1)
    fid = _folds(400, 5)
    for key in ("logreg", "rf", "svc"):
        row = mv.assess_classification(key, y, p, fid, "out-of-fold rows", 0.8, 0.79,
                                       y_train=y, n_columns=4,
                                       X_train=np.column_stack([np.log(p / (1 - p))]))
        assert [k for k, _ in mv.CLASSIFICATION_CHECKS] == list(row)
        assert all(c.status in mv.STATUSES and c.reason for c in row.values())
    missing = mv.assess_classification("logreg", None, None, None, "out-of-fold rows", None, None)
    assert {c.status for c in missing.values()} == {mv.NOT_COMPUTED}


def test_models_without_warnings_lists_only_clean_rows():
    clean = {"pattern": mv.Check("pattern", mv.PASS, "", "r"),
             "influence": mv.Check("influence", mv.NOT_APPLICABLE, "", "r")}
    warned = {"pattern": mv.Check("pattern", mv.WARN, "", "r")}
    assert mv.models_without_warnings({"glm": clean, "rf": warned}) == ["glm"]
    assert mv.warned_checks(warned) == ["pattern"]
