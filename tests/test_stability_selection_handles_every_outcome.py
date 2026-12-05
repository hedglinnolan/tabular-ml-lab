"""Stability selection with error control, for every outcome type.

Meinshausen & Bühlmann (2010) with the parameters of the R package stabs
(stabsel_parameters, sampling.type = "MB"): two of q, the cutoff and the PFER
are chosen and the third derived; each half-subsample selects the first q
variables on its lasso path; the stable set is every variable selected in at
least the cutoff share of the halves; the expected number of stable variables
unrelated to the outcome is at most q^2 / ((2 * cutoff - 1) * p).

The per-subsample numbers are pinned against base R in
tests/test_stability_selection_counts_match_r.py; these tests cover the rules.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import ml.feature_selection as fs  # noqa: E402
from ml.feature_selection import stability_selection  # noqa: E402


# ── parameters ─────────────────────────────────────────────────────────────

def test_defaults_are_cutoff_three_quarters_and_one_expected_false_selection():
    rng = np.random.RandomState(0)
    X = rng.normal(size=(80, 20))
    y = X[:, 0] + rng.normal(size=80)
    res = stability_selection(X, y, [f"f{j}" for j in range(20)], "regression")
    assert res.details["cutoff"] == 0.75
    assert res.details["pfer_requested"] == 1.0
    assert res.details["q"] == 3                      # floor(sqrt(1 * 0.5 * 20))
    assert res.details["pfer_bound"] == pytest.approx(0.9)
    assert res.details["false_selection_control"] is True


def test_two_of_three_are_required_and_checked():
    with pytest.raises(ValueError, match="exactly two"):
        fs.stability_parameters(20, cutoff=0.75, q=3, pfer=1.0)
    with pytest.raises(ValueError, match="between 0.5 and 1"):
        fs.stability_parameters(20, cutoff=0.4, pfer=1.0)
    with pytest.raises(ValueError, match="cannot exceed"):
        fs.stability_parameters(20, q=21, pfer=1.0)
    with pytest.raises(ValueError, match="greater than 0"):
        fs.stability_parameters(20, cutoff=0.75, pfer=0)


def test_too_few_features_for_the_bound_is_explained_not_run():
    # floor(sqrt(1 * 0.5 * 1)) = 0: no feature could be selected in a half.
    with pytest.raises(ValueError, match="q would be 0"):
        fs.stability_parameters(1, cutoff=0.75, pfer=1.0)


def test_the_bound_is_stated_in_words():
    assert fs.stability_bound_sentence(0.9) == (
        "On average, at most 0.9 of the selected features is expected to be unrelated "
        "to the outcome (Meinshausen-Bühlmann error bound).")
    assert "at most 2 of the selected features are expected" in fs.stability_bound_sentence(2.0)


# ── the path rule ──────────────────────────────────────────────────────────

def test_variables_entering_together_beyond_q_are_all_left_out():
    path = [frozenset(), frozenset({1}), frozenset({1, 2}), frozenset({1, 2, 3, 4})]
    assert fs._first_q_on_path(path, 3) == frozenset({1, 2})
    assert fs._first_q_on_path(path, 4) == frozenset({1, 2, 3, 4})


def test_a_variable_that_left_the_path_still_counts_toward_q():
    path = [frozenset({1}), frozenset({1, 2}), frozenset({2}), frozenset({2, 3})]
    assert fs._first_q_on_path(path, 2) == frozenset({2})
    assert fs._first_q_on_path(path, 3) == frozenset({2, 3})


# ── every outcome runs, and the result says what it controls ───────────────

@pytest.mark.parametrize("n_classes", [2, 3, 4])
def test_class_outcomes_run_and_find_the_related_feature(n_classes):
    rng = np.random.RandomState(n_classes)
    n = 240
    X = rng.normal(size=(n, 10))
    y = np.digitize(X[:, 0] + 0.5 * rng.normal(size=n),
                    np.quantile(X[:, 0], np.linspace(0, 1, n_classes + 1)[1:-1]))
    res = stability_selection(X, y, [f"f{j}" for j in range(10)], "classification",
                              n_bootstrap=20)
    assert res.details["n_fits_succeeded"] == 20
    assert "f0" in res.selected_features


def test_the_numeric_path_does_not_depend_on_the_outcome_units():
    rng = np.random.RandomState(5)
    X = rng.normal(size=(100, 12))
    y = X[:, 0] - 0.5 * X[:, 1] + rng.normal(size=100)
    names = [f"f{j}" for j in range(12)]
    a = stability_selection(X, y, names, "regression", n_bootstrap=30)
    b = stability_selection(X, y * 1000.0, names, "regression", n_bootstrap=30)
    assert a.scores == b.scores


def test_the_logistic_solver_reaches_its_optimum():
    rng = np.random.RandomState(6)
    Z = fs._standardize_subsample(rng.normal(size=(50, 6)))
    for K in (2, 3):
        y = rng.randint(0, K, size=50)
        Y = (y[:, None] == np.arange(K)[None, :]).astype(float)
        Yf = Y[:, [1]] if K == 2 else Y
        lam = 0.3 * float(np.max(np.abs(Z.T @ (Yf - Yf.mean(axis=0))) / 50))
        b0 = (np.log(Yf.mean(axis=0) / (1 - Yf.mean(axis=0))) if K == 2
              else np.log(Yf.mean(axis=0)) - np.log(Yf.mean(axis=0)[0]))
        B, b0, worst = fs._l1_logistic_solve(Z, Yf, K == 2, lam, np.zeros((6, Yf.shape[1])), b0)
        assert worst < 1e-10
        assert np.any(B != 0)


def test_the_result_states_q_the_cutoff_and_the_bound():
    rng = np.random.RandomState(7)
    X = rng.normal(size=(80, 20))
    y = X[:, 0] + rng.normal(size=80)
    res = stability_selection(X, y, [f"f{j}" for j in range(20)], "regression",
                              n_bootstrap=20)
    assert "the first 3 to enter the lasso path" in res.description
    assert "at least 75%" in res.description
    assert "at most 0.9 of the selected features is expected to be unrelated" in res.description
