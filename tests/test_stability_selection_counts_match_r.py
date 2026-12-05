"""Stability selection matches an independent base-R computation, subsample by subsample.

tests/r/stability_selection_reference.R (R 4.6.0, ``Rscript --vanilla``) takes
the app's 100 half-subsamples from tests/r/fixtures/stability_subsamples.csv,
standardizes the 20 features on each half, follows the lasso path until q = 3
variables have entered (cutoff 0.75, PFER 1, as stabs' stabsel_parameters
derives them: q = floor(sqrt(1 * 0.5 * 20)) = 3, bound 0.9), and applies stabs'
conservative rule: at most q variables may ever have entered, and variables
entering together enter only if together they stay within q.

* numeric outcome: R's own LARS with the lasso step (the exact path); the app
  uses scikit-learn's lars_path;
* two classes and three classes: R's coordinate-descent L1 logistic and
  multinomial fits on the grid lambda_max * 10^(-k/50), certified by their KKT
  conditions (largest violation 1.6e-14); the app solves the same problems with
  its own active-set Newton solver.

Every subsample's selected set is pinned (a bitmask, feature j counting
2^(j-1)), so the two implementations agree on all 300 subsamples, not only on
the counts. Sets are compared exactly.
"""
import csv
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import ml.feature_selection as fs  # noqa: E402

PRIMES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71]
NAMES = [f"x{k + 1}" for k in range(20)]

R_PARAMETERS = [  # (p, cutoff, q, PFER) given -> (q, cutoff, bound)
    (dict(p=20, cutoff=0.75, pfer=1.0), (3, 0.75, 0.90000000000000002)),
    (dict(p=50, cutoff=0.75, pfer=1.0), (5, 0.75, 1.0)),
    (dict(p=10, cutoff=0.9, pfer=2.0), (4, 0.90000000000000002, 2.0)),
    (dict(p=20, q=4, pfer=1.0), (4, 0.90000000000000002, 1.0)),
    (dict(p=20, cutoff=0.8, q=3), (3, 0.80000000000000004, 0.74999999999999989)),
]

R_MASKS = {
    "numeric": [
        7, 35, 515, 7, 515, 131, 515, 131, 515, 131075, 34817, 7, 131075, 131, 131075, 7,
        16387, 7, 7, 11, 262147, 262147, 131075, 515, 69, 262147, 131075, 7, 7, 131, 33281,
        262147, 131, 7, 32773, 262147, 133, 262147, 515, 515, 131, 262147, 131, 517, 7,
        8195, 515, 262147, 19, 7, 7, 7, 131, 7, 7, 262147, 515, 7, 67, 262147, 7, 262147,
        131075, 7, 2051, 262147, 131, 11, 515, 262147, 515, 262147, 32771, 131, 515, 262147,
        7, 7, 131077, 131, 262149, 11, 515, 131, 262147, 515, 262147, 7, 7, 4225, 7, 32771,
        7, 7, 262147, 262147, 259, 262273, 11, 515,
    ],
    "two-class": [
        2051, 259, 7, 2054, 7, 2051, 16387, 7, 7, 515, 259, 1030, 6, 65539, 7, 259, 7, 7, 7,
        515, 7, 259, 3, 7, 262147, 524545, 4102, 7, 7, 515, 1027, 7, 65539, 7, 259, 259,
        259, 7, 7, 7, 262147, 259, 1027, 259, 7, 262145, 2051, 259, 7, 16387, 7, 262, 7, 7,
        7, 2051, 16387, 262150, 262147, 3, 7, 7, 7, 259, 1027, 262, 67, 7, 7, 131, 259, 7,
        4101, 7, 259, 2051, 7, 4099, 259, 515, 7, 1027, 259, 7, 1027, 259, 131, 7, 7, 261,
        7, 259, 262, 16387, 1027, 3, 7, 131075, 7, 259,
    ],
    "three-class": [
        2051, 4099, 515, 2051, 19, 16387, 7, 7, 7, 2051, 2051, 7, 7, 2051, 2051, 7, 7, 7, 7,
        2051, 7, 67, 2051, 517, 67, 2051, 7, 7, 7, 515, 3, 7, 32771, 7, 2051, 2051, 2051,
        513, 7, 515, 2051, 515, 2051, 7, 7, 7, 3, 3, 515, 7, 7, 7, 2051, 515, 7, 2051,
        32771, 7, 2051, 19, 7, 7, 7, 7, 2051, 261, 7, 7, 7, 16387, 2051, 7, 7, 515, 515, 67,
        7, 3, 7, 515, 262147, 259, 2051, 7, 2051, 515, 7, 7, 7, 524293, 2051, 7, 3, 7, 2051,
        7, 7, 524291, 2053, 2051,
    ],
}
R_COUNTS = {
    "numeric": [100, 90, 31, 4, 1, 1, 2, 15, 1, 17, 0, 2, 1, 1, 1, 5, 0, 7, 21, 0],
    "two-class": [92, 96, 48, 0, 0, 0, 1, 2, 23, 4, 7, 6, 3, 0, 4, 0, 2, 1, 5, 1],
    "three-class": [100, 95, 47, 0, 2, 0, 3, 0, 2, 12, 0, 25, 1, 0, 2, 2, 0, 0, 1, 2],
}
R_STABLE = {"numeric": ["x1", "x2"], "two-class": ["x1", "x2"], "three-class": ["x1", "x2"]}


def _frac(v):
    return v - np.floor(v)


I = np.arange(60, dtype=float)
X = np.column_stack([_frac(I * np.sqrt(pr) + 0.1 * (k + 1)) for k, pr in enumerate(PRIMES)])
U = _frac(I * 0.8191725133961645 + 0.6)
S = 3 * (X[:, 0] - 0.5) - 2.5 * (X[:, 1] - 0.5) + 2 * (X[:, 2] - 0.5)


def _outcome(kind):
    if kind == "numeric":
        return S + 4 * (U - 0.5), "regression"
    if kind == "two-class":
        return (U < 1 / (1 + np.exp(-4 * S))).astype(int), "classification"
    t = S + (U - 0.5)
    return np.where(t < -0.3, 0, np.where(t < 0.3, 1, 2)), "classification"


def _fixture_subsamples():
    path = os.path.join(ROOT, "tests", "r", "fixtures", "stability_subsamples.csv")
    with open(path, encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))[1:]
    return np.array(rows, dtype=int)


def _run(monkeypatch, kind):
    seen = []
    real = fs._subsample_selection

    def recording(X_sub, y_sub, q, task_type):
        chosen = real(X_sub, y_sub, q, task_type)
        seen.append((X_sub.copy(), chosen))
        return chosen

    monkeypatch.setattr(fs, "_subsample_selection", recording)
    y, task = _outcome(kind)
    return fs.stability_selection(X, y, NAMES, task_type=task), seen


@pytest.mark.parametrize("given,expected", R_PARAMETERS)
def test_parameters_are_stabs_parameters(given, expected):
    got = fs.stability_parameters(**given)
    assert got["q"] == expected[0]
    assert got["cutoff"] == pytest.approx(expected[1], abs=1e-15)
    assert got["pfer_bound"] == pytest.approx(expected[2], abs=1e-15)


def test_the_app_fits_exactly_the_fixture_subsamples(monkeypatch):
    _, seen = _run(monkeypatch, "numeric")
    sub = _fixture_subsamples()
    assert len(seen) == len(sub) == 100
    for (X_sub, _), rows in zip(seen, sub):
        np.testing.assert_array_equal(X_sub, X[rows])


@pytest.mark.parametrize("kind", ["numeric", "two-class", "three-class"])
def test_every_subsample_selects_what_r_selects(monkeypatch, kind):
    res, seen = _run(monkeypatch, kind)
    masks = [sum(2 ** j for j in chosen) for _, chosen in seen]
    assert masks == R_MASKS[kind]
    assert [round(res.scores[nm] * 100) for nm in NAMES] == R_COUNTS[kind]
    assert res.selected_features == R_STABLE[kind]
    assert res.details["q"] == 3
    assert res.details["pfer_bound"] == pytest.approx(0.9, abs=1e-15)
