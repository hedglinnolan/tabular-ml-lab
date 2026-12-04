"""The stability-selection screen: the subsamples, the per-subsample selections
and the frequencies match an independent base-R computation, for a numeric
outcome (lasso), a two-class outcome (L1-penalized logistic regression) and a
three-class outcome (L1-penalized multinomial logistic regression).

tests/r/stability_selection_reference.R (R 4.6.0, ``Rscript --vanilla``) reads
the app's 100 half-subsamples from tests/r/fixtures/stability_subsamples.csv
and refits each with its own solver at the app's penalty, alpha = 0.01 on the
mean-loss scale for every outcome (for the logistic fits, scikit-learn's
C = 1 / (alpha * n) = 1 / (0.01 * 30)):

* numeric outcome, coordinate-descent lasso: selections 95, 55, 52, 62, 40 of
  100, so features 1 and 4 clear 0.6;
* two-class outcome, L1 logistic: 99, 96, 89, 89, 96 of 100, with the 31
  unselected (subsample, feature) cells listed below;
* three-class outcome, L1 multinomial (a feature is selected when any class's
  coefficient is non-zero): 100, 100, 100, 99, 98, with 3 unselected cells.

Each logistic solution in R is certified by its KKT conditions (largest
violation 1.1e-14). scikit-learn's saga stops short of those optima
(coefficients off by up to 0.0035 with two classes and 0.026 with three) and
selects the same features on every subsample.

What this does NOT establish: that the screen controls false selections. The
app fixes the penalty and the threshold, where Meinshausen & Buhlmann (2010)
and stabs::stabsel tune the penalty per subsample and derive the threshold
from a PFER bound; no R package computes the app's procedure.

Selections are counts out of 100, so they are compared exactly.
"""
import csv
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

NAMES = ["x1", "x2", "x3", "x4", "x5"]
R_COUNTS = [95, 55, 52, 62, 40]
R_KEPT = ["x1", "x4"]

# (subsample, feature), 1-based, as the R script prints them.
R_CLASS = {
    "two-class": {
        "counts": [99, 96, 89, 89, 96],
        "unselected": [(2, 1), (2, 3), (3, 4), (10, 3), (10, 4), (13, 2), (17, 4), (18, 5),
                       (20, 3), (20, 4), (23, 3), (26, 4), (29, 3), (36, 4), (45, 5), (46, 4),
                       (51, 4), (53, 3), (53, 5), (54, 3), (57, 2), (59, 5), (65, 3), (67, 4),
                       (79, 3), (80, 2), (80, 4), (90, 3), (95, 2), (96, 4), (99, 3)],
    },
    "three-class": {
        "counts": [100, 100, 100, 99, 98],
        "unselected": [(40, 5), (55, 4), (66, 5)],
    },
}


def _frac(v):
    return v - np.floor(v)


I = np.arange(60, dtype=float)
G = [0.6180339887498949, 0.7548776662466927, 0.5698402909980532,
     0.4142135623730951, 0.3247179572447460]
X = np.column_stack([_frac(I * gk + 0.1 * (k + 1)) for k, gk in enumerate(G)])
U = _frac(I * 0.8191725133961645 + 0.6)
SIGNAL = 3 * (X[:, 0] - 0.5) - 2 * (X[:, 1] - 0.5) + 0.5 * (X[:, 2] - 0.5)


def _outcome(kind):
    if kind == "numeric":
        return 0.2 * (0.4 * X[:, 0] - 0.25 * X[:, 1] + 0.05 * X[:, 2]) + 0.2 * 0.3 * (U - 0.5) * 3
    if kind == "two-class":
        return (U < 1 / (1 + np.exp(-SIGNAL))).astype(int)
    t = SIGNAL + 2 * (U - 0.5)
    return np.where(t < -0.4, 0, np.where(t < 0.4, 1, 2))


def _fixture_subsamples():
    path = os.path.join(ROOT, "tests", "r", "fixtures", "stability_subsamples.csv")
    with open(path, encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))[1:]
    return np.array(rows, dtype=int)


def _run_recording(monkeypatch, kind="numeric"):
    import sklearn.linear_model as sklm
    from ml.feature_selection import stability_selection

    fits = []
    base = sklm.Lasso if kind == "numeric" else sklm.LogisticRegression

    class Recording(base):
        def fit(self, A, b, *args, **kwargs):
            out = super().fit(A, b, *args, **kwargs)
            fits.append((np.array(A, copy=True), np.atleast_2d(np.abs(self.coef_) > 1e-10)))
            return out

    monkeypatch.setattr(sklm, base.__name__, Recording)
    task = "regression" if kind == "numeric" else "classification"
    return stability_selection(X, _outcome(kind), NAMES, task_type=task), fits


@pytest.mark.parametrize("kind", ["numeric", "two-class", "three-class"])
def test_the_app_fits_exactly_the_fixture_subsamples(monkeypatch, kind):
    from sklearn.preprocessing import StandardScaler

    _, fits = _run_recording(monkeypatch, kind)
    Z = StandardScaler().fit_transform(X)
    sub = _fixture_subsamples()
    assert len(fits) == len(sub) == 100
    for (X_sub, _), rows in zip(fits, sub):
        np.testing.assert_array_equal(X_sub, Z[rows])


def test_numeric_outcome_counts_and_kept_features_match_r(monkeypatch):
    res, fits = _run_recording(monkeypatch)
    counts = np.sum([sel[0] for _, sel in fits], axis=0)
    assert counts.tolist() == R_COUNTS
    assert [res.scores[n] for n in NAMES] == [c / 100 for c in R_COUNTS]
    assert res.selected_features == R_KEPT
    assert res.details["n_fits_succeeded"] == 100


@pytest.mark.parametrize("kind", ["two-class", "three-class"])
def test_class_outcome_selections_match_r(monkeypatch, kind):
    res, fits = _run_recording(monkeypatch, kind)
    sel = np.array([s.any(axis=0) for _, s in fits])        # any class's coefficient
    ref = R_CLASS[kind]
    assert sel.sum(axis=0).tolist() == ref["counts"]
    assert [(int(k) + 1, int(j) + 1) for k, j in np.argwhere(~sel)] == ref["unselected"]
    assert [res.scores[n] for n in NAMES] == [c / 100 for c in ref["counts"]]
    assert res.selected_features == NAMES
    assert res.details["n_fits_succeeded"] == 100
