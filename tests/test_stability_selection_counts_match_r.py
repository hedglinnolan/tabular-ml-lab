"""Stability selection: the subsamples, the per-subsample selections and the
frequencies match an independent base-R computation, for a numeric outcome
(lasso) and a two-class outcome (L1-penalized logistic regression).

tests/r/stability_selection_reference.R (R 4.6.0, ``Rscript --vanilla``) reads
the app's 100 half-subsamples from tests/r/fixtures/stability_subsamples.csv
and refits each with its own solver at the app's fixed penalty:

* numeric outcome: a coordinate-descent lasso at alpha = 0.01 on standardized
  features. Selections 95, 55, 52, 62, 40 of 100, so features 1 and 4 clear 0.6.
* two-class outcome, unrelated to the features by construction: an
  L1-penalized logistic regression (IRLS with coordinate descent) at
  scikit-learn's C = 100, i.e. lambda = 1 / (n C) = 1 / 3000 on the mean log
  loss, each solution certified by its KKT conditions (largest violation
  8.6e-15). Selections 100, 99, 100, 100, 100: the one coefficient that is
  exactly zero is feature 2 on the 4th subsample, so every feature is kept.
  scikit-learn's saga stops short of these optima (coefficients off by up to
  about 4e-4; the smallest selected coefficient is 8.8e-5 and saga is within
  2.1e-5 of it), and selects the same features on every subsample.

What this does NOT establish: that the procedure controls false selections.
The app fixes the penalty and the threshold, where Meinshausen & Buhlmann
(2010) and stabs::stabsel tune the penalty per subsample and derive the
threshold from a PFER bound; no R package computes the app's procedure. At
C = 100 the logistic penalty is so light that features unrelated to the
outcome are selected in at least 99 of 100 subsamples.

Selections are counts out of 100, so they are compared exactly.
"""
import csv
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

R_COUNTS = [95, 55, 52, 62, 40]
R_KEPT = ["x1", "x4"]
R_COUNTS_CLASS = [100, 99, 100, 100, 100]
R_UNSELECTED_CLASS = [(3, 1)]           # (subsample, feature), 0-based: 4th subsample, x2
NAMES = ["x1", "x2", "x3", "x4", "x5"]


def _frac(v):
    return v - np.floor(v)


def _data():
    i = np.arange(60, dtype=float)
    g = [0.6180339887498949, 0.7548776662466927, 0.5698402909980532,
         0.4142135623730951, 0.3247179572447460]
    X = np.column_stack([_frac(i * gk + 0.1 * (k + 1)) for k, gk in enumerate(g)])
    e = _frac(i * 0.8191725133961645 + 0.6) - 0.5
    y = 0.2 * (0.4 * X[:, 0] - 0.25 * X[:, 1] + 0.05 * X[:, 2]) + 0.2 * 0.3 * e * 3
    return X, y


def _class_outcome():
    i = np.arange(60, dtype=float)
    return (_frac(i * 0.8191725133961645 + 0.6) < 0.5).astype(int)


def _fixture_subsamples():
    path = os.path.join(ROOT, "tests", "r", "fixtures", "stability_subsamples.csv")
    with open(path, encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))[1:]
    return np.array(rows, dtype=int)


def _run_recording(monkeypatch, task_type="regression"):
    import sklearn.linear_model as sklm
    from ml.feature_selection import stability_selection

    fits = []
    base = sklm.Lasso if task_type == "regression" else sklm.LogisticRegression

    class Recording(base):
        def fit(self, X, y, *args, **kwargs):
            out = super().fit(X, y, *args, **kwargs)
            fits.append((np.array(X, copy=True), np.abs(self.coef_.ravel()) > 1e-10))
            return out

    monkeypatch.setattr(sklm, base.__name__, Recording)
    X, y = _data()
    if task_type != "regression":
        y = _class_outcome()
    return stability_selection(X, y, NAMES, task_type=task_type), fits


def test_the_app_fits_exactly_the_fixture_subsamples(monkeypatch):
    from sklearn.preprocessing import StandardScaler

    _, fits = _run_recording(monkeypatch)
    X, _ = _data()
    Z = StandardScaler().fit_transform(X)
    sub = _fixture_subsamples()
    assert len(fits) == len(sub) == 100
    for (X_sub, _), rows in zip(fits, sub):
        np.testing.assert_array_equal(X_sub, Z[rows])


def test_selection_counts_and_kept_features_match_r(monkeypatch):
    res, fits = _run_recording(monkeypatch)
    counts = np.sum([sel for _, sel in fits], axis=0)
    assert counts.tolist() == R_COUNTS
    assert [res.scores[n] for n in NAMES] == [c / 100 for c in R_COUNTS]
    assert res.selected_features == R_KEPT
    assert res.details["n_fits_succeeded"] == 100


def test_the_class_path_fits_the_same_subsamples(monkeypatch):
    from sklearn.preprocessing import StandardScaler

    _, fits = _run_recording(monkeypatch, "classification")
    Z = StandardScaler().fit_transform(_data()[0])
    sub = _fixture_subsamples()
    assert len(fits) == len(sub) == 100
    for (X_sub, _), rows in zip(fits, sub):
        np.testing.assert_array_equal(X_sub, Z[rows])


def test_class_outcome_selections_match_r(monkeypatch):
    res, fits = _run_recording(monkeypatch, "classification")
    sel = np.array([s for _, s in fits])
    assert sel.sum(axis=0).tolist() == R_COUNTS_CLASS
    assert [tuple(int(v) for v in cell) for cell in np.argwhere(~sel)] == R_UNSELECTED_CLASS
    assert [res.scores[n] for n in NAMES] == [c / 100 for c in R_COUNTS_CLASS]
    assert res.selected_features == NAMES
    assert res.details["n_fits_succeeded"] == 100
