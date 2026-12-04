"""Stability selection: the subsamples, the per-subsample selections and the
frequencies match an independent base-R computation.

tests/r/stability_selection_reference.R (R 4.6.0, ``Rscript --vanilla``) reads
the app's 100 half-subsamples from tests/r/fixtures/stability_subsamples.csv,
fits each with its own coordinate-descent lasso at the app's fixed penalty
(alpha = 0.01 on standardized features), and counts the selections:
95, 55, 52, 62, 40 of 100, so features 1 and 4 clear 0.6.

What this does NOT establish: that the procedure controls false selections.
The app fixes the penalty and the threshold, where Meinshausen & Buhlmann
(2010) and stabs::stabsel tune the penalty per subsample and derive the
threshold from a PFER bound; no R package computes the app's procedure.

Frequencies are counts out of 100, so they are compared exactly.
"""
import csv
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

R_COUNTS = [95, 55, 52, 62, 40]
R_KEPT = ["x1", "x4"]
NAMES = ["x1", "x2", "x3", "x4", "x5"]


def _data():
    i = np.arange(60, dtype=float)
    g = [0.6180339887498949, 0.7548776662466927, 0.5698402909980532,
         0.4142135623730951, 0.3247179572447460]
    X = np.column_stack([(i * gk + 0.1 * (k + 1)) - np.floor(i * gk + 0.1 * (k + 1))
                         for k, gk in enumerate(g)])
    e = (i * 0.8191725133961645 + 0.6) - np.floor(i * 0.8191725133961645 + 0.6) - 0.5
    y = 0.2 * (0.4 * X[:, 0] - 0.25 * X[:, 1] + 0.05 * X[:, 2]) + 0.2 * 0.3 * e * 3
    return X, y


def _fixture_subsamples():
    path = os.path.join(ROOT, "tests", "r", "fixtures", "stability_subsamples.csv")
    with open(path, encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))[1:]
    return np.array(rows, dtype=int)


def _run_recording(monkeypatch):
    import sklearn.linear_model as sklm
    from ml.feature_selection import stability_selection

    fits = []

    class Recording(sklm.Lasso):
        def fit(self, X, y, *args, **kwargs):
            out = super().fit(X, y, *args, **kwargs)
            fits.append((np.array(X, copy=True), np.abs(self.coef_) > 1e-10))
            return out

    monkeypatch.setattr(sklm, "Lasso", Recording)
    X, y = _data()
    return stability_selection(X, y, NAMES, task_type="regression"), fits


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
