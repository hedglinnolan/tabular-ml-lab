"""The clustering statistics the app computes itself match base R.

Expected values are printed by tests/r/clustering_reference.R (R 4.6.0,
``Rscript --vanilla``), which writes each definition out in base R:

* seed stability: mean and minimum pairwise adjusted Rand index, with the ARI
  written from ``table()`` and ``choose()`` (Hubert & Arabie 1985, the
  definition ``mclust::adjustedRandIndex`` implements);
* the shuffled-baseline p-value, ``(1 + #{null >= observed}) / (1 + m)``;
* cluster-outcome association: ``kruskal.test``, eta-squared from
  ``summary(aov())``, ``chisq.test`` and Cramer's V on a 3x3 table.

The 2x2 Cramer's V is pinned on fix/cramers-v-uses-the-uncorrected-chi-square,
which changes it. Tolerance 1e-12: every quantity is closed-form arithmetic, so
the only differences are summation order. feature_dominance rounds its score to
three places, so that one is compared to R's value rounded the same way.
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import ml.clustering as clus  # noqa: E402

TOL = 1e-12

LABELINGS = [
    [0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2],
    [1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2],
    [2, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0, 0, 0, 2, 1, 1, 1, 1, 1, 1],
    [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2],
    [0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2],
    [1, 1, 1, 0, 0, 0, 0, 1, 1, 2, 2, 2, 2, 2, 0, 0, 0, 2, 2, 1],
    [0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2],
    [2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 0, 0],
]
R_MEAN_ARI = 0.54155248540521628
R_MIN_ARI = 0.0074441687344913333

R_PERMUTATION_P = 0.44444444444444442
R_NULL_MEAN = 0.22625000000000001
R_EXCESS = 0.013749999999999984

CLUSTERS = [0] * 5 + [1] * 5 + [2] * 5
Y_NUMERIC = [3.1, 2.8, 3.5, 2.9, 3.3, 4.0, 3.9, 4.4, 3.5, 4.1, 5.2, 4.8, 3.9, 5.5, 5.0]
R_KW_H = 10.753405017921143
R_KW_P = 0.0046230412605306765
R_ETA_SQ = 0.77691587535107665

TABLE_3X3 = [[12, 5, 3], [4, 10, 6], [2, 5, 13]]
R_3X3_P = 0.00078057536728364798
R_3X3_V = 0.39806983804301976


class _Fixed:
    """Stands in for the k-means estimator: returns a fixed labeling."""

    def __init__(self, labels):
        self.labels = np.asarray(labels)

    def fit_predict(self, X):
        return self.labels


def test_seed_stability_mean_and_min_ari_match_r(monkeypatch):
    monkeypatch.setattr(clus, "_estimator",
                        lambda k, n_rows, n_init, seed: _Fixed(LABELINGS[seed - clus.SEED]))
    fn = getattr(clus.seed_stability, "__wrapped__", clus.seed_stability)
    out = fn(np.zeros((20, 2)), 3, n_seeds=10)
    assert out["mean_ari"] == pytest.approx(R_MEAN_ARI, abs=TOL)
    assert out["min_ari"] == pytest.approx(R_MIN_ARI, abs=TOL)


def test_the_shuffled_baseline_p_value_matches_r(monkeypatch):
    scores = iter([0.24, 0.21, 0.25, 0.19, 0.24, 0.22, 0.27, 0.20, 0.23])
    monkeypatch.setattr(clus, "_silhouette", lambda *a, **k: next(scores))
    fn = getattr(clus.sweep_k, "__wrapped__", clus.sweep_k)
    X = np.random.RandomState(11).normal(size=(40, 2))
    row = fn(X, (2,), null_reps=8)["table"][0]
    assert row["p_value"] == pytest.approx(R_PERMUTATION_P, abs=TOL)
    assert row["null_silhouette"] == pytest.approx(R_NULL_MEAN, abs=TOL)
    assert row["excess"] == pytest.approx(R_EXCESS, abs=TOL)


def _association(frame_target, labels, task_type):
    fn = getattr(clus.target_association, "__wrapped__", clus.target_association)
    df = pd.DataFrame({"y": frame_target})
    return fn(df, np.asarray(labels), np.arange(len(df)), "y", task_type, data_id="r-ref")


def test_numeric_outcome_kruskal_and_eta_squared_match_r():
    out = _association(Y_NUMERIC, CLUSTERS, "regression")
    assert out["effect_name"] == "eta-squared"
    assert out["effect"] == pytest.approx(R_ETA_SQ, abs=TOL)
    assert out["p_value"] == pytest.approx(R_KW_P, rel=1e-9)


def test_kruskal_statistic_matches_r():
    """target_association reports only p; the H it comes from is scipy's kruskal."""
    from scipy.stats import kruskal
    groups = [np.array(Y_NUMERIC[i:i + 5]) for i in (0, 5, 10)]
    assert kruskal(*groups).statistic == pytest.approx(R_KW_H, abs=TOL)


def test_class_outcome_three_by_three_matches_r():
    labels, target = [], []
    for c, row in enumerate(TABLE_3X3):
        for t, k in enumerate(row):
            labels += [c] * k
            target += [t] * k
    out = _association(target, labels, "classification")
    assert out["effect_name"] == "Cramer's V"
    assert out["effect"] == pytest.approx(R_3X3_V, abs=TOL)
    assert out["p_value"] == pytest.approx(R_3X3_P, rel=1e-9)


def test_feature_dominance_correlation_ratio_is_eta_squared():
    fn = getattr(clus.feature_dominance, "__wrapped__", clus.feature_dominance)
    df = pd.DataFrame({"v": Y_NUMERIC})
    out = fn(df, np.asarray(CLUSTERS), np.arange(len(df)), ["v"], data_id="r-ref")
    row = out["table"][0]
    assert row["Measure"] == "correlation ratio"
    assert row["Explained by split"] == round(R_ETA_SQ, 3)
