"""The report's CV table shows the metric the models were ranked on.

The report printed "Mean CV Accuracy" and fold-by-fold differences in accuracy,
while the primary model was ranked on cross-validated AUC. The table now reads
each model's fold scores on the ranking metric (AUC for classification, RMSE for
regression), so the number beside the choice is the one the choice was made on.
"""
from __future__ import annotations

import os
import sys

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from ml.eval import cv_fold_differences, cv_results_on_metric  # noqa: E402


def _results():
    return {
        "glm": {"cv_results": {"scores": [0.60, 0.62, 0.64], "mean": 0.62, "std": 0.02,
                               "metric": "Accuracy", "folds": 3,
                               "fold_metrics": {"AUC": [0.70, 0.66, 0.68],
                                                "Accuracy": [0.60, 0.62, 0.64]}}},
        "logreg": {"cv_results": {"scores": [0.61, 0.63, 0.65], "mean": 0.63, "std": 0.02,
                                  "metric": "Accuracy", "folds": 3,
                                  "fold_metrics": {"AUC": [0.69, 0.67, 0.66],
                                                   "Accuracy": [0.61, 0.63, 0.65]}}},
    }


def test_the_scores_become_the_ranking_metric():
    view = cv_results_on_metric(_results(), "AUC")
    cv = view["glm"]["cv_results"]
    assert cv["metric"] == "AUC"
    assert np.isclose(cv["mean"], 0.68)
    assert np.isclose(cv["std"], np.std([0.70, 0.66, 0.68], ddof=1))
    diffs = cv_fold_differences(["glm", "logreg"], view)
    assert diffs[("glm", "logreg")]["metric"] == "AUC"
    assert np.allclose(diffs[("glm", "logreg")]["fold_deltas"], [0.01, -0.01, 0.02])


def test_a_model_without_the_fold_metric_is_left_alone():
    res = {"nn": {"cv_results": {"scores": [1.0, 1.1], "metric": "RMSE"}}}
    assert cv_results_on_metric(res, "RMSE")["nn"] is res["nn"]


def test_the_report_builds_its_cv_table_from_the_ranked_view():
    with open(os.path.join(PROJECT_ROOT, "pages", "10_Report_Export.py"), encoding="utf-8") as fh:
        src = fh.read()
    start = src.index("# Cross-Validation Results")
    block = src[start:src.index("### Fold-by-fold differences", start)]
    assert "model_results = _cv_on_metric(model_results, _ranked_metric)" in block
