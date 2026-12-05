"""Performance is decided by cross-validation, or by the validation set — never the test set.

Owner decisions D5 and D16, and the tie rule. The fixtures here put a test-set
ranking in `metrics` that disagrees with the cross-validated one, so any code
path that read it would change the answer.
"""
from __future__ import annotations

import numpy as np
import pytest

from ml import unseen_performance as up


def _cv(folds, n=100, primary="RMSE", task="regression"):
    """A cv_results dict with the fields the page stores, fold values given."""
    k = len(folds)
    fid = np.repeat(np.arange(k), n // k)
    y = np.linspace(0, 1, len(fid))
    if task == "regression":
        fm = {"RMSE": list(folds), "MAE": [f * 0.8 for f in folds], "R2": [0.5] * k}
        pred = y + 0.1
        proba = None
    else:
        fm = {"AUC": list(folds), "F1": [0.5] * k, "Accuracy": [0.7] * k}
        y = (np.arange(len(fid)) % 2).astype(int)
        proba = np.column_stack([1 - (0.3 + 0.4 * y), 0.3 + 0.4 * y])
        pred = y
    return {"scores": np.asarray(folds) ** 2, "mean": float(np.mean(folds)), "std": 0.0,
            "folds": k, "strategy": "standard", "fold_failures": None,
            "fold_metrics": fm, "primary": primary,
            "oof": {"pred": pred, "proba": proba, "fold_id": fid, "y": y,
                    "classes": np.unique(y)}}


def _results():
    # Cross-validation ranks GLM first; the TEST metrics rank RF first.
    return {
        "rf": {"metrics": {"RMSE": 1.0}, "cv_results": _cv([4.4, 4.6, 4.5, 4.7, 4.3])},
        "glm": {"metrics": {"RMSE": 9.0}, "cv_results": _cv([4.0, 4.1, 3.9, 4.2, 4.0])},
        "knn_reg": {"metrics": {"RMSE": 5.0}, "cv_results": _cv([5.0, 5.2, 5.1, 4.9, 5.3])},
    }


def test_the_ranking_is_cross_validated_and_ignores_test_metrics():
    res = _results()
    basis = up.basis_for(res, use_cv=True)
    assert basis.kind == up.CV and basis.label == "5-fold cross-validation"
    rows = up.performance_rows(res, "regression", basis)
    assert [r["model"] for r in up.ranked(rows, "regression")] == ["glm", "rf", "knn_reg"]
    assert up.best_models(rows, "regression") == ["glm"]
    glm = next(r for r in rows if r["model"] == "glm")
    assert glm["primary"] == pytest.approx(4.04)
    assert glm["sd"] == pytest.approx(np.std([4.0, 4.1, 3.9, 4.2, 4.0], ddof=1))
    assert (glm["fold_min"], glm["fold_max"]) == (3.9, 4.2)


def test_a_tie_at_the_printed_precision_is_reported_as_a_tie():
    res = {
        "ridge": {"cv_results": _cv([4.0001, 4.0, 4.0, 4.0, 4.0])},
        "lasso": {"cv_results": _cv([4.0, 4.0, 4.0, 4.0, 4.0002])},
        "rf": {"cv_results": _cv([4.5] * 5)},
    }
    rows = up.performance_rows(res, "regression", up.basis_for(res, use_cv=True))
    assert up.fmt_metric("RMSE", rows[0]["primary"]) == up.fmt_metric("RMSE", rows[1]["primary"])
    assert sorted(up.best_models(rows, "regression")) == ["lasso", "ridge"]


def test_auc_ranks_highest_first_and_differences_keep_their_direction():
    res = {
        "logreg": {"cv_results": _cv([0.80, 0.82, 0.81, 0.79, 0.83], primary="AUC", task="classification")},
        "rf": {"cv_results": _cv([0.78, 0.80, 0.82, 0.77, 0.79], primary="AUC", task="classification")},
    }
    rows = up.performance_rows(res, "classification", up.basis_for(res, use_cv=True))
    assert up.best_models(rows, "classification") == ["logreg"]
    diff = up.differences_from_best(rows, "classification", "logreg")["rf"]
    assert diff["mean"] < 0
    assert diff["best_better"] == 4           # logreg higher in 4 of 5 folds (tie in fold 3 is not "better")
    rmse = up.differences_from_best(up.performance_rows(_results(), "regression",
                                                        up.basis_for(_results(), True)),
                                    "regression", "glm")["rf"]
    assert rmse["mean"] > 0 and rmse["best_better"] == 5


def test_without_cross_validation_the_validation_set_decides_and_is_named():
    rng = np.random.default_rng(0)
    y = rng.normal(size=120)
    res = {
        "glm": {"metrics": {"RMSE": 99.0}, "cv_results": None, "y_val": y,
                "y_val_pred": y + rng.normal(0, 0.5, 120)},
        "rf": {"metrics": {"RMSE": 0.01}, "cv_results": None, "y_val": y,
               "y_val_pred": y + rng.normal(0, 1.0, 120)},
    }
    basis = up.basis_for(res, use_cv=False)
    assert basis.kind == up.VALIDATION and basis.label == "validation set (n=120)"
    rows = up.performance_rows(res, "regression", basis)
    assert up.best_models(rows, "regression") == ["glm"]
    assert all(r["sd"] is None and r["fold_values"] is None for r in rows)


def test_the_validation_gap_interval_covers_a_planted_gap():
    rng = np.random.default_rng(1)
    y = rng.normal(size=2000)
    a = y + rng.normal(0, 1.0, 2000)          # RMSE about 1.0
    b = y + rng.normal(0, 1.5, 2000)          # RMSE about 1.5
    gi = up.validation_gap_interval(y, a, b, "regression")
    assert gi["lower"] < gi["gap"] < gi["upper"]
    assert gi["lower"] > 0                    # b is clearly worse
    assert gi["gap"] == pytest.approx(0.5, abs=0.1)


def test_the_coach_view_carries_unseen_rows_not_test_rows():
    view = up.unseen_view(_results(), "regression", up.basis_for(_results(), True))
    assert view["rf"]["metrics"]["RMSE"] == pytest.approx(4.5)      # CV mean, not the test 1.0
    assert len(view["glm"]["y_test"]) == 100                         # the out-of-fold rows


def test_a_model_without_cross_validation_says_so_instead_of_vanishing():
    res = dict(_results())
    res["nn"] = {"metrics": {}, "cv_results": None}
    rows = up.performance_rows(res, "regression", up.basis_for(res, True))
    nn = next(r for r in rows if r["model"] == "nn")
    assert nn["primary"] is None and nn["missing"] == "not cross-validated"
    assert up.ranked(rows, "regression")[-1]["model"] == "nn"
