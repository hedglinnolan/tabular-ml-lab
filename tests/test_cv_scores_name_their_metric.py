"""Cross-validation scores say which metric they are, and regression reports RMSE.

Regression CV used to score with negated MSE and print it under "Mean Score",
beside a test-set table in RMSE. It now scores each fold's RMSE on that fold's
held-out rows and reports their mean: **the mean of the per-fold RMSE**, not
the square root of the mean MSE (the two differ; by Jensen's inequality the
mean of square roots is the smaller). Classification CV is accuracy, named.

The expected per-fold values are derived independently: the same KFold
(5 folds, shuffled, seed 42), a LinearRegression fitted on each training part,
and sqrt(mean(residual^2)) on each held-out part.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _regression_data():
    rng = np.random.RandomState(7)
    X = pd.DataFrame(rng.normal(size=(120, 3)), columns=["a", "b", "c"])
    y = 3 * X["a"] - 2 * X["b"] + rng.normal(scale=2.0, size=120)
    return X, y


def test_regression_cv_scores_are_per_fold_rmse():
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import KFold
    from ml.eval import perform_cross_validation

    X, y = _regression_data()
    res = perform_cross_validation(LinearRegression(), X, y, cv_folds=5, task_type="regression")

    expected = []
    for tr, te in KFold(n_splits=5, shuffle=True, random_state=42).split(X):
        m = LinearRegression().fit(X.iloc[tr], y.iloc[tr])
        r = y.iloc[te].to_numpy() - m.predict(X.iloc[te])
        expected.append(np.sqrt(np.mean(r ** 2)))
    expected = np.array(expected)

    np.testing.assert_allclose(res["scores"], expected, rtol=1e-12)
    assert res["mean"] == pytest.approx(expected.mean(), rel=1e-12)
    # and it is not the square root of the mean MSE
    assert res["mean"] != pytest.approx(np.sqrt(np.mean(expected ** 2)), rel=1e-9)
    assert res["metric"] == "RMSE"
    assert "mean of the per-fold RMSE" in res["metric_definition"]


def test_classification_cv_is_named_accuracy():
    from sklearn.linear_model import LogisticRegression
    from ml.eval import perform_cross_validation

    rng = np.random.RandomState(3)
    X = pd.DataFrame(rng.normal(size=(100, 2)), columns=["a", "b"])
    y = (X["a"] + rng.normal(size=100) > 0).astype(int)
    res = perform_cross_validation(LogisticRegression(), X, y, cv_folds=5,
                                   task_type="classification")
    assert res["metric"] == "Accuracy"
    assert "accuracy" in res["metric_definition"].lower()


def test_the_train_page_names_the_metric_in_table_and_plot():
    # The cross-validation table and fold plot are built in
    # utils/train_results_ui.py since the Train & Compare redesign.
    src = ((ROOT / "pages" / "06_Train_and_Compare.py").read_text(encoding="utf-8")
           + (ROOT / "utils" / "train_results_ui.py").read_text(encoding="utf-8"))
    assert "'Mean Score'" not in src
    assert "'Std Score'" not in src
    assert 'yaxis_title="Score"' not in src
    assert "cv_metric_definition(primary)" in src


def test_the_definition_names_the_per_fold_mean():
    from ml.eval import cv_metric_definition
    assert "not the square root of the mean MSE" in cv_metric_definition("RMSE")
    assert "per-fold AUC" in cv_metric_definition("AUC")


def test_the_export_names_the_metric():
    src = (ROOT / "pages" / "10_Report_Export.py").read_text(encoding="utf-8")
    assert "| Model | Mean Score |" not in src
    assert "metric_definition" in src
