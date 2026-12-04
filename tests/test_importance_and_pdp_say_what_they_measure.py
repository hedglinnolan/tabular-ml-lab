"""Permutation importance names its metric; the PDP states its grid.

Permutation importance ran with `scoring=None`, i.e. the estimator's own
`score`: R² for a regressor, accuracy for a classifier. Nothing on the page or
in the Methods said which. The scoring is now passed explicitly (same numbers
for scikit-learn estimators, checked below) and named.

The partial dependence grid spans each feature's 5th to 95th percentile
(scikit-learn's default `percentiles=(0.05, 0.95)`), which the page never
said; the range is now passed explicitly and stated.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def test_the_named_scoring_is_what_the_estimator_score_computed():
    from sklearn.inspection import permutation_importance
    from sklearn.linear_model import LinearRegression, LogisticRegression
    from ml.regime import permutation_scoring

    rng = np.random.RandomState(0)
    X = rng.normal(size=(150, 3))
    y_reg = X[:, 0] * 2 + rng.normal(size=150)
    y_cls = (X[:, 1] + rng.normal(size=150) > 0).astype(int)
    for task, est, y in (("regression", LinearRegression(), y_reg),
                         ("classification", LogisticRegression(), y_cls)):
        est.fit(X, y)
        scoring, label = permutation_scoring(task)
        default = permutation_importance(est, X, y, n_repeats=5, random_state=42)
        named = permutation_importance(est, X, y, n_repeats=5, random_state=42, scoring=scoring)
        np.testing.assert_array_equal(default.importances_mean, named.importances_mean)
    assert permutation_scoring("regression") == ("r2", "R²")
    assert permutation_scoring("classification") == ("accuracy", "accuracy")


def test_the_page_passes_and_shows_both():
    src = (ROOT / "pages" / "07_Explainability.py").read_text(encoding="utf-8")
    pi_call = src[src.index("pi = permutation_importance("):][:400]
    assert "scoring=" in pi_call
    assert "Decrease in {" in src                        # the importance axis names its metric
    assert src.count("percentiles=(0.05, 0.95)") >= 2    # 1-D and 2-D calls
    assert "5th to 95th percentile" in src


@pytest.mark.parametrize("task,metric", [("regression", "R²"), ("classification", "accuracy")])
def test_the_methods_section_names_the_metric_and_the_grid(task, metric):
    from ml.publication import generate_methods_section

    text = generate_methods_section(
        data_config={"feature_cols": ["a"], "target_col": "y"},
        preprocessing_config={}, model_configs={"rf": {}}, split_config={},
        n_total=100, n_train=70, n_val=0, n_test=30,
        feature_names=["a"], target_name="y", task_type=task,
        metrics_used=["Accuracy"] if task == "classification" else ["RMSE"],
        explainability_methods=["permutation_importance", "partial_dependence"],
    )
    assert f"decrease in {metric}" in text, text[-900:]
    assert "5th to 95th percentile" in text, text[-900:]
