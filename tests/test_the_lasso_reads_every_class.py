"""LASSO Path reads every class's coefficients for an outcome with three or more classes.

A multinomial fit has one row of coefficients per class. `lasso_path_selection`
used to flatten the rows and pair the result with the predictor names, which
kept only the first class's row: a predictor that separates only the other
classes was never selected. It now keeps a predictor when any class's
coefficient is non-zero (the rule stability selection uses) and scores it by
its largest absolute coefficient across classes.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ml.feature_selection import lasso_path_selection  # noqa: E402

NAMES = ["a", "b", "n1", "n2"]


@pytest.fixture(scope="module")
def three_classes():
    rng = np.random.RandomState(0)
    n = 240
    a = rng.normal(size=n)          # separates class 0 from the rest
    b = rng.normal(size=n)          # separates class 1 from class 2, and nothing else
    noise = rng.normal(size=(n, 2))
    y = np.where(a < -0.3, 0, np.where(b < 0, 1, 2))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return lasso_path_selection(np.column_stack([a, b, noise]), y, NAMES,
                                    task_type="classification")


def test_a_predictor_that_separates_only_the_later_classes_is_kept(three_classes):
    by_class = three_classes.details["coefficients_by_class"]
    # The first class's row has no coefficient for b: the old rule, which read
    # only that row, would have dropped it.
    assert by_class["0"]["b"] == 0.0
    assert by_class["1"]["b"] != 0.0 and by_class["2"]["b"] != 0.0
    assert "b" in three_classes.selected_features
    assert "a" in three_classes.selected_features


def test_a_predictor_is_kept_when_any_class_uses_it(three_classes):
    by_class = three_classes.details["coefficients_by_class"]
    for f in NAMES:
        used = any(abs(by_class[k][f]) > 1e-10 for k in by_class)
        assert (f in three_classes.selected_features) == used, f


def test_the_score_is_the_largest_absolute_coefficient_across_classes(three_classes):
    by_class = three_classes.details["coefficients_by_class"]
    for f in NAMES:
        largest = max(abs(by_class[k][f]) for k in by_class)
        assert three_classes.scores[f] == pytest.approx(largest, rel=1e-12)
        assert abs(three_classes.details["coefficients"][f]) == pytest.approx(largest, rel=1e-12)
    assert three_classes.details["score_label"] == "Largest |standardized coefficient| across classes"
    assert "any class's coefficient is non-zero" in three_classes.description


def test_two_classes_read_their_one_row():
    rng = np.random.RandomState(1)
    X = rng.normal(size=(200, 3))
    y = (X[:, 0] + 0.2 * rng.normal(size=200) > 0).astype(int)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = lasso_path_selection(X, y, ["x0", "x1", "x2"], task_type="classification")
    assert "coefficients_by_class" not in r.details
    assert r.details["score_label"] == "|Standardized coefficient|"
    assert "x0" in r.selected_features
    for f, c in r.details["coefficients"].items():
        assert (f in r.selected_features) == (abs(c) > 1e-10)


def test_the_page_labels_the_score_column_from_the_result():
    src = (ROOT / "pages" / "04_Feature_Selection.py").read_text(encoding="utf-8")
    assert 'result.details.get("score_label")' in src
