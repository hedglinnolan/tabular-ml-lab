"""Univariate screening runs when the outcome's classes are written as text.

Feature Selection passes the outcome column as it is stored. An outcome coded
"yes"/"no" (or "low"/"mid"/"high") reached `np.isnan`, which cannot read text,
so ticking Univariate Screening on such a target only ever printed "could not
run: ufunc 'isnan' not supported for the input types". The same rows coded as
numbers must give the same answer whichever way the labels are written.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def _rows(n_classes):
    rng = np.random.RandomState(7)
    n = 120
    g = rng.randint(0, n_classes, n)
    x = rng.normal(size=n) + 1.2 * (g == 1)
    z = rng.normal(size=n)
    return np.column_stack([x, z]), g


@pytest.mark.parametrize("n_classes,labels", [(2, ["no", "yes"]), (3, ["low", "mid", "high"])])
def test_text_labels_screen_like_their_numeric_codes(n_classes, labels):
    from ml.feature_selection import univariate_screening

    X, g = _rows(n_classes)
    as_text = np.array([labels[k] for k in g], dtype=object)
    by_text = univariate_screening(X, as_text, ["x", "z"], task_type="classification")
    by_code = univariate_screening(X, g.astype(float), ["x", "z"], task_type="classification")

    assert by_text.details["test_names"] == by_code.details["test_names"]
    assert "failed" not in by_text.details["test_names"].values()
    for f in ("x", "z"):
        assert by_text.details["raw_p_values"][f] == pytest.approx(by_code.details["raw_p_values"][f])
        assert by_text.scores[f] == pytest.approx(by_code.scores[f])
    assert by_text.selected_features == by_code.selected_features == ["x"]


def test_missing_values_in_a_feature_still_drop_only_those_rows():
    from ml.feature_selection import univariate_screening

    X, g = _rows(2)
    X[:5, 0] = np.nan
    as_text = np.array(["no", "yes"], dtype=object)[g]
    by_text = univariate_screening(X, as_text, ["x", "z"], task_type="classification")
    by_code = univariate_screening(X, g.astype(float), ["x", "z"], task_type="classification")
    assert by_text.details["raw_p_values"]["x"] == pytest.approx(by_code.details["raw_p_values"]["x"])
