"""The spread of a permutation importance is the sample SD across repeats.

scikit-learn's `importances_std` divides by R, the number of repeats. Every
other SD the app reports is a sample SD (denominator R - 1), as R's `sd()` is,
so the Explainability page now reports `sd()` of scikit-learn's `importances`
for each feature. With the default 10 repeats the old value was sqrt(9/10),
about 5% too small.
"""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def test_the_sd_has_denominator_r_minus_one():
    from ml.regime import permutation_importance_sd
    imp = np.array([[0.10, 0.12, 0.08, 0.11], [0.0, 0.0, 0.0, 0.0], [0.30, 0.20, 0.25, 0.35]])
    np.testing.assert_allclose(permutation_importance_sd(imp), np.std(imp, axis=1, ddof=1))
    # R: sd(c(0.10, 0.12, 0.08, 0.11)) = 0.017078251276599329
    assert permutation_importance_sd(imp)[0] == pytest.approx(0.017078251276599329, abs=1e-15)
    assert np.isnan(permutation_importance_sd(np.array([[0.1], [0.2]]))).all()


def test_the_page_stores_the_sample_sd_of_the_repeats():
    from tests.test_the_test_set_stays_sealed_everywhere import (_clf_study, _explain_app,
                                                                  _run_explain)
    at = _run_explain(_explain_app(_clf_study()))
    assert not at.exception
    for name, rec in at.session_state["permutation_importance"].items():
        imp = np.asarray(rec["importances"])
        assert imp.shape[1] == 10
        np.testing.assert_allclose(rec["importances_std"], np.std(imp, axis=1, ddof=1))
        moving = np.std(imp, axis=1) > 0
        assert moving.any()
        assert not np.allclose(np.asarray(rec["importances_std"])[moving],
                               np.std(imp, axis=1, ddof=0)[moving]), name
