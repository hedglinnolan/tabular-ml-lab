"""The hypothesis tests the app runs match base R.

Expected values are printed by tests/r/hypothesis_tests_reference.R (R 4.6.0,
``Rscript --vanilla``): kruskal.test (tie-corrected), chisq.test (Yates'
correction on a 2x2 table, its default; none applies to a 2x3 table),
fisher.test's p-value, and shapiro.test.

Not pinned here: the Fisher estimate, which main reports as the sample odds
ratio ad/bc and fix/wilcoxon-and-fisher-follow-r changes to R's conditional
MLE (pinned there against the same script), and the Wilcoxon signed-rank test,
whose R convention the owner has yet to choose.

Tolerances: 1e-12 absolute on statistics; 1e-9 relative on p-values (tail
probabilities from different implementations of the same distribution
functions); Shapiro-Wilk 1e-9 (both sides run Royston's AS R94).
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ml.stats_tests import (  # noqa: E402
    categorical_association_test,
    k_sample_location_test,
    normality_check,
)

TOL = 1e-12

KW_GROUPS = [np.array([2.1, 3.4, 2.8, 3.4, 1.9, 2.5]),
             np.array([3.9, 4.4, 3.4, 5.0, 4.1]),
             np.array([2.8, 3.1, 2.2, 2.5, 3.0, 2.9, 3.6])]
R_KW = (9.3600454927557681, 0.009278802825508926)

T22 = np.array([[18, 7], [9, 16]])
R_CHI_YATES = (5.1529790660225441, 0.023206526406763055)
T23 = np.array([[12, 9, 4], [6, 10, 14]])
R_CHI_23 = (7.2132553606237817, 0.02714322833930443)

R_FISHER_P = {
    ((3, 1), (1, 3)): 0.4857142857142856,
    ((8, 2), (1, 5)): 0.034965034965034968,
    ((5, 0), (2, 6)): 0.020979020979020987,
    ((12, 5), (4, 14)): 0.0067095484515806644,
}

SW_X = np.array([4.2, 5.1, 3.9, 6.3, 5.5, 4.8, 7.9, 5.0, 4.4, 6.1, 5.7, 9.8, 4.6, 5.2, 6.8])
R_SW = (0.87603965111886573, 0.041426785846966699)


def test_kruskal_wallis_matches_r():
    stat, p, name = k_sample_location_test(KW_GROUPS, parametric=False)
    assert name == "Kruskal–Wallis"
    assert stat == pytest.approx(R_KW[0], abs=TOL)
    assert p == pytest.approx(R_KW[1], rel=1e-9)


def test_chi_square_on_a_two_by_two_table_is_yates_corrected_as_in_r():
    stat, p, name = categorical_association_test(T22, use_fisher=False)
    assert stat == pytest.approx(R_CHI_YATES[0], abs=TOL)
    assert p == pytest.approx(R_CHI_YATES[1], rel=1e-9)


def test_chi_square_on_a_larger_table_matches_r():
    stat, p, name = categorical_association_test(T23, use_fisher=False)
    assert stat == pytest.approx(R_CHI_23[0], abs=TOL)
    assert p == pytest.approx(R_CHI_23[1], rel=1e-9)


@pytest.mark.parametrize("table", list(R_FISHER_P))
def test_fisher_p_value_matches_r(table):
    _, p, name = categorical_association_test(np.array(table), use_fisher=True)
    assert "Fisher" in name
    assert p == pytest.approx(R_FISHER_P[table], rel=1e-9)


def test_shapiro_wilk_matches_r():
    stat, p, _ = normality_check(SW_X)
    assert stat == pytest.approx(R_SW[0], abs=1e-9)
    assert p == pytest.approx(R_SW[1], rel=1e-9)
