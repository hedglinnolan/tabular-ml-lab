"""The Wilcoxon signed-rank and Fisher exact tests follow R's conventions.

WILCOXON (owner decision). Zero differences are dropped; the exact null
distribution is used when n < 50 and there are no ties or zeros; otherwise
the normal approximation with tie correction and continuity correction. The
statistic is R's V, the sum of the positive ranks. The test name says which
applied. This is the default of R 4.0-4.5. R 4.6.0 changed it ("wilcox.test()
can now perform exact (conditional) inference in case of ties", NEWS 4.6.0),
so for the tie and zero cases the R 4.6.0 call that reproduces the rule is
`wilcox.test(d, exact = FALSE, correct = TRUE)`; the others use the default.

    d1 <- x - y  (R's depression data, n = 9):      V = 40,   p = 0.0390625 (exact)
    sin(1:49) + 0.1 * (1:49) - 2:                   V = 824,  p = 0.0350051690241102 (exact)
    sin(1:60) + 0.1 * (1:60) - 2:                   V = 1429, p = 0.000156713042790635 (normal, cc)
    c(1,2,2,3,-1,4,5,5,-2,6), exact = FALSE:        V = 49.5, p = 0.0278018301200724
    c(0,1.5,2.1,-0.3,0,3.2,1.1,2.7,-0.8,1.9), exact = FALSE: V = 33, p = 0.0423152749057141

FISHER. The p-value is unchanged (it already equaled R's). The estimate is
now R's conditional maximum-likelihood odds ratio with its 95% CI, not the
sample odds ratio ad/bc. `fisher.test` finds these by `uniroot` at its
default tolerance; the same roots found to 1e-13 in base R from the
noncentral hypergeometric distribution are the exact oracle:

    [[3,1],[1,3]]: MLE 6.40831965819967, CI 0.211735595446579-626.243530588814
                   (fisher.test prints 6.40830886700579, 0.211732915305503-621.933750545416842)
    [[8,2],[1,5]]: MLE 15.465819716921,  CI 1.00884920794769-1059.6394950863
                   (fisher.test prints 15.4696874628869, 1.00884938039662-1049.79144613175481)
    [[5,0],[2,6]]: MLE Inf, CI 1.21098826259752-Inf (fisher.test)
"""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

EXACT = ("Wilcoxon signed-rank (exact)")
NORMAL = ("Wilcoxon signed-rank (normal approximation with continuity correction)")

CASES = [
    (np.array([1.83, 0.50, 1.62, 2.48, 1.68, 1.88, 1.55, 3.06, 1.30])
     - np.array([0.878, 0.647, 0.598, 2.05, 1.06, 1.29, 1.06, 3.14, 1.29]),
     40.0, 0.0390625, EXACT),
    (np.sin(np.arange(1, 50)) + 0.1 * np.arange(1, 50) - 2, 824.0, 0.0350051690241102, EXACT),
    (np.sin(np.arange(1, 61)) + 0.1 * np.arange(1, 61) - 2, 1429.0, 0.000156713042790635, NORMAL),
    (np.array([1, 2, 2, 3, -1, 4, 5, 5, -2, 6], float), 49.5, 0.0278018301200724, NORMAL),
    (np.array([0, 1.5, 2.1, -0.3, 0, 3.2, 1.1, 2.7, -0.8, 1.9]), 33.0, 0.0423152749057141, NORMAL),
]


@pytest.mark.parametrize("d,v,p,name", CASES, ids=["exact-n9", "exact-n49", "normal-n60",
                                                   "ties", "zeros"])
def test_wilcoxon_signed_rank_matches_r(d, v, p, name):
    from ml.stats_tests import paired_location_test

    stat, pval, test_name = paired_location_test(d, parametric=False)
    assert stat == pytest.approx(v, abs=1e-9)
    assert pval == pytest.approx(p, rel=1e-9)
    assert test_name == name


TIGHT = {
    ((3, 1), (1, 3)): (6.40831965819967, 0.211735595446579, 626.243530588814),
    ((8, 2), (1, 5)): (15.465819716921, 1.00884920794769, 1059.6394950863),
}
FISHER_TEST_PRINTS = {
    ((3, 1), (1, 3)): (6.40830886700579, 0.211732915305503, 621.933750545416842, 0.485714285714286),
    ((8, 2), (1, 5)): (15.4696874628869, 1.00884938039662, 1049.79144613175481, 0.034965034965035),
}


@pytest.mark.parametrize("table", list(TIGHT))
def test_fisher_conditional_mle_and_ci_match_r(table):
    from ml.stats_tests import fisher_conditional_or

    est, lo, hi = fisher_conditional_or(np.array(table))
    t_est, t_lo, t_hi = TIGHT[table]
    assert est == pytest.approx(t_est, rel=1e-8)
    assert lo == pytest.approx(t_lo, rel=1e-8)
    assert hi == pytest.approx(t_hi, rel=1e-8)
    # and fisher.test's printed values, within its uniroot tolerance
    r_est, r_lo, r_hi, _ = FISHER_TEST_PRINTS[table]
    assert est == pytest.approx(r_est, rel=1e-3)
    assert lo == pytest.approx(r_lo, rel=1e-4)
    assert hi == pytest.approx(r_hi, rel=0.02)


def test_fisher_with_a_zero_cell_is_infinite_as_in_r():
    from ml.stats_tests import fisher_conditional_or

    est, lo, hi = fisher_conditional_or(np.array([[5, 0], [2, 6]]))
    assert np.isinf(est) and np.isinf(hi)
    assert lo == pytest.approx(1.21098826259752, rel=1e-4)


def test_the_association_test_reports_the_conditional_mle_and_r_p_value():
    from ml.stats_tests import categorical_association_test

    stat, p, name = categorical_association_test(np.array([[3, 1], [1, 3]]), use_fisher=True)
    assert stat == pytest.approx(6.40831965819967, rel=1e-8)   # not ad/bc = 9
    assert p == pytest.approx(0.485714285714286, rel=1e-9)
    assert "Fisher" in name


def test_the_hypothesis_page_labels_the_estimate():
    with open(os.path.join(ROOT, "pages", "09_Hypothesis_Testing.py"), encoding="utf-8") as fh:
        src = fh.read()
    assert "Odds ratio (conditional MLE)" in src
    assert "OR (conditional MLE) =" in src          # the Table 1 footnote
    assert "fisher_conditional_or" in src
