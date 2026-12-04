"""The two-sample t-test is Welch's, and the app calls it that.

`scipy.stats.ttest_ind` defaults to `equal_var=True`, Student's pooled-variance
test; R's `t.test` defaults to Welch's. The owner chose Welch's, which does not
assume the two groups share a variance.

ORACLE. The expected values are base R 4.6.0's, printed by
    x <- c(10.1, 9.8, ...); y <- c(14.2, 6.1, ...)     # the vectors below
    t.test(x, y)                       # Welch: the default
    t.test(x, y, var.equal = TRUE)     # Student, for contrast
run with Rscript --vanilla on 2026-12-02. The groups differ in size (12 vs 30)
and in spread (SD about 0.3 vs 5), so the two tests disagree: Welch p = 0.016,
Student p = 0.115. Tolerance: 1e-9 absolute on t and df, 1e-9 relative on p —
R printed 15 significant digits.
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

X = [10.1, 9.8, 10.4, 10.0, 9.7, 10.3, 10.2, 9.9, 10.5, 10.1, 9.6, 10.0]
Y = [14.2, 6.1, 19.8, 11.5, 3.9, 16.7, 12.3, 8.8, 21.4, 9.5, 13.9, 5.2, 17.6, 10.4,
     15.1, 7.3, 18.9, 12.8, 4.6, 14.7, 11.1, 20.3, 8.1, 13.4, 6.8, 16.2, 9.9, 15.8,
     12.0, 10.7]

R_WELCH = {"t": -2.55628238850144, "df": 29.4713353450409, "p": 0.0159853896895993}
R_STUDENT = {"t": -1.61029704841151, "df": 40.0, "p": 0.115197552185458}


def test_welch_matches_base_r():
    from ml.stats_tests import welch_t_test
    t, df, p = welch_t_test(np.array(X), np.array(Y))
    assert t == pytest.approx(R_WELCH["t"], abs=1e-9)
    assert df == pytest.approx(R_WELCH["df"], abs=1e-9)
    assert p == pytest.approx(R_WELCH["p"], rel=1e-9)


def test_the_hypothesis_page_test_is_welchs():
    from ml.stats_tests import TWO_SAMPLE_T_TEST, two_sample_location_test
    stat, p, name = two_sample_location_test(np.array(X), np.array(Y), parametric=True)
    assert name == TWO_SAMPLE_T_TEST == "Welch's t-test"
    assert stat == pytest.approx(R_WELCH["t"], abs=1e-9)
    assert p == pytest.approx(R_WELCH["p"], rel=1e-9)
    # Not Student's: the construction makes the two disagree.
    assert abs(p - R_STUDENT["p"]) > 0.05


def test_table_one_uses_welchs_test_and_names_it():
    from ml.stats_tests import TWO_SAMPLE_T_TEST
    from ml.table_one import Table1Config, generate_table1
    df = pd.DataFrame({
        "value": X + Y,
        "group": ["a"] * len(X) + ["b"] * len(Y),
    })
    _, meta = generate_table1(df, Table1Config(
        grouping_var="group", continuous_vars=["value"], categorical_vars=[],
        show_pvalues=True, pvalue_correction="fdr_bh"))
    assert meta["normality"] is not None
    assert meta["tests_used"]["value"] == TWO_SAMPLE_T_TEST
    assert meta["raw_p_values"]["value"] == pytest.approx(R_WELCH["p"], rel=1e-9)


#: R 4.6.0's wilcox.test(x, y) on the vectors above, printed by Rscript --vanilla
#: on 2026-12-04: "Wilcoxon rank sum exact test" (the data have ties, so the
#: exact distribution is conditional on them).
R_RANK_SUM = {"W": 118.0, "p": 0.085590432764107}


def test_the_nonparametric_branch_is_not_welch():
    """Guard the other way: the rank-based choice is still the rank-sum test.

    The non-parametric branch is the Wilcoxon rank-sum (Mann-Whitney) test as
    R 4.6.0 computes it (fix/wilcoxon-tests-match-r-4-6), not anything Welch's.
    """
    from ml.stats_tests import two_sample_location_test
    stat, p, name = two_sample_location_test(np.array(X), np.array(Y), parametric=False)
    assert name.startswith("Wilcoxon rank-sum (Mann-Whitney)")
    assert "Welch" not in name
    assert stat == pytest.approx(R_RANK_SUM["W"], abs=1e-12)
    assert p == pytest.approx(R_RANK_SUM["p"], rel=1e-12)


def _source(*parts):
    with open(os.path.join(ROOT, *parts), encoding="utf-8") as fh:
        return fh.read()


def test_no_surface_offers_an_unnamed_or_student_t_test():
    """The page reads the name from `ml.stats_tests`; no bare label is left."""
    page = _source("pages", "09_Hypothesis_Testing.py")
    assert "TWO_SAMPLE_T_TEST" in page
    assert 'parametric_name="t-test"' not in page
    assert 'checkbox_label="Use parametric test (t-test)"' not in page
    assert "<strong>t-test</strong>" not in page
    stats_src = _source("ml", "stats_tests.py")
    table_src = _source("ml", "table_one.py")
    assert '"t-test (ind.)"' not in stats_src
    assert 'test_name = "t-test"' not in table_src
    theory = _source("pages", "11_Theory_Reference.py")
    assert "**Student's t-test** compares" not in theory
