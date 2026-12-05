"""The k-sample parametric test is Welch's ANOVA, and the app calls it that.

`scipy.stats.f_oneway` is the classic one-way ANOVA, which pools the group
variances. The owner chose Welch's ANOVA (statsmodels `anova_oneway`,
`use_var="unequal"`), which does not assume equal variances. Kruskal–Wallis,
the non-parametric choice, is unchanged.

ORACLE. Base R 4.6.0, Rscript --vanilla, 2026-12-02:
    oneway.test(v ~ g, var.equal = FALSE)   # Welch's ANOVA
    oneway.test(v ~ g, var.equal = TRUE)    # classic, for contrast
on the three groups below, which differ in size (8, 15, 12) and spread (SD
about 0.2, 2.0 and 0.4). Welch: F = 40.88, p = 8.7e-08; classic: F = 1.93,
p = 0.16. Tolerance: 1e-9 absolute on F and the dfs, 1e-9 relative on p.
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

G1 = [5.1, 4.9, 5.3, 5.0, 5.2, 4.8, 5.1, 5.0]
G2 = [6.5, 3.2, 8.9, 4.4, 7.7, 2.9, 9.4, 5.8, 6.1, 3.7, 8.2, 4.9, 7.3, 5.5, 6.8]
G3 = [5.9, 6.4, 5.6, 6.8, 6.1, 5.7, 6.5, 6.2, 5.8, 6.6, 6.0, 6.3]

R_WELCH = {"F": 40.8822176541563, "df1": 2.0, "df2": 19.9783956311361,
           "p": 8.67370102026269e-08}
R_CLASSIC_P = 0.161715928510011


def _groups():
    return [np.array(G1), np.array(G2), np.array(G3)]


def test_welch_anova_matches_base_r():
    from ml.stats_tests import welch_anova
    F, df1, df2, p = welch_anova(_groups())
    assert F == pytest.approx(R_WELCH["F"], abs=1e-9)
    assert df1 == pytest.approx(R_WELCH["df1"], abs=1e-9)
    assert df2 == pytest.approx(R_WELCH["df2"], abs=1e-9)
    assert p == pytest.approx(R_WELCH["p"], rel=1e-9)


def test_the_hypothesis_page_test_is_welchs_anova():
    from ml.stats_tests import K_SAMPLE_ANOVA, k_sample_location_test
    stat, p, name = k_sample_location_test(_groups(), parametric=True)
    assert name == K_SAMPLE_ANOVA == "Welch's ANOVA"
    assert stat == pytest.approx(R_WELCH["F"], abs=1e-9)
    assert p == pytest.approx(R_WELCH["p"], rel=1e-9)
    assert abs(p - R_CLASSIC_P) > 0.1, "the classic ANOVA would be p = 0.16 here"


def test_table_one_uses_welchs_anova_and_names_it():
    from ml.stats_tests import K_SAMPLE_ANOVA
    from ml.table_one import Table1Config, generate_table1
    df = pd.DataFrame({
        "value": G1 + G2 + G3,
        "group": ["a"] * len(G1) + ["b"] * len(G2) + ["c"] * len(G3),
    })
    _, meta = generate_table1(df, Table1Config(
        grouping_var="group", continuous_vars=["value"], categorical_vars=[],
        show_pvalues=True, pvalue_correction="fdr_bh"))
    assert meta["tests_used"]["value"] == K_SAMPLE_ANOVA
    assert meta["raw_p_values"]["value"] == pytest.approx(R_WELCH["p"], rel=1e-9)


@pytest.mark.parametrize("bad", [[5.0], [5.0, 5.0, 5.0]])
def test_a_group_with_no_variance_estimate_is_undefined_not_a_number(bad):
    """Welch weights each group by n / s²: one value or no spread has no s²."""
    from ml.stats_tests import K_SAMPLE_ANOVA, k_sample_location_test
    stat, p, name = k_sample_location_test([np.array(bad), np.array(G2), np.array(G3)],
                                           parametric=True)
    assert np.isnan(stat) and np.isnan(p)
    assert name.startswith(K_SAMPLE_ANOVA) and "undefined" in name


def test_kruskal_wallis_is_unchanged():
    from scipy.stats import kruskal
    from ml.stats_tests import k_sample_location_test
    stat, p, name = k_sample_location_test(_groups(), parametric=False)
    ref = kruskal(G1, G2, G3)
    assert name == "Kruskal–Wallis"
    assert (stat, p) == pytest.approx((ref.statistic, ref.pvalue))


def _source(*parts):
    with open(os.path.join(ROOT, *parts), encoding="utf-8") as fh:
        return fh.read()


def test_no_surface_offers_an_unnamed_classic_anova():
    page = _source("pages", "09_Hypothesis_Testing.py")
    assert "K_SAMPLE_ANOVA" in page
    assert 'parametric_name="ANOVA"' not in page
    assert "<strong>ANOVA</strong>" not in page
    assert "f_oneway(" not in _source("ml", "stats_tests.py")
    table_src = _source("ml", "table_one.py")
    assert "f_oneway(" not in table_src and 'test_name = "ANOVA"' not in table_src
