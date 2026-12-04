"""Table 1: the SMD is tableone's, and Fisher's test is chosen by expected counts.

Expected values from base R 4.6.0 (script in the commit message's branch
notes; reproduced here):

    # continuous SMD, unweighted average of the two variances (tableone)
    abs(mean(g1) - mean(g2)) / sqrt((var(g1) + var(g2)) / 2)

    # categorical SMD, Yang & Dalton (2012): reference level dropped,
    # T = pA - pB, S_kk = (a_k(1-a_k) + b_k(1-b_k))/2, S_kl = -(a_k a_l + b_k b_l)/2
    sqrt(t(T) %*% solve(S) %*% T)

    chisq.test(m)$expected; fisher.test(m)$p.value; chisq.test(m)$p.value

Before the change the continuous SMD weighted the variances by n - 1
(1.438 here, not 1.413), categorical rows had no SMD, and Fisher's test was
chosen when the smallest OBSERVED count was below 5.
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ml.table_one import Table1Config, generate_table1  # noqa: E402

G1 = [5.1, 6.2, 5.8, 7.0, 6.6, 5.5]
G2 = [4.2, 5.0, 4.8, 5.9, 4.4, 5.3, 4.9, 5.6, 6.1, 4.7]
R_SMD_CONT = 1.41349895436829
R_SMD_CAT3 = 0.770380508492328   # A: 10, 5, 5; B: 6, 12, 2
R_SMD_CAT2 = 0.757033298610225   # A: 12, 8; B: 5, 15 (equals the binary formula)


def _cat_frame(counts_a, counts_b, levels):
    rows = []
    for g, counts in (("A", counts_a), ("B", counts_b)):
        for level, n in zip(levels, counts):
            rows += [{"g": g, "x": level}] * n
    return pd.DataFrame(rows)


# ── SMD ──────────────────────────────────────────────────────────────────

def test_continuous_smd_uses_the_unweighted_average_variance():
    from ml.table_one import _smd
    assert _smd(pd.Series(G1), pd.Series(G2)) == pytest.approx(R_SMD_CONT, abs=1e-12)


def test_continuous_smd_in_the_table():
    df = pd.DataFrame({"g": ["A"] * 6 + ["B"] * 10, "v": G1 + G2})
    table, _ = generate_table1(df, Table1Config(grouping_var="g", continuous_vars=["v"],
                                                show_pvalues=False, show_smd=True))
    assert table.iloc[0]["SMD"] == "1.413"


@pytest.mark.parametrize("counts_a,counts_b,levels,expected", [
    ((10, 5, 5), (6, 12, 2), ("a", "b", "c"), R_SMD_CAT3),
    ((12, 8), (5, 15), ("no", "yes"), R_SMD_CAT2),
])
def test_categorical_smd_is_yang_and_dalton(counts_a, counts_b, levels, expected):
    from ml.table_one import _smd_categorical

    df = _cat_frame(counts_a, counts_b, levels)
    got = _smd_categorical(df.loc[df.g == "A", "x"], df.loc[df.g == "B", "x"])
    assert got == pytest.approx(expected, abs=1e-12)


def test_categorical_smd_is_on_the_variable_row():
    df = _cat_frame((10, 5, 5), (6, 12, 2), ("a", "b", "c"))
    table, _ = generate_table1(df, Table1Config(grouping_var="g", categorical_vars=["x"],
                                                show_pvalues=False, show_smd=True))
    assert table.loc["x, n/observed (%)", "SMD"] == "0.770"


def test_categorical_smd_ignores_missing_values_like_tableone():
    from ml.table_one import _smd_categorical

    df = _cat_frame((10, 5, 5), (6, 12, 2), ("a", "b", "c"))
    a = pd.concat([df.loc[df.g == "A", "x"], pd.Series([np.nan] * 4)])
    assert _smd_categorical(a, df.loc[df.g == "B", "x"]) == pytest.approx(R_SMD_CAT3, abs=1e-12)


# ── Fisher by expected count ─────────────────────────────────────────────

def _two_by_two(m):
    """m[row][col], rows = x yes/no, cols = group A/B."""
    rows = []
    for x, (a, b) in zip(("yes", "no"), m):
        rows += [{"x": x, "g": "A"}] * a + [{"x": x, "g": "B"}] * b
    return pd.DataFrame(rows)


def test_fisher_when_an_expected_count_is_below_5_even_if_no_observed_count_is():
    # observed min 5, expected 1, 9, 9, 81
    df = _two_by_two([[5, 5], [5, 85]])
    _, meta = generate_table1(df, Table1Config(grouping_var="g", categorical_vars=["x"]))
    assert meta["tests_used"]["x"] == "Fisher's exact"
    assert meta["raw_p_values"]["x"] == pytest.approx(0.000671627748265049, rel=1e-9)


def test_chi_square_when_every_expected_count_is_5_or_more_even_if_an_observed_count_is_not():
    # observed min 4, expected 10, 10, 10, 10
    df = _two_by_two([[4, 16], [16, 4]])
    _, meta = generate_table1(df, Table1Config(grouping_var="g", categorical_vars=["x"]))
    assert meta["tests_used"]["x"] == "Chi-square"
    assert meta["raw_p_values"]["x"] == pytest.approx(0.000504218229449006, rel=1e-9)


def test_the_table_states_the_rule():
    df = _two_by_two([[5, 5], [5, 85]])
    _, meta = generate_table1(df, Table1Config(grouping_var="g", categorical_vars=["x"],
                                               show_smd=True))
    note = meta["test_rule_note"]
    assert "expected count below 5" in note
    assert "Yang and Dalton" in note


def test_both_pages_print_the_rule_beside_the_tests():
    root = os.path.join(os.path.dirname(__file__), "..", "pages")
    for page in ("02_EDA.py", "10_Report_Export.py"):
        src = open(os.path.join(root, page), encoding="utf-8").read()
        assert 'test_rule_note' in src, page
