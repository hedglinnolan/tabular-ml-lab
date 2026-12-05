"""Table 1 uses Fisher's exact test for any table with an expected count below 5.

The rule chose Fisher's test only for a 2x2 table; a 3x4 table with an
expected count of 1 still got the chi-square approximation. SciPy's
`fisher_exact` is exact only for 2x2 (larger tables get an unseeded Monte
Carlo estimate), so `ml/fisher_rxc.py` computes the r x c p-value exactly with
the network algorithm, as R's fisher.test, and falls back to R's simulated
p-value (fixed seed, B stated in the label) only for a table too large for it.

R numbers: base R 4.6.0, tests/r/fisher_rxc_reference.R, fisher.test(t)$p.value.
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ml.fisher_rxc import MC_REPLICATES, fisher_exact_rxc
from ml.table_one import (Table1Config, generate_table1, table1_test_notes,
                          table1_to_latex)

ROOT = os.path.join(os.path.dirname(__file__), "..")

T2X3 = [[3, 1, 6], [2, 7, 1]]
T3X3 = [[2, 0, 4], [1, 5, 1], [3, 2, 0]]
T2X4 = [[1, 4, 6, 2], [5, 1, 2, 7]]

R_FISHER = {
    "t2x3": (T2X3, 0.018099547511312056),
    "t3x3": (T3X3, 0.023535696329813782),
    "t2x4": (T2X4, 0.029883372113147216),
    "job4x4": (np.array([1, 2, 1, 0, 3, 3, 6, 1, 10, 10, 14, 9, 6, 7, 12, 11]).reshape(4, 4).T,
               0.78268493896569258),
    "t2x4_rare_n2000": ([[3, 160, 350, 487], [3, 140, 350, 507]], 0.61269753087021894),
    "t3x4_n250": ([[1, 2, 20, 30], [2, 1, 40, 35], [3, 4, 50, 62]], 0.73235222970738889),
    "t2x6_rare_n1000": ([[2, 4, 100, 120, 130, 144], [1, 6, 110, 115, 125, 143]],
                        0.92358841279419213),
    "t3x3_strong": ([[12, 1, 0], [2, 10, 1], [0, 3, 9]], 5.1738552591820422e-09),
}


@pytest.mark.parametrize("name", sorted(R_FISHER))
def test_the_r_by_c_p_value_is_rs_fisher_test(name):
    table, r_p = R_FISHER[name]
    res = fisher_exact_rxc(table)
    assert res.method == "exact"
    assert res.label == "Fisher's exact"
    assert abs(res.p_value - r_p) <= 1e-8
    # and the same transposed: the test does not care which margin is rows
    assert abs(fisher_exact_rxc(np.asarray(table).T).p_value - r_p) <= 1e-8


@pytest.mark.parametrize("table", [[[5, 5], [5, 85]], [[8, 2], [1, 5]], [[0, 7], [4, 3]]])
def test_a_2x2_table_gets_scipys_exact_answer(table):
    assert fisher_exact_rxc(table).p_value == pytest.approx(
        stats.fisher_exact(table)[1], abs=1e-12)


def _frame(table, var_levels=None, group_levels=None):
    """table[i][j] = count of variable level i in group j."""
    table = np.asarray(table)
    var_levels = var_levels or [f"v{i}" for i in range(table.shape[0])]
    group_levels = group_levels or [f"g{j}" for j in range(table.shape[1])]
    rows = []
    for i, lv in enumerate(var_levels):
        for j, g in enumerate(group_levels):
            rows += [{"x": lv, "g": g}] * int(table[i, j])
    return pd.DataFrame(rows)


@pytest.mark.parametrize("name", ["t2x3", "t3x3", "t2x4"])
def test_table_one_uses_fisher_for_a_table_larger_than_2x2(name):
    table, r_p = R_FISHER[name]
    _, meta = generate_table1(_frame(table), Table1Config(grouping_var="g",
                                                          categorical_vars=["x"]))
    assert meta["tests_used"]["x"] == "Fisher's exact"
    assert abs(meta["raw_p_values"]["x"] - r_p) <= 1e-8


def test_a_larger_table_with_every_expected_count_5_or_more_keeps_the_chi_square():
    table = [[20, 25, 30], [22, 18, 35]]
    _, meta = generate_table1(_frame(table), Table1Config(grouping_var="g",
                                                          categorical_vars=["x"]))
    assert meta["tests_used"]["x"] == "Chi-square"
    assert meta["raw_p_values"]["x"] == pytest.approx(
        stats.chi2_contingency(np.asarray(table))[1], rel=1e-12)


def test_the_rule_says_any_table_size():
    _, meta = generate_table1(_frame(T3X3), Table1Config(grouping_var="g",
                                                         categorical_vars=["x"]))
    note = meta["test_rule_note"]
    assert "any table with an expected count below 5" in note
    assert "2×2 table with any expected count" not in note
    assert "Monte Carlo" not in note, "no table here needed the simulated p-value"


def test_a_table_too_large_for_the_exact_algorithm_says_monte_carlo_and_b(monkeypatch):
    import ml.table_one as table_one

    real = table_one.fisher_exact_rxc
    monkeypatch.setattr(table_one, "fisher_exact_rxc",
                        lambda t: real(t, max_paths=0))
    _, meta = generate_table1(_frame(T3X3), Table1Config(grouping_var="g",
                                                         categorical_vars=["x"]))
    label = meta["tests_used"]["x"]
    assert label == f"Fisher's exact (Monte Carlo, B = {MC_REPLICATES:,})"
    assert f"B = {MC_REPLICATES:,}" in meta["test_rule_note"]
    assert "seed" in meta["test_rule_note"]
    # R's simulated p-value estimates the exact one ...
    assert meta["raw_p_values"]["x"] == pytest.approx(R_FISHER["t3x3"][1], abs=0.003)
    # ... and a fixed seed gives the same number every time.
    _, again = generate_table1(_frame(T3X3), Table1Config(grouping_var="g",
                                                          categorical_vars=["x"]))
    assert again["raw_p_values"]["x"] == meta["raw_p_values"]["x"]


def test_the_simulated_p_value_is_rs_estimator():
    res = fisher_exact_rxc(R_FISHER["t3x3_strong"][0], max_paths=0, replicates=2000)
    assert res.method == "monte_carlo" and res.replicates == 2000
    # (1 + hits) / (B + 1): never below 1 / (B + 1), as R.
    assert res.p_value == pytest.approx(1 / 2001)


def test_the_exported_table_names_the_test_behind_each_p_value():
    df = _frame(T2X4)
    df["age"] = np.linspace(20, 80, len(df))
    table_df, meta = generate_table1(df, Table1Config(grouping_var="g", categorical_vars=["x"],
                                                      continuous_vars=["age"]))
    notes = table1_test_notes(meta)
    assert any("x, Fisher's exact" in n and "age, " in n for n in notes), notes
    latex = table1_to_latex(table_df, notes=notes)
    assert "x, Fisher's exact" in latex
    assert "any table with an expected count below 5" in latex
    assert "×" not in latex and "−" not in latex, "pdfLaTeX cannot set these"


def test_every_table_one_export_carries_the_notes():
    pages = os.path.join(ROOT, "pages")
    eda = open(os.path.join(pages, "02_EDA.py"), encoding="utf-8").read()
    export = open(os.path.join(pages, "10_Report_Export.py"), encoding="utf-8").read()
    assert "table1_to_latex(table1_df, notes=table1_test_notes(table1_metadata))" in eda
    assert "notes=table1_test_notes(table1_metadata)" in export
    assert "table1_footnotes=_table1_footnotes" in export
    assert "_table1_test_notes(_cached_bundle.get('table1_metadata'))" in export
