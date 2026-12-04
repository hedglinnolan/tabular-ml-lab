"""The Hypothesis Testing page reports Cramér's V for a categorical association.

The page kept only the statistic and p-value of its chi-square test, and its
interpretation read `cramers_v`, `dof` and `min_expected` from a results dict
that never held them, so every run printed "cramers_v=N/A".

V is computed from the UNCORRECTED Pearson chi-square, as R:

    sqrt(chisq.test(t, correct = FALSE)$statistic / (n * (min(dim(t)) - 1)))

Numbers printed by base R 4.6.0 (tests/r/cramers_v_reference.R).
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ml.stats_tests import categorical_association_summary, cramers_v

T2X2 = [[12, 5], [3, 10]]
T2X3 = [[10, 7, 3], [4, 9, 12]]
T3X3 = [[8, 2, 5], [3, 9, 4], [2, 6, 11]]

# name: (table, V, X2 default (Yates on 2x2 only), p default, df, min expected)
R = {
    "t2x2": (T2X2, 0.470870955797419, 4.886877828054299, 0.0270615819116472, 1, 6.5),
    "t2x3": (T2X3, 0.415309695115757, 7.761696428571428, 0.0206333162834802, 2, 6.222222222222222),
    "t3x3": (T3X3, 0.363564696745347, 13.217928871953641, 0.0102586158809049, 4, 3.9),
}


@pytest.mark.parametrize("name", sorted(R))
def test_cramers_v_matches_r(name):
    table, v, *_ = R[name]
    assert cramers_v(np.array(table)) == pytest.approx(v, rel=1e-12)


@pytest.mark.parametrize("name", sorted(R))
def test_the_summary_carries_everything_the_page_prints(name):
    table, v, x2, p, dof, min_expected = R[name]
    out = categorical_association_summary(np.array(table))
    assert out["cramers_v"] == pytest.approx(v, rel=1e-12)
    assert out["stat"] == pytest.approx(x2, rel=1e-12)
    assert out["p"] == pytest.approx(p, rel=1e-10)
    assert out["dof"] == dof
    assert out["min_expected"] == pytest.approx(min_expected, rel=1e-12)
    assert out["n"] == int(np.sum(table))


def test_v_is_the_same_whichever_test_gives_the_p_value():
    chi = categorical_association_summary(np.array(T2X2), use_fisher=False)
    fisher = categorical_association_summary(np.array(T2X2), use_fisher=True)
    assert fisher["test_name"] == "Fisher exact"
    assert fisher["cramers_v"] == chi["cramers_v"]


def _frame_from_table(table, row_labels, col_labels):
    rows = []
    for i, r in enumerate(table):
        for j, count in enumerate(r):
            rows += [(row_labels[i], col_labels[j])] * count
    df = pd.DataFrame(rows, columns=["diet", "region"])
    df["glucose"] = np.linspace(80.0, 140.0, len(df))
    return df


def test_the_page_stores_and_shows_cramers_v():
    from streamlit.testing.v1 import AppTest

    from tests.integration.conftest import inject_data_state

    df = _frame_from_table(T2X3, ["omnivore", "vegetarian"], ["north", "south", "west"])
    at = AppTest.from_file("pages/09_Hypothesis_Testing.py", default_timeout=60)
    inject_data_state(at, df)
    at.run()
    at.selectbox(key="test_type_selection").set_value(
        "Categorical association (two categorical variables)")
    at.run()
    at.selectbox(key="cat_var1").set_value("diet")
    at.run()
    at.selectbox(key="cat_var2").set_value("region")
    at.run()
    at.button(key="run_cat_assoc").click()
    at.run()

    results = at.session_state["hypothesis_test_results"]
    assert results["cramers_v"] == pytest.approx(R["t2x3"][1], rel=1e-12)
    assert results["dof"] == 2
    assert results["min_expected"] == pytest.approx(R["t2x3"][5], rel=1e-12)
    shown = {m.label: m.value for m in at.metric}
    assert shown.get("Cramér's V") == f"{R['t2x3'][1]:.3f}"
