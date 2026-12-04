"""Cramer's V is computed from the uncorrected chi-square statistic.

scipy's `chi2_contingency` applies Yates' continuity correction to a 2x2
table by default, and V was taken from that corrected statistic, which
understates it. Convention, and R's `DescTools::CramerV(correct = FALSE)`, use
the uncorrected statistic. Expected values from base R 4.6.0:

    x <- chisq.test(m, correct = FALSE)$statistic
    sqrt(x / (sum(m) * (min(dim(m)) - 1)))

2x2 [[30, 10], [15, 25]]: X2 = 11.4285714285714, V = 0.377964473009227
(from the Yates statistic 9.9556 it was 0.352766841475279).
3x2 [[20, 5], [10, 12], [4, 18]]: V = 0.511890696888991 (no correction applies).
The p-value is unchanged: Yates-corrected on a 2x2 table, as R's chisq.test.
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def _frame(table):
    """Rows = cluster, columns = target level, entries = counts."""
    labels, target = [], []
    for c, row in enumerate(table):
        for t, k in enumerate(row):
            labels += [c] * k
            target += [t] * k
    return np.array(labels), pd.DataFrame({"y": target})


def _assoc(table):
    import ml.clustering as clus
    fn = getattr(clus.target_association, "__wrapped__", clus.target_association)
    labels, df = _frame(table)
    return fn(df, labels, np.arange(len(df)), "y", "classification", data_id=str(table))


def test_two_by_two_v_is_from_the_uncorrected_statistic():
    out = _assoc([[30, 10], [15, 25]])
    assert out["effect"] == pytest.approx(0.377964473009227, abs=1e-12)
    assert out["p_value"] == pytest.approx(0.00160364726241411, rel=1e-9)  # unchanged, Yates


def test_larger_tables_are_unchanged():
    out = _assoc([[20, 5], [10, 12], [4, 18]])
    assert out["effect"] == pytest.approx(0.511890696888991, abs=1e-12)


def test_feature_dominance_uses_it_too():
    import ml.clustering as clus
    fn = getattr(clus.feature_dominance, "__wrapped__", clus.feature_dominance)
    labels, df = _frame([[30, 10], [15, 25]])
    df["smoker"] = np.where(df["y"] == 1, "yes", "no")
    out = fn(df, labels, np.arange(len(df)), ["smoker"], data_id="cv-test")
    row = out["table"][0] if isinstance(out["table"], list) else out["table"].iloc[0]
    assert row["Measure"] == "Cramer's V"
    assert row["Explained by split"] == pytest.approx(0.378, abs=5e-4)
