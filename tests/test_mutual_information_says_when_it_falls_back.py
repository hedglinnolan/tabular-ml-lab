"""EDA rankings that say "mutual information" are mutual information.

`mutual_info_classif` raises on a NaN, and the dose-response and linearity
actions then ranked by |Pearson r| with the class codes, silently. The
linearity action also stored mutual information under `feature_correlations`,
which the narrative and the LLM context print as |r|. Mutual information is
now computed for each feature on its own complete cases, so there is no
fallback, and it is stored and named as mutual information.

The data are built so the two rankings disagree: `u` relates to the class
through its magnitude (high mutual information, Pearson r near 0) and `w`
weakly and linearly; one missing value in `u` used to force the fallback. The
expected values come from scikit-learn's `mutual_info_classif` run directly on
each feature's complete cases.
"""
import os
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def _frame():
    rng = np.random.RandomState(3)
    n = 600
    u = rng.normal(size=n)
    w = rng.normal(size=n)
    y = ((np.abs(u) > 1.0) ^ (rng.uniform(size=n) < 0.1)).astype(int)
    y = np.where(rng.uniform(size=n) < 0.15 + 0.1 * (w > 0), 1 - y, y)
    df = pd.DataFrame({"u": u, "w": w + 0.3 * y, "y": y})
    df.loc[5, "u"] = np.nan
    return df


def _signals():
    return SimpleNamespace(task_type_final="classification", numeric_cols=["u", "w", "y"])


def _expected_order(df):
    from sklearn.feature_selection import mutual_info_classif
    mi = {}
    for f in ("u", "w"):
        pair = df[[f, "y"]].dropna()
        mi[f] = mutual_info_classif(pair[[f]], pair["y"], random_state=42)[0]
    return sorted(mi, key=mi.get, reverse=True), mi


def test_the_construction_discriminates():
    df = _frame()
    order, _ = _expected_order(df)
    pearson = sorted(("u", "w"), key=lambda f: abs(df[f].corr(df["y"])), reverse=True)
    assert order == ["u", "w"] and pearson == ["w", "u"]


def test_linearity_ranks_by_mutual_information_and_names_it():
    from ml.eda_actions import linearity_scatter

    df = _frame()
    out = linearity_scatter(df, "y", ["u", "w"], _signals(), {})
    order, mi = _expected_order(df)
    got = out["stats"]["feature_mutual_information"]
    assert [g[0] for g in got] == order
    assert got[0][1] == mi["u"] or abs(got[0][1] - mi["u"]) < 1e-12
    assert "feature_correlations" not in out["stats"], "MI stored where |r| is read"
    assert any("mutual information" in f for f in out["findings"])


def test_dose_response_ranks_by_mutual_information_and_names_it():
    from ml.eda_actions import dose_response_trends

    df = _frame()
    out = dose_response_trends(df, "y", ["u", "w"], _signals(), {})
    titles = [fig.layout.title.text for kind, fig in out["figures"]]
    assert titles and "u vs y" in titles[0], titles
    assert any("mutual information" in f for f in out["findings"])
