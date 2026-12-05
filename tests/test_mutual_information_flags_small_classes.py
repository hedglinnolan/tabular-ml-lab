"""A mutual-information estimate with a very small outcome class is called unreliable.

scikit-learn's `mutual_info_classif` estimates mutual information from each
row's k = 3 nearest neighbors within its own class. With fewer than about 8
rows in a class the estimate rests on a handful of distances, and how ties
among them are broken differs between neighbor-search algorithms, so the
number is not stable. The app keeps the estimate (it does not reimplement the
estimator) and says, for each feature, that it is unreliable and why.
"""
import os
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def _frame(n_small: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    n = 200
    y = np.array([0] * (n - 2 * n_small) + [1] * n_small + [2] * n_small)
    u = rng.normal(size=n) + (y == 1) * 2.0
    w = rng.normal(size=n)
    return pd.DataFrame({"u": u, "w": w, "y": y})


def _signals():
    return SimpleNamespace(task_type_final="classification", numeric_cols=["u", "w", "y"])


def test_the_threshold_is_eight_rows():
    from ml.eda_actions import MI_MIN_CLASS_ROWS, small_classes
    assert MI_MIN_CLASS_ROWS == 8
    assert small_classes(["a"] * 20 + ["b"] * 7) == ["b"]
    assert small_classes(["a"] * 20 + ["b"] * 8) == []


def test_each_feature_carries_its_small_classes():
    from ml.eda_actions import _mutual_information_ranking
    ranked = _mutual_information_ranking(_frame(5), ["u", "w"], "y")
    assert {r[0] for r in ranked} == {"u", "w"}
    for feat, mi, n, small in ranked:
        assert sorted(small) == [1, 2]
    ranked = _mutual_information_ranking(_frame(20), ["u", "w"], "y")
    assert all(r[3] == [] for r in ranked)


def test_a_feature_missing_rows_is_judged_on_its_own_complete_cases():
    from ml.eda_actions import _mutual_information_ranking
    df = _frame(9)
    df.loc[df.index[df["y"] == 1][:3], "u"] = np.nan      # u keeps 6 rows of class 1
    small = {r[0]: r[3] for r in _mutual_information_ranking(df, ["u", "w"], "y")}
    assert small["u"] == [1] and small["w"] == []


def test_the_linearity_action_says_the_estimate_is_unreliable():
    from ml.eda_actions import linearity_scatter
    out = linearity_scatter(_frame(5), "y", ["u", "w"], _signals(), {})
    assert any("(unreliable)" in f for f in out["findings"])
    assert any("fewer than 8 rows" in w for w in out["warnings"])
    assert set(out["stats"]["feature_mutual_information_unreliable"]) == {"u", "w"}
    clean = linearity_scatter(_frame(20), "y", ["u", "w"], _signals(), {})
    assert not any("unreliable" in f for f in clean["findings"])
    assert clean["stats"]["feature_mutual_information_unreliable"] == {}


def test_the_dose_response_action_says_its_choice_may_change():
    from ml.eda_actions import dose_response_trends
    out = dose_response_trends(_frame(5), "y", ["u", "w"], _signals(), {})
    assert any("fewer than 8 rows" in w for w in out["warnings"])


def test_the_eda_interaction_gains_are_flagged_too():
    with open(os.path.join(os.path.dirname(__file__), "..", "pages", "02_EDA.py"),
              encoding="utf-8") as fh:
        src = fh.read()
    block = src[src.index("interactions = _compute_interactions("):][:1200]
    assert "small_classes(" in block and "mi_unreliable_note(" in block
