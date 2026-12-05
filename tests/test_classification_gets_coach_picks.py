"""Classification gets Model Coach picks, as regression does.

Cause: `select_top_picks` built its imbalanced-outcome headline from
`_imbalance.CITATION`, but `ml/model_coach.py` never imported
`ml.imbalance_advice` under that name. The NameError was raised for every
imbalanced classification target, and Preprocess catches the coach's errors
and logs them at debug level, so the page showed no picks and preselected no
models; Train & Compare then said "Please select at least one model to train".
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def _picks(df, target, task):
    from ml.dataset_profile import compute_dataset_profile
    from ml.model_coach import select_top_picks

    feats = [c for c in df.columns if c != target]
    profile = compute_dataset_profile(df, target, feats, task)
    return select_top_picks(profile)


def test_the_imbalanced_practice_dataset_gets_picks():
    from utils.datasets import generate_imbalanced_classification

    picks, _skips, headline = _picks(generate_imbalanced_classification(), "target",
                                     "classification")
    assert len(picks) >= 2, picks
    assert "class imbalance" in headline
    assert "van den Goorbergh" in headline   # the citation the NameError hid


def test_a_balanced_classification_target_gets_picks():
    rng = np.random.RandomState(0)
    df = pd.DataFrame(rng.normal(size=(400, 4)), columns=list("abcd"))
    df["y"] = (df["a"] + rng.normal(size=400) > 0).astype(int)
    picks, _skips, _headline = _picks(df, "y", "classification")
    assert len(picks) >= 2, picks


def test_regression_still_gets_picks():
    rng = np.random.RandomState(1)
    df = pd.DataFrame(rng.normal(size=(400, 4)), columns=list("abcd"))
    df["y"] = 2 * df["a"] + rng.normal(size=400)
    picks, _skips, _headline = _picks(df, "y", "regression")
    assert len(picks) >= 2, picks
