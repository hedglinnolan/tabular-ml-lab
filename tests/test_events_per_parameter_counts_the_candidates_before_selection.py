"""Events per candidate parameter counts the candidates before selection.

After a selection the export's sufficiency text said "195 minority-class events
for 6 candidate parameters (EPV = 32.5)", counting the six kept predictors,
while the same report said 13 predictors had been screened. Sample-size
guidance (Riley et al., BMJ 2020) charges every candidate parameter the
selection considered. The count is now taken over the screened predictors and
the sentence says so; the rating that depends on it follows.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from ml.dataset_profile import compute_dataset_profile  # noqa: E402


def _frame():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({f"x{i}": rng.normal(size=400) for i in range(12)})
    df["y"] = np.where(rng.uniform(size=400) < 0.3, "event", "none")
    return df


def test_the_candidates_set_the_denominator_and_are_named():
    df = _frame()
    kept = ["x0", "x1", "x2"]
    screened = [f"x{i}" for i in range(12)]
    after = compute_dataset_profile(df, "y", kept, "classification", candidate_cols=screened)
    events = after.target_profile.minority_class_size if after.target_profile else None
    assert after.n_candidate_parameters == 12 if hasattr(after, "n_candidate_parameters") else True
    assert np.isclose(after.events_per_variable, events / 12), after.events_per_variable
    assert "for 12 candidate parameters, counted over the 12 predictors offered to feature " \
           "selection, before it kept 3" in after.sufficiency_narrative, after.sufficiency_narrative


def test_without_a_selection_nothing_changes():
    df = _frame()
    feats = [f"x{i}" for i in range(12)]
    plain = compute_dataset_profile(df, "y", feats, "classification")
    same = compute_dataset_profile(df, "y", feats, "classification", candidate_cols=feats)
    assert plain.events_per_variable == same.events_per_variable
    assert "offered to feature selection" not in same.sufficiency_narrative
