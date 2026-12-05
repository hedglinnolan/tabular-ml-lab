"""The F1 label names the event, and the split records how the event was chosen.

The event of a two-class outcome is named on Upload & Audit (`ml.event_class`)
and encoded as class 1 by `ml/splits.py`, so the label reads
"F1 (event: case)" and the split's `class_encoding` records how that class was
set: "chosen at upload", or the suggestion it took ("the less frequent
class", "1 is the usual code for the event in a 1/0 outcome"). It used to be
the level that sorted last, which made
"control" the event of case/control, and the label had to admit it.
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def test_the_label_names_the_event():
    from ml.eval import f1_label
    assert f1_label([0, 1], positive_name="case", target="group") == "F1 (event: case)"


def test_a_zero_one_outcome_names_its_coded_event():
    from ml.eval import f1_label
    assert f1_label([0, 1], target="diabetes") == "F1 (event: 1)"


def test_three_or_more_classes_stay_macro():
    from ml.eval import f1_label
    assert f1_label([0, 1, 2], target="grade") == "Macro F1"


def _case_control(n=200, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"x": rng.normal(size=n),
                         "group": np.where(rng.uniform(size=n) < 0.3, "case", "control")})


def test_the_split_records_the_event_and_how_it_was_set():
    """The fact the label states is the split's own record, not a re-derivation."""
    from ml.splits import SplitSpec, make_split
    df = _case_control()
    suggested = make_split(df, ["x"], "group", "classification",
                           SplitSpec(train_size=0.7, val_size=0.15, test_size=0.15))
    assert suggested.class_encoding["positive_class"] == "case"
    assert suggested.class_encoding["assigned_by"] == "the less frequent class"
    chosen = make_split(df, ["x"], "group", "classification",
                        SplitSpec(train_size=0.7, val_size=0.15, test_size=0.15,
                                  event_class="control"))
    assert chosen.class_encoding["positive_class"] == "control"
    assert chosen.class_encoding["assigned_by"] == "chosen at upload"


def test_the_eda_probe_names_the_event_it_scored():
    from ml.eda_actions import quick_probe_baselines
    from ml.eda_recommender import compute_dataset_signals

    rng = np.random.default_rng(1)
    n = 300
    x = rng.normal(size=n)
    df = pd.DataFrame({"x": x, "z": rng.normal(size=n),
                       "group": np.where(x + rng.normal(0, 1, n) > 1.0, "case", "control")})
    signals = compute_dataset_signals(df, "group", "classification", "cross_sectional", None)
    result = quick_probe_baselines(df, "group", ["x", "z"], signals, {})
    tables = [f[1] for f in result.get("figures", []) if f[0] == "table"]
    cols = set().union(*[set(t.columns) for t in tables]) if tables else set()
    assert "F1 (event: case)" in cols, cols


def test_train_and_compare_names_the_event_from_the_split():
    with open(os.path.join(ROOT, "pages", "06_Train_and_Compare.py"), encoding="utf-8") as fh:
        src = fh.read()
    i = src.index("st.session_state[_F1_LABEL_KEY] = _f1_label(")
    call = src[i - 400:i + 300]
    assert "class_encoding" in call and "positive_class" in call
