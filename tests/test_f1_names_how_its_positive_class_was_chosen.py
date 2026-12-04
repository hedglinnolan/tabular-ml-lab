"""The F1 label names the event and says how the positive class was chosen.

Classic has no control for setting the event: `ml/binary_text.apply_positive_class`
is reached only from TurboTab's engine. A text outcome is encoded by
`ml/splits.py` with LabelEncoder, so class 1 is the level that sorts last
(recorded as `assigned_by: "alphabetical order (LabelEncoder)"`): for
case/control that is "control". The label now says so instead of presenting
an alphabetical choice as the event, e.g.
"F1 (positive class: group = control, chosen alphabetically)". A 0/1 outcome
names 1 as coded; any other pair of numeric codes names the larger value.
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

ALPHABETICAL = "alphabetical order (LabelEncoder)"


def test_an_alphabetical_choice_is_named_as_one():
    from ml.eval import f1_label
    assert f1_label([0, 1], positive_name="control", target="group",
                    assigned_by=ALPHABETICAL) == (
        "F1 (positive class: group = control, chosen alphabetically)")


def test_a_zero_one_outcome_names_the_coded_event():
    from ml.eval import f1_label
    assert f1_label([0, 1], target="diabetes") == "F1 (positive class: diabetes = 1)"


def test_other_numeric_codes_say_the_larger_value_was_taken():
    from ml.eval import f1_label
    assert f1_label([1, 2], target="stage") == (
        "F1 (positive class: stage = 2, the larger value)")


def test_three_or_more_classes_stay_macro():
    from ml.eval import f1_label
    assert f1_label([0, 1, 2], target="grade", assigned_by=ALPHABETICAL) == "Macro F1"


def test_the_split_records_the_alphabetical_choice_the_label_reads():
    """The fact the label states is the split's own record, not a re-derivation."""
    from ml.splits import SplitSpec, make_split

    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=200),
                       "group": np.where(rng.uniform(size=200) < 0.3, "case", "control")})
    split = make_split(df, ["x"], "group", "classification",
                       SplitSpec(train_size=0.7, val_size=0.15, test_size=0.15))
    enc = split.class_encoding
    assert enc["positive_class"] == "control"
    assert "alphabetical" in enc["assigned_by"]


def test_the_eda_probe_says_its_positive_class_was_alphabetical():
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
    assert "F1 (positive class: group = control, chosen alphabetically)" in cols, cols


def test_train_and_compare_passes_the_target_and_how_the_class_was_chosen():
    with open(os.path.join(ROOT, "pages", "06_Train_and_Compare.py"), encoding="utf-8") as fh:
        src = fh.read()
    i = src.index("st.session_state[_F1_LABEL_KEY] = _f1_label(")
    call = src[i:i + 300]
    assert "target=" in call and "assigned_by=" in call
