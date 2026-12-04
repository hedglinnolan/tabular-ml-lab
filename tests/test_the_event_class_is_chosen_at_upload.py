"""The event class of a two-class outcome is chosen at upload, and no number depends on how labels sort.

Classic had no setting for which class is the event, so the split's
LabelEncoder made the label that sorts last class 1: 'obese' against
'control' was the event, 'case' against 'control' was not. Now Upload & Audit
proposes an event (1 of 0/1, True, yes; else the rarer class), the researcher
can change it, and the split encodes it as 1. F1, precision, recall, average
precision and calibration then describe that class, and renaming the labels
while keeping the same event changes nothing.
"""
from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from sklearn.linear_model import LogisticRegression

from ml.eval import calculate_classification_metrics, f1_label
from ml.event_class import EventEncoder, default_event, event_sentence, resolve_event
from ml.model_validity import calibration_fit
from ml.splits import SplitSpec, make_split

ROOT = pathlib.Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def clean():
    st.session_state.clear()
    yield
    st.session_state.clear()


# ── the proposal ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("values, event", [
    ([0, 1, 1, 0, 0], "1"), ([1.0, 0.0, 0.0], "1"), (["0", "1", "1"], "1"),
    ([True, False, False], "True"), (["true", "false", "true"], "true"),
    (["yes", "no", "no"], "yes"), (["No", "Yes", "Yes"], "Yes"),
])
def test_a_conventional_outcome_proposes_its_event(values, event):
    proposed, why = default_event(values)
    assert proposed == event
    assert why.startswith(f"{event} is the usual code for the event")


def test_otherwise_the_rarer_class_is_proposed_whatever_it_is_called():
    assert default_event(["control"] * 7 + ["obese"] * 3)[0] == "obese"
    assert default_event(["case"] * 3 + ["control"] * 7)[0] == "case"
    event, why = default_event(["a", "b"])
    assert event == "b" and "equally frequent" in why


def test_the_choice_wins_when_it_is_one_of_the_labels():
    values = ["case"] * 3 + ["control"] * 7
    assert resolve_event(values, "control") == ("control", "chosen at upload")
    assert resolve_event(values, "nonsense")[0] == "case"


# ── the split encodes the event as 1 ───────────────────────────────────────

def _study(event_name="obese", other_name="control", n=400, seed=0):
    rng = np.random.default_rng(seed)
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    p = 1 / (1 + np.exp(-(-1.2 + 1.5 * x1 - 0.8 * x2)))
    y = np.where(rng.random(n) < p, event_name, other_name)
    return pd.DataFrame({"x1": x1, "x2": x2, "status": y})


def _metrics(df, event):
    split = make_split(df, ["x1", "x2"], "status", "classification",
                       SplitSpec(random_state=7, event_class=event))
    model = LogisticRegression().fit(split.X_train, split.y_train)
    proba = model.predict_proba(split.X_test)
    pred = model.predict(split.X_test)
    from sklearn.metrics import precision_score, recall_score
    m = calculate_classification_metrics(split.y_test, pred, proba)
    fit = calibration_fit(split.y_test, proba[:, 1])
    out = {k: m[k] for k in ("F1", "PR-AUC", "ROC-AUC") if k in m}
    out["Precision"] = precision_score(split.y_test, pred, pos_label=1)
    out["Recall"] = recall_score(split.y_test, pred, pos_label=1)
    return split, out, fit


def test_the_event_is_class_one_even_when_it_sorts_first():
    df = _study(event_name="case", other_name="control")
    split = make_split(df, ["x1", "x2"], "status", "classification",
                       SplitSpec(event_class="case"))
    assert split.class_encoding["positive_class"] == "case"
    assert list(split.label_encoder.classes_) == ["control", "case"]
    y_all = np.r_[split.y_train, split.y_val, split.y_test]
    labels = df.loc[split.train_labels + split.val_labels + split.test_labels, "status"]
    assert ((y_all == 1) == (labels.to_numpy() == "case")).all()


def test_renaming_the_labels_with_the_same_event_changes_no_number():
    """Results must not depend on alphabetical order."""
    df = _study("obese", "control")
    renamed = df.assign(status=df["status"].map({"obese": "aaa", "control": "zzz"}))
    s1, m1, c1 = _metrics(df, "obese")
    s2, m2, c2 = _metrics(renamed, "aaa")
    np.testing.assert_array_equal(s1.y_test, s2.y_test)
    assert m1 == pytest.approx(m2)
    assert (c1["slope"], c1["citl"]) == pytest.approx((c2["slope"], c2["citl"]))
    assert {"F1", "Precision", "Recall", "PR-AUC"} <= set(m1)


def test_choosing_the_other_class_reads_the_other_class():
    df = _study("obese", "control")
    _, m_obese, c_obese = _metrics(df, "obese")
    _, m_control, c_control = _metrics(df, "control")
    assert m_obese["F1"] != pytest.approx(m_control["F1"])
    assert m_obese["ROC-AUC"] == pytest.approx(m_control["ROC-AUC"]), "AUC has no event"
    assert c_obese["citl"] == pytest.approx(-c_control["citl"], abs=1e-6)


def test_a_zero_one_outcome_whose_event_is_zero_is_recoded():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"x": rng.normal(size=200), "died": rng.integers(0, 2, 200)})
    split = make_split(df, ["x"], "died", "classification", SplitSpec(event_class="0"))
    labels = df.loc[split.train_labels, "died"].to_numpy()
    assert ((split.y_train == 1) == (labels == 0)).all()
    plain = make_split(df, ["x"], "died", "classification", SplitSpec())
    assert ((plain.y_train == 1) == (df.loc[plain.train_labels, "died"].to_numpy() == 1)).all()


def test_the_encoder_reads_an_external_file_that_stores_1_as_1_point_0():
    enc = EventEncoder(other="0", event="1")
    np.testing.assert_array_equal(enc.transform([1.0, 0.0, 1]), [1, 0, 1])
    assert list(enc.inverse_transform([1, 0])) == ["1", "0"]
    with pytest.raises(ValueError):
        enc.transform([2])


# ── what the reader is told ────────────────────────────────────────────────

def test_metric_labels_name_the_event():
    assert f1_label([0, 1], "obese") == "F1 (event: obese)"
    assert f1_label([0, 1, 2]) == "Macro F1"
    st.session_state["target_class_encoding"] = {"classes": ["control", "obese"],
                                                 "positive_class": "obese"}
    from ml.event_class import with_event
    from ml.eval import metric_display_names
    from ml.unseen_performance import metric_label
    assert with_event("Average precision") == "Average precision (event: obese)"
    assert metric_display_names()["PR-AUC"] == "Average precision (PR-AUC) (event: obese)"
    assert metric_label("CITL") == "Calibration-in-the-large (event: obese)"
    assert "obese" in event_sentence("obesity")


def test_the_methods_name_the_event():
    from ml.narrative_engine import NarrativeEngine
    from utils.workflow_provenance import WorkflowProvenance
    prov = WorkflowProvenance()
    prov.record_upload("obesity", "classification", ["x1"], 400)
    st.session_state["target_class_encoding"] = {"classes": ["control", "obese"],
                                                 "positive_class": "obese"}
    said = NarrativeEngine(prov).generate().study_design
    assert "The event class of obesity was obese" in said, said


# ── chosen at upload, saved with the session, reset on change ──────────────

def test_the_event_class_travels_with_a_saved_session():
    from utils.session_manager import _collect_session_data, _restore_session_data
    from utils.session_state import DataConfig
    st.session_state["data_config"] = DataConfig(target_col="status", feature_cols=["x1"],
                                                 task_type="classification",
                                                 event_class="obese")
    archive, _ = _collect_session_data()
    st.session_state.clear()
    _restore_session_data(archive)
    assert st.session_state["data_config"].event_class == "obese"


def test_upload_asks_and_a_change_resets_like_a_target_change():
    page = (ROOT / "pages" / "01_Upload_and_Audit.py").read_text(encoding="utf-8")
    ui = (ROOT / "utils" / "event_class_ui.py").read_text(encoding="utf-8")
    assert '"Which class is the event?"' in ui
    assert "render_event_class_choice(df, target_col)" in page
    target_pick = page.index('"Target Variable (what you want to predict)"')
    assert target_pick < page.index("render_event_class_choice(df, target_col)")
    # The same invalidation key a target change trips.
    assert '+ (f"|event={data_config.event_class}" if data_config.event_class else "")' in page
    assert "event_class=event_class if task_type_final == 'classification' else None" in page
    assert "'event_class': data_config.event_class" in page
    # Labels stop naming the old event once its split is reset.
    assert "st.session_state.pop('target_class_encoding', None)" in page


def test_train_and_compare_hands_the_event_to_the_split():
    page = (ROOT / "pages" / "06_Train_and_Compare.py").read_text(encoding="utf-8")
    assert 'event_class=getattr(data_config, "event_class", None)' in page
