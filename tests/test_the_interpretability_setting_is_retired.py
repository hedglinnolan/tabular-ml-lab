"""The Preprocess page has no interpretability setting; each transform says what it does.

"Interpretability preference" offered High, Balanced and Performance. Only
High did anything: it switched off log and power transforms, PCA and
cluster features, which are off unless the researcher chooses them anyway.
Balanced and Performance built identical pipelines. The owner's decision: a
control whose only effect is to take tools away is not a useful choice. It
is gone, and each transform that replaces a measured variable says, at its
control, what it does to coefficients and importances.

An older session that stored the setting still loads and replays; the value
is ignored.
"""
from __future__ import annotations

import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

POWER_NOTE = "Coefficients and importances will then refer to the transformed values"
PCA_NOTE = "Coefficients and importances will then refer to the PCA components"
KMEANS_NOTE = "refer to distances to cluster centers, not to a variable you measured"


def _src(rel: str) -> str:
    with open(os.path.join(ROOT, rel), encoding="utf-8") as fh:
        return fh.read()


def test_the_setting_and_its_override_are_gone_from_the_page():
    page = _src("pages/05_Preprocess.py")
    for gone in ('key="interpretability_mode"', "apply_interpretability_overrides",
                 "_interpretability_guidance", '"interpretability_mode": imode',
                 "Balanced (recommended)", "Interpretability overrides applied"):
        assert gone not in page, gone


def test_replay_no_longer_parks_or_restores_it():
    replay = _src("utils/replay.py")
    assert 'st.session_state.get("interpretability_mode")' not in replay
    assert 'st.session_state["interpretability_mode"] =' not in replay


def test_the_theory_reference_describes_the_notes_not_the_levels():
    theory = _src("pages/11_Theory_Reference.py")
    assert "Interpretability preference has three levels" not in theory
    assert "(High, Balanced or Performance) sits beside both" not in theory
    assert "compare the models with and without it on cross-validation" in theory


# ── the page, in AppTest ─────────────────────────────────────────────────────

def _advanced(**state):
    from streamlit.testing.v1 import AppTest
    from tests.integration.conftest import build_test_dataframe, inject_data_state
    at = AppTest.from_file("pages/05_Preprocess.py", default_timeout=180)
    inject_data_state(at, build_test_dataframe(n=120))
    for k, v in state.items():
        at.session_state[k] = v
    at.run()
    mode = [r for r in at.radio if r.label == "Configuration mode"][0]
    mode.set_value([o for o in mode.options if "smart" not in o.lower()][0]).run()
    assert not at.exception, [str(e.value)[:300] for e in at.exception]
    return at


def _captions(at) -> str:
    return " ".join(c.value for c in at.caption)


def test_no_widget_offers_an_interpretability_level():
    at = _advanced()
    labels = [w.label for w in list(at.selectbox) + list(at.radio) + list(at.checkbox)]
    assert not [lbl for lbl in labels if "nterpretab" in (lbl or "")], labels


def test_turning_a_transform_on_shows_its_note_and_off_removes_it():
    at = _advanced()
    # One tab per model the page configures; Smart Defaults may have turned a
    # power transform on for some of them before the switch to Advanced.
    for box in [s for s in at.selectbox if s.label == "Power transform"]:
        box.set_value("none")
    at.run()
    assert POWER_NOTE not in _captions(at)
    power = [s for s in at.selectbox if s.label == "Power transform"][0]
    power.set_value("yeo-johnson").run()
    assert _captions(at).count(POWER_NOTE) == 1
    assert PCA_NOTE not in _captions(at) and KMEANS_NOTE not in _captions(at)
    [c for c in at.checkbox if "PCA" in (c.label or "")][0].check().run()
    assert PCA_NOTE in _captions(at)
    [c for c in at.checkbox if "Cluster-based" in (c.label or "")][0].check().run()
    assert KMEANS_NOTE in _captions(at)
    assert not at.exception


def test_an_old_session_value_is_ignored_and_the_page_still_renders():
    at = _advanced(interpretability_mode="high")
    assert not at.exception
    assert not [s for s in at.selectbox if "nterpretab" in (s.label or "")]


# ── replay of decisions parked by an older version ───────────────────────────

@pytest.fixture
def clean_state():
    import streamlit as st
    before = dict(st.session_state)
    st.session_state.clear()
    yield st.session_state
    st.session_state.clear()
    st.session_state.update(before)


def test_a_parked_decision_with_the_old_setting_is_claimed_without_it(clean_state):
    from utils import replay as R
    clean_state[R._DECISIONS_KEY] = {
        "from_label": "Female", "reason": "cohort switch",
        "preprocess": {"config_by_model": {"ridge": {"numeric_scaling": "robust",
                                                     "interpretability_mode": "high"}},
                       "widgets": {}, "mode": R.ADVANCED_MODE_LABEL,
                       "interpretability_mode": "high"},
        "models": {"picks": ["ridge"], "hyperparams": {}},
    }
    got = R.claim_for_preprocess_page()
    assert got is not None and got["models"] == ["ridge"]
    assert clean_state["preprocess_ridge_numeric_scaling"] == "robust"
    assert "interpretability_mode" not in clean_state


def test_a_saved_session_with_the_old_setting_still_loads(monkeypatch):
    """`preprocessing_config_by_model` saved with `interpretability_mode` comes back."""
    from tests.test_session_manager import _FakeSessionState, _populated_state
    from utils import session_manager
    from utils import session_state as ss_module
    state = _FakeSessionState()

    class _FakeStreamlit:
        session_state = state

    monkeypatch.setattr(session_manager, "st", _FakeStreamlit())
    monkeypatch.setattr(ss_module, "st", _FakeStreamlit())
    _populated_state(state)
    state["preprocessing_config_by_model"] = {"ridge": {"numeric_scaling": "standard",
                                                       "interpretability_mode": "high"}}
    archive, _ = session_manager._collect_session_data()
    state.clear()
    restored, _, warnings = session_manager._restore_session_data(archive)
    assert restored > 0
    assert state["preprocessing_config_by_model"]["ridge"]["numeric_scaling"] == "standard"
    assert not [w for w in warnings if "nterpretab" in w]
