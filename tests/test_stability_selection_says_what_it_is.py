"""The stability-selection screen is described as what it is, everywhere it appears.

It is a selection-frequency screen in the spirit of stability selection
(Meinshausen & Bühlmann, 2010): one fixed penalty, a 0.6 frequency threshold,
and no control of false selections, so a feature unrelated to the outcome can
pass. The Theory Reference used to credit it with that method's "error control
guarantees" and call it "conservative"; the Feature Selection page called it
"very reliable". scripts/stability_screen_noise_simulation.py measures how
often unrelated features pass, and the Theory Reference reports those rates.
"""
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _src(*parts):
    return ROOT.joinpath(*parts).read_text(encoding="utf-8")


def test_the_note_says_what_the_screen_does_and_does_not_do():
    from ml.feature_selection import STABILITY_SCREEN_NOTE as note
    assert "selection-frequency screen in the spirit of stability selection" in note
    assert "one fixed penalty" in note
    assert "60% by default" in note
    assert "does not control false selections" in note
    assert "a feature unrelated to the outcome can pass" in note


def test_the_feature_selection_page_shows_the_note_and_drops_the_old_claim():
    page = _src("pages", "04_Feature_Selection.py")
    assert "help=STABILITY_SCREEN_NOTE" in page
    assert "st.caption(STABILITY_SCREEN_NOTE)" in page
    assert "very reliable" not in page
    assert "bootstraps" not in page


def test_the_theory_reference_no_longer_claims_error_control():
    theory = _src("pages", "11_Theory_Reference.py")
    assert "error control guarantees" not in theory
    assert "can be conservative" not in theory
    assert "Stability-Selection Screen (Selection Frequency)" in theory
    assert "it does not control false" in theory
    assert "A feature unrelated to the outcome can pass it" in theory
    assert "At least one unrelated feature" in theory
    assert "any class uses it" in theory


def test_the_methods_section_says_what_the_screen_is():
    from ml.publication import STABILITY_SCREEN_METHODS_SENTENCE, generate_methods_section

    st.session_state["methodology_log"] = [
        {"step": "Feature Selection", "action": "ran",
         "details": {"methods": ["lasso", "stability"],
                     "methods_completed": ["lasso", "stability"],
                     "n_features_before": 10, "n_features_after": 4,
                     "consensus_threshold": 2}},
        {"step": "Feature Selection Applied", "action": "applied",
         "details": {"method": "consensus", "n_features_selected": 4,
                     "consensus_threshold": 2}},
    ]
    try:
        text = generate_methods_section(
            data_config={"feature_cols": ["a"] * 10, "target_col": "y"},
            preprocessing_config={}, model_configs={}, split_config={},
            n_total=100, n_train=70, n_val=15, n_test=15,
            feature_names=[f"f{i}" for i in range(10)], target_name="y",
            task_type="regression", metrics_used=["RMSE"])
    finally:
        del st.session_state["methodology_log"]
    assert "LASSO and a stability-selection screen" in text
    assert STABILITY_SCREEN_METHODS_SENTENCE.strip() in text
    assert "does not control the number of false selections" in text
