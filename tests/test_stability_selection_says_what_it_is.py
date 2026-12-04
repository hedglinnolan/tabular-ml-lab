"""Stability selection is described as what it is, everywhere it appears.

It is Meinshausen & Bühlmann's (2010) stability selection with the parameters
of the R package stabs: q features per half, a cutoff, and the bound
q^2 / ((2 * cutoff - 1) * p) on the expected number of stable features
unrelated to the outcome. The Feature Selection page asks for the cutoff and
the bound and shows q; the result, the Theory Reference and the Methods text
state the bound and its two assumptions.
"""
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _src(*parts):
    return ROOT.joinpath(*parts).read_text(encoding="utf-8")


def test_the_note_names_the_method_and_its_bound():
    from ml.feature_selection import STABILITY_NOTE as note
    assert "Meinshausen and Bühlmann, 2010" in note
    assert "100 random halves" in note
    assert "(q)" in note and "(the cutoff)" in note
    assert "upper bound on the expected number of kept features that are unrelated" in note


def test_the_feature_selection_page_asks_for_the_cutoff_and_the_bound():
    page = _src("pages", "04_Feature_Selection.py")
    assert "Cutoff: share of the halves a feature must be selected in" in page
    assert "Error bound: expected number of selected features unrelated to the outcome" in page
    assert "Set q (features selected per half) directly" in page
    assert "stability_parameters(len(numeric_features), **stability_kwargs)" in page
    assert "**q = {_sp['q']}**" in page
    assert "does no worse than chance" in page
    # the fixed-penalty screen and its controls are gone
    assert "frequency screen" not in page
    assert "fs_stability_thresh" not in page
    assert "fs_n_bootstrap" not in page


def _page_defs(*names):
    """The named top-level defs and assignments of page 04, executed alone."""
    import ast
    tree = ast.parse(_src("pages", "04_Feature_Selection.py"))
    keep = [n for n in tree.body
            if (isinstance(n, ast.FunctionDef) and n.name in names)
            or (isinstance(n, ast.Assign)
                and {t.id for t in n.targets if isinstance(t, ast.Name)} & set(names))]
    ns: dict = {}
    exec(compile(ast.Module(body=keep, type_ignores=[]), "page04", "exec"), ns)
    return ns


def test_counts_on_the_page_take_the_right_number():
    ns = _page_defs("_count")
    assert ns["_count"](1, "stable feature") == "1 stable feature"
    assert ns["_count"](3, "stable feature") == "3 stable features"
    assert ns["_count"](0, "requested method") == "0 requested methods"
    page = _src("pages", "04_Feature_Selection.py")
    assert "(s)" not in page
    assert "_count(len(result.selected_features), 'stable feature')" in page


def test_the_stability_table_column_is_the_selection_frequency():
    ns = _page_defs("_SCORE_COLUMN")
    assert ns["_SCORE_COLUMN"].get("Stability Selection") == "Selection frequency"
    assert ns["_SCORE_COLUMN"].get("LASSO", "Score") == "Score"
    assert '_SCORE_COLUMN.get(result.method, "Score")' in _src("pages", "04_Feature_Selection.py")


def test_the_theory_reference_states_the_bound_and_its_assumptions():
    theory = _src("pages", "11_Theory_Reference.py")
    assert 'section("Stability Selection")' in theory
    assert r"\mathbb{E}(V) \le \frac{q^2}{(2\pi_{\mathrm{thr}} - 1)\, p}" in theory
    assert "q = floor(√(bound × (2 × cutoff − 1) × p))" in theory
    assert "equally likely to be picked by the lasso" in theory
    assert "no worse than random" in theory
    assert "below the bound of 0.8 or 1 the runs stated" in theory   # the simulation
    assert "selection-frequency screen" not in theory


def test_the_methods_section_states_q_the_cutoff_and_the_bound():
    from ml.publication import generate_methods_section

    st.session_state["methodology_log"] = [
        {"step": "Feature Selection", "action": "ran",
         "details": {"methods": ["lasso", "stability"],
                     "methods_completed": ["lasso", "stability"],
                     "n_features_before": 20, "n_features_after": 4,
                     "consensus_threshold": 2,
                     "stability": {"q": 3, "cutoff": 0.75, "pfer_bound": 0.9,
                                   "n_subsamples": 100}}},
        {"step": "Feature Selection Applied", "action": "applied",
         "details": {"method": "consensus", "n_features_selected": 4,
                     "consensus_threshold": 2}},
    ]
    try:
        text = generate_methods_section(
            data_config={"feature_cols": ["a"] * 20, "target_col": "y"},
            preprocessing_config={}, model_configs={}, split_config={},
            n_total=100, n_train=70, n_val=15, n_test=15,
            feature_names=[f"f{i}" for i in range(20)], target_name="y",
            task_type="regression", metrics_used=["RMSE"])
    finally:
        del st.session_state["methodology_log"]
    assert "LASSO and stability selection" in text
    assert "100 random halves of the training rows, each time until 3 features had entered" in text
    assert "at least 75% of the halves" in text
    assert "is at most 0.9" in text
