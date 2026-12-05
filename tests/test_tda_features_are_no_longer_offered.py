"""Feature Engineering no longer offers Topological Data Analysis features (#187).

The tab computed its features on ONE point cloud for the whole dataset and
copied them onto every row: each column was a constant, so it carried no
information about anyone. The tab, its controls and every sentence that
offered it are gone. A saved session (.tmllab) made while it existed still
loads, without the TDA columns, and says so plainly.

`ml/macro_shape.py` stays: the EDA page's persistence diagram uses it.
`ml/compat.py` patched giotto-tda only for the removed tab, so it went with it.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tests.test_session_manager import _FakeSessionState, _populated_state  # noqa: E402


def _src(rel: str) -> str:
    with open(os.path.join(ROOT, rel), encoding="utf-8") as fh:
        return fh.read()


# ── the page ─────────────────────────────────────────────────────────────────

def test_the_feature_engineering_page_has_no_tda_tab_or_controls():
    page = _src("pages/03_Feature_Engineering.py")
    for gone in ("TDA (advanced)", "tda_btn", "gtda", "VietorisRipsPersistence",
                 "Homology Dimensions", "Compute TDA Features", "patch_gtda_for_sklearn",
                 "np.tile(tda_features_array", "Subsample for TDA"):
        assert gone not in page, gone
    assert "with _fe_tabs[6]:" not in page
    assert '"🌀 PCA/UMAP", "🕳️ Missingness",' in page
    assert "Stateful transforms (PCA, binning, UMAP) are fit on training rows" in page


def test_the_page_renders_six_tabs_and_none_is_tda():
    from streamlit.testing.v1 import AppTest
    from tests.conftest import build_regression_df, inject_uploaded_state
    at = AppTest.from_file("pages/03_Feature_Engineering.py", default_timeout=120)
    inject_uploaded_state(at.session_state, build_regression_df(), "glucose", "regression")
    at.run()
    assert not at.exception, [str(e.value)[:300] for e in at.exception]
    labels = [t.label for t in at.tabs]
    assert labels[:6] == ["➕ Polynomial", "🧮 Transforms", "➗ Ratios", "📊 Binning",
                          "🌀 PCA/UMAP", "🕳️ Missingness"], labels
    assert not any("TDA" in lbl for lbl in labels), labels


def test_no_text_offers_tda_features():
    assert "Topological data analysis features" not in _src("ml/publication.py")
    assert "Consider TDA features" not in _src("pages/02_EDA.py")
    assert "or TDA features" not in _src("pages/01_Upload_and_Audit.py")
    assert "Topological Data Analysis (persistent homology)" not in _src("app.py")
    readme = _src("README.md")
    assert "missingness indicators, TDA" not in readme
    assert "the Feature Engineering page tells you if they're missing" not in readme
    theory = _src("pages/11_Theory_Reference.py")
    assert "PCA, UMAP, and even TDA" not in theory
    assert "Very high impact** — TDA" not in theory


def test_a_tda_log_line_no_longer_becomes_a_methods_technique():
    """The Methods section named "Topological data analysis features"."""
    import inspect
    from ml import publication
    assert "Topological" not in inspect.getsource(publication)


def test_the_persistence_diagram_on_eda_keeps_its_engine():
    assert os.path.exists(os.path.join(ROOT, "ml", "macro_shape.py"))
    assert "compute_persistence" in _src("pages/02_EDA.py")
    assert not os.path.exists(os.path.join(ROOT, "ml", "compat.py"))
    import ml.macro_shape  # noqa: F401  (imports without the shim)


# ── a saved session that carries TDA features ────────────────────────────────

TDA_COLS = ["TDA_H0_entropy", "TDA_H1_wasserstein_amplitude"]


@pytest.fixture
def fake_session(monkeypatch):
    from utils import session_manager
    from utils import session_state as ss_module
    state = _FakeSessionState()

    class _FakeStreamlit:
        session_state = state

    monkeypatch.setattr(session_manager, "st", _FakeStreamlit())
    monkeypatch.setattr(ss_module, "st", _FakeStreamlit())
    return state


def _session_with_tda(state):
    """What a session saved while the tab existed carried."""
    from utils.replay import Step
    from utils.workflow_provenance import WorkflowProvenance
    from utils.session_state import log_methodology  # noqa: F401
    _populated_state(state)
    eng = state["df_engineered"].copy()
    for c in TDA_COLS:
        eng[c] = 0.731           # one number, copied onto every row
    state["df_engineered"] = eng
    state["engineered_feature_names"] = ["age_sq"] + TDA_COLS
    state["selected_features"] = ["age", "bmi", "age_sq"] + TDA_COLS
    state["data_config"].feature_cols = ["age", "bmi", "age_sq"] + TDA_COLS
    state["engineered_feature_transforms"] = {"age_sq": "square",
                                              **{c: "tda" for c in TDA_COLS}}
    state["preprocessing_config_by_model"] = {"ridge": {
        "numeric_features": ["age", "bmi", "age_sq"] + TDA_COLS,
        "numeric_imputation": "median"}}
    state["methodology_log"] = [{"step": "Feature Engineering",
                                 "action": "Created 3 engineered features",
                                 "details": {"techniques": [
                                     "Polynomial degree 2 (full): +1 features",
                                     "TDA (H[0, 1]): +2 features"],
                                     "feature_count": 3}}]
    state["fe_recipe"] = [Step(kind="polynomial", params={"degree": 2}, produced=["age_sq"]),
                          Step(kind="tda", params={"homology_dims": [0, 1]},
                               produced=list(TDA_COLS), mode="manual")]
    prov = WorkflowProvenance()
    prov.record_feature_engineering(
        transforms=["Polynomial degree 2 (full): +1 features", "TDA (H[0, 1]): +2 features"],
        n_created=3, n_before=2, n_after=5)
    state["workflow_provenance"] = prov


def _save_and_restore(state):
    from utils.session_manager import _collect_session_data, _restore_session_data
    archive, _ = _collect_session_data()
    state.clear()
    return _restore_session_data(archive)


def test_the_session_loads_without_the_tda_features_and_says_so(fake_session):
    _session_with_tda(fake_session)
    restored, _, warnings = _save_and_restore(fake_session)
    assert restored > 0

    eng = fake_session["df_engineered"]
    assert not [c for c in eng.columns if c.startswith("TDA_")]
    assert "age_sq" in eng.columns                       # the rest came back
    assert fake_session["engineered_feature_names"] == ["age_sq"]
    assert fake_session["selected_features"] == ["age", "bmi", "age_sq"]
    assert fake_session["data_config"].feature_cols == ["age", "bmi", "age_sq"]
    assert fake_session["engineered_feature_transforms"] == {"age_sq": "square"}
    assert fake_session["preprocessing_config_by_model"]["ridge"]["numeric_features"] == [
        "age", "bmi", "age_sq"]
    assert [s.kind for s in fake_session["fe_recipe"]] == ["polynomial"]
    techniques = fake_session["methodology_log"][0]["details"]["techniques"]
    assert techniques == ["Polynomial degree 2 (full): +1 features"]
    fe = fake_session["workflow_provenance"].feature_engineering
    assert fe.transforms_applied == ["Polynomial degree 2 (full): +1 features"]

    said = [w for w in warnings if "Topological Data Analysis" in w]
    assert len(said) == 1, warnings
    assert "no longer offers TDA features" in said[0]
    assert "were not restored" in said[0]
    assert "TDA_H0_entropy" in said[0]


def test_a_session_without_tda_gets_no_notice(fake_session):
    _populated_state(fake_session)
    _, _, warnings = _save_and_restore(fake_session)
    assert not [w for w in warnings if "Topological" in w], warnings


def test_the_notice_reaches_the_sidebar_list_of_restore_warnings():
    """`render_session_controls` prints every load warning in the sidebar."""
    src = _src("utils/session_manager.py")
    assert '"warnings": load_warnings' in src
    assert 'for w in restore_notice.get("warnings", []):' in src
    assert "_retire_tda_features(warnings)" in src
