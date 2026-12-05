"""No feature-engineering step is inferred from the other predictor counts.

A session that never opened Feature Engineering exported "The raw dataset
contained 2 predictor variables, feature engineering yielded 3 candidates, and
feature selection retained 2". The engineered count was computed as
`candidate - original`, and the page passed the SELECTED predictors as the
"original" list, so the gap between what selection screened (3) and what it kept
(2) became an engineering step. The count is now what the record holds, or
nothing is said.
"""
from __future__ import annotations

import os
import sys

import pytest
import streamlit as st

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from ml.latex_report import _format_abstract_predictor_sentence  # noqa: E402
from ml.narrative_engine import NarrativeEngine                  # noqa: E402
from ml.publication import _resolve_workflow_feature_counts      # noqa: E402
from utils.workflow_provenance import WorkflowProvenance         # noqa: E402


@pytest.fixture(autouse=True)
def clean():
    st.session_state.clear()
    yield
    st.session_state.clear()


def test_the_resolver_does_not_infer_an_engineered_count():
    st.session_state["selected_features"] = ["feature_1", "feature_3"]
    counts = _resolve_workflow_feature_counts(
        ["feature_1", "feature_3"],
        {"Feature Selection": [{"details": {"n_features_before": 3,
                                            "n_features_after": 2}}]},
        {"feature_cols": ["feature_1", "feature_3"]},
    )
    assert counts["engineered"] is None, counts


def test_the_abstract_names_no_engineering_step_without_a_record():
    said = _format_abstract_predictor_sentence(
        {"original": 2, "candidate": 3, "selected": 2, "engineered": None},
        ["feature_1", "feature_3"])
    assert "feature engineering" not in said.lower(), said


def test_a_recorded_engineering_step_is_still_reported():
    said = _format_abstract_predictor_sentence(
        {"original": 10, "candidate": 13, "selected": 5, "engineered": 3},
        [f"f{i}" for i in range(5)])
    assert "feature engineering yielded 13 candidates" in said, said


def test_the_methods_name_no_engineering_step_without_a_record():
    prov = WorkflowProvenance()
    prov.record_upload("target", "regression", ["feature_1", "feature_2", "feature_3"], 500)
    prov.record_feature_selection(method="consensus", n_before=3, n_after=2,
                                  features_kept=["feature_1", "feature_3"],
                                  consensus_methods=["lasso", "rfe"])
    said = NarrativeEngine(prov, manuscript_context={
        "feature_counts": {"original": 2, "candidate": 3, "selected": 2,
                           "engineered": None},
        "feature_names_for_manuscript": ["feature_1", "feature_3"],
    }).generate().predictor_variables
    assert "Feature engineering" not in said, said


def test_the_page_passes_the_offered_predictors_as_the_original_list():
    path = os.path.join(PROJECT_ROOT, "pages", "10_Report_Export.py")
    with open(path, encoding="utf-8") as fh:
        src = fh.read()
    start = src.index("feature_counts = _resolve_workflow_feature_counts(")
    call = src[start:src.index(")", src.index("data_config=", start)) + 2]
    assert "selected_features" not in call, call
