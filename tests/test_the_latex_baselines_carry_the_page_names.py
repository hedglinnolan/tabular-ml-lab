"""The LaTeX baselines carry the names Train & Compare gives them.

The manuscript listed "Baseline: Logistic Regression (Accuracy = ..., F1 = ...)"
beside the researcher's own "Logistic Regression", while the page calls the
baseline "Plain logistic regression", and its F1 did not say which class it
was for. The manuscript now uses the page's names and the recorded F1 label.
"""
from __future__ import annotations

import os
import sys

import pytest
import streamlit as st

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from ml.baseline_models import baseline_display_name  # noqa: E402
from ml.eval import F1_LABEL_KEY                       # noqa: E402
from ml.latex_report import generate_latex_report     # noqa: E402


@pytest.fixture(autouse=True)
def clean():
    st.session_state.clear()
    yield
    st.session_state.clear()


def test_the_names_match_the_page():
    assert baseline_display_name("Baseline: Logistic Regression") == "Plain logistic regression"
    assert baseline_display_name("Baseline: Mean") == "Predict the mean"


def test_the_manuscript_sentence_uses_them_and_labels_f1():
    st.session_state[F1_LABEL_KEY] = "F1 (event: deficient)"
    tex = generate_latex_report(
        model_results={"glm": {"metrics": {"ROC-AUC": 0.66, "F1": 0.75, "Accuracy": 0.65}}},
        task_type="classification", n_total=600, n_train=420, n_val=90, n_test=90,
        manuscript_context={
            "selected_model_results": {"glm": {"metrics": {"ROC-AUC": 0.66, "F1": 0.75}}},
            "baseline_results": {
                "Baseline: Majority Class": {"metrics": {"Accuracy": 0.6, "F1": 0.75}},
                "Baseline: Logistic Regression": {"metrics": {"Accuracy": 0.64, "F1": 0.74,
                                                              "ROC-AUC": 0.65}}}})
    assert "Baseline: Logistic Regression" not in tex
    assert "Plain logistic regression (Accuracy = 0.6400, F1 (event: deficient) = 0.7400" in tex
    assert "Predict the majority class (" in tex
