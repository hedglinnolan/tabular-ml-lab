"""A classification model's headline is discrimination and calibration.

Train & Compare reports test-set performance as the AUC with its bootstrap
interval, the calibration slope and calibration-in-the-large, then F1 and
accuracy read at the 0.5 threshold. The export led with accuracy and an
unlabelled F1 instead: "achieved accuracy = 0.6556 on the held-out test set",
"On the test set, Logistic Regression had F1 0.4895. Discrimination was
supported by an AUC of 0.7184", and a LaTeX table of Accuracy, F1, ROC-AUC.
Every surface now states the same headline in the same order and names.
"""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import streamlit as st

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from ml.headline_metrics import headline_by_model, calibration_on_test_rows  # noqa: E402
from ml.latex_report import _build_structured_abstract_sections, generate_latex_report  # noqa: E402
from ml.narrative_engine import NarrativeEngine  # noqa: E402
from utils.workflow_provenance import WorkflowProvenance  # noqa: E402


@pytest.fixture(autouse=True)
def clean():
    st.session_state.clear()
    yield
    st.session_state.clear()


def _result(seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, 200)
    p1 = np.clip(0.35 * y + rng.uniform(0.1, 0.6, 200), 0.01, 0.99)
    proba = np.column_stack([1 - p1, p1])
    return {"metrics": {"Accuracy": 0.6556, "F1": 0.7559, "ROC-AUC": 0.6582,
                        "LogLoss": 0.63},
            "y_test": y, "y_test_pred": (p1 >= 0.5).astype(int), "y_test_proba": proba,
            "test_opened": {"at": "t"}}


def _ci(lo, hi):
    return SimpleNamespace(ci_lower=lo, ci_upper=hi)


def _context():
    results = {"glm": _result(0), "logreg": _result(1)}
    boot = {"glm": {"AUC": _ci(0.535, 0.770), "F1": _ci(0.70, 0.80)},
            "logreg": {"AUC": _ci(0.542, 0.778)}}
    return {"selected_model_results": results, "selected_bootstrap_results": boot,
            "manuscript_primary_model": None, "best_model_by_metric": "glm",
            "models_trained": ["glm", "logreg"], "models_marked": ["glm", "logreg"],
            "test_headline_by_model": headline_by_model("classification", results, boot),
            "selected_on_holdout": False}


def _draft():
    prov = WorkflowProvenance()
    prov.record_upload("status", "classification", ["a", "b"], 600)
    prov.record_training(models_trained=["glm", "logreg"])
    return NarrativeEngine(prov, manuscript_context=_context()).generate()


def test_the_headline_has_the_auc_interval_and_the_calibration_pair():
    parts = _context()["test_headline_by_model"]["glm"]
    labels = [p[0] for p in parts]
    assert labels[:3] == ["AUC", "Calibration slope", "Calibration-in-the-large"], labels
    assert labels[3:] == ["F1 at the 0.5 threshold", "Accuracy at the 0.5 threshold"], labels
    assert parts[0][2] == (0.535, 0.770)
    cal = calibration_on_test_rows(_result(0))
    assert cal["slope"] is not None and cal["citl"] is not None


def test_the_results_lead_with_the_auc_and_label_the_threshold():
    said = _draft().results
    assert "accuracy = 0.6556, F1" not in said, said
    lead = said.split("On the test set, the primary model, GLM (OLS/Logistic), had ")[1]
    assert lead.startswith("AUC = 0.658 (95% CI: 0.535–0.770), calibration slope = "), lead
    assert "calibration-in-the-large = " in lead, lead
    assert "F1 at the 0.5 threshold = 0.756" in lead, lead
    assert "accuracy at the 0.5 threshold = 0.656" in lead, lead


def test_the_discussion_and_conclusions_do_not_headline_accuracy():
    said = _draft().discussion
    assert "achieved accuracy" not in said, said
    assert "achieved AUC = 0.658 (95% CI: 0.535–0.770), calibration slope = " in said, said
    assert "with AUC = 0.658" in said.split("### Conclusions")[1], said


def test_the_abstract_leads_with_the_auc_and_calibration():
    ctx = _context()
    said = _build_structured_abstract_sections(
        "classification", "status", 600, 420, 90, 90, ctx["selected_model_results"],
        ctx["selected_bootstrap_results"], manuscript_context=ctx)["results"]
    assert "had F1 0." not in said and "Discrimination was supported" not in said, said
    assert said.startswith("On the test set, GLM (OLS/Logistic) had AUC = 0.658 "
                           "(95% CI: 0.535–0.770), calibration slope = "), said


def test_the_latex_table_columns_follow_train_and_compare():
    ctx = _context()
    tex = generate_latex_report(model_results=ctx["selected_model_results"],
                                bootstrap_results=ctx["selected_bootstrap_results"],
                                task_type="classification", n_total=600, n_train=420,
                                n_val=90, n_test=90, manuscript_context=ctx)
    table = tex.split(r"\label{tab:model_performance}")[1].split(r"\end{table}")[0]
    header = next(l for l in table.splitlines() if l.startswith("Model &"))
    assert header.startswith(r"Model & AUC [95\% CI] & Calibration slope & "
                             r"Calibration-in-the-large & F1 at the 0.5 threshold"), header
    assert "0.658 [0.535, 0.770]" in table, table
    assert "read at the 0.5 probability threshold" in tex


def test_the_latex_calibration_sentence_uses_the_page_name():
    from ml.latex_report import _calibration_prose_by_model
    said = " ".join(_calibration_prose_by_model({"glm": {"weak_slope": 0.91,
                                                         "weak_intercept": -0.02}}))
    assert "weak calibration slope" not in said, said
    assert "calibration slope = 0.910" in said, said


def test_report_md_reads_the_same_headline():
    with open(os.path.join(PROJECT_ROOT, "pages", "10_Report_Export.py"), encoding="utf-8") as fh:
        src = fh.read()
    assert "**Test Accuracy:**" not in src
    assert "primary_metric = 'F1' if 'F1' in best_model['metrics'] else 'Accuracy'" not in src
    assert "_report_headline(best_model_key)" in src
