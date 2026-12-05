"""The Methods section says no primary model was named when none was, and why.

The draft used to close Model Development with "The model demonstrating the
best performance on the primary evaluation metric was selected for reporting"
whenever no primary model reached it. That happens in two real sessions: no
model was marked for the paper (the test set was never opened), and the marked
models tied on the metric that ranks them. In neither did any step select a
model, so the sentence described something the run did not do.
"""
from __future__ import annotations

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from ml.narrative_engine import NarrativeEngine          # noqa: E402
from utils.workflow_provenance import WorkflowProvenance  # noqa: E402

FALSE = "selected for reporting"


def _prov(task: str = "regression") -> WorkflowProvenance:
    prov = WorkflowProvenance()
    prov.record_upload("target", task, ["a", "b", "c"], 500)
    prov.record_training(models_trained=["ridge", "glm", "elasticnet", "histgb_reg"],
                         primary_model="", use_cv=True, cv_folds=5,
                         cv_models_run=["ridge", "glm", "elasticnet", "histgb_reg"])
    return prov


def _section(context):
    return NarrativeEngine(_prov(), manuscript_context=context).generate().model_development


def test_a_tie_among_the_marked_models_is_named_with_its_metric():
    said = _section({
        "selected_model_results": {"ridge": {"metrics": {"RMSE": 0.99}},
                                   "glm": {"metrics": {"RMSE": 0.99}}},
        "manuscript_primary_model": None,
        "best_model_by_metric": None,
        "models_marked": ["ridge", "glm"],
        "primary_tied": ["ridge", "glm"],
        "primary_tie_criterion": "the RMSE in 5-fold cross-validation",
        "selected_on_holdout": False,
    })
    assert FALSE not in said, said
    assert "No primary model was named" in said, said
    assert "tied on the RMSE in 5-fold cross-validation" in said, said
    assert "Ridge Regression and GLM" in said, said


def test_no_marked_model_is_stated_as_the_reason():
    said = _section({
        "selected_model_results": {},
        "manuscript_primary_model": None,
        "best_model_by_metric": None,
        "models_marked": [],
        "primary_tied": [],
        "selected_on_holdout": False,
    })
    assert FALSE not in said, said
    assert "No primary model was named: no model was marked for the paper." in said, said


def test_a_caller_that_records_nothing_about_marks_gets_the_bare_fact():
    said = NarrativeEngine(_prov()).generate().model_development
    assert FALSE not in said, said
    assert "No primary model was named." in said, said
    assert "marked" not in said.split("No primary model was named")[-1], said


def test_a_named_primary_model_is_still_named():
    said = _section({
        "selected_model_results": {"ridge": {"metrics": {"RMSE": 0.99}},
                                   "glm": {"metrics": {"RMSE": 1.01}}},
        "manuscript_primary_model": None,
        "best_model_by_metric": "glm",
        "models_marked": ["ridge", "glm"],
        "primary_selection_criteria": "the researcher's review",
        "best_metric_name": "the RMSE in 5-fold cross-validation",
        "selected_on_holdout": False,
    })
    assert "GLM (OLS/Logistic) was the primary model" in said, said
    assert "No primary model was named" not in said, said
