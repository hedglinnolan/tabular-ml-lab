"""The Results point to where the per-model numbers are, not to a missing table.

The Results said "Performance across all candidate models is summarized in
Table 1." In the .tex, Table 1 is the population table and the performance
table is the next one; the Markdown draft has no table at all. The per-model
test-set numbers are in Model Evaluation, and the sentence now says so.
"""
from __future__ import annotations

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from ml.narrative_engine import NarrativeEngine          # noqa: E402
from utils.workflow_provenance import WorkflowProvenance  # noqa: E402


def _draft(metrics):
    prov = WorkflowProvenance()
    prov.record_upload("target", "regression", ["a", "b"], 500)
    prov.record_training(models_trained=["ridge", "glm", "rf"],
                         metrics_by_model=metrics)
    return NarrativeEngine(prov).generate()


def test_two_scored_models_are_pointed_to_model_evaluation():
    draft = _draft({"ridge": {"RMSE": 1.0}, "glm": {"RMSE": 1.1}})
    assert "Table 1" not in draft.results, draft.results
    assert "given under Model Evaluation above" in draft.results, draft.results
    assert "**Ridge Regression**" in draft.model_evaluation


def test_one_scored_model_needs_no_pointer():
    draft = _draft({"glm": {"RMSE": 1.1}})
    assert "Model Evaluation above" not in draft.results, draft.results
