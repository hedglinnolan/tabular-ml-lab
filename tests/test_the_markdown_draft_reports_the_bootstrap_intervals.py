"""The Markdown draft reports each test-set number with its bootstrap interval.

Model Evaluation and Results look for `<metric>_ci_lower` / `_ci_upper` keys,
which no producer ever wrote, so methods_section.md printed every test-set
number bare while the LaTeX table beside it showed the bootstrap intervals.
The export's intervals now reach the draft.
"""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from ml.narrative_engine import NarrativeEngine          # noqa: E402
from utils.workflow_provenance import WorkflowProvenance  # noqa: E402


def _ci(lo, hi):
    return SimpleNamespace(ci_lower=lo, ci_upper=hi)


def test_model_evaluation_and_results_carry_the_intervals():
    prov = WorkflowProvenance()
    prov.record_upload("target", "regression", ["a", "b"], 500)
    prov.record_training(models_trained=["ridge", "glm"])
    draft = NarrativeEngine(prov, manuscript_context={
        "selected_model_results": {"ridge": {"metrics": {"RMSE": 0.9938, "R2": 0.5812}},
                                   "glm": {"metrics": {"RMSE": 0.9941, "R2": 0.5809}}},
        "selected_bootstrap_results": {"ridge": {"RMSE": _ci(0.8579, 1.2002),
                                                 "R2": _ci(0.4301, 0.7048)},
                                       "glm": {"RMSE": _ci(0.8586, 1.2011)}},
        "manuscript_primary_model": None, "best_model_by_metric": "ridge",
    }).generate()
    evaluation = draft.model_evaluation
    assert "root mean squared error (RMSE)=0.9938 (95% CI: 0.8579–1.2)" in evaluation, evaluation
    assert "coefficient of determination (R²)=0.5812 (95% CI: 0.4301–0.7048)" in evaluation, evaluation
    assert "_ci_lower" not in evaluation
    assert "R² = 0.5812 (95% CI: 0.4301–0.7048)" in draft.results, draft.results
