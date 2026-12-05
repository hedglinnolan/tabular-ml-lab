"""The draft lists every model trained, then names the ones marked for the paper.

Only the marked models are scored on the test set, so the export hands the
narrative their scores and no others. The narrative then took that dict's keys
as the list of models TRAINED: a run that trained Ridge, ElasticNet, GLM and
gradient boosting and marked two said "The following model candidates were
trained and compared: Ridge Regression, GLM", "compared across 2 candidate
models", and the abstract said "2 models were compared" (and "0 models were
compared" when nothing was marked).

The scores stay restricted to the marked models; only the prose list changes.
"""
from __future__ import annotations

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from ml.latex_report import _build_structured_abstract_sections  # noqa: E402
from ml.narrative_engine import NarrativeEngine                  # noqa: E402
from utils.workflow_provenance import WorkflowProvenance         # noqa: E402

TRAINED = ["ridge", "elasticnet", "glm", "histgb_reg"]
MARKED = ["glm", "ridge"]


def _prov() -> WorkflowProvenance:
    prov = WorkflowProvenance()
    prov.record_upload("target", "regression", ["a", "b", "c"], 500)
    prov.record_training(models_trained=TRAINED, use_cv=True, cv_folds=5,
                         cv_models_run=TRAINED)
    return prov


def _context(marked=MARKED):
    return {
        "selected_model_results": {m: {"metrics": {"RMSE": 1.0, "R2": 0.5}}
                                   for m in marked},
        "manuscript_primary_model": None,
        "best_model_by_metric": None,
        "models_trained": TRAINED,
        "models_marked": list(marked),
        "selected_on_holdout": False,
    }


def test_model_development_lists_all_four_and_names_the_two_marked():
    said = NarrativeEngine(_prov(), manuscript_context=_context()).generate().model_development
    assert ("trained and compared: Ridge Regression, ElasticNet Regression, "
            "GLM (OLS/Logistic), Histogram Gradient Boosting (Regression).") in said, said
    assert ("GLM (OLS/Logistic) and Ridge Regression were marked for the paper; "
            "only they were scored on the test set.") in said, said


def test_the_scores_stay_restricted_to_the_marked_models():
    engine = NarrativeEngine(_prov(), manuscript_context=_context())
    assert set(engine.ctx["metrics_by_model"]) == set(MARKED)
    evaluation = engine.generate().model_evaluation
    assert "ElasticNet" not in evaluation and "Gradient Boosting" not in evaluation, evaluation


def test_the_discussion_counts_every_trained_model():
    said = NarrativeEngine(_prov(), manuscript_context=_context()).generate().discussion
    assert "compared across 4 candidate models" in said, said
    assert "compared across 2 candidate models" not in said, said


def test_the_abstract_counts_every_trained_model_and_names_the_marked():
    ctx = _context()
    sections = _build_structured_abstract_sections(
        "regression", "target", 500, 350, 75, 75,
        ctx["selected_model_results"], {}, manuscript_context=ctx)
    said = sections["methods"]
    assert "2 models were compared" not in said, said
    assert "4 models were trained and compared" in said, said
    assert "marked for the paper and scored on the test set" in said, said


def test_the_abstract_with_nothing_marked_does_not_say_zero_models():
    ctx = _context(marked=[])
    sections = _build_structured_abstract_sections(
        "regression", "target", 500, 350, 75, 75, {}, {}, manuscript_context=ctx)
    said = sections["methods"]
    assert "0 models" not in said, said
    assert ("4 models were trained and compared; none was marked for the paper, "
            "so none was scored on the test set.") in said, said
