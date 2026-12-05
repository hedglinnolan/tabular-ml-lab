"""The abstract reports no single model as "the" result when none is primary.

With no primary model named — a tie among the marked models on the metric that
ranks them — the abstract fell back to the first key of the results dict and
wrote "On the test set, Ridge Regression had an RMSE of 0.9938 ... The model
explained 58% of outcome variance", as if Ridge were the paper's model. It now
gives one clause per reported model and names none as primary.
"""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from ml.latex_report import _build_structured_abstract_sections  # noqa: E402


def _ci(lo, hi):
    return SimpleNamespace(ci_lower=lo, ci_upper=hi)


RESULTS = {"ridge": {"metrics": {"RMSE": 0.9938, "R2": 0.5812}},
           "glm": {"metrics": {"RMSE": 0.9941, "R2": 0.5809}}}
BOOT = {"ridge": {"RMSE": _ci(0.8579, 1.2002)}, "glm": {"RMSE": _ci(0.8586, 1.2011)}}


def _abstract(primary=None, by_metric=None, results=RESULTS):
    ctx = {"selected_model_results": results, "selected_bootstrap_results": BOOT,
           "manuscript_primary_model": primary, "best_model_by_metric": by_metric,
           "models_trained": ["ridge", "glm", "elasticnet", "histgb_reg"],
           "models_marked": list(results)}
    return _build_structured_abstract_sections(
        "regression", "target", 500, 350, 75, 75, results, BOOT,
        manuscript_context=ctx)["results"]


def test_a_tie_gets_one_clause_per_model_and_no_single_model_sentence():
    said = _abstract()
    assert "On the test set, Ridge Regression had an RMSE of 0.9938." not in said, said
    assert "The model explained" not in said, said
    assert "No primary model was named." in said, said
    assert "Ridge Regression had an RMSE of 0.9938 (95% CI: [0.8579, 1.2002])" in said, said
    assert "GLM (OLS/Logistic) had an RMSE of 0.9941 (95% CI: [0.8586, 1.2011])" in said, said


def test_a_named_primary_model_keeps_its_sentence():
    said = _abstract(by_metric="glm")
    assert "On the test set, GLM (OLS/Logistic) had an RMSE of 0.9941" in said, said
    assert "No primary model was named" not in said, said


def test_a_single_reported_model_is_still_the_result():
    said = _abstract(results={"glm": RESULTS["glm"]})
    assert "On the test set, GLM (OLS/Logistic) had an RMSE of 0.9941" in said, said
