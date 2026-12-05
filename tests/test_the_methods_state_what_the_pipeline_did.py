"""The Methods state the procedures the pipeline ran, with the details it recorded.

The compiled draft named stability selection among the consensus methods and
said nothing about it; called the GLM a model without saying it is unpenalized,
beside a Logistic Regression whose penalty it did not name; said nothing about
the LASSO's rule with three or more classes; described missing data as "median
imputation" (read from one field) though categorical columns and missing-value
indicators were handled too; and said nothing about the rows explainability and
sensitivity analyses used. Each is now stated from what the session recorded.
"""
from __future__ import annotations

import os
import sys

import pytest
import streamlit as st

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from ml.narrative_engine import NarrativeEngine          # noqa: E402
from utils.workflow_provenance import WorkflowProvenance  # noqa: E402


@pytest.fixture(autouse=True)
def clean():
    st.session_state.clear()
    yield
    st.session_state.clear()


LOGGED = {
    "Feature Selection": [{"details": {"stability": {"q": 5, "cutoff": 0.6,
                                                     "pfer_bound": 0.69, "n_subsamples": 100}}}],
    "Explainability": [{"details": {
        "analyses": ["permutation_importance", "shap"],
        "models": ["glm", "logreg"],
        "models_by_analysis": {"permutation_importance": ["glm", "logreg"], "shap": ["glm"]},
        "rows": {"part": "val", "n": 90},
        "test_rows_models_by_analysis": {"permutation_importance": ["glm"]},
        "n_test_rows": 90}}],
    "Sensitivity Analysis": [
        {"action": "Ran seed stability analysis",
         "details": {"model": "glm", "n_seeds": 8, "metric": "AUC", "rows": "development",
                     "n_development_rows": 510, "n_training_rows": 420,
                     "n_validation_rows": 90, "n_held_out_per_seed": 102}},
        {"action": "Ran feature dropout analysis",
         "details": {"model": "glm", "n_features_tested": 5, "metric": "AUC",
                     "rows": {"part": "val", "n": 90}}}],
}


def _draft(**extra):
    prov = WorkflowProvenance()
    prov.record_upload("status", "classification", ["a", "b", "c", "d"], 600)
    prov.record_feature_selection(method="consensus", n_before=4, n_after=3,
                                  features_kept=["a", "b", "c"],
                                  consensus_methods=["lasso", "rfe", "stability"])
    prov.record_training(models_trained=["glm", "logreg"],
                         hyperparameters={"logreg": {"C": 1.0, "penalty": "l2"}})
    prov.record_sensitivity(seed_stability=True, feature_dropout=True)
    context = {"logged_steps": LOGGED,
               "explainability_methods": ["permutation_importance", "shap"],
               "missing_data_by_model": {
                   "glm": {"numeric_imputation": "median",
                           "categorical_imputation": "most_frequent",
                           "numeric_missing_indicators": True},
                   "logreg": {"numeric_imputation": "median",
                              "categorical_imputation": "most_frequent",
                              "numeric_missing_indicators": True}}}
    context.update(extra)
    return NarrativeEngine(prov, manuscript_context=context).generate()


def test_stability_selection_is_stated_with_q_the_cutoff_and_the_bound():
    said = _draft().predictor_variables
    assert "Meinshausen and Bühlmann" in said, said
    assert "until 5 features had entered" in said and "at least 60%" in said, said
    assert "at most 0.69" in said, said


def test_the_lasso_rule_for_three_or_more_classes_is_stated_when_it_applied():
    assert "any class's coefficient" not in _draft().predictor_variables
    said = _draft(lasso_any_class=True).predictor_variables
    assert "LASSO kept a predictor when any class's coefficient for it was non-zero" in said


def test_the_glm_is_unpenalized_and_the_logistic_penalty_is_named():
    said = _draft().model_development
    assert "GLM (OLS/Logistic) was fitted without a penalty: unpenalized " \
           "maximum-likelihood logistic regression." in said, said
    assert "Logistic Regression was trained with an L2 penalty, C=1" in said, said


def test_missing_data_states_both_strategies_and_the_indicators():
    said = _draft().missing_data
    assert said.startswith("Missing values were imputed within each model's preprocessing "
                           "pipeline, numeric predictors with the median and categorical "
                           "predictors with the most frequent category"), said
    assert "indicator column" in said, said


def test_explainability_names_the_method_metric_and_rows():
    said = _draft().explainability
    assert "decrease in accuracy" in said, said
    # Models by their display names, never the session keys.
    assert "for GLM (OLS/Logistic) and Logistic Regression" in said, said
    assert "glm, logreg" not in said, said
    assert "90 validation observations" in said, said
    assert "test" in said and "marked for the paper" in said, said


def test_sensitivity_names_the_rows():
    said = _draft().sensitivity_analysis
    assert "510 development observations" in said, said
    assert "the test set was not used" in said, said
    assert "scored on the 90 validation observations" in said, said
