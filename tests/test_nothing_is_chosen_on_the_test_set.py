"""Nothing is chosen on the test set: the export's primary model is a marked one.

Owner decision D14. The test set opens only for the models the researcher
marks for the paper, and it chooses nothing. Report Export used to rank the
opened models on their TEST metrics (`_get_export_best_model`), call the winner
"best by held-out metric", and record `selected_on_holdout=True`, so the
Methods said the primary model was selected on the held-out set. The Results
and Discussion drafts did the same on their own (lowest RMSE, "strongest",
"best overall performance"), and the test-stage coach ranked the opened models
to find a "top two" and invited the researcher to prefer the simpler one.

Now the primary model is the only marked model, or, among several, the one
`ml.unseen_performance` ranks first on the rows that decided performance
(cross-validation, else the validation set). Every fixture below gives the
test metrics a ranking that disagrees with the cross-validated one, so any
path that read them would change the answer.
"""
from __future__ import annotations

import ast
import pathlib

import numpy as np
import pytest
import streamlit as st

from ml import unseen_performance as up
from utils import paper_marks as pm

ROOT = pathlib.Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def clean():
    st.session_state.clear()
    yield
    st.session_state.clear()


def _cv(folds, n=100):
    k = len(folds)
    fid = np.repeat(np.arange(k), n // k)
    y = np.linspace(0, 1, len(fid))
    return {"folds": k, "fold_failures": None, "primary": "RMSE",
            "fold_metrics": {"RMSE": list(folds), "MAE": [f * 0.8 for f in folds],
                             "R2": [0.5] * k},
            "oof": {"pred": y + 0.1, "proba": None, "fold_id": fid, "y": y,
                    "classes": None}}


def _opened(at="2026-12-04T10:00:00", basis="5-fold cross-validation"):
    return {"at": at, "basis": basis, "group": "", "carried_from": None}


def _results():
    """GLM ranks first in cross-validation; RF has the best TEST RMSE.

    RF, GLM and Ridge are marked (opened); KNN has the best cross-validated
    RMSE of all and was not marked.
    """
    return {
        "rf": {"metrics": {"RMSE": 1.0, "R2": 0.95}, "test_opened": _opened(),
               "cv_results": _cv([4.4, 4.6, 4.5, 4.7, 4.3])},
        "glm": {"metrics": {"RMSE": 9.0, "R2": 0.10}, "test_opened": _opened(),
                "cv_results": _cv([4.0, 4.1, 3.9, 4.2, 4.0])},
        "ridge": {"metrics": {"RMSE": 5.0, "R2": 0.50}, "test_opened": _opened(),
                  "cv_results": _cv([4.2, 4.3, 4.1, 4.4, 4.2])},
        "knn_reg": {"metrics": {}, "cv_results": _cv([3.0, 3.1, 2.9, 3.2, 3.0])},
    }


BASIS = up.Basis(up.CV, "5-fold cross-validation", "out-of-fold rows", n_folds=5)


# ── the pure choice ─────────────────────────────────────────────────────────

def test_one_marked_model_is_the_primary_model():
    res = _results()
    assert up.primary_among(res, ["glm"], "regression", BASIS) == ("glm", [])


def test_several_marked_models_are_ranked_on_cross_validation_not_the_test_set():
    res = _results()
    model, tied = up.primary_among(res, ["rf", "glm", "ridge"], "regression", BASIS)
    assert (model, tied) == ("glm", []), "RF has the best test RMSE; GLM ranks first in CV"


def test_a_tie_on_unseen_rows_names_no_primary_model():
    res = _results()
    res["ridge"]["cv_results"] = _cv([4.0, 4.1, 3.9, 4.2, 4.0])
    model, tied = up.primary_among(res, ["rf", "glm", "ridge"], "regression", BASIS)
    assert model is None and sorted(tied) == ["glm", "ridge"]


def test_the_export_primary_is_marked_and_never_an_unmarked_better_model():
    res = _results()
    pick = pm.export_primary(res, "regression", BASIS)
    assert pick["marked"] == ["rf", "glm", "ridge"]
    assert pick["model"] == "glm", "KNN ranks first in CV but was not marked"
    assert pick["criterion_name"] == "the RMSE in 5-fold cross-validation"
    assert "ranked first on the RMSE in 5-fold cross-validation" in pick["criterion"]
    assert "recorded before the test set was opened" in pick["criterion"]
    assert "held-out" not in pick["criterion"]


def test_the_export_primary_is_ranked_among_the_models_the_export_includes():
    pick = pm.export_primary(_results(), "regression", BASIS, among=["rf", "ridge"])
    assert pick["model"] == "ridge" and pick["marked"] == ["rf", "ridge"]


def test_the_validation_set_ranks_when_cross_validation_is_off():
    rng = np.random.default_rng(0)
    y = rng.normal(size=200)
    res = {
        "rf": {"metrics": {"RMSE": 0.1}, "test_opened": _opened(basis="validation set (n=200)"),
               "y_val": y, "y_val_pred": y + rng.normal(scale=1.0, size=200)},
        "glm": {"metrics": {"RMSE": 9.0}, "test_opened": _opened(basis="validation set (n=200)"),
                "y_val": y, "y_val_pred": y + rng.normal(scale=0.3, size=200)},
    }
    basis = up.basis_for(res, use_cv=False)
    pick = pm.export_primary(res, "regression", basis)
    assert pick["model"] == "glm"
    assert pick["criterion_name"] == "the RMSE on the validation set (n=200)"


def test_the_record_names_the_ranked_primary_and_no_selection_on_the_test_set():
    from utils.workflow_provenance import get_provenance
    prov = get_provenance()
    prov.record_training(models_trained=["rf", "glm", "ridge", "knn_reg"])
    pm.record_opening_in_provenance(_results(), BASIS.label, "regression", BASIS)
    assert prov.training.primary_model == "glm"
    assert prov.training.selected_on_holdout is False
    assert "ranked first" in prov.training.selection_criteria
    assert set(prov.training.metrics_by_model) == {"rf", "glm", "ridge"}


# ── the export page uses it ─────────────────────────────────────────────────

def _page10():
    return (ROOT / "pages" / "10_Report_Export.py").read_text(encoding="utf-8")


def test_report_export_ranks_no_model_on_its_test_metrics():
    src = _page10()
    tree = ast.parse(src)
    names = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    assert "_get_export_best_model" not in names
    prim = next(n for n in ast.walk(tree)
                if isinstance(n, ast.FunctionDef) and n.name == "_get_export_primary")
    body = "\n".join(ast.unparse(s) for s in prim.body[1:])      # past the docstring
    assert "export_primary" in body and "metrics" not in body
    for stale in ("Best by current held-out metric", "Best Model (by held-out",
                  "current best held-out metric winner", "describe best-by-metric only",
                  "Best model: **"):
        assert stale not in src, stale


def test_only_marked_models_can_be_reported_or_named_primary():
    """The report's model list, and so the manuscript-primary choices, came from
    every trained model; an unmarked one could be named primary."""
    src = _page10()
    assert "all_model_names = list(model_results.keys()) if model_results else []" in src
    assert "all_model_names = list(trained_models.keys())" not in src
    assert 'primary_options = [' in src and '+ selected_for_report' in src


def test_the_export_context_says_nothing_was_chosen_on_the_test_set():
    src = _page10()
    assert "'selected_on_holdout': False" in src
    assert "'primary_selection_criteria': primary_selection_criteria" in src


# ── the drafts say so ───────────────────────────────────────────────────────

def _draft(context):
    from ml.narrative_engine import NarrativeEngine
    from utils.workflow_provenance import WorkflowProvenance
    prov = WorkflowProvenance()
    prov.record_upload("glucose", "regression", ["age", "bmi"], 500)
    prov.record_training(models_trained=["rf", "glm", "ridge"],
                         metrics_by_model={k: v["metrics"] for k, v in _results().items()
                                           if v.get("test_opened")})
    return NarrativeEngine(prov, manuscript_context=context).generate()


def _export_context():
    pick = pm.export_primary(_results(), "regression", BASIS)
    return {"manuscript_primary_model": None, "best_model_by_metric": pick["model"],
            "best_metric_name": pick["criterion_name"],
            "primary_selection_criteria": pick["criterion"], "selected_on_holdout": False}


def test_the_methods_name_the_marked_primary_and_its_unseen_criterion():
    said = _draft(_export_context()).model_development
    assert "GLM" in said or "Generalized Linear" in said or "glm" in said.lower(), said
    assert "ranked first on the RMSE in 5-fold cross-validation" in said, said
    assert "optimistic" not in said, "nothing was chosen on the held-out set"
    assert "scored best on the held-out" not in said


def test_the_results_and_discussion_rank_nothing_on_the_test_set():
    draft = _draft(_export_context())
    for section in (draft.results, draft.discussion.split("### Comparison")[0]):
        low = section.lower()
        for ranking in ("best overall", "best point-estimate", "lowest rmse",
                        "strongest", "outperformed", "comparable to"):
            assert ranking not in low, (ranking, section)
    assert "the primary model," in draft.results


def test_with_no_primary_named_the_results_single_out_no_model():
    from ml.narrative_engine import NarrativeEngine
    from utils.workflow_provenance import WorkflowProvenance
    prov = WorkflowProvenance()
    prov.record_upload("glucose", "regression", ["age"], 500)
    prov.record_training(models_trained=["rf", "glm"],
                         metrics_by_model={"rf": {"RMSE": 1.0, "R2": 0.9},
                                           "glm": {"RMSE": 9.0, "R2": 0.1}})
    results = NarrativeEngine(prov).generate().results
    assert "Random Forest" not in results and "primary model" not in results, results


# ── the test-stage coach ranks nothing ─────────────────────────────────────

class _CI:
    def __init__(self, lo, hi):
        self.ci_lower, self.ci_upper = lo, hi


def test_overlapping_test_intervals_are_reported_without_a_ranking_or_advice():
    from ml.model_coach import run_post_training_diagnostics
    res = {"glm": {"metrics": {"RMSE": 2.3}}, "rf": {"metrics": {"RMSE": 2.0}}}
    boot = {"glm": {"RMSE": _CI(1.9, 2.6)}, "rf": {"RMSE": _CI(1.8, 2.4)}}
    hits = [f for f in run_post_training_diagnostics(res, "regression", bootstrap_results=boot,
                                                     stage="test")
            if f["id"] == "train_ci_overlap_top_models"]
    assert hits
    f = hits[0]
    text = " ".join(str(f[k]) for k in ("finding", "implication", "recommended_action",
                                         "manuscript_text"))
    for word in ("top two", "best", "prefer", "simpler", "ranking"):
        assert word not in text.lower(), (word, text)
    assert f["finding"].index("GLM" if "GLM" in f["finding"] else "glm") < f["finding"].index("Random Forest" if "Random Forest" in f["finding"] else "rf"), (
        "models are named in the order given, not by their test scores")


def test_the_test_stage_findings_name_no_best_model():
    from ml.model_coach import run_post_training_diagnostics
    y = np.array([0] * 80 + [1] * 20)
    reg = {"glm": {"metrics": {"R2": 0.05, "RMSE": 3.0}}, "rf": {"metrics": {"R2": 0.10, "RMSE": 2.0}}}
    clf = {"glm": {"metrics": {"Accuracy": 0.79, "ROC-AUC": 0.55}, "y_test": y},
           "rf": {"metrics": {"Accuracy": 0.80, "ROC-AUC": 0.58}, "y_test": y}}
    found = (run_post_training_diagnostics(reg, "regression", stage="test")
             + run_post_training_diagnostics(clf, "classification", stage="test"))
    assert {f["id"] for f in found} >= {"train_low_performance", "train_accuracy_below_nir"}
    for f in found:
        text = f"{f['finding']} {f.get('manuscript_text', '')}"
        assert "best model" not in text.lower() and "best accuracy" not in text.lower(), text
