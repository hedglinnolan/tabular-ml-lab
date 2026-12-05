"""Nothing is called held-out when no test set was sealed.

When no test set is sealed at upload, every page warns that the target-aware
steps see every row and that later performance is not held-out. The export
still described its numbers as held-out ("on the held-out test set", "Model
performance on the held-out test set"). With no seal it now says so in the
Study Design and the limitations, and calls the numbers test-set results.
"""
from __future__ import annotations

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from ml.latex_report import generate_latex_report      # noqa: E402
from ml.narrative_engine import NarrativeEngine        # noqa: E402
from utils.insight_ledger import InsightLedger          # noqa: E402
from utils.workflow_provenance import WorkflowProvenance  # noqa: E402

RESULTS = {"ridge": {"metrics": {"RMSE": 0.99, "R2": 0.60}}}


def _context(sealed):
    return {"selected_model_results": RESULTS, "manuscript_primary_model": None,
            "best_model_by_metric": "ridge", "test_set_sealed": sealed,
            "baseline_results": {"Baseline: Mean": {"metrics": {"RMSE": 1.5}}}}


def _draft(sealed):
    prov = WorkflowProvenance()
    prov.record_upload("target", "regression", ["a", "b"], 500)
    prov.record_split("random", 350, 75, 75, 42) if hasattr(prov, "record_split") else None
    prov.record_training(models_trained=["ridge"])
    return NarrativeEngine(prov, InsightLedger(), manuscript_context=_context(sealed)).generate()


def test_without_a_seal_the_draft_says_so_and_calls_nothing_held_out():
    draft = _draft(False)
    text = draft.to_markdown()
    assert "held-out test set" not in text, text
    assert "No test set was sealed at upload" in draft.study_design, draft.study_design
    assert "no test set was sealed at upload" in draft.discussion, draft.discussion
    assert "achieved R² = 0.6 on the test set" in draft.discussion, draft.discussion


def test_with_a_seal_nothing_changes():
    draft = _draft(True)
    assert "No test set was sealed" not in draft.to_markdown()
    assert "on the held-out test set" in draft.discussion


def test_the_latex_drops_held_out_without_a_seal():
    tex = generate_latex_report(model_results=RESULTS, task_type="regression", n_total=500,
                                n_train=350, n_val=75, n_test=75,
                                manuscript_context=_context(False))
    assert "held-out" not in tex.split(r"\section{Results}")[1].split(r"\section{Discussion}")[0]
    assert "Model performance on the test set" in tex
    assert "evaluated on the same test set achieved" in tex
