"""The draft's reading note stays in the Markdown and out of the LaTeX Methods.

The Markdown draft opens with "> How to read this draft ...", a note to the
author about which passages are compiled and which are theirs. The LaTeX
converter put the text before the first heading into the Methods section, so the
.tex and the PDF opened their Methods with that note as if it were manuscript
text.
"""
from __future__ import annotations

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from ml.latex_report import generate_latex_report      # noqa: E402
from ml.narrative_engine import NarrativeEngine        # noqa: E402
from utils.workflow_provenance import WorkflowProvenance  # noqa: E402


def _markdown() -> str:
    prov = WorkflowProvenance()
    prov.record_upload("target", "regression", ["a", "b"], 200)
    prov.record_training(models_trained=["ridge"], primary_model="ridge",
                         metrics_by_model={"ridge": {"RMSE": 1.0, "R2": 0.4}})
    return NarrativeEngine(prov).generate().to_markdown()


def test_the_markdown_keeps_the_note():
    assert _markdown().startswith("> **How to read this draft.**")


def test_the_latex_methods_do_not_open_with_the_note():
    tex = generate_latex_report(
        methods_section=_markdown(),
        model_results={"ridge": {"metrics": {"RMSE": 1.0, "R2": 0.4}}},
        task_type="regression", n_total=200, n_train=140, n_val=30, n_test=30)
    assert "How to read this draft" not in tex
    methods = tex.split(r"\section{Methods}", 1)[1].split(r"\section{Results}", 1)[0]
    assert r"\subsection{Study Design}" in methods, methods[:400]


def test_other_text_before_the_first_heading_still_reaches_the_methods():
    draft = ("> **How to read this draft.** A note.\n\n"
             "A line the author wrote before any heading.\n\n"
             "## Methods\n\n### Study Design\n\nA cohort.\n")
    tex = generate_latex_report(methods_section=draft,
                                model_results={"ridge": {"metrics": {"RMSE": 1.0}}},
                                task_type="regression", n_total=200, n_train=140,
                                n_val=30, n_test=30)
    assert "How to read this draft" not in tex
    assert "A line the author wrote before any heading." in tex
