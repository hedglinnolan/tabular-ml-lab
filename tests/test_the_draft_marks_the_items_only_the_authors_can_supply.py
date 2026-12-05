"""The draft marks the TRIPOD+AI items only the authors can supply.

Health inequalities (3c), the dates of the data (5b), the setting (6a),
treatments (6c), fairness (14), ethical approval (17), funding, conflicts,
protocol, registration and data sharing (18a-e) and patient and public
involvement (19) had no place in the draft at all, so their absence read like
items the study had nothing to report on. Each is now a marked gap in both the
Markdown draft and the LaTeX manuscript.
"""
from __future__ import annotations

import os
import re
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from ml.latex_report import generate_latex_report      # noqa: E402
from ml.narrative_engine import NarrativeEngine        # noqa: E402
from utils.workflow_provenance import WorkflowProvenance  # noqa: E402

ITEMS = ["3c", "5b", "6a", "6c", "14", "17", "18a", "18b", "18c", "18d", "18e", "19"]


def _markdown():
    prov = WorkflowProvenance()
    prov.record_upload("y", "regression", ["a", "b"], 200)
    prov.record_training(models_trained=["ridge"], primary_model="ridge",
                         metrics_by_model={"ridge": {"RMSE": 1.0}})
    return NarrativeEngine(prov).generate().to_markdown()


def _marked(text, item):
    return re.search(r"\[INVESTIGATOR: [^\]]*\(TRIPOD\+AI " + re.escape(item) + r"\)\.\]", text)


def test_every_author_only_item_is_a_marked_gap_in_the_markdown():
    md = _markdown()
    missing = [i for i in ITEMS if not _marked(md, i)]
    assert not missing, missing
    assert "## Declarations" in md
    assert "### Ethical Approval" in md and "### Fairness" in md


def test_every_author_only_item_is_a_marked_gap_in_the_latex():
    tex = generate_latex_report(methods_section=_markdown(),
                                model_results={"ridge": {"metrics": {"RMSE": 1.0}}},
                                task_type="regression", n_total=200, n_train=140,
                                n_val=30, n_test=30)
    flat = tex.replace(r"\_", "_").replace(r"\textbf{", "").replace(r"\%", "%")
    missing = [i for i in ITEMS if f"(TRIPOD+AI {i})" not in flat]
    assert not missing, missing
    assert r"\section*{Declarations}" in tex
    assert "Unmapped Compiled Draft Sections" not in tex
