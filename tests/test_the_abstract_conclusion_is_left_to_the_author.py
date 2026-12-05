"""The abstract's conclusion is left to the author.

It printed "These results indicate measurable predictive signal but still leave
substantial unexplained variation" (regression) or "...that requires domain
interpretation before use" (classification) whatever the results were — an
AUC of 0.52 got the same sentence as 0.92. Only the author's gap remains.
"""
from __future__ import annotations

import os
import sys

import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from ml.latex_report import _build_structured_abstract_sections  # noqa: E402


@pytest.mark.parametrize("task,metrics", [
    ("regression", {"RMSE": 1.0, "R2": 0.02}),
    ("classification", {"ROC-AUC": 0.52, "F1": 0.1, "Accuracy": 0.5}),
])
def test_no_fixed_verdict_is_printed_and_the_gap_remains(task, metrics):
    results = {"glm": {"metrics": metrics}}
    said = _build_structured_abstract_sections(
        task, "y", 500, 350, 75, 75, results, {},
        manuscript_context={"selected_model_results": results,
                            "best_model_by_metric": "glm"})["conclusions"]
    assert "measurable predictive signal" not in said, said
    assert said.startswith("[INVESTIGATOR: interpret the practical importance"), said
