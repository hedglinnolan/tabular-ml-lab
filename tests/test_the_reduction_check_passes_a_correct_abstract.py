"""The abstract reduction check passes a correct abstract when engineering added
as many columns as selection removed.

Feature engineering took 10 predictors to 11 and selection kept 10. The abstract
said so correctly ("feature engineering yielded 11 candidates, and feature
selection retained 10 predictors"), and the check failed it because the original
count equalled the selected one, which blocked the download until the author
overrode a correct draft. Selection reduces the set it screened: 11, not 10.
"""
from __future__ import annotations

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from ml.manuscript_validator import validate_manuscript_bundle  # noqa: E402

NAME = "Abstract feature-selection language matches actual reduction"


def _check(feature_counts, abstract):
    report = validate_manuscript_bundle(
        manuscript_context={"feature_counts": feature_counts,
                            "feature_names_for_manuscript": [f"f{i}" for i in range(10)]},
        methods_text="## Methods\n",
        report_text=f"## Abstract (Draft)\n\n**Methods:** {abstract}\n",
        latex_text="",
        task_type="regression",
    )
    return next(c for c in report.checks if c.name == NAME)


def test_ten_to_eleven_to_ten_passes():
    check = _check({"original": 10, "candidate": 11, "selected": 10, "engineered": 1},
                   "The raw dataset contained 10 predictor variables, feature engineering "
                   "yielded 11 candidates, and feature selection retained 10 predictors "
                   "for final modeling.")
    assert check.status == "PASS", check.detail


def test_no_reduction_at_all_still_fails_reduction_language():
    check = _check({"original": 10, "candidate": 10, "selected": 10},
                   "Feature selection reduced the set and retained 10 predictors.")
    assert check.status == "FAIL", check.detail
