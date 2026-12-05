"""The export says which models the test set was opened for, or that it never was.

The report's notes said "All models were evaluated on the same held-out test
set", and the page's banner said "The exported report packages held-out
(lockbox) results", whatever the session did. Only the models marked for the
paper are scored on the test set, and with nothing marked it is never opened.
"""
from __future__ import annotations

import os
import sys

import pytest
import streamlit as st

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.paper_marks import export_banner_context, export_test_set_sentence  # noqa: E402

LABEL = {"glm": "GLM", "ridge": "Ridge Regression", "rf": "Random Forest",
         "histgb_reg": "HGB"}.get


@pytest.fixture(autouse=True)
def clean():
    st.session_state.clear()
    yield
    st.session_state.clear()


def _results(opened):
    out = {m: {"metrics": {}} for m in ("glm", "ridge", "rf", "histgb_reg")}
    for m in opened:
        out[m] = {"metrics": {"RMSE": 1.0}, "test_opened": {"at": "now"}}
    return out


def test_two_of_four_marked_are_named_as_the_only_models_scored():
    said = export_test_set_sentence(_results(["glm", "ridge"]), LABEL)
    assert "All models were evaluated" not in said
    assert said == ("The test set was opened only for the 2 models marked for the paper: "
                    "GLM and Ridge Regression. No other model was scored on it.")


def test_nothing_marked_says_the_test_set_was_never_opened():
    said = export_test_set_sentence(_results([]), LABEL)
    assert said.startswith("The test set was never opened"), said


def test_the_banner_claims_test_results_only_when_some_exist():
    assert "held-out (lockbox) results" not in export_banner_context(_results([]))
    assert "holds no test-set results" in export_banner_context(_results([]))
    assert "test-set results of the models marked" in export_banner_context(_results(["glm"]))


def test_the_page_no_longer_carries_either_fixed_sentence():
    path = os.path.join(PROJECT_ROOT, "pages", "10_Report_Export.py")
    with open(path, encoding="utf-8") as fh:
        src = fh.read()
    assert "All models were evaluated on the same held-out test set" not in src
    assert "packages held-out (lockbox) results" not in src
