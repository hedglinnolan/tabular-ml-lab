"""Marks carried from another group's run say where they came from.

In a cohort study the second group can inherit the first group's marks. The
decision log records that ("... marked for the paper ..., carried from the
sex = F run (sex = M)"), but the Methods described the primary model as chosen
on "the researcher's review of its performance in 5-fold cross-validation and
of the validity checks, recorded before the test set was opened" — a review of
this group's results that the log does not record.
"""
from __future__ import annotations

import os
import sys

import pytest
import streamlit as st

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from ml.holdout_selection import carried_from_of, marked_phrase, marked_primary_phrase  # noqa: E402
from ml.unseen_performance import Basis                                                   # noqa: E402
from utils.paper_marks import export_primary                                              # noqa: E402


@pytest.fixture(autouse=True)
def clean():
    st.session_state.clear()
    yield
    st.session_state.clear()


def test_a_carried_mark_names_the_run_it_came_from():
    said = marked_phrase("5-fold cross-validation", carried_from="sex = F")
    assert "researcher's review" not in said, said
    assert said == ("the marks carried from the sex = F run, recorded for this group "
                    "before its test set was opened")


def test_a_fresh_mark_still_names_the_review():
    said = marked_phrase("5-fold cross-validation")
    assert said.startswith("the researcher's review of its performance in 5-fold"), said


def test_several_carried_marks_keep_the_ranking_clause():
    said = marked_primary_phrase("AUC", "5-fold cross-validation", 2, carried_from="sex = F")
    assert said.startswith("the marks carried from the sex = F run"), said
    assert "of the 2 models marked for the paper, it ranked first" in said, said


def test_the_opening_record_is_where_the_carry_is_read():
    results = {"glm": {"metrics": {"AUC": 0.7},
                       "test_opened": {"at": "t", "basis": "5-fold cross-validation",
                                       "group": "sex = M", "carried_from": "sex = F"}},
               "logreg": {"metrics": {}}}
    assert carried_from_of(results) == "sex = F"
    pick = export_primary(results, "classification",
                          Basis("cv", "5-fold cross-validation", "out-of-fold rows", n_folds=5))
    assert pick["model"] == "glm"
    assert pick["criterion"].startswith("the marks carried from the sex = F run"), pick
