"""The non-test rows are not called training rows.

With a sealed test set the dataset profile is computed on every row that is not
a test row: training and validation together. The export labelled that count
"training rows only, n=510 of 600" beside "420 training, 90 validation", and the
cohort comparison table headed the same kind of count "Trained on" (255) while
the group's manifest reported `n_train` 210. Both now name what they count.
"""
from __future__ import annotations

import ast
import os
import sys
import types
from types import SimpleNamespace

import pytest
import streamlit as st

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.cohort_export import comparison_table  # noqa: E402


@pytest.fixture(autouse=True)
def clean():
    st.session_state.clear()
    yield
    st.session_state.clear()


def _scope_fields():
    path = os.path.join(PROJECT_ROOT, "pages", "10_Report_Export.py")
    with open(path, encoding="utf-8") as fh:
        tree = ast.parse(fh.read(), filename=path)
    fn = next(n for n in tree.body
              if isinstance(n, ast.FunctionDef) and n.name == "_profile_scope_fields")
    module = types.ModuleType("_scope_probe")
    module.st = st
    module.__dict__.update(Dict=dict, Any=object)
    exec(compile(ast.Module(body=[fn], type_ignores=[]), path, "exec"), module.__dict__)
    return module._profile_scope_fields


def test_the_profile_scope_names_training_and_validation_together():
    st.session_state["dataset_profile_scope"] = {
        "rows": "training", "n_rows": 510, "n_rows_total": 600,
        "reason": "held-out test rows are excluded to prevent selection leakage"}
    note = _scope_fields()()["row_scope_note"]
    assert "training rows only" not in note, note
    assert note.startswith("non-test rows only (training and validation together), n=510 of 600"), note


def test_the_cohort_comparison_does_not_call_non_test_rows_trained_on():
    runs = [SimpleNamespace(label="F", n_train=255, n_test=45, metrics={"AUC": 0.7},
                            dropped_features=[], seal_opens=1),
            SimpleNamespace(label="M", n_train=255, n_test=44, metrics={"AUC": 0.68},
                            dropped_features=[], seal_opens=1)]
    table = comparison_table(runs)
    assert "Trained on" not in table.columns, list(table.columns)
    assert "Training + validation rows" in table.columns, list(table.columns)
