"""A three-class outcome: the results say what they computed, and nothing they did not.

Walking Train & Compare with a three-class outcome showed the binary wording
everywhere: calibration slope and calibration-in-the-large columns of dashes
with no reason, "F1 at 0.5" and "Accuracy at 0.5" over labels that come from
the most probable class, a confusion matrix titled "at a 0.5 threshold" with
the classes shown as 0, 1, 2, and a calibration note about "probabilities for
two classes". The decision log also printed the regression GLM as
"GLM (OLS/Logistic) (OLS)".
"""
from __future__ import annotations

import numpy as np
import pytest
import streamlit as st
from sklearn.preprocessing import LabelEncoder

from ml import unseen_performance as up
from utils import train_results_ui as tr


@pytest.fixture(autouse=True)
def clean():
    st.session_state.clear()
    yield
    st.session_state.clear()


def _three_classes():
    st.session_state["f1_classes"] = [0, 1, 2]


def test_the_multiclass_caption_names_the_rule_it_used():
    said = tr.classification_caption("out-of-fold rows", 3)
    assert "0.5" not in said
    assert "highest predicted probability" in said
    assert "two-class outcome only" in said
    binary = tr.classification_caption("out-of-fold rows", 2)
    assert "at least 0.5" in binary


def test_the_performance_table_has_no_calibration_columns_with_three_classes():
    _three_classes()
    rows = [{"model": "logreg", "primary": 0.78, "sd": 0.03, "fold_min": 0.73, "fold_max": 0.82,
             "fold_values": [0.78] * 5, "missing": "",
             "secondary": {"Calibration slope": None, "CITL": None, "F1": 0.6, "Accuracy": 0.62}}]
    basis = up.Basis(up.CV, "5-fold cross-validation", "out-of-fold rows", n_folds=5)
    table = tr._performance_table(rows, "classification", basis, ["logreg"])
    assert "Calibration slope" not in table.columns
    assert "Calibration-in-the-large" not in table.columns
    assert "Accuracy" in table.columns


def test_the_binary_performance_table_keeps_them():
    st.session_state["f1_classes"] = [0, 1]
    rows = [{"model": "logreg", "primary": 0.78, "sd": 0.03, "fold_min": 0.73, "fold_max": 0.82,
             "fold_values": [0.78] * 5, "missing": "",
             "secondary": {"Calibration slope": 1.0, "CITL": 0.0, "F1": 0.6, "Accuracy": 0.62}}]
    basis = up.Basis(up.CV, "5-fold cross-validation", "out-of-fold rows", n_folds=5)
    table = tr._performance_table(rows, "classification", basis, ["logreg"])
    assert {"Calibration slope", "Calibration-in-the-large"} <= set(table.columns)


def test_the_test_table_reads_the_most_probable_class_with_three_classes():
    _three_classes()
    y = np.array([0, 1, 2] * 10)
    proba = np.full((30, 3), 1 / 3)
    mr = {"logreg": {"metrics": {"ROC-AUC": 0.84, "F1": 0.70, "Accuracy": 0.71},
                     "y_test": y, "y_test_proba": proba, "test_scoring": None}}
    table = tr._test_table(mr, ["logreg"], "classification")
    cols = list(table.columns)
    assert not any("0.5" in c for c in cols), cols
    assert "Calibration slope" not in cols and "Calibration-in-the-large" not in cols
    assert cols[:2] == ["Model", "AUC"]


def test_encoded_classes_are_shown_by_their_own_names():
    enc = LabelEncoder().fit(["high", "low", "medium"])
    st.session_state["target_label_encoder"] = enc
    assert tr._class_names(np.array([0, 1, 2])) == ["high", "low", "medium"]
    st.session_state.pop("target_label_encoder")
    assert tr._class_names(np.array([0, 1])) == ["0", "1"]


def test_the_confusion_matrix_title_follows_the_number_of_classes():
    import ast
    import pathlib
    src = (pathlib.Path(tr.__file__)).read_text(encoding="utf-8")
    assert "each row given its most probable class" in src
    fn = next(n for n in ast.walk(ast.parse(src))
              if isinstance(n, ast.FunctionDef) and n.name == "_render_details")
    body = ast.unparse(fn)
    assert "_class_names(classes)" in body
    assert "analyze_confusion_matrix(np.asarray(_class_names(y))" in body
    assert "model_name=model_label(name, task_type)" in body


def test_an_already_qualified_glm_name_is_not_renamed_twice():
    from utils.insight_ledger import _clean_for_manuscript
    said = _clean_for_manuscript("Before the test set was opened, GLM (OLS) and Ridge "
                                 "Regression were marked for the paper.")
    assert "GLM (OLS) and" in said and "(OLS/Logistic) (OLS)" not in said, said
    assert _clean_for_manuscript("glm was trained.").startswith("GLM (OLS/Logistic) was")
