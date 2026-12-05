"""A multiclass model's coefficient table names each class.

With three or more outcome classes a logistic model holds one row of
coefficients per class. The report printed `coef[0]`, the first class's row,
unlabelled, as if it were the model's coefficients. Every class now gets its
own column, headed by the class.
"""
from __future__ import annotations

import ast
import os
import types
from typing import Any, List, Optional

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAGE = os.path.join(PROJECT_ROOT, "pages", "10_Report_Export.py")


def _fns():
    with open(PAGE, encoding="utf-8") as fh:
        tree = ast.parse(fh.read())
    wanted = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in
              ("extract_model_coefficients", "_per_class_coefficients", "_outcome_class_names")]
    ns = {"np": np, "pd": pd, "st": st, "Optional": Optional, "List": List, "Any": Any,
          "logger": types.SimpleNamespace(debug=lambda *a, **k: None)}
    exec(compile(ast.Module(body=wanted, type_ignores=[]), PAGE, "exec"), ns)
    return ns


def _model(classes):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 3))
    y = np.array(classes)[rng.integers(0, len(classes), 300)]
    return LogisticRegression(max_iter=500).fit(X, y)


def test_three_classes_get_three_labelled_columns():
    fns = _fns()
    model = _model(["low", "mid", "high"])
    table = fns["extract_model_coefficients"](model, "logreg", ["a", "b", "c"],
                                               class_names=["high", "low", "mid"])
    assert list(table.columns) == ["Feature", "Coefficient (high)", "Coefficient (low)",
                                   "Coefficient (mid)"], list(table.columns)
    assert table.iloc[0]["Feature"] == "(Intercept)"
    np.testing.assert_allclose(
        table.set_index("Feature").loc["a", ["Coefficient (high)", "Coefficient (low)",
                                             "Coefficient (mid)"]].to_numpy(dtype=float),
        model.coef_[:, 0])


def test_two_classes_keep_one_column():
    fns = _fns()
    table = fns["extract_model_coefficients"](_model(["no", "yes"]), "logreg", ["a", "b", "c"])
    assert list(table.columns) == ["Feature", "Coefficient"], list(table.columns)
