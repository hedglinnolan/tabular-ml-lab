"""The test set is read only for the models marked for the paper, and only after the marks are logged.

Owner decision D14. Training used to score every model on the test set and
name a "Best" there, before cross-validation was even shown. Now training does
not read the test set at all; `utils.paper_marks.open_test_set` records the
marks in the decision log first, then scores the marked models and nothing
else, then records the opening.
"""
from __future__ import annotations

import ast
import pathlib

import numpy as np
import pandas as pd
import pytest
import streamlit as st

from utils import paper_marks as pm

ROOT = pathlib.Path(__file__).resolve().parent.parent
PAGE_06 = ROOT / "pages" / "06_Train_and_Compare.py"


@pytest.fixture(autouse=True)
def _clean_state():
    keys = ("paper_marks", "methodology_log", "test_lockbox", "data_config",
            "_raw_data_fingerprint", "cohort_run", "insight_ledger")

    def _wipe():
        for key in keys:
            st.session_state.pop(key, None)
    _wipe()
    yield
    _wipe()


class _Recorder:
    def __init__(self):
        self.events = []


class _Pipe:
    def __init__(self, rec, name):
        self.rec, self.name = rec, name

    def transform(self, X):
        self.rec.events.append(("read test rows", self.name))
        return np.asarray(X, dtype=float)


class _Model:
    def __init__(self, offset=0.0):
        self.offset = offset

    def predict(self, X):
        return X[:, 0] + self.offset

    def supports_proba(self):
        return False


def _setup(rec, names=("glm", "rf", "knn_reg")):
    rng = np.random.default_rng(0)
    X_test = pd.DataFrame({"x": rng.normal(size=40)})
    y_test = X_test["x"].to_numpy() + rng.normal(0, 0.1, 40)
    trained = {n: _Model(i * 0.1) for i, n in enumerate(names)}
    results = {n: {"metrics": {}, "cv_results": None} for n in names}
    pipes = {n: _Pipe(rec, n) for n in names}
    log = lambda step, action, details: rec.events.append(("log", step, details))
    opened = lambda source: rec.events.append(("open", source))
    return X_test, y_test, trained, results, pipes, log, opened


def test_the_marks_are_logged_before_any_test_row_is_read():
    rec = _Recorder()
    X_test, y_test, trained, results, pipes, log, opened = _setup(rec)
    pm.open_test_set(["glm", "rf"], results, trained, pipes, X_test, y_test, "regression",
                     basis_label="5-fold cross-validation", log=log, record_open=opened)
    kinds = [e[0] if e[0] != "log" else e[1] for e in rec.events]
    assert kinds[0] == pm.STEP_MARKED, "the first thing that happens is the record of the marks"
    first_read = kinds.index("read test rows")
    assert kinds.index(pm.STEP_MARKED) < first_read
    assert kinds.count("open") == 1, "one opening per press, however many models it scores"
    assert kinds.index("open") > first_read
    assert kinds[-1] == pm.STEP_OPENED
    assert rec.events[0][2]["marked_models"] == ["glm", "rf"]


def test_an_unmarked_model_is_never_scored_on_the_test_set():
    rec = _Recorder()
    X_test, y_test, trained, results, pipes, log, opened = _setup(rec)
    out = pm.open_test_set(["glm"], results, trained, pipes, X_test, y_test, "regression",
                           basis_label="5-fold cross-validation", log=log, record_open=opened)
    assert out["opened"] == ["glm"]
    assert ("read test rows", "rf") not in rec.events
    assert ("read test rows", "knn_reg") not in rec.events
    assert results["rf"]["metrics"] == {} and "y_test_pred" not in results["rf"]
    assert results["glm"]["metrics"]["RMSE"] > 0
    assert pm.opened_models(results) == ["glm"]
    assert list(pm.opened_results(results)) == ["glm"]
    assert rec.events[-1][2]["not_scored"] == ["rf", "knn_reg"]


def test_nothing_scored_means_nothing_opened():
    rec = _Recorder()
    X_test, y_test, trained, results, pipes, log, opened = _setup(rec)
    pipes["glm"] = None
    out = pm.open_test_set(["glm"], results, trained, pipes, X_test, y_test, "regression",
                           basis_label="5-fold cross-validation", log=log, record_open=opened)
    assert out["opened"] == [] and "glm" in out["errors"]
    assert not any(e[0] == "open" for e in rec.events)
    assert [e[1] for e in rec.events if e[0] == "log"] == [pm.STEP_MARKED]


def test_a_second_press_is_a_second_counted_opening():
    rec = _Recorder()
    X_test, y_test, trained, results, pipes, log, opened = _setup(rec)
    pm.open_test_set(["glm"], results, trained, pipes, X_test, y_test, "regression",
                     basis_label="5-fold cross-validation", log=log, record_open=opened)
    pm.open_test_set(["glm", "rf"], results, trained, pipes, X_test, y_test, "regression",
                     basis_label="5-fold cross-validation", log=log, record_open=opened)
    assert sum(1 for e in rec.events if e[0] == "open") == 2
    second_marks = [e for e in rec.events if e[0] == "log" and e[1] == pm.STEP_MARKED][1]
    assert second_marks[2]["previously_opened"] == ["glm"]


def test_the_real_decision_log_holds_marking_before_opening():
    from utils.session_state import DataConfig, _STEP_TO_PAGE
    st.session_state["data_config"] = DataConfig(target_col="y", task_type="regression")
    st.session_state["test_lockbox"] = {"labels": list(range(40)), "opened_count": 0}
    rec = _Recorder()
    X_test, y_test, trained, results, pipes, _, _ = _setup(rec)
    pm.open_test_set(["glm"], results, trained, pipes, X_test, y_test, "regression",
                     basis_label="5-fold cross-validation")
    steps = [e["step"] for e in st.session_state["methodology_log"]]
    assert steps == [pm.STEP_MARKED, pm.STEP_OPENED]
    assert st.session_state["test_lockbox"]["opened_count"] == 1
    # Both belong to page 06, so a cohort switch archives them with their group.
    assert _STEP_TO_PAGE[pm.STEP_MARKED] == _STEP_TO_PAGE[pm.STEP_OPENED] == "06_Train_and_Compare"


def test_the_marks_carry_to_the_next_group_only_under_the_same_question():
    from utils.session_state import DataConfig
    st.session_state["data_config"] = DataConfig(target_col="y", task_type="regression")
    rec = _Recorder()
    X_test, y_test, trained, results, pipes, log, opened = _setup(rec)
    pm.open_test_set(["glm", "rf"], results, trained, pipes, X_test, y_test, "regression",
                     basis_label="5-fold cross-validation", log=log, record_open=opened)
    assert pm.carried_marks(["glm", "rf", "knn_reg"])[0] == ["glm", "rf"]
    assert pm.carried_marks(["glm"])[0] == ["glm"], "a model the next group did not train is dropped"
    st.session_state["data_config"] = DataConfig(target_col="other", task_type="regression")
    assert pm.carried_marks(["glm", "rf"]) == ([], ""), "a different question carries nothing"


def test_the_cross_group_row_puts_cross_validation_before_the_test_set():
    results = {"glm": {"metrics": {"RMSE": 4.4}, "test_opened": {"at": "t"}},
               "rf": {"metrics": {}}}
    rows = [{"model": "glm", "primary": 4.1}, {"model": "rf", "primary": 4.0}]
    out = pm.cohort_metrics(results, ["glm", "rf"], rows, "regression", "5-fold CV")
    keys = list(out)
    assert keys == ["Marked for the paper", "GLM RMSE, 5-fold CV", "GLM RMSE, test",
                    "RF RMSE, 5-fold CV", "RF RMSE, test"]
    assert out["GLM RMSE, test"] == 4.4 and out["RF RMSE, test"] is None


# ── training does not read the test set ─────────────────────────────────────

def _train_models_body() -> ast.FunctionDef:
    tree = ast.parse(PAGE_06.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_train_models":
            return node
    raise AssertionError("pages/06 no longer defines _train_models")


def test_training_never_reads_the_test_rows():
    body = _train_models_body()
    names = {n.id for n in ast.walk(body) if isinstance(n, ast.Name)}
    for forbidden in ("X_test", "y_test", "X_test_model", "y_test_eval"):
        assert forbidden not in names, f"_train_models reads {forbidden}"
    strings = " ".join(n.value for n in ast.walk(body)
                       if isinstance(n, ast.Constant) and isinstance(n.value, str))
    assert "y_test_original" not in strings and "X_test" not in strings


def test_training_does_not_count_an_opening():
    calls = {n.func.id if isinstance(n.func, ast.Name) else getattr(n.func, "attr", "")
             for n in ast.walk(_train_models_body()) if isinstance(n, ast.Call)}
    assert "record_lockbox_open" not in calls
