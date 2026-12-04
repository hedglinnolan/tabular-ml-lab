"""A cohort run carries the models marked for the paper to the next group (K7).

"Same question, different people" (`utils/cohorts.py`): decisions replay,
fits do not. The marks are a decision, so they survive the reset a cohort
switch performs and arrive pre-filled in the next group; the test-set opening
is a fit-side fact of one group, so it is archived with that group. The decision
log records the marking and the opening per group, and the cross-group table
compares the same marked model, cross-validation first and the test set second.
"""
from __future__ import annotations

import pandas as pd
import pytest
import streamlit as st

from utils import paper_marks as pm


@pytest.fixture(autouse=True)
def _clean():
    keys = ("paper_marks", "methodology_log", "data_config", "_raw_data_fingerprint",
            "cohort_run", "cohort_runs_done", "test_lockbox", "raw_data")

    def _wipe():
        for k in keys:
            st.session_state.pop(k, None)
    _wipe()
    yield
    _wipe()


def test_the_marks_are_a_decision_not_a_branch_result():
    from turbotab.cascade import BRANCH_KEYS
    assert pm.MARKS_KEY not in BRANCH_KEYS, (
        "archived with a branch, the marks would vanish from the next group "
        "instead of carrying to it")


def test_the_marks_survive_the_reset_a_cohort_switch_performs():
    from utils.session_state import DataConfig, reset_downstream_results
    st.session_state["data_config"] = DataConfig(target_col="y", task_type="regression")
    st.session_state[pm.MARKS_KEY] = {"models": ["glm"], "group": "sex = Female",
                                      "question": pm._question(), "at": "t"}
    reset_downstream_results(clear_feature_engineering=True, preserve_branches=True)
    assert pm.carried_marks(["glm", "rf"]) == (["glm"], "sex = Female")


def test_a_new_dataset_drops_the_marks():
    from utils.session_state import reset_data_dependent_state
    st.session_state[pm.MARKS_KEY] = {"models": ["glm"], "question": ["y", "regression", ""]}
    reset_data_dependent_state()
    assert pm.MARKS_KEY not in st.session_state


def test_the_log_entries_travel_with_their_group():
    from utils.cohorts import _branch_methodology_entries
    log = [{"step": pm.STEP_MARKED, "action": "a", "details": {}},
           {"step": pm.STEP_OPENED, "action": "b", "details": {}},
           {"step": "Feature Engineering", "action": "c", "details": {}}]
    kept = _branch_methodology_entries(log)
    assert [e["step"] for e in kept] == [pm.STEP_MARKED, pm.STEP_OPENED], (
        "the marking and the opening are per-group records; feature engineering is shared")


def test_the_log_names_the_group_and_where_the_marks_came_from():
    from utils.session_state import DataConfig
    st.session_state["data_config"] = DataConfig(target_col="y", task_type="regression")
    st.session_state["cohort_run"] = {"column": "sex", "label": "Male", "labels": [0, 1]}
    events = []

    class _Pipe:
        def transform(self, X):
            return X.to_numpy(dtype=float)

    class _M:
        def predict(self, X):
            return X[:, 0]

    X = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]})
    pm.open_test_set(["glm"], {"glm": {"metrics": {}}}, {"glm": _M()}, {"glm": _Pipe()},
                     X, X["x"].to_numpy(), "regression", basis_label="5-fold cross-validation",
                     carried_from="sex = Female",
                     log=lambda s, a, d: events.append((s, a, d)), record_open=lambda s: None)
    marked = events[0]
    assert marked[0] == pm.STEP_MARKED
    assert "carried from the sex = Female run" in marked[1] and "(sex = Male)" in marked[1]
    assert marked[2]["group"] == "sex = Male" and marked[2]["carried_from"] == "sex = Female"
    assert events[-1][2]["group"] == "sex = Male"


def test_the_cross_group_table_compares_the_same_marked_model():
    from utils.cohort_ui import _runs_table
    from utils.cohorts import CohortRun
    female = pm.cohort_metrics({"glm": {"metrics": {"RMSE": 4.4}, "test_opened": {"at": "t"}}},
                               ["glm"], [{"model": "glm", "primary": 4.1}], "regression",
                               "5-fold CV")
    male = pm.cohort_metrics({"glm": {"metrics": {}}}, ["glm"],
                             [{"model": "glm", "primary": 3.9}], "regression", "5-fold CV")
    runs = [CohortRun("sex", "Female", 100, 20, completed=True, metrics=female),
            CohortRun("sex", "Male", 90, 18, completed=True, metrics=male)]
    table = _runs_table(runs)
    cols = list(table.columns)
    assert cols.index("GLM RMSE, 5-fold CV") < cols.index("GLM RMSE, test")
    assert table["GLM RMSE, test"].tolist() == ["4.400", "—"], (
        "the Male group's test set has not been opened, and the table must say so")
    assert table["Marked for the paper"].tolist() == ["GLM", "GLM"]
