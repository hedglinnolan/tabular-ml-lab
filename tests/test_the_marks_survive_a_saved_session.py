"""The models marked for the paper, and each opening for them, survive a saved session.

`utils.paper_marks.MARKS_KEY` was in no bucket of `utils/session_manager.py`, so
a .tmllab save dropped it. Trained models and their results are never saved, so
the `test_opened` record on each result went too: a restored session forgot
which models were marked, and Train & Compare said the test set was "still
sealed" over a lockbox chip that counted an opening.

The marks record now lists every opening and is saved as plain JSON. After a
restore the models are retrained with no test metric; the marks seed the
widget, the page says when the test set was opened and for which models, and
reading it again scores the marked models only and is logged as a further
opening.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import streamlit as st

from utils import paper_marks as pm


@pytest.fixture(autouse=True)
def clean():
    st.session_state.clear()
    yield
    st.session_state.clear()


class _Pipe:
    def __init__(self, reads, name):
        self.reads, self.name = reads, name

    def transform(self, X):
        self.reads.append(self.name)
        return np.asarray(X, dtype=float)


class _Model:
    def predict(self, X):
        return X[:, 0]

    def supports_proba(self):
        return False


def _study():
    from utils.session_state import DataConfig, _content_fingerprint
    rng = np.random.default_rng(1)
    raw = pd.DataFrame({"x": rng.normal(size=120), "y": rng.normal(size=120)})
    st.session_state["raw_data"] = raw
    st.session_state["_raw_data_fingerprint"] = _content_fingerprint(raw)
    st.session_state["data_config"] = DataConfig(target_col="y", feature_cols=["x"],
                                                 task_type="regression")
    X_test = raw[["x"]].iloc[:30]
    return X_test, raw["y"].iloc[:30].to_numpy()


def _retrained(names=("rf", "glm")):
    """What training writes: results with no test metric."""
    return ({n: {"metrics": {}, "cv_results": None} for n in names},
            {n: _Model() for n in names})


def _open(names, results, trained, X_test, y_test, reads, log):
    return pm.open_test_set(names, results, trained, {n: _Pipe(reads, n) for n in trained},
                            X_test, y_test, "regression",
                            basis_label="5-fold cross-validation",
                            log=lambda step, action, d: log.append((step, d)),
                            record_open=lambda source: None)


def _save_and_restore():
    from utils.session_manager import _collect_session_data, _restore_session_data
    archive, _ = _collect_session_data()
    st.session_state.clear()
    _restore_session_data(archive)


def test_the_marks_and_the_opening_round_trip_through_a_saved_session():
    X_test, y_test = _study()
    results, trained = _retrained()
    _open(["rf"], results, trained, X_test, y_test, [], [])
    before = dict(st.session_state[pm.MARKS_KEY])
    assert before["models"] == ["rf"]
    assert [e["model"] for e in before["opened"]] == ["rf"]

    _save_and_restore()

    after = st.session_state.get(pm.MARKS_KEY)
    assert after == before, "the marks record changed on the way through the archive"
    assert pm.carried_marks(["rf", "glm"]) == (["rf"], ""), (
        "the restored marks do not seed the next marking")


def test_a_restored_session_says_when_the_test_set_was_opened_not_that_it_is_sealed():
    X_test, y_test = _study()
    results, trained = _retrained()
    _open(["rf"], results, trained, X_test, y_test, [], [])
    _save_and_restore()

    retrained, _ = _retrained()
    earlier = pm.restored_openings(retrained)
    assert [e["model"] for e in earlier] == ["rf"]
    note = pm.sealed_note(retrained, 30)
    assert "still sealed" not in note
    assert "opened for RF in the saved session" in note


def test_a_reloaded_session_cannot_read_the_test_set_for_unmarked_models():
    X_test, y_test = _study()
    results, trained = _retrained()
    _open(["rf"], results, trained, X_test, y_test, [], [])
    _save_and_restore()

    # Retrained after the restore: nothing carries a test metric, so nothing
    # can report one, and no restored record hands one to an unmarked model.
    results, trained = _retrained()
    assert pm.opened_models(results) == []
    assert pm.opened_results(results) == {}

    reads, log = [], []
    marks, _ = pm.carried_marks(list(trained))
    out = _open(marks, results, trained, X_test, y_test, reads, log)
    assert reads == ["rf"], "a model that was not marked was scored on the test set"
    assert out["opened"] == ["rf"]
    assert results["glm"]["metrics"] == {} and "test_opened" not in results["glm"]
    assert set(pm.opened_results(results)) == {"rf"}
    marked_entry = next(d for step, d in log if step == pm.STEP_MARKED)
    assert marked_entry["previously_opened"] == ["rf"], (
        "reading the test set again after a restore is not logged as a further opening")
    assert [step for step, _ in log] == [pm.STEP_MARKED, pm.STEP_OPENED]


def test_the_openings_accumulate_across_presses():
    X_test, y_test = _study()
    results, trained = _retrained(("rf", "glm", "ridge"))
    _open(["rf"], results, trained, X_test, y_test, [], [])
    _open(["rf", "glm"], results, trained, X_test, y_test, [], [])
    rec = st.session_state[pm.MARKS_KEY]
    assert rec["models"] == ["rf", "glm"]
    # The second press read rf again with glm: every read is on record.
    assert [e["model"] for e in rec["opened"]] == ["rf", "rf", "glm"]


def test_the_marks_key_is_saved_and_never_with_a_test_metric():
    from utils import session_manager as sm
    assert pm.MARKS_KEY in sm._PLAIN_KEYS
    X_test, y_test = _study()
    results, trained = _retrained()
    _open(["rf"], results, trained, X_test, y_test, [], [])
    flat = repr(st.session_state[pm.MARKS_KEY])
    for metric in ("RMSE", "MAE", "R2", "metrics"):
        assert metric not in flat, f"the saved marks carry {metric}"
