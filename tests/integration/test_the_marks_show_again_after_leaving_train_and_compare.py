"""The paper marks still show after the researcher leaves Train & Compare and returns.

The "Models to report in the paper" box is a keyed widget, and Streamlit drops
a widget's value at the end of any run that does not render it, so a visit to
another page cleared it. The marks were seeded only once per training run, so
on return the box was empty while the line under it said the test set was open
for the marked models. The box is now filled again from the opened (or
carried) models whenever its value is gone.

AppTest never performs a real page switch, so it cannot show the drop itself;
the test removes the value the way Streamlit's end-of-run cleanup does.
"""
import os
import sys

import pytest
import streamlit as st

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from utils import train_results_ui as tru  # noqa: E402


class _State(dict):
    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError as e:
            raise AttributeError(k) from e

    def __setattr__(self, k, v):
        self[k] = v


def _results():
    return {"ridge": {"metrics": {"RMSE": 9.0}, "test_opened": {"at": "2026-12-05T01:57:29"}},
            "rf": {"metrics": {"RMSE": 9.7}, "test_opened": {"at": "2026-12-05T01:57:29"}},
            "hgb": {"metrics": {}}}


def test_the_opened_marks_come_back_after_a_visit_to_another_page(monkeypatch):
    state = _State(model_results=_results())
    monkeypatch.setattr(st, "session_state", state)
    options = ["ridge", "rf", "hgb"]

    tru._seed_marks(options)
    assert state[tru._MARK_WIDGET] == ["ridge", "rf"]

    del state[tru._MARK_WIDGET]          # a run on another page drops the value
    tru._seed_marks(options)

    assert state[tru._MARK_WIDGET] == ["ridge", "rf"]


def test_a_choice_made_on_the_page_is_kept_between_runs(monkeypatch):
    state = _State(model_results=_results())
    monkeypatch.setattr(st, "session_state", state)
    options = ["ridge", "rf", "hgb"]

    tru._seed_marks(options)
    state[tru._MARK_WIDGET] = ["ridge", "rf", "hgb"]   # the researcher adds a model
    tru._seed_marks(options)

    assert state[tru._MARK_WIDGET] == ["ridge", "rf", "hgb"]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
