"""Upload & Audit flags the values outside their hard limits, and changes none.

For every numeric column the card says what the app takes it to be (matched
variable, inferred unit, confidence), the hard limits with their sources, and
the rows outside them: row label, the participant ID when one is declared, and
the value. Each flagged column is written to the decision log once.

The limits are the bundle's, so each case below is built from the bundle's own
floor and ceiling: a value equal to a limit is inside it, and a value one step
past it is outside.
"""
from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd
import pytest
import streamlit as st

from ml.hard_limits import (COLUMN_LABEL, LIMIT_LABEL, ROW_LABEL, VALUE_LABEL,
                            flagged_rows, fmt_limit, read_hard_limits,
                            readings_table)
from ml.physiology_reference import DEFAULT_NHANES_REFERENCE
from utils.hard_limit_card import (LOG_STEP, log_hard_limit_findings,
                                   render_hard_limit_card)

ROOT = pathlib.Path(__file__).resolve().parent.parent
VARIABLES = DEFAULT_NHANES_REFERENCE["variables"]
STEP = 0.01          # every bundled limit has at most two decimals


@pytest.fixture(autouse=True)
def clean():
    st.session_state.clear()
    yield
    st.session_state.clear()


def _column(key: str) -> pd.Series:
    """Typical values for `key`, then floor, ceiling, and one step past each."""
    v = VARIABLES[key]
    typical = np.linspace(v["p01"], v["p99"], 40)
    edges = [v["floor"], v["ceiling"], v["floor"] - STEP, v["ceiling"] + STEP]
    return pd.Series(np.r_[typical, edges], name=key)


@pytest.mark.parametrize("key", sorted(VARIABLES))
def test_a_value_on_the_limit_is_inside_and_one_step_past_is_outside(key):
    s = _column(key)
    (reading,) = read_hard_limits(s.to_frame())
    assert reading.variable == key
    assert reading.factor == 1.0, "the fixture must read in the limits' unit"
    v = VARIABLES[key]
    assert reading.n_outside == 2, reading.flagged
    flagged = dict(zip(reading.flagged[ROW_LABEL], reading.flagged[VALUE_LABEL]))
    n = len(s)
    assert flagged == {n - 2: pytest.approx(v["floor"] - STEP),
                       n - 1: pytest.approx(v["ceiling"] + STEP)}
    assert list(reading.flagged[LIMIT_LABEL]) == [f"below {v['floor']:g}",
                                                  f"above {v['ceiling']:g}"]


def test_a_column_inside_its_limits_flags_nothing():
    v = VARIABLES["hba1c"]
    s = pd.Series(np.linspace(v["floor"], v["ceiling"], 50), name="hba1c")
    (reading,) = read_hard_limits(s.to_frame())
    assert reading.has_limits and reading.n_outside == 0


def test_an_unrecognized_column_gets_no_limits_and_no_flags():
    df = pd.DataFrame({"hba1c_lab2": [5.0, 6.0, 999.0, -4.0]})
    (reading,) = read_hard_limits(df)
    assert not reading.recognized
    assert not reading.has_limits and reading.n_outside == 0
    row = readings_table([reading]).iloc[0]
    assert row["Read as"] == "not recognized"
    assert row["Hard limits"] == "none apply"


def test_a_recognized_column_states_its_unit_confidence_and_source():
    df = pd.DataFrame({"glucose": np.linspace(80, 120, 30)})
    row = readings_table(read_hard_limits(df)).iloc[0]
    assert row["Read as"] == "glucose"
    assert row["Unit (inferred)"] == "mg/dL"
    assert row["Confidence"] == "high"
    v = VARIABLES["glucose"]
    assert row["Hard limits"] == f"{v['floor']:g}–{v['ceiling']:g} mg/dL"
    assert "floor: Convention" in row["Source"]
    assert "GLU_J" in row["Source"]


def test_the_flagged_rows_carry_the_row_label_and_the_declared_id():
    ceiling = VARIABLES["bp_sys"]["ceiling"]
    df = pd.DataFrame({"seqn": [101, 102, 103, 104, 105],
                       "sbp": [120.0, 130.0, ceiling + 10, 118.0, 140.0]},
                      index=[10, 11, 12, 13, 14])
    (_seqn, reading) = read_hard_limits(df, id_col="seqn")
    assert list(reading.flagged.columns) == [ROW_LABEL, "seqn", VALUE_LABEL,
                                             LIMIT_LABEL]
    assert reading.flagged.iloc[0].tolist() == [12, 103, ceiling + 10,
                                                f"above {ceiling:g}"]


def test_a_column_in_another_unit_is_checked_against_limits_in_that_unit():
    """Weight in pounds is read as lb, and the kilogram limits are put in lb."""
    pounds = np.r_[np.linspace(150, 250, 40), [2000.0]]
    (reading,) = read_hard_limits(pd.DataFrame({"weight": pounds}))
    assert reading.inferred_unit == "lb" and reading.converted
    lo, hi, unit = reading.column_limits
    v = VARIABLES["weight"]
    assert unit == "lb"
    assert (lo, hi) == (pytest.approx(v["floor"] / reading.factor),
                        pytest.approx(v["ceiling"] / reading.factor))
    assert reading.n_outside == 1
    row = reading.flagged.iloc[0]
    assert row[VALUE_LABEL] == 2000.0
    assert row[LIMIT_LABEL] == f"above {fmt_limit(hi)}"
    assert list(reading.flagged.columns) == [ROW_LABEL, VALUE_LABEL, LIMIT_LABEL]
    text = reading.limits_text()
    assert text.endswith(f"lb ({v['floor']:g}–{v['ceiling']:g} kg)"), text


def test_the_combined_table_names_each_column():
    df = pd.DataFrame({"glucose": [90.0, 3000.0, 95.0, 100.0],
                       "hba1c": [5.0, 5.5, 40.0, 6.0]})
    rows = flagged_rows(read_hard_limits(df))
    assert list(rows[COLUMN_LABEL]) == ["glucose", "hba1c"]
    assert list(rows[ROW_LABEL]) == [1, 2]


# ── the decision log, once per flagged column ─────────────────────────────

def _two_flagged_one_clean():
    return pd.DataFrame({"glucose": [90.0, 3000.0, 95.0, 100.0],
                         "hba1c": [5.0, 5.5, 40.0, 6.0],
                         "bmi": [22.0, 25.0, 30.0, 28.0]})


def test_each_flagged_column_is_logged_once_across_reruns():
    calls = []
    readings = read_hard_limits(_two_flagged_one_clean())
    assert log_hard_limit_findings(readings, log=lambda **kw: calls.append(kw)) == 2
    assert log_hard_limit_findings(readings, log=lambda **kw: calls.append(kw)) == 0
    assert [c["details"]["column"] for c in calls] == ["glucose", "hba1c"]
    assert all(c["step"] == LOG_STEP for c in calls)
    assert all(c["details"]["data_changed"] is False for c in calls)


def test_the_logged_line_is_one_line_that_names_column_count_and_limits():
    calls = []
    readings = read_hard_limits(_two_flagged_one_clean())
    log_hard_limit_findings(readings, log=lambda **kw: calls.append(kw))
    action = calls[0]["action"]
    v = VARIABLES["glucose"]
    assert "\n" not in action
    assert action.startswith("glucose has values outside its hard limits")
    assert f"1 of 4 recorded values fall outside {v['floor']:g}–{v['ceiling']:g} mg/dL" in action
    assert "no value was changed" in action


def test_a_changed_count_is_logged_again():
    calls = []
    log = lambda **kw: calls.append(kw)  # noqa: E731
    # Twenty rows, so a second impossible glucose leaves most of the column
    # where glucose sits and its unit stays clear.
    df = pd.DataFrame({"glucose": [90.0, 3000.0] + [95.0, 100.0] * 9,
                       "hba1c": [5.0, 40.0] + [5.5, 6.0] * 9})
    log_hard_limit_findings(read_hard_limits(df), log=log)
    df.loc[3, "glucose"] = 5000.0
    log_hard_limit_findings(read_hard_limits(df), log=log)
    assert [c["details"]["column"] for c in calls] == ["glucose", "hba1c", "glucose"]


def test_the_real_log_holds_one_entry_per_flagged_column():
    df = _two_flagged_one_clean()
    for _ in range(3):                  # three reruns of the page
        render_hard_limit_card(df, list(df.columns))
    entries = [e for e in st.session_state.get("methodology_log", [])
               if e["step"] == LOG_STEP]
    assert [e["details"]["column"] for e in entries] == ["glucose", "hba1c"]


def test_the_card_changes_no_value():
    df = _two_flagged_one_clean()
    before = df.copy()
    render_hard_limit_card(df, list(df.columns), id_col=None)
    pd.testing.assert_frame_equal(df, before)


def test_the_audit_step_is_filed_under_upload_and_data_preparation():
    from ml.publication import _audit_phase_for_step
    from utils.session_state import _STEP_TO_CATEGORY, _STEP_TO_PAGE
    assert _STEP_TO_PAGE[LOG_STEP] == "01_Upload_and_Audit"
    assert _STEP_TO_CATEGORY[LOG_STEP] == "data_quality"
    assert _audit_phase_for_step(LOG_STEP) == "Data Preparation"


def test_the_page_renders_the_card_beside_the_numeric_statistics():
    page = (ROOT / "pages" / "01_Upload_and_Audit.py").read_text(encoding="utf-8")
    stats = page.index('"Numeric Column Statistics"')
    card = page.index("render_hard_limit_card(")
    suggested = page.index("# SUGGESTED ACTIONS")
    assert stats < card < suggested
