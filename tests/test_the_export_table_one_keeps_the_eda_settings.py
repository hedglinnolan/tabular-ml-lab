"""The export's Table 1 keeps the settings chosen on EDA, and leaves out IDs.

EDA's Table 1 controls are keyed widgets, and Streamlit removes a keyed widget's
value at the end of any run that does not render it. The export read those keys
after EDA had been left, so its Table 1 was never stratified and its SMD and
test columns followed the defaults. The values are now parked under a key no
widget owns and claimed back when EDA renders the controls again.

The export's Table 1 also described "patient_id, median [IQR]".
"""
from __future__ import annotations

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.table1_settings import (PARKED_KEY, claim_table1_widgets,  # noqa: E402
                                   export_table1_features, export_table1_settings,
                                   park_table1_settings)


def test_parked_settings_outlive_the_widget_keys():
    state = {}
    park_table1_settings("sex", True, True, False, state=state)
    # Leaving EDA removes the widget keys; the parked record stays.
    for k in ("table1_group", "table1_pval", "table1_smd", "table1_miss"):
        state.pop(k, None)
    assert export_table1_settings(state) == {"group": "sex", "show_pvalues": True,
                                             "show_smd": True, "show_missing": False}


def test_coming_back_to_eda_claims_the_parked_values_before_the_widgets():
    state = {PARKED_KEY: {"group": "sex", "show_pvalues": False, "show_smd": True,
                          "show_missing": True}}
    claim_table1_widgets(state)
    assert state["table1_group"] == "sex"
    assert state["table1_smd"] is True and state["table1_pval"] is False


def test_a_live_widget_value_is_not_overwritten():
    state = {PARKED_KEY: {"group": "sex"}, "table1_group": "smoking"}
    claim_table1_widgets(state)
    assert state["table1_group"] == "smoking"


def test_nothing_chosen_gives_the_defaults():
    assert export_table1_settings({}) == {"group": None, "show_pvalues": True,
                                          "show_smd": False, "show_missing": True}


def test_identifiers_are_left_out_of_table_one():
    kept = export_table1_features(["patient_id", "age", "bmi", "subject_id", "uric_acid"])
    assert kept == ["age", "bmi", "uric_acid"], kept


def test_the_export_reads_the_parked_settings_not_the_widget_keys():
    with open(os.path.join(PROJECT_ROOT, "pages", "10_Report_Export.py"), encoding="utf-8") as fh:
        src = fh.read()
    for key in ("'table1_group')", "'table1_pval'", "'table1_smd'", "'table1_miss'"):
        assert f"st.session_state.get({key}" not in src, key
    with open(os.path.join(PROJECT_ROOT, "pages", "02_EDA.py"), encoding="utf-8") as fh:
        eda = fh.read()
    claim = eda.index("claim_table1_widgets()")
    assert claim < eda.index('key="table1_group"'), "the claim must run before the widget exists"
    assert "park_table1_settings(grouping_var, show_pvalues, show_smd, show_missing)" in eda
