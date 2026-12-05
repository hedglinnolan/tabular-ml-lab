"""Table 1's settings, kept where the export can read them.

EDA's Table 1 controls are keyed widgets (`table1_group`, `table1_pval`,
`table1_smd`, `table1_miss`), and Streamlit removes a keyed widget's value at
the end of any run that does not render it — leaving EDA is such a run. The
export read those keys, so by the time anyone reached Report Export they were
gone: the manuscript Table 1 was never stratified, and its SMD and test columns
followed the defaults whatever the researcher had chosen.

EDA now PARKS the values under a key no widget owns (`PARKED_KEY`) each time it
renders the controls, and CLAIMS them back into the widget keys on the run that
renders them again, before they are instantiated — the same park-and-claim rule
the rest of the app follows for widget state. The export reads the parked
values.

Identifier and join-key columns are kept out of the export's Table 1: a
participant ID summarized as "median [IQR]" describes nobody.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List

#: Not a widget key, so it survives every run that does not render EDA.
PARKED_KEY = "table1_settings"

#: Widget key -> setting name in the parked record.
WIDGET_KEYS = {"table1_group": "group", "table1_pval": "show_pvalues",
               "table1_smd": "show_smd", "table1_miss": "show_missing"}

#: What the controls start at when nothing has been chosen.
DEFAULTS = {"group": None, "show_pvalues": True, "show_smd": False, "show_missing": True}


def _state():
    import streamlit as st
    return st.session_state


def claim_table1_widgets(state=None) -> None:
    """Seed EDA's Table 1 widget keys from the parked settings.

    Call before the widgets are instantiated on the run that renders them. A
    key the widget still holds (the page was not left) is not overwritten.
    """
    state = state if state is not None else _state()
    parked = state.get(PARKED_KEY)
    if not isinstance(parked, dict):
        return
    for widget_key, name in WIDGET_KEYS.items():
        if widget_key in state or name not in parked:
            continue
        value = parked[name]
        if widget_key == "table1_group":
            value = "None" if value in (None, "") else value
        state[widget_key] = value


def park_table1_settings(group: Any, show_pvalues: bool, show_smd: bool,
                         show_missing: bool, state=None) -> None:
    """Record the chosen settings under a key no widget owns."""
    state = state if state is not None else _state()
    state[PARKED_KEY] = {
        "group": None if group in (None, "", "None") else str(group),
        "show_pvalues": bool(show_pvalues), "show_smd": bool(show_smd),
        "show_missing": bool(show_missing),
    }


def export_table1_settings(state=None) -> Dict[str, Any]:
    """The settings the export's Table 1 uses: the parked ones, else defaults."""
    state = state if state is not None else _state()
    parked = state.get(PARKED_KEY)
    out = dict(DEFAULTS)
    if isinstance(parked, dict):
        out.update({k: parked[k] for k in DEFAULTS if k in parked})
    return out


def is_identifier_column(name: Any) -> bool:
    """A row identifier or join key: registered as one, or named like one."""
    try:
        from utils.combine import is_reserved_column
        if is_reserved_column(name):
            return True
    except Exception:
        pass
    try:
        from utils.test_lockbox import _id_kind
        return _id_kind(name) is not None
    except Exception:
        return False


def export_table1_features(features: Iterable[Any]) -> List[Any]:
    """The predictors Table 1 describes: every one except identifiers."""
    return [f for f in features if not is_identifier_column(f)]
