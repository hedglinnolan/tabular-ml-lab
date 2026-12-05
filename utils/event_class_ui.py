"""Upload & Audit's "Which class is the event?" for a two-class outcome.

`ml.event_class` holds the rules; this renders the choice beside the target and
returns it. Upload & Audit saves it in `DataConfig.event_class`, which travels
with a saved session, records it in the decision log, and resets downstream
results when it changes, exactly as a target change does.
"""
from __future__ import annotations

from typing import Optional

import pandas as pd
import streamlit as st

from ml.event_class import canon, default_event, two_classes

#: Where the page notes how the event was set, for the decision log.
SET_BY_KEY = "_event_class_set_by"


def widget_key(target_col: str) -> str:
    return f"event_class_choice__{target_col}"


def render_event_class_choice(df: pd.DataFrame, target_col: str) -> Optional[str]:
    """The event class of `target_col` when it has two classes; None otherwise."""
    if df is None or target_col not in df.columns:
        st.session_state.pop(SET_BY_KEY, None)
        return None
    values = df[target_col]
    pair = two_classes(values)
    if pair is None:
        st.session_state.pop(SET_BY_KEY, None)
        return None
    proposed, why = default_event(values)
    saved = st.session_state.get("data_config")
    if (saved is not None and getattr(saved, "target_col", None) == target_col
            and canon(getattr(saved, "event_class", None) or "") in pair):
        start = canon(saved.event_class)
    else:
        start = proposed
    counts = values.dropna().map(canon).value_counts()
    choice = st.selectbox(
        "Which class is the event?",
        options=pair,
        index=pair.index(start),
        key=widget_key(target_col),
        format_func=lambda c: f"{c}  ({int(counts.get(c, 0)):,} rows)",
        help=("The class your question is about, for example the disease or the "
              "outcome you want to predict. F1, precision, recall, the precision-recall "
              "curve and calibration are all read for this class. Changing it after "
              "training resets the results, which then have to be recomputed."),
    )
    st.caption(f"Suggested: **{proposed}** ({why})." if choice == proposed else
               f"You chose **{choice}**; the app suggested {proposed} ({why}).")
    st.session_state[SET_BY_KEY] = ("suggested: " + why) if choice == proposed else "chosen at upload"
    return choice
