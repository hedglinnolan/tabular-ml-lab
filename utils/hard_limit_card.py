"""The Upload & Audit card for values outside their hard limits.

`ml.hard_limits` reads; this renders the reading and records each flagged
column once in the decision log. Nothing here changes the data.
"""
from __future__ import annotations

from typing import Callable, Optional, Sequence

import pandas as pd
import streamlit as st

from ml.hard_limits import (HardLimitReading, flagged_rows, fmt_limit,
                            read_hard_limits, readings_table, unclear_note)

#: Session key holding the findings already written to the decision log.
LOGGED_KEY = "_hard_limit_findings_logged"
#: The decision-log step these findings are filed under. A finding, not a
#: cleaning operation: the Methods paragraph's "data cleaning operations were
#: performed" reads the `Data Cleaning` step, and no value is changed here.
LOG_STEP = "Data Audit"
#: Height of one st.dataframe row, in pixels.
_TABLE_ROW_PX = 35


def _signature(r: HardLimitReading) -> tuple:
    return (r.column, r.variable, r.n_outside, r.n_present, r.floor,
            r.ceiling, r.unit, r.inferred_unit, tuple(r.candidates))


def log_hard_limit_findings(readings: Sequence[HardLimitReading],
                            log: Optional[Callable[..., None]] = None) -> int:
    """Write one decision-log line per flagged column, once.

    Streamlit reruns the page on every widget touch, and the methodology log
    appends, so a finding already logged for the same column and the same
    count is not written again. Returns how many lines were written.
    """
    if log is None:
        from utils.session_state import log_methodology as log
    done = st.session_state.get(LOGGED_KEY)
    if not isinstance(done, set):
        done = set()
    written = 0
    for r in readings:
        if not r.n_outside:
            continue
        sig = _signature(r)
        if sig in done:
            continue
        log(step=LOG_STEP, action=r.summary(), details={
            "source": "hard_limit_audit",
            "action_type": "data_audit",
            "column": r.column,
            "variable": r.variable,
            "n_outside": r.n_outside,
            "n_present": r.n_present,
            "floor": r.floor,
            "ceiling": r.ceiling,
            "unit": r.unit,
            "read_in_unit": r.inferred_unit if r.unit_clear else None,
            "unit_unclear_between": list(r.candidates) or None,
            "limits_checked": r.limits_text(),
            "floor_source": (r.sources or {}).get("floor", {}).get("source"),
            "ceiling_source": (r.sources or {}).get("ceiling", {}).get("source"),
            "data_changed": False,
        })
        done.add(sig)
        written += 1
    st.session_state[LOGGED_KEY] = done
    return written


def _sources_markdown(readings: Sequence[HardLimitReading]) -> str:
    lines, seen = [], set()
    for r in readings:
        if not r.sources or r.variable in seen:
            continue
        seen.add(r.variable)
        for side, value in (("floor", r.floor), ("ceiling", r.ceiling)):
            s = r.sources[side]
            if s.get("basis") == "convention":
                said = "a convention, not a sourced limit"
            else:
                said = s["source"] + (f" ([link]({s['url']}))" if s.get("url") else "")
            lines.append(f"- **{r.variable}** {side} {value:g} {r.unit}: "
                         f"{said}. {s['note']}")
    return "\n".join(lines)


def render_hard_limit_card(df: pd.DataFrame, numeric_cols: Sequence[str],
                           id_col: Optional[str] = None) -> list:
    """Render the card inside the caller's container. Returns the readings."""
    readings = read_hard_limits(df, columns=list(numeric_cols), id_col=id_col)
    n_flagged_cols = sum(1 for r in readings if r.n_outside)
    unclear = [r for r in readings if r.unit_unclear]
    st.caption(
        "What the app takes each numeric column to be, the hard limits it holds "
        "for that variable, and the values outside them. A value outside a hard "
        "limit is a suspected entry error, not an outlier: check it against the "
        "source records. Each column is checked in the unit the app reads it "
        "in; when that unit is unclear, only values impossible in every unit "
        "it could be in are flagged. This card "
        f"changes nothing. It applies a fixed rule to all {len(df):,} rows, so "
        "it uses nothing learned from any held-out row. Columns are matched by "
        "exact name or a declared alias; a column that is not recognized gets "
        "no limits.")
    table = readings_table(readings)
    # Every column in view up to fifteen, so the last one is not hidden behind
    # the table's own scroll bar.
    st.dataframe(table, hide_index=True, width="stretch",
                 height=_TABLE_ROW_PX * (min(len(table), 15) + 1) + 3)

    if unclear:
        st.info("\n\n".join(unclear_note(r) for r in unclear))

    if not n_flagged_cols:
        if any(r.checked for r in readings):
            unchecked = any(r.unit_unclear and not r.checked for r in readings)
            st.success("No value in a checked column is outside its hard limits."
                       if unchecked else
                       "No value in a recognized column is outside its hard limits.")
        _render_sources(readings)
        return readings

    log_hard_limit_findings(readings)
    rows = flagged_rows(readings)
    index_note = ("Row is the table's row label, counted from 0 in the order "
                  "the rows were loaded." if isinstance(df.index, pd.RangeIndex)
                  and df.index.start == 0 and df.index.step == 1
                  else "Row is the table's row label.")
    id_note = (f" `{id_col}` identifies the participant." if id_col and
               id_col in df.columns else "")
    st.warning(
        f"**{len(rows):,} value(s) in {n_flagged_cols} column(s) are outside "
        f"their hard limits.** {index_note}{id_note} Each column is recorded "
        f"once in the decision log; no value was changed.")
    for r in readings:
        if not r.n_outside:
            continue
        read_as = f" (read as {r.variable})" if r.column != r.variable else ""
        if r.unit_unclear:
            lo, hi, unit = r.column_limits
            limits = (f"{fmt_limit(lo)}–{fmt_limit(hi)}: impossible whether read as "
                      f"{unit} (the hard limits of {r.stated_limits_text()})")
        elif r.converted:
            lo, hi, unit = r.column_limits
            limits = (f"{fmt_limit(lo)}–{fmt_limit(hi)} {unit} (the hard limits "
                      f"of {r.stated_limits_text()}, in the column's unit)")
        else:
            limits = r.limits_text()
        st.markdown(f"**{r.column}**{read_as}: {r.n_outside:,} of "
                    f"{r.n_present:,} recorded values outside {limits}")
        st.dataframe(r.flagged, hide_index=True, width="stretch")
    csv_text = rows.to_csv(index=False)
    st.download_button("Download the flagged rows (CSV)", data=csv_text,
                       file_name="values_outside_hard_limits.csv",
                       mime="text/csv", key="hard_limit_rows_csv")
    st.markdown("Copy as text:")
    st.code(csv_text, language=None)
    _render_sources(readings)
    return readings


def _render_sources(readings: Sequence[HardLimitReading]) -> None:
    """The citations, after the findings: what to check comes first."""
    src = _sources_markdown(readings)
    if src:
        st.markdown("**Where each limit comes from**")
        st.markdown(src)
