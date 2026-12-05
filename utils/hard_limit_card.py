"""The Upload & Audit card for values outside their hard limits.

`ml.hard_limits` reads; this renders the reading and records each flagged
column once in the decision log. Nothing here changes the data.

The card is brief: one sentence, one row per variable worth a look, one button
that copies every flagged entry, and a link to where each limit comes from.
The citations themselves live on the Theory Reference page, rendered by
`render_hard_limit_sources_section` from the same bundle the card reads, so
the two cannot drift.
"""
from __future__ import annotations

import json
from typing import Any, Callable, Dict, Optional, Sequence

import pandas as pd
import streamlit as st

from ml.hard_limits import (HardLimitReading, copy_text, count_table,
                            flagged_rows, quiet_summary, read_hard_limits)
from utils.faq_links import (TECHNICAL_FAQ_ANCHOR, THEORY_PAGE_PATH,  # noqa: F401
                             faq_link_html)

#: Session key holding the findings already written to the decision log.
LOGGED_KEY = "_hard_limit_findings_logged"
#: The decision-log step these findings are filed under. A finding, not a
#: cleaning operation: the Methods paragraph's "data cleaning operations were
#: performed" reads the `Data Cleaning` step, and no value is changed here.
LOG_STEP = "Data Audit"

#: The anchor of the Technical FAQ entry the card's link opens, on the Theory
#: Reference page (`utils.faq_links`). The entry's heading takes the same
#: anchor, so it is stable.
HARD_LIMITS_ANCHOR = "hard-limits-where-each-comes-from"
HARD_LIMITS_TITLE = "Hard limits: where each comes from"
SOURCES_LINK_TEXT = "Where these limits come from"
#: The lead sentence above the count table.
FLAGGED_LEAD = "The app flagged what look like data-entry errors in these variables:"
#: The count table's column names and variable names in body text. `st.table`
#: draws header cells in a faded gray that reads as disabled on this card.
TABLE_HEADER_STYLE = [{"selector": "th", "props": [("color", "inherit")]}]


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


def sources_link_html() -> str:
    """The card's one link to the citations, opened in a new tab with the entry open."""
    return faq_link_html(HARD_LIMITS_ANCHOR, SOURCES_LINK_TEXT)


def copy_button_html(text: str, label: str) -> str:
    """A one-click copy button for `text`, run inside a component iframe.

    Streamlit's component iframes are allowed `clipboard-write`, so
    `navigator.clipboard.writeText` works on the click; `execCommand("copy")`
    is the fallback for a browser that refuses it, and the button says when
    neither worked so the download beside it can be used instead.
    """
    payload = json.dumps(text)
    return f"""
<style>
  body {{ margin: 0; font-family: "Source Sans Pro", "Source Sans 3", system-ui, sans-serif; }}
  button {{ font: inherit; font-size: 1rem; color: rgb(49, 51, 63); background: #fff;
           border: 1px solid rgba(49, 51, 63, 0.2); border-radius: 0.5rem;
           padding: 0.25rem 0.75rem; min-height: 2.5rem; cursor: pointer; }}
  button:hover {{ border-color: #667eea; color: #667eea; }}
  span {{ margin-left: 0.6rem; font-size: 0.9rem; color: #15803d; }}
</style>
<button id="copy" type="button">{label}</button><span id="said" role="status"></span>
<script>
  const text = {payload};
  document.getElementById("copy").addEventListener("click", async () => {{
    let ok = false;
    try {{ await navigator.clipboard.writeText(text); ok = true; }}
    catch (e) {{
      const ta = document.createElement("textarea");
      ta.value = text; document.body.appendChild(ta); ta.select();
      try {{ ok = document.execCommand("copy"); }} catch (e2) {{ ok = false; }}
      ta.remove();
    }}
    const said = document.getElementById("said");
    said.style.color = ok ? "#15803d" : "#b91c1c";
    said.textContent = ok ? "Copied." : "This browser blocked copying; use the download.";
  }});
</script>"""


def _render_copy_button(text: str, n_values: int) -> None:
    import streamlit.components.v1 as components
    label = f"Copy the {n_values:,} flagged value{'' if n_values == 1 else 's'}"
    components.html(copy_button_html(text, label), height=48)


def render_hard_limit_card(df: pd.DataFrame, numeric_cols: Sequence[str],
                           id_col: Optional[str] = None) -> list:
    """Render the card inside the caller's container. Returns the readings."""
    readings = read_hard_limits(df, columns=list(numeric_cols), id_col=id_col)
    n_flagged_cols = sum(1 for r in readings if r.n_outside)
    st.caption(
        "Values no person or instrument could have produced, checked against hard "
        "limits in each column's own unit. A flagged value is a suspected "
        "data-entry error: check it against the source records. This card "
        f"changes nothing, and its rule, the same for all {len(df):,} rows, "
        "uses nothing learned from any held-out row. " + population_note())
    st.markdown(sources_link_html(), unsafe_allow_html=True)

    table = count_table(readings)
    if n_flagged_cols:
        log_hard_limit_findings(readings)
        st.markdown(FLAGGED_LEAD)
    elif any(r.checked for r in readings):
        st.success("No value in a checked column is outside its hard limits.")
    if len(table):
        st.table(table.set_index(table.columns[0]).style.set_table_styles(TABLE_HEADER_STYLE))

    if n_flagged_cols:
        rows = flagged_rows(readings)
        c1, c2 = st.columns([1, 1])
        with c1:
            _render_copy_button(copy_text(readings, id_col if id_col in df.columns else None),
                                len(rows))
        with c2:
            st.download_button("Download them (CSV)", data=rows.to_csv(index=False),
                               file_name="values_outside_hard_limits.csv",
                               mime="text/csv", key="hard_limit_rows_csv")
        index_note = ("Rows are the table's row labels, counted from 0 in the order "
                      "the rows were loaded." if isinstance(df.index, pd.RangeIndex)
                      and df.index.start == 0 and df.index.step == 1
                      else "Rows are the table's row labels.")
        id_note = (f" `{id_col}` identifies the participant." if id_col and
                   id_col in df.columns else "")
        st.caption(f"{index_note}{id_note} Each flagged column is recorded once in "
                   f"the decision log; no value was changed.")

    quiet = quiet_summary(readings)
    if quiet:
        st.caption(quiet)
    return readings


# ── the citations, on the Theory Reference page ────────────────────────────

def population_note(reference: Optional[Dict[str, Any]] = None) -> str:
    """Whom the hard limits are for, from the bundle the card and the FAQ read."""
    from ml.physiology_reference import HARD_LIMIT_POPULATION_KEY, load_reference_bundle
    ref = reference if reference is not None else load_reference_bundle()["nhanes"]
    return str(ref.get(HARD_LIMIT_POPULATION_KEY) or "")


def hard_limit_sources_markdown(reference: Optional[Dict[str, Any]] = None) -> str:
    """Every hard limit with its source, link and note, and the column names
    that earn it: one block per variable, from the bundle the card reads."""
    from ml.hard_limits import fmt_limit
    from ml.physiology_reference import get_hard_limit_sources, load_reference_bundle
    ref = reference if reference is not None else load_reference_bundle()["nhanes"]
    blocks = []
    for key, v in (ref.get("variables") or {}).items():
        if v.get("floor") is None or v.get("ceiling") is None:
            continue
        sources = get_hard_limit_sources(ref, key) or {}
        unit = v.get("unit", "")
        names = ", ".join([key] + [a for a in (v.get("aliases") or []) if a != key])
        lines = [f"**{key}** ({unit}). Columns named {names}."]
        for side, value in (("Floor", v["floor"]), ("Ceiling", v["ceiling"])):
            s = sources.get(side.lower()) or {}
            if s.get("basis") == "convention":
                said = "a convention, not a sourced limit"
            elif s.get("url"):
                said = f"[{s['source']}]({s['url']})"
            else:
                said = s.get("source") or "no source recorded"
            note = f" {s['note']}" if s.get("note") else ""
            lines.append(f"- {side} {fmt_limit(value)} {unit}: {said}.{note}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def render_hard_limit_sources_section(reference: Optional[Dict[str, Any]] = None,
                                      expanded: bool = False) -> None:
    """The Technical FAQ entry the card links to, under its stable anchor.

    The heading and one sentence are always shown; every limit with its source
    is in an expander, open when the card's link opened the page.
    """
    st.subheader(HARD_LIMITS_TITLE, anchor=HARD_LIMITS_ANCHOR)
    st.markdown(
        "A hard limit is a value no person on record has had, or one the instrument "
        "behind the reference data cannot report, so a value outside it is a "
        "suspected data-entry error rather than an unusual measurement. "
        + population_note(reference))
    with st.expander("Every limit and its source", expanded=expanded, type="compact"):
        st.markdown(
            "Upload & Audit flags values outside these limits, and Preprocess's "
            "plausibility filtering can set them to missing or remove their rows. Each "
            "column is checked in the unit the app reads it in; when that unit is "
            "unclear, only values impossible in every unit it could be in are flagged. "
            "A limit no source could be found for is marked as a convention.")
        st.markdown(hard_limit_sources_markdown(reference))
