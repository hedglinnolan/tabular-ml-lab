"""The Technical FAQ at the end of the Theory Reference page, rendered from the registry.

Every entry comes from `ml.technical_faq`: one heading per entry with a stable
anchor, a one-line summary, and two collapsed expanders. The first holds what
is computed, by which function, what it means, how it was checked, where
conventions differ, and references. The second, the worked example, runs only
when opened: it shows the app's code, runs that code, and sets its output
beside the hand calculation and R 4.6.0's value.

Other pages link to an entry with `utils.faq_links.render_faq_link`; the link's
`?faq=<anchor>` opens that entry's details here.
"""
from __future__ import annotations

import html
import math
from typing import Any, Optional

import pandas as pd
import streamlit as st

from ml import technical_faq as faq
from utils.faq_links import FAQ_QUERY_KEY
from utils.hard_limit_card import HARD_LIMITS_ANCHOR, render_hard_limit_sources_section

_CSS = """
<style>
.st-key-technical-faq h3 { font-size: 1.1rem !important; font-weight: 700 !important;
  margin: 1.3rem 0 0.15rem 0 !important; letter-spacing: -0.005em; }
.st-key-technical-faq [data-testid="stMarkdownContainer"] p,
.st-key-technical-faq [data-testid="stMarkdownContainer"] li { font-size: 0.94rem; line-height: 1.6; }
.st-key-technical-faq code, .st-key-technical-faq pre { font-variant-ligatures: none !important;
  font-feature-settings: "liga" 0, "calt" 0 !important; }
.st-key-technical-faq [data-testid="stCode"] pre, .st-key-technical-faq [data-testid="stCode"] code {
  font-size: 0.8rem !important; line-height: 1.55 !important; }
.faq-intro { color: #334155; font-size: 0.94rem; line-height: 1.6; max-width: 62rem; }
.faq-index { columns: 3 16rem; column-gap: 2rem; margin: 0.8rem 0 0.6rem 0; padding: 1rem 1.3rem 0.4rem 1.3rem;
  background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px; }
.faq-index > div { break-inside: avoid; margin: 0 0 0.9rem 0; }
.faq-index h5 { font-size: 0.72rem; font-weight: 700; text-transform: uppercase;
  letter-spacing: 0.06em; color: #5b5fc7; margin: 0 0 0.3rem 0; padding: 0; }
.faq-index ul { list-style: none; margin: 0; padding: 0; }
.faq-index li { margin: 0 0 0.2rem 0; padding: 0; font-size: 0.85rem !important; line-height: 1.38 !important; }
.faq-index a { color: #1e293b; text-decoration: none; border-bottom: 1px solid #cbd5e1; }
.faq-index a:hover { color: #4f46e5; border-bottom-color: #4f46e5; }
.faq-group { margin: 2.4rem 0 0.1rem 0; padding-top: 0.7rem; border-top: 2px solid #c7d2fe; }
.faq-group .faq-group-title { font-size: 0.78rem; font-weight: 700; text-transform: uppercase;
  letter-spacing: 0.07em; color: #4f46e5; }
.faq-group .faq-group-blurb { font-size: 0.88rem; color: #64748b; margin-top: 0.1rem; }
.faq-meta { font-size: 0.78rem; color: #64748b; margin: 0 0 0.3rem 0; }
.faq-kind { display: inline-block; padding: 0.05rem 0.5rem; border-radius: 999px;
  font-weight: 600; margin-right: 0.45rem; border: 1px solid; }
.faq-kind-library { background: #eff6ff; color: #1d4ed8; border-color: #bfdbfe; }
.faq-kind-custom { background: #f0fdf4; color: #15803d; border-color: #bbf7d0; }
.faq-kind-rule { background: #fffbeb; color: #b45309; border-color: #fde68a; }
.faq-kind-reference { background: #faf5ff; color: #7e22ce; border-color: #e9d5ff; }
.faq-summary { font-size: 0.94rem; color: #1e293b; margin: 0 0 0.3rem 0; line-height: 1.55; }
.faq-label { font-size: 0.72rem; font-weight: 700; text-transform: uppercase;
  letter-spacing: 0.07em; color: #64748b; margin: 1rem 0 0.25rem 0; }
.faq-convention { border-left: 3px solid #f59e0b; background: #fffbeb; padding: 0.55rem 0.9rem;
  margin: 0.4rem 0; border-radius: 0 6px 6px 0; font-size: 0.9rem; line-height: 1.55; color: #422006; }
.faq-convention strong { color: #78350f; }
.st-key-technical-faq [data-testid="stExpanderDetails"] { border-left: 2px solid #e2e8f0;
  padding-left: 1rem; margin-left: 0.2rem; }
</style>
"""


def _md(text: str) -> str:
    """Escape for an HTML block while keeping `code` spans readable."""
    out = html.escape(text)
    parts = out.split("`")
    return "".join(f"<code>{p}</code>" if i % 2 else p for i, p in enumerate(parts))


def _link(path: str) -> str:
    return f"[`{path}`]({faq.REPOSITORY_URL}{path})"


def _fmt(x: Any) -> str:
    if x is None:
        return "—"
    if isinstance(x, str):
        return x
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    if not math.isfinite(v):
        return str(v)
    if v == int(v) and abs(v) < 1e12:
        return f"{int(v)}"
    return f"{v:.6g}" if abs(v) >= 1e-4 else f"{v:.4e}"


def _agree(live: float, other: Optional[float], tol: float) -> str:
    if other is None:
        return "—"
    return "✓" if math.isclose(live, other, rel_tol=tol, abs_tol=1e-12) else "✗"


def _render_index() -> None:
    blocks = []
    for g in faq.GROUPS:
        items = "".join(f'<li><a href="#{e.anchor}">{_md(e.title)}</a></li>'
                        for e in faq.entries_in(g.key))
        if items:
            blocks.append(f"<div><h5>{_md(g.title)}</h5><ul>{items}</ul></div>")
    st.markdown(f"<div class='faq-index'>{''.join(blocks)}</div>", unsafe_allow_html=True)


def _render_details(e: faq.Entry) -> None:
    st.markdown("<div class='faq-label'>What is computed</div>", unsafe_allow_html=True)
    st.code(e.formula, language="text", wrap_lines=True)
    st.markdown("<div class='faq-label'>Computed by</div>", unsafe_allow_html=True)
    st.markdown(e.implementation)
    st.markdown("<div class='faq-label'>What it means</div>", unsafe_allow_html=True)
    st.markdown(e.meaning)
    st.markdown("<div class='faq-label'>How it was verified</div>", unsafe_allow_html=True)
    st.markdown(e.verification)
    refs = [*(f"R script {_link(p)}" for p in e.r_scripts), *(f"test {_link(p)}" for p in e.pytests)]
    if refs:
        st.markdown("Sources: " + " · ".join(refs))
    if e.conventions:
        st.markdown("<div class='faq-label'>Where conventions differ</div>", unsafe_allow_html=True)
        for c in e.conventions:
            st.markdown(f"<div class='faq-convention'><strong>{_md(c.title)}.</strong> "
                        f"{_md(c.text)}</div>", unsafe_allow_html=True)
    if e.references:
        st.markdown("<div class='faq-label'>References</div>", unsafe_allow_html=True)
        st.markdown("\n".join(f"- {r}" for r in e.references))


def _render_example(e: faq.Entry) -> None:
    ex = e.example
    st.markdown("<div class='faq-label'>Data</div>", unsafe_allow_html=True)
    st.markdown(ex.data)
    st.markdown("<div class='faq-label'>The app's code</div>", unsafe_allow_html=True)
    st.code(ex.code, language="python", wrap_lines=True)
    try:
        res = faq.run_example(ex)
    except Exception as exc:  # shown, never hidden: a failing example is a finding
        st.error(f"The example did not run: {type(exc).__name__}: {exc}")
        return
    rows = []
    for v in ex.values:
        live = float(res[v.name])
        r = faq.r_value(e, v)
        rows.append({"Number": v.label, "Live (computed now)": _fmt(live),
                     "By hand": _fmt(v.hand) if v.hand is not None else "not by hand",
                     f"R {faq.r_version()}": _fmt(r),
                     "Agree": ("✓" if (v.hand is None or _agree(live, v.hand, v.tol) == "✓")
                               and _agree(live, r, v.r_tol or v.tol) == "✓" else "✗")})
    st.markdown("<div class='faq-label'>Live output, hand calculation and R</div>",
                unsafe_allow_html=True)
    st.table(pd.DataFrame(rows).set_index("Number"))
    extra = {k: val for k, val in res.items() if k not in {v.name for v in ex.values}}
    if extra:
        st.caption("Also returned: " + "; ".join(f"{k}: {_fmt(val)}" for k, val in extra.items()))
    if ex.note:
        st.caption(ex.note)
    st.markdown("<div class='faq-label'>By hand</div>", unsafe_allow_html=True)
    st.markdown(ex.hand)
    st.markdown("<div class='faq-label'>In R</div>", unsafe_allow_html=True)
    st.code(ex.r_code, language="r", wrap_lines=True)
    st.caption(f"Base R {faq.r_version()}, `Rscript --vanilla`. Every example's R code is in "
               f"[{faq.R_SCRIPT_PATH.as_posix()}]({faq.REPOSITORY_URL}{faq.R_SCRIPT_PATH.as_posix()}); "
               f"the R column above is what it printed.")


def _render_entry(e: faq.Entry, open_anchor: Optional[str]) -> None:
    opened = open_anchor == e.anchor
    if e.anchor == HARD_LIMITS_ANCHOR:
        render_hard_limit_sources_section(expanded=opened)
    else:
        st.subheader(e.title, anchor=e.anchor)
    kind = faq.KINDS[e.kind]
    st.markdown(
        f"<div class='faq-meta'><span class='faq-kind faq-kind-{e.kind}'>{_md(kind)}</span>"
        f"Shown on: {_md(' · '.join(e.surfaces))}</div>", unsafe_allow_html=True)
    if e.anchor != HARD_LIMITS_ANCHOR:
        st.markdown(f"<div class='faq-summary'>{_md(e.summary)}</div>", unsafe_allow_html=True)
    if e.status:
        st.warning(e.status)
    with st.expander("What is computed, and how it was checked", expanded=opened, type="compact"):
        _render_details(e)
    if e.example is not None:
        box = st.expander("Worked example: check it by hand and in R", key=f"faq_example_{e.anchor}",
                          on_change="rerun", type="compact")
        with box:
            if box.open:
                _render_example(e)


def render_technical_faq() -> None:
    """The whole Technical FAQ: intro, index, then every group and entry."""
    open_anchor = st.query_params.get(FAQ_QUERY_KEY)
    st.markdown(_CSS, unsafe_allow_html=True)
    with st.container(key="technical-faq"):
        st.markdown(
            "<div class='faq-intro'>Every number the app reports: what is computed, by which "
            "function, what it means, and how it was checked. Each entry's worked example runs "
            "the app's own code on data small enough to check by hand, and sets the live output "
            "beside the hand calculation and the R code that reproduces it. The same registry "
            "writes the verification table, "
            f"<a href='{faq.REPOSITORY_URL}docs/technical_faq/verification_table.md' "
            "target='_blank' rel='noopener'>docs/technical_faq/verification_table.md</a>.</div>",
            unsafe_allow_html=True)
        _render_index()
        for g in faq.GROUPS:
            entries = faq.entries_in(g.key)
            if not entries:
                continue
            st.markdown(f"<div class='faq-group'><div class='faq-group-title'>{_md(g.title)}</div>"
                        f"<div class='faq-group-blurb'>{_md(g.blurb)}</div></div>",
                        unsafe_allow_html=True)
            for e in entries:
                _render_entry(e, open_anchor)
