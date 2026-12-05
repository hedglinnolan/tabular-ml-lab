"""The Technical FAQ at the end of the Theory Reference page, rendered from the registry.

Every entry comes from `ml.technical_faq`: one heading per entry with a stable
anchor, a one-line summary, and two collapsed toggles. The first holds what is
computed (display formulas, rendered by KaTeX), by which function, what it
means, how it was checked, where conventions differ, and references. The
second, the worked example, runs only when opened. It shows, in this order:
the data as small tables, the app's code, the steps as numbered one-line
derivations a reader can check with a calculator, the R code, and a table of the
live output beside the value the steps arrive at and R 4.6.0's value. R is the
independent check; the steps show the arithmetic.

Other pages link to an entry with `utils.faq_links.render_faq_link`; the link's
`?faq=<anchor>` opens that entry's details here.
"""
from __future__ import annotations

import html
import math
from typing import Any, Optional

import streamlit as st

from ml import technical_faq as faq
from ml.technical_faq.model import Table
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
.st-key-technical-faq table { width: auto !important; border-collapse: collapse; margin: 0.15rem 0 0.4rem 0;
  font-size: 0.86rem; font-variant-numeric: tabular-nums; }
.st-key-technical-faq th { font-weight: 600; color: #475569; background: #f8fafc;
  padding: 0.28rem 0.75rem !important; border-bottom: 1px solid #cbd5e1 !important; }
.st-key-technical-faq td { padding: 0.24rem 0.75rem !important; border-bottom: 1px solid #eef2f7 !important; }
.st-key-technical-faq .katex { font-size: 1.04em; }
.st-key-technical-faq th .katex, .st-key-technical-faq td .katex { font-size: 1.12em; }
.st-key-technical-faq [data-testid="stMarkdownContainer"] ol li { margin-bottom: 0.3rem; }
.st-key-technical-faq ol li .katex { display: inline-block; white-space: nowrap; }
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
.faq-label { font-size: 0.72rem; font-weight: 700; text-transform: uppercase;
  letter-spacing: 0.07em; color: #64748b; margin: 1.15rem 0 0.3rem 0;
  padding-bottom: 0.15rem; border-bottom: 1px solid #eef2f7; }
.faq-caption { font-size: 0.8rem; color: #64748b; margin: 0.2rem 0 0.1rem 0; }
.faq-formula-note { font-size: 0.82rem; color: #64748b; margin: -0.35rem 0 0.5rem 0; text-align: center; }
[class*="st-key-faqconv-"] { border-left: 3px solid #f59e0b; background: #fffbeb;
  padding: 0.65rem 0.95rem 0.9rem 0.95rem; border-radius: 0 6px 6px 0; margin: 0.4rem 0; overflow: visible; }
[class*="st-key-faqconv-"] table { background: #ffffff; margin-bottom: 0.1rem !important; }
[class*="st-key-faqconv-"] p { font-size: 0.9rem !important; color: #422006; }
[class*="st-key-faqsum-"] p { font-size: 0.94rem !important; color: #1e293b; margin-bottom: 0.1rem; }
.st-key-technical-faq [data-testid="stExpanderDetails"] { border-left: 2px solid #e2e8f0;
  padding-left: 1rem; margin-left: 0.2rem; }
</style>
"""


def _md(text: str) -> str:
    """Escape for an HTML block while keeping `code` spans readable."""
    out = html.escape(text)
    parts = out.split("`")
    return "".join(f"<code>{p}</code>" if i % 2 else p for i, p in enumerate(parts))


def _label(text: str) -> None:
    st.markdown(f"<div class='faq-label'>{_md(text)}</div>", unsafe_allow_html=True)


def _link(path: str) -> str:
    return f"[`{path}`]({faq.REPOSITORY_URL}{path})"


def _fmt(x: Any) -> str:
    """A number as a reader writes it: integers whole, others to 6 significant digits."""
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
    s = f"{v:.6g}" if abs(v) >= 1e-4 else f"{v:.4e}"
    return s.replace("-", "−")


def _close(a: float, b: Optional[float], tol: float) -> bool:
    return b is not None and math.isclose(a, b, rel_tol=tol, abs_tol=1e-12)


def table_markdown(t: Table) -> str:
    """A Markdown table (KaTeX renders `$...$` in its cells)."""
    n = len(t.columns)
    align = t.align or ("l" + "r" * (n - 1))
    rule = {"l": ":---", "c": ":---:", "r": "---:"}
    lines = ["| " + " | ".join(str(c) for c in t.columns) + " |",
             "|" + "|".join(rule[a] for a in align) + "|"]
    for row in t.rows:
        lines.append("| " + " | ".join(_fmt(c) if not isinstance(c, str) else c for c in row) + " |")
    return "\n".join(lines)


def _render_table(t: Table) -> None:
    if t.caption:
        st.caption(t.caption)
    st.markdown(table_markdown(t))


def steps_markdown(steps) -> str:
    """The worked steps as a numbered list, one line per step."""
    lines = []
    for i, s in enumerate(steps, start=1):
        math_part = ""
        if s.math:
            m = s.math
            if "\\frac" in m or "\\sum" in m or "\\sqrt" in m:
                m = "\\displaystyle " + m
            math_part = f"&ensp;→&ensp;${m}$" if s.text else f"${m}$"
        lines.append(f"{i}. {s.text}{math_part}")
    return "\n".join(lines)


def _render_index() -> None:
    blocks = []
    for g in faq.GROUPS:
        items = "".join(f'<li><a href="#{e.anchor}">{_md(e.title)}</a></li>'
                        for e in faq.entries_in(g.key))
        if items:
            blocks.append(f"<div><h5>{_md(g.title)}</h5><ul>{items}</ul></div>")
    st.markdown(f"<div class='faq-index'>{''.join(blocks)}</div>", unsafe_allow_html=True)


def _render_details(e: faq.Entry) -> None:
    _label("What is computed")
    for f in e.formula:
        st.latex(f.latex)
        if f.note:
            st.caption(f.note)
    _label("Computed by")
    st.markdown(e.implementation)
    _label("What it means")
    st.markdown(e.meaning)
    _label("How it was verified")
    st.markdown(e.verification)
    refs = [*(f"R script {_link(p)}" for p in e.r_scripts), *(f"test {_link(p)}" for p in e.pytests)]
    if refs:
        st.markdown("Sources: " + " · ".join(refs))
    if e.conventions:
        _label("Where conventions differ")
        for i, c in enumerate(e.conventions):
            with st.container(key=f"faqconv-{e.anchor}-{i}"):
                st.markdown(f"**{c.title}.** {c.text}")
                if c.table is not None:
                    _render_table(c.table)
                    st.markdown("<div style='height:0.1rem'></div>", unsafe_allow_html=True)
    if e.references:
        _label("References")
        st.markdown("\n".join(f"- {r}" for r in e.references))


def comparison_markdown(e: faq.Entry, res: dict) -> str:
    rows = []
    for v in e.example.values:
        live = float(res[v.name])
        r = faq.r_value(e, v)
        ok = (v.derived is None or _close(live, v.derived, v.tol)) and _close(live, r, v.r_tol or v.tol)
        rows.append((v.label, _fmt(live), _fmt(v.derived) if v.derived is not None else "—",
                     _fmt(r), "✓" if ok else "✗"))
    return table_markdown(Table(("Number", "App (live)", "Step by step", f"R {faq.r_version()}", ""),
                                tuple(rows), align="lrrrc"))


def _render_example(e: faq.Entry) -> None:
    ex = e.example
    _label("Data")
    for t in ex.data:
        _render_table(t)
    if ex.data_note:
        st.caption(ex.data_note)
    _label("The app's code")
    st.code(ex.code, language="python", wrap_lines=True)
    try:
        res = faq.run_example(ex)
    except Exception as exc:  # shown, never hidden: a failing example is a finding
        st.error(f"The example did not run: {type(exc).__name__}: {exc}")
        return
    _label("Step by step")
    st.caption("Each step is small enough to check with a calculator.")
    st.markdown(steps_markdown(ex.steps))
    _label("R")
    st.code(ex.r_code, language="r", wrap_lines=True)
    st.markdown(
        f"<div class='faq-caption'>Base R {faq.r_version()}, <code>Rscript --vanilla</code>. Every "
        f"example's R code is in <a href='{faq.REPOSITORY_URL}{faq.R_SCRIPT_PATH.as_posix()}' "
        f"target='_blank' rel='noopener'>{faq.R_SCRIPT_PATH.as_posix()}</a>.</div>",
        unsafe_allow_html=True)
    _label("App vs step by step vs R")
    st.markdown(comparison_markdown(e, res))
    extra = {k: val for k, val in res.items() if k not in {v.name for v in ex.values}}
    notes = []
    if extra:
        notes.append("Also returned: " + "; ".join(f"{k}: {_fmt(val)}" for k, val in extra.items()))
    if ex.note:
        notes.append(ex.note)
    for n in notes:
        st.caption(n)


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
        with st.container(key=f"faqsum-{e.anchor}"):
            st.markdown(e.summary)
    if e.status:
        st.warning(e.status)
    with st.expander("What is computed, and how it was checked", expanded=opened, type="compact"):
        _render_details(e)
    if e.example is not None:
        box = st.expander("Worked example: check it yourself, step by step and in R", key=f"faq_example_{e.anchor}",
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
            "<div class='faq-intro'>The numbers the app reports: what is computed, by which "
            "function, what it means, and how it was checked. Each entry's worked example runs "
            "the app's own code on data small enough to follow step by step, and sets the live "
            "output beside the R code that reproduces it, which is the independent check. A number "
            "computed by the same function on other rows (the quick probe, the baselines, external "
            "validation) is covered by that function's entry. Not yet covered: "
            + ", ".join(faq.NOT_YET_COVERED) + ". The same registry writes the verification table, "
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
