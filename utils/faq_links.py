"""Links into the Technical FAQ on the Theory Reference page.

A page that shows a number with a Technical FAQ entry adds one small link per
section, "How this is computed ↗", which opens the entry in a new tab. The
link carries the entry's anchor twice: in the query (`?faq=<anchor>`), so the
Theory Reference page opens that entry's details, and in the fragment
(`#<anchor>`), so the browser scrolls to it. Kept free of heavy imports so any
page can use it.
"""
from __future__ import annotations

import html

#: The Theory Reference page as Streamlit serves it (pages/11_Theory_Reference.py),
#: relative to any page of the app.
THEORY_PAGE_PATH = "Theory_Reference"
#: The anchor of the Technical FAQ's own heading.
TECHNICAL_FAQ_ANCHOR = "technical-faq"
#: The query parameter that names the entry to open.
FAQ_QUERY_KEY = "faq"
LINK_TEXT = "How this is computed"


def faq_href(anchor: str) -> str:
    """The URL of a Technical FAQ entry, relative to any page of the app."""
    return f"{THEORY_PAGE_PATH}?{FAQ_QUERY_KEY}={anchor}#{anchor}"


def faq_link_html(anchor: str, text: str = LINK_TEXT) -> str:
    """An HTML link that opens the entry in a new tab."""
    return (f'<a href="{faq_href(anchor)}" target="_blank" rel="noopener">'
            f'{html.escape(text)} ↗</a>')


def render_faq_link(anchor: str, text: str = LINK_TEXT) -> None:
    """The small link, right-aligned under a section's heading or table."""
    import streamlit as st
    st.markdown(
        f"<div style='text-align:right;font-size:0.82rem;margin:-0.35rem 0 0.35rem 0;'>"
        f"{faq_link_html(anchor, text)}</div>", unsafe_allow_html=True)
