"""The hard-limits card is brief, and its citations live on the Theory Reference page.

The card listed a table of rows per flagged variable, a copyable CSV dump and
every limit's citation, so the one thing to act on, which variables hold what
look like data-entry errors, sat inside a long page. Now it shows one sentence,
one row per variable with a flagged value or an unclear unit, one button that
copies every flagged entry by variable, and a link to the citations, which the
Theory Reference page renders from the same bundle under a stable anchor.
"""
from __future__ import annotations

import ast
import pathlib

import numpy as np
import pandas as pd
import pytest
import streamlit as st

from ml.hard_limits import copy_text, fmt_limit, read_hard_limits
from ml.physiology_reference import DEFAULT_NHANES_REFERENCE

ROOT = pathlib.Path(__file__).resolve().parent.parent
VARIABLES = DEFAULT_NHANES_REFERENCE["variables"]


@pytest.fixture(autouse=True)
def clean():
    st.session_state.clear()
    yield
    st.session_state.clear()


@pytest.mark.parametrize("value, shown", [
    (10 / 18, "0.56"), (1456 / 18, "80.9"), (54.6 / 2.54, "21.5"),
    (272 / 2.54, "107.1"), (635 / 0.453592, "1400"), (30000 / 0.239, "125523"),
    (0.0, "0"), (2.13, "2.13"), (1456, "1456"), (25.9, "25.9")])
def test_limits_are_rounded_the_way_a_reader_writes_them(value, shown):
    assert fmt_limit(value) == shown


@pytest.mark.parametrize("key", sorted(VARIABLES))
def test_every_stated_limit_keeps_its_own_digits(key):
    v = VARIABLES[key]
    for side in ("floor", "ceiling"):
        assert fmt_limit(v[side]) == f"{v[side]:g}", (key, side)


def test_the_copied_list_has_one_line_per_variable():
    rng = np.random.default_rng(0)
    glucose = rng.uniform(4, 10, 60)
    glucose[7], glucose[31] = 95.0, 0.2
    height = rng.uniform(150, 195, 60)
    height[42] = 1750.0
    df = pd.DataFrame({"seqn": np.arange(1001, 1061), "glucose": glucose,
                       "height_cm": height})
    text = copy_text(read_hard_limits(df), id_col=None)
    assert text.splitlines() == [
        "glucose (mmol/L), 2 values: row 7 = 95 (above 80.9); row 31 = 0.2 (below 0.56)",
        "height_cm (cm), 1 value: row 42 = 1750 (above 272)",
    ]
    with_id = copy_text(read_hard_limits(df, id_col="seqn"), id_col="seqn")
    assert with_id.splitlines()[1] == "height_cm (cm), 1 value: row 42 (seqn 1043) = 1750 (above 272)"


def test_the_copy_button_writes_to_the_clipboard_from_its_frame():
    from utils.hard_limit_card import copy_button_html
    html = copy_button_html('glucose (mmol/L), 1 value: row 7 = 95 (above 80.9)\n"x"', "Copy")
    assert "navigator.clipboard.writeText(text)" in html
    assert 'execCommand("copy")' in html
    assert '"glucose (mmol/L), 1 value: row 7 = 95 (above 80.9)\\n\\"x\\""' in html


def test_the_sources_section_lists_every_limit_with_its_link():
    from ml.physiology_reference import get_hard_limit_sources
    from utils.hard_limit_card import hard_limit_sources_markdown
    md = hard_limit_sources_markdown()
    for key, v in VARIABLES.items():
        assert f"**{key}** ({v['unit']})" in md, key
        assert f"Floor {fmt_limit(v['floor'])} {v['unit']}" in md, key
        assert f"Ceiling {fmt_limit(v['ceiling'])} {v['unit']}" in md, key
        for side in ("floor", "ceiling"):
            s = get_hard_limit_sources(DEFAULT_NHANES_REFERENCE, key)[side]
            if s["basis"] != "convention" and s.get("url"):
                assert f"({s['url']})" in md, (key, side)


def test_the_card_link_and_the_section_anchor_are_one_constant():
    import utils.hard_limit_card as card
    # The link opens the entry (`?faq=`) and scrolls to it (`#`), in a new tab.
    assert card.sources_link_html().startswith(
        f'<a href="{card.THEORY_PAGE_PATH}?faq={card.HARD_LIMITS_ANCHOR}#{card.HARD_LIMITS_ANCHOR}" '
        f'target="_blank"')
    src = (ROOT / "utils" / "hard_limit_card.py").read_text(encoding="utf-8")
    assert "st.subheader(HARD_LIMITS_TITLE, anchor=HARD_LIMITS_ANCHOR)" in src
    # Streamlit serves pages/11_Theory_Reference.py at /Theory_Reference.
    assert (ROOT / "pages" / f"11_{card.THEORY_PAGE_PATH}.py").exists()


def test_the_theory_reference_renders_the_section_under_every_chapter():
    src = (ROOT / "pages" / "11_Theory_Reference.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    top = [ast.unparse(n) for n in tree.body]
    renderer = next(i for i, s in enumerate(top) if s == "CHAPTER_RENDERERS[chapter]()")
    faq = next(i for i, s in enumerate(top)
               if s == "st.header('Technical FAQ', anchor=TECHNICAL_FAQ_ANCHOR)")
    section = next(i for i, s in enumerate(top) if s == "render_technical_faq()")
    assert renderer < faq < section, "the FAQ follows whichever chapter is open, at top level"
    # The Technical FAQ renders the hard-limits entry with the card's own section.
    ui = (ROOT / "utils" / "technical_faq_ui.py").read_text(encoding="utf-8")
    assert "render_hard_limit_sources_section(expanded=opened)" in ui


def test_the_card_no_longer_lists_the_citations():
    src = (ROOT / "utils" / "hard_limit_card.py").read_text(encoding="utf-8")
    fn = next(n for n in ast.walk(ast.parse(src))
              if isinstance(n, ast.FunctionDef) and n.name == "render_hard_limit_card")
    body = ast.unparse(fn)
    assert "hard_limit_sources_markdown" not in body and "st.code" not in body
    assert "st.dataframe" not in body
