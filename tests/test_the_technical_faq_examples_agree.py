"""Every Technical FAQ worked example agrees with R, and its steps arrive at the same numbers.

For each entry in `ml/technical_faq`, the snippet shown on the Theory Reference
page is run here exactly as the page runs it, and every number it produces is
held to

* the number the worked steps arrive at, written in the registry as arithmetic, and
* R 4.6.0's value for the entry's R code, pinned in
  `ml/technical_faq/r_values.json` by running `tests/r/technical_faq_examples.R`
  (`Rscript --vanilla`; see `scripts/export_verification_table.py --pin`).

R is not needed to run this file. It also holds the bold numbers in each
worked steps to the values, the committed R script and verification table
to what the registry writes, and the registry's anchors to the page's links.
"""
import math
import os
import re
import sys
import warnings
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ml import technical_faq as faq  # noqa: E402

EXAMPLES = [e for e in faq.ENTRIES if e.example is not None]


def _close(a: float, b: float, rel: float) -> bool:
    return math.isclose(a, b, rel_tol=rel, abs_tol=1e-12)


@pytest.fixture(scope="module")
def live():
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for e in EXAMPLES:
            out[e.anchor] = faq.run_example(e.example)
    return out


@pytest.mark.parametrize("e", EXAMPLES, ids=lambda e: e.anchor)
def test_the_steps_arrive_at_the_live_output(e, live):
    res = live[e.anchor]
    for v in e.example.values:
        assert v.name in res, f"{e.anchor}: the snippet does not produce {v.name!r}"
        if v.derived is None:
            continue
        got = float(res[v.name])
        assert _close(got, float(v.derived), v.tol), (e.anchor, v.name, got, v.derived)


@pytest.mark.parametrize("e", EXAMPLES, ids=lambda e: e.anchor)
def test_live_equals_r(e, live):
    pins = faq.r_values().get(e.anchor)
    assert pins is not None, f"{e.anchor}: no R values pinned; rerun the R script and --pin"
    for v in e.example.values:
        assert v.name in pins, f"{e.anchor}: R printed no {v.name!r}"
        got = float(live[e.anchor][v.name])
        tol = v.r_tol if v.r_tol is not None else v.tol
        assert _close(got, pins[v.name], tol), (e.anchor, v.name, got, pins[v.name])


def test_every_entry_has_a_worked_example_with_steps():
    for e in faq.ENTRIES:
        assert e.example is not None, e.anchor
        assert any(v.derived is not None for v in e.example.values), e.anchor


def test_the_pins_and_the_values_name_the_same_numbers():
    pins = faq.r_values()
    for e in EXAMPLES:
        assert set(pins.get(e.anchor, {})) == {v.name for v in e.example.values}, e.anchor
    assert set(pins) == {e.anchor for e in EXAMPLES}
    assert faq.r_version() == "4.6.0"


_NUMBER = re.compile(r"(?<![A-Za-z_])-?\d+(?:\.\d+)?")


@pytest.mark.parametrize("e", EXAMPLES, ids=lambda e: e.anchor)
def test_the_steps_print_the_numbers_they_claim(e):
    """Each value the steps derive appears, rounded as printed, in some step."""
    shown = []
    for step in e.example.steps:
        for s in _NUMBER.findall(step.text + " " + step.math):
            shown.append((float(s), len(s.split(".")[1]) if "." in s else 0))
    for v in e.example.values:
        if v.derived is None:
            continue
        assert any(abs(b - v.derived) <= 0.5 * 10 ** (-d) + 1e-9 for b, d in shown), (
            f"{e.anchor}: no step shows {v.name} = {v.derived}")


def _strings(obj):
    import dataclasses
    if isinstance(obj, str):
        yield obj
    elif dataclasses.is_dataclass(obj):
        for f in dataclasses.fields(obj):
            yield from _strings(getattr(obj, f.name))
    elif isinstance(obj, (tuple, list)):
        for x in obj:
            yield from _strings(x)


@pytest.mark.parametrize("e", faq.ENTRIES, ids=lambda e: e.anchor)
def test_no_text_carries_a_stray_escape(e):
    """A LaTeX command in a non-raw string ('\\alpha', '\\bar') turns into a control character."""
    for s in _strings(e):
        assert not any(ord(c) < 32 and c != "\n" for c in s), (e.anchor, s[:80])


_NOT_MARKDOWN = {"code", "r_code", "latex", "math", "anchor", "group", "kind", "name", "obj",
                 "package", "method", "r_scripts", "pytests", "title", "surfaces", "references"}


def _markdown_strings(obj, field=""):
    """(field, text) for every string the page renders as Markdown with KaTeX."""
    import dataclasses
    if isinstance(obj, str):
        yield field, obj
    elif dataclasses.is_dataclass(obj):
        for f in dataclasses.fields(obj):
            if f.name not in _NOT_MARKDOWN:
                yield from _markdown_strings(getattr(obj, f.name), f.name)
    elif isinstance(obj, (tuple, list)):
        for x in obj:
            yield from _markdown_strings(x, field)


@pytest.mark.parametrize("e", faq.ENTRIES, ids=lambda e: e.anchor)
def test_inline_math_is_balanced_and_no_symbol_was_dropped(e):
    """Every `$...$` opens and closes, none is empty, and no plain-text symbol stands in for math.

    A caption or note that ends in ', <number>' is the shape a dropped inline
    formula leaves behind ('the mean of x, 4' where '$\\hat\\theta = 4$' was meant).
    """
    for field, s in _markdown_strings(e):
        text = re.sub(r"`[^`]*`", "", s)            # code spans are not math
        assert len(re.findall(r"(?<!\\)\$", text)) % 2 == 0, (e.anchor, field, s[:80])
        assert not re.search(r"\$\s*\$", text), (e.anchor, field, s[:80])
        assert not re.search("[̀-ͯ]", s), (e.anchor, field, "a combining accent: write it as LaTeX")
        if field in ("caption", "data_note", "note", "summary"):
            assert not re.search(r",\s*-?\d+(\.\d+)?\s*\.?$", s.strip()), (e.anchor, field, s[-60:])


def test_the_worked_steps_are_steps_and_the_data_are_tables():
    for e in EXAMPLES:
        assert e.example.steps and all(isinstance(s.text, str) for s in e.example.steps), e.anchor
        assert e.example.data, e.anchor
        for t in e.example.data:
            assert t.rows and all(len(r) == len(t.columns) for r in t.rows), (e.anchor, t.columns)
            assert not any("|" in str(c) for r in t.rows for c in r), (e.anchor, "a | breaks the table")
        assert e.formula, e.anchor


def test_anchors_are_unique_slugs_and_groups_exist():
    anchors = [e.anchor for e in faq.ENTRIES]
    assert len(anchors) == len(set(anchors))
    groups = {g.key for g in faq.GROUPS}
    for e in faq.ENTRIES:
        assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", e.anchor), e.anchor
        assert e.group in groups, e.anchor
        assert e.rows, e.anchor


def test_the_hard_limits_entry_keeps_its_anchor():
    from utils.hard_limit_card import HARD_LIMITS_ANCHOR
    assert faq.entry(HARD_LIMITS_ANCHOR).group == "upload"


def test_the_r_script_is_what_the_registry_writes():
    committed = (ROOT / faq.R_SCRIPT_PATH).read_text(encoding="utf-8")
    assert committed == faq.r_script(), (
        "tests/r/technical_faq_examples.R is stale: run "
        "python scripts/export_verification_table.py --r-script")


def test_the_verification_table_is_what_the_registry_writes():
    sys.path.insert(0, str(ROOT / "scripts"))
    import export_verification_table as ex
    import csv
    import io
    out = ROOT / ex.DEFAULT_OUT
    # The Markdown table is committed; the CSV (the repository ignores *.csv) is
    # written beside it on demand and must carry the same rows.
    assert (out / "verification_table.md").read_text(encoding="utf-8") == ex.table_markdown()
    rows = list(csv.reader(io.StringIO(ex.table_csv())))
    assert tuple(rows[0]) == ex.COLUMNS
    assert [tuple(r) for r in rows[1:]] == list(ex.table_rows())


def _faq_link_targets(path: Path):
    """Anchor-like strings inside any page code whose name mentions the FAQ."""
    import ast
    tree = ast.parse(path.read_text(encoding="utf-8"))
    slug = re.compile(r"[a-z0-9]+(-[a-z0-9]+)+")
    for node in ast.walk(tree):
        name = ""
        if isinstance(node, ast.Call):
            f = node.func
            name = f.id if isinstance(f, ast.Name) else getattr(f, "attr", "")
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            name = " ".join(getattr(t, "id", "") for t in targets)
        elif isinstance(node, ast.FunctionDef):
            name = node.name
        if "faq" not in name.lower():
            continue
        for sub in ast.walk(node):
            if isinstance(sub, ast.Constant) and isinstance(sub.value, str) \
                    and slug.fullmatch(sub.value):
                yield sub.value


def test_every_page_link_opens_an_entry_that_exists():
    from utils.faq_links import TECHNICAL_FAQ_ANCHOR
    anchors = {e.anchor for e in faq.ENTRIES} | {TECHNICAL_FAQ_ANCHOR}
    files = sorted((ROOT / "pages").glob("*.py")) + sorted((ROOT / "utils").glob("*.py"))
    linked = {(f.name, a) for f in files for a in _faq_link_targets(f)}
    assert linked, "no page links into the Technical FAQ"
    missing = sorted((f, a) for f, a in linked if a not in anchors)
    assert not missing, missing
    pages_with_links = {f for f, _ in linked}
    for page in ("02_EDA.py", "04_Feature_Selection.py", "07_Explainability.py",
                 "08_Sensitivity_Analysis.py", "09_Hypothesis_Testing.py", "train_results_ui.py"):
        assert page in pages_with_links, page


def test_the_scripts_and_tests_an_entry_names_exist():
    for e in faq.ENTRIES:
        for p in (*e.r_scripts, *e.pytests):
            assert (ROOT / p).exists(), (e.anchor, p)
