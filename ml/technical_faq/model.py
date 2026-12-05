"""The shape of a Technical FAQ entry.

Each entry documents one number, or one family of numbers, that the app
reports, in the order a package help page uses: what is computed, by which
function with which arguments, what it means, how it was checked, where
conventions differ, and a worked example small enough to follow step by step.

Everything a reader checks is structured rather than written into prose:
formulas are LaTeX (`Formula`), example data are tables (`Table`), and the
worked steps are a list of one-line derivations, each with its formula and the
number it gives (`Step`). The steps show the arithmetic so a reader can check it
with a calculator; the independent check is R. The page renders the LaTeX with KaTeX.

The worked example is code, not a picture of code: `Example.code` is the
snippet shown on the page, and the page runs that same string to print the
live output. `Value` holds, for each number the example produces, the value
the steps derive, written as arithmetic, and the name under which R 4.6.0's result is pinned
in `r_values.json`. `tests/test_the_technical_faq_examples_agree.py` runs every
snippet and holds the live output to both.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

#: What computes the number. "library" is a call to a published package whose
#: result the app reports; "custom" is the application's own code; "rule" is
#: a decision rule with a stated cut point; "reference" is reference data.
#: Which rows Explainability and the seed sweep use (utils/analysis_rows.py).
ANALYSIS_ROWS = (
    "the validation rows for every model (the training rows, labeled optimistic, when "
    "there is no validation set), and the test rows only for a model marked for the paper "
    "after its test set is opened (`utils/analysis_rows.py`)")

#: How the event of a two-class outcome is set, for every entry whose number
#: is read for one class (F1, average precision, calibration, decision curves).
EVENT_CLASS = (
    "Class 1 is the event named on Upload & Audit (*Which class is the event?*, which "
    "suggests 1, True or yes, and otherwise the less frequent class). `ml/splits.py` "
    "`make_split` encodes that class as 1 and the other as 0 (`ml/event_class.py` "
    "`EventEncoder`), so `y_proba[:, 1]` is each row's predicted probability of the event, "
    "whatever the labels are called or how they sort.")

KINDS = {
    "library": "Library call",
    "custom": "The application's own code",
    "rule": "Decision rule",
    "reference": "Reference data",
}


@dataclass(frozen=True)
class Formula:
    """One display formula (LaTeX, rendered by KaTeX) and an optional note (Markdown)."""
    latex: str
    note: str = ""


@dataclass(frozen=True)
class Table:
    """A small table. Column labels and cells are Markdown, so `$...$` math works.

    `align` gives one character per column, `l`, `c` or `r`; by default the first
    column is left-aligned and the rest right-aligned, which suits numbers.
    """
    columns: Tuple[str, ...]
    rows: Tuple[Tuple[Any, ...], ...]
    caption: str = ""
    align: str = ""


@dataclass(frozen=True)
class Step:
    """One line of the worked steps: a few words, then the formula and its number."""
    text: str
    math: str = ""


@dataclass(frozen=True)
class Value:
    """One number of a worked example.

    `name` is its key in the snippet's `result` dict and in `r_values.json`.
    `derived` is the number the worked steps arrive at, written as arithmetic; it is None only for
    a supplementary value the page shows beside a convention note (for
    example a published example too large to enumerate in steps), and then the
    value is still held to R. `tol` is the relative tolerance for both
    comparisons; `r_tol` overrides it for R where R's own algorithm stops
    early (it is stated beside the value). `label` is Markdown.
    """
    name: str
    label: str
    derived: Optional[float]
    tol: float = 1e-9
    r_tol: Optional[float] = None


@dataclass(frozen=True)
class Example:
    """A worked example: tiny data, the app's code, the worked steps, and R."""
    data: Tuple[Table, ...]
    code: str
    steps: Tuple[Step, ...]
    r_code: str
    values: Tuple[Value, ...]
    #: One sentence under the data tables (what the data are, what is assumed).
    data_note: str = ""
    #: Shown under the comparison when the example simplifies something
    #: (a gate lowered so the data fit on screen, a step shown on its own).
    note: str = ""


@dataclass(frozen=True)
class Convention:
    """An honest-broker note: another valid convention, and where they part."""
    title: str
    text: str
    table: Optional[Table] = None


@dataclass(frozen=True)
class TableRow:
    """One row of the verification table: function or object, package, method."""
    obj: str
    package: str
    method: str


@dataclass(frozen=True)
class Entry:
    anchor: str
    title: str
    group: str
    summary: str
    surfaces: Tuple[str, ...]
    kind: str
    formula: Tuple[Formula, ...]
    implementation: str
    meaning: str
    verification: str
    rows: Tuple[TableRow, ...]
    r_scripts: Tuple[str, ...] = ()
    pytests: Tuple[str, ...] = ()
    conventions: Tuple[Convention, ...] = ()
    references: Tuple[str, ...] = ()
    example: Optional[Example] = None
    #: A caution shown at the top of the entry (for example, code that is
    #: being rewritten). Empty for a settled entry.
    status: str = ""

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"{self.anchor}: unknown kind {self.kind!r}")


@dataclass(frozen=True)
class Group:
    key: str
    title: str
    blurb: str


def T(columns, *rows, caption: str = "", align: str = "") -> Table:
    """A `Table` from a column tuple and rows."""
    return Table(tuple(columns), tuple(tuple(r) for r in rows), caption, align)


def S(text: str, math: str = "") -> Step:
    return Step(text, math)


def F(latex: str, note: str = "") -> Formula:
    return Formula(latex, note)


def column(name: str, values, label: str = "$i$") -> Table:
    """A one-variable data table: observation number and value."""
    return T((label, name), *((i, v) for i, v in enumerate(values, start=1)))


def run_example(example: Example) -> Dict[str, Any]:
    """Run an example's snippet and return its `result` dict.

    The snippet is a constant in this package, never user input; it is run in
    a fresh namespace so it cannot see or change the page's variables.
    """
    namespace: Dict[str, Any] = {"__name__": "technical_faq_example"}
    exec(compile(example.code, "<technical-faq-example>", "exec"), namespace)
    result = namespace.get("result")
    if not isinstance(result, dict):
        raise RuntimeError("a worked example must set `result` to a dict")
    return result


def as_float(value: Any) -> float:
    """A result value as a float (numpy scalars and bools included)."""
    return float(value)
