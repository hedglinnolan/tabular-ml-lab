"""The shape of a Technical FAQ entry.

Each entry documents one number, or one family of numbers, that the app
reports, in the order a package help page uses: what is computed, by which
function with which arguments, what it means, how it was checked, where
conventions differ, and a worked example small enough to do by hand.

The worked example is code, not a picture of code: `Example.code` is the
snippet shown on the page, and the page runs that same string to print the
live output. `Value` holds, for each number the example produces, the hand
calculation as arithmetic and the name under which R 4.6.0's result is pinned
in `r_values.json`. `tests/test_the_technical_faq_examples_agree.py` runs every
snippet and holds the live output to both.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

#: What computes the number. "library" is a call to a published package whose
#: result the app reports; "custom" is the application's own code; "rule" is
#: a decision rule with a stated cut point; "reference" is reference data.
KINDS = {
    "library": "Library call",
    "custom": "The application's own code",
    "rule": "Decision rule",
    "reference": "Reference data",
}


@dataclass(frozen=True)
class Value:
    """One number of a worked example.

    `name` is its key in the snippet's `result` dict and in `r_values.json`.
    `hand` is the hand calculation written as arithmetic; it is None only for
    a supplementary value the page shows beside a convention note (for
    example a published example too large to enumerate by hand), and then the
    value is still held to R. `tol` is the relative tolerance for both
    comparisons; `r_tol` overrides it for R where R's own algorithm stops
    early (it is stated beside the value).
    """
    name: str
    label: str
    hand: Optional[float]
    tol: float = 1e-9
    r_tol: Optional[float] = None


@dataclass(frozen=True)
class Example:
    """A worked example: tiny data, the app's code, the hand steps, and R."""
    data: str
    code: str
    hand: str
    r_code: str
    values: Tuple[Value, ...]
    #: Shown under the live output when the example simplifies something
    #: (a gate lowered so the data fit on screen, a step shown on its own).
    note: str = ""


@dataclass(frozen=True)
class Convention:
    """An honest-broker note: another valid convention, and where they part."""
    title: str
    text: str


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
    formula: str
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


def _field_names() -> Tuple[str, ...]:
    return tuple(f for f in Entry.__dataclass_fields__)  # pragma: no cover
