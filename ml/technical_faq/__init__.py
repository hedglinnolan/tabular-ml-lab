"""The Technical FAQ registry: one entry per number, or family of numbers, the app reports.

This package is the single source for three things that must agree:

* the Technical FAQ at the end of the Theory Reference page
  (`utils/technical_faq_ui.py` renders `ENTRIES` grouped by `GROUPS`);
* the verification table, written as CSV and Markdown by
  `scripts/export_verification_table.py` from each entry's `rows`;
* the R script `tests/r/technical_faq_examples.R`, written by the same script
  from each worked example's `r_code`, whose printed values are pinned in
  `r_values.json`.

`tests/test_the_technical_faq_examples_agree.py` runs every worked example and
holds its live output equal to R 4.6.0 and to the numbers its steps show.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

from ml.technical_faq import (calibration, eda, explain, hypothesis, performance, residuals,
                              selection, uncertainty, validity)
from ml.technical_faq.model import (KINDS, Convention, Entry, Example, Group, TableRow, Value,
                                    as_float, run_example)

#: The groups, in the order of the app's pages.
GROUPS: Tuple[Group, ...] = (
    Group("upload", "Upload & Audit", "The checks run as soon as data arrive."),
    Group("eda", "Explore (EDA)", "Screens of the data before any model is fitted."),
    Group("selection", "Feature Selection", "How predictors are screened and selected."),
    Group("performance", "Train & Compare: performance on unseen rows",
          "The metrics that rank models, from cross-validation or the validation set."),
    Group("validity", "Train & Compare: validity",
          "Whether a model behaves the way its numbers assume."),
    Group("calibration", "Calibration and clinical usefulness",
          "Whether predicted risks can be taken at face value; the decision curve is computed but "
          "not yet shown on a page."),
    Group("test_set", "Train & Compare: the test set", "The final estimate and its uncertainty."),
    Group("residuals", "Residuals", "Where and how a regression model misses."),
    Group("explain", "Explainability", "What the model relies on, and how two models agree."),
    Group("sensitivity", "Sensitivity Analysis", "How much the result depends on luck."),
    Group("tests", "Hypothesis Testing and Table 1", "Classical tests and the characteristics table."),
)

_ORDER = {g.key: i for i, g in enumerate(GROUPS)}

#: Every entry, in group order and, within a group, in the order written.
ENTRIES: Tuple[Entry, ...] = tuple(sorted(
    (*eda.ENTRIES, *selection.ENTRIES, *performance.ENTRIES, *validity.ENTRIES,
     *calibration.ENTRIES, *uncertainty.ENTRIES, *residuals.ENTRIES, *explain.ENTRIES,
     *hypothesis.ENTRIES),
    key=lambda e: _ORDER[e.group]))

R_VALUES_PATH = Path(__file__).with_name("r_values.json")
R_SCRIPT_PATH = Path("tests") / "r" / "technical_faq_examples.R"
#: Public source links for scripts and tests named in the entries.
REPOSITORY_URL = "https://github.com/hedglinnolan/tabular-ml-lab/blob/main/"

#: Numbers shown on a page that no entry documents yet; the FAQ's opening
#: paragraph names them, so it does not claim to cover every number.
NOT_YET_COVERED: Tuple[str, ...] = (
    "the outlier counts and the Calinski–Harabasz and Davies–Bouldin indices on Explore (EDA)",
    "the feature-dropout check on Sensitivity Analysis",
    "the sample-size statement on Explore (EDA) and Report Export",
)


def entry(anchor: str) -> Entry:
    """The entry with this anchor (KeyError if none)."""
    for e in ENTRIES:
        if e.anchor == anchor:
            return e
    raise KeyError(anchor)


def entries_in(group: str) -> List[Entry]:
    return [e for e in ENTRIES if e.group == group]


@lru_cache(maxsize=1)
def r_values() -> Dict[str, Dict[str, float]]:
    """R 4.6.0's printed values for every worked example, by anchor and name."""
    data = json.loads(R_VALUES_PATH.read_text(encoding="utf-8"))
    return {k: {n: float(v) for n, v in d.items()} for k, d in data["values"].items()}


def r_version() -> str:
    return json.loads(R_VALUES_PATH.read_text(encoding="utf-8")).get("r_version", "")


def r_value(e: Entry, v: Value) -> Optional[float]:
    return r_values().get(e.anchor, {}).get(v.name)


def verification_rows() -> Iterator[Tuple[Entry, TableRow]]:
    """(entry, row) for every row of the verification table, in page order."""
    for e in ENTRIES:
        for row in e.rows:
            yield e, row


# ── the R script ────────────────────────────────────────────────────────────

_R_HEADER = """\
# Technical FAQ worked examples, reproduced in R.
#
# WRITTEN BY scripts/export_verification_table.py FROM ml/technical_faq; do not
# edit it directly. Each block is the R code shown under one worked example on the
# Theory Reference page. Run with R 4.6.0 (base R and recommended packages):
#
#   Rscript --vanilla tests/r/technical_faq_examples.R
#
# Every printed line is "anchor<TAB>name<TAB>value" with 17 significant
# digits. `scripts/export_verification_table.py --pin <output>` writes them to
# ml/technical_faq/r_values.json, which tests/test_the_technical_faq_examples_agree.py
# holds the app's live output to.

.faq_print <- function(anchor, v) {
  for (n in names(v)) cat(anchor, "\\t", n, "\\t", formatC(v[[n]], digits = 17, format = "g"), "\\n", sep = "")
}
cat("R_VERSION\\t", paste(R.version$major, R.version$minor, sep = "."), "\\n", sep = "")
"""


def r_script() -> str:
    """The R script, one local block per worked example."""
    parts = [_R_HEADER]
    for e in ENTRIES:
        if e.example is None:
            continue
        body = "\n".join("  " + line for line in e.example.r_code.strip().splitlines())
        parts.append(f"\n# {e.title}\n.faq_print({e.anchor!r}, local({{\n{body}\n}}))\n")
    return "".join(parts)


def parse_r_output(text: str) -> Tuple[str, Dict[str, Dict[str, float]]]:
    """(R version, {anchor: {name: value}}) from the script's printed lines."""
    version = ""
    values: Dict[str, Dict[str, float]] = {}
    for line in text.splitlines():
        parts = line.rstrip("\r").split("\t")
        if len(parts) == 2 and parts[0] == "R_VERSION":
            version = parts[1].strip()
        elif len(parts) == 3:
            anchor, name, value = (p.strip() for p in parts)
            values.setdefault(anchor, {})[name] = float(value)
    return version, values


__all__ = ["GROUPS", "ENTRIES", "KINDS", "Convention", "Entry", "Example", "Group", "TableRow",
           "Value", "as_float", "entry", "entries_in", "r_script", "r_value", "r_values",
           "r_version", "run_example", "parse_r_output", "verification_rows", "REPOSITORY_URL",
           "R_SCRIPT_PATH", "R_VALUES_PATH"]
