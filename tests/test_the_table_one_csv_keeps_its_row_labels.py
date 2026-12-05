"""The exported Table 1 CSV keeps its row labels.

`table1_final.csv` was written with `to_csv(index=False)`, and Table 1 keeps its
characteristics in the index, so the CSV held a column of numbers with no row
saying what it described ("50.2 ± 12.5", "301/600 (50.2%)", ...).
"""
from __future__ import annotations

import io
import os
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from ml.table_one import generate_feature_table1, table1_to_csv  # noqa: E402


def _table():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"age": rng.normal(50, 12, 200),
                       "sex": rng.choice(["F", "M"], 200)})
    table, _, _ = generate_feature_table1(df, ["age", "sex"], show_pvalues=False,
                                          show_missing=False)
    return table


def test_every_row_keeps_its_characteristic():
    table = _table()
    back = pd.read_csv(io.StringIO(table1_to_csv(table)))
    assert back.columns[0] == "Characteristic", list(back.columns)
    labels = [str(v) for v in back.iloc[:, 0].tolist()]
    assert any(l.startswith("age") for l in labels), labels
    assert any(l.startswith("sex") for l in labels), labels


def test_the_page_writes_the_csv_through_the_helper():
    path = os.path.join(PROJECT_ROOT, "pages", "10_Report_Export.py")
    with open(path, encoding="utf-8") as fh:
        src = fh.read()
    assert "table1_display.to_csv(index=False)" not in src
    assert "table1_to_csv(table1_display)" in src
