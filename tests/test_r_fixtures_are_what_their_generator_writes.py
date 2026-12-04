"""The CSVs the R reference scripts read are what their generator writes.

tests/r/fixtures/write_fixtures.py regenerates each fixture from the same
seeded generators the pinning tests use. If a committed CSV drifts from what
it would write now, an R script would be checking the app against different
data from the data the Python pin uses, and both could pass while disagreeing.
Line endings are normalized, since a checkout may convert them.

Numbers are compared to a relative 1e-12, not character by character. Some
fixtures pass simulated values through exp and log, whose last bit can differ
between platforms' math libraries, so a fixture written on Windows can print a
different 17th digit on Linux. A drift that matters (other data, other rows,
another seed) is many orders of magnitude larger and still fails.
"""
import csv
import importlib.util
import io
import math
import os

import pytest

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "r", "fixtures")


def _generator():
    spec = importlib.util.spec_from_file_location(
        "write_fixtures", os.path.join(FIXTURES, "write_fixtures.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GENERATED = _generator().fixtures()


def _differences(committed, generated):
    """Where the committed CSV differs from the generated one, beyond float noise."""
    if committed == generated:
        return []
    old = list(csv.reader(io.StringIO(committed)))
    new = list(csv.reader(io.StringIO(generated)))
    if old[:1] != new[:1]:
        return ["the columns differ"]
    if len(old) != len(new):
        return [f"{len(old)} rows committed, {len(new)} generated"]
    out = []
    for r, (a_row, b_row) in enumerate(zip(old, new)):
        if len(a_row) != len(b_row):
            out.append(f"row {r} has a different number of cells")
            continue
        for a, b in zip(a_row, b_row):
            try:
                same = math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=1e-15)
            except ValueError:
                same = a == b
            if not same:
                out.append(f"row {r}: {a} != {b}")
    return out


def _is_number(cell):
    try:
        float(cell)
        return True
    except ValueError:
        return False


@pytest.mark.parametrize("name", sorted(GENERATED))
def test_committed_fixture_equals_the_generated_one(name):
    with open(os.path.join(FIXTURES, name), encoding="utf-8", newline="") as fh:
        committed = fh.read().replace("\r\n", "\n")
    assert _differences(committed, GENERATED[name]) == []


def test_a_real_drift_still_fails():
    text = GENERATED[sorted(GENERATED)[0]]
    rows = list(csv.reader(io.StringIO(text)))
    col = next(i for i, cell in enumerate(rows[1]) if _is_number(cell))
    rows[1][col] = repr(float(rows[1][col]) * (1 + 1e-9) + 1e-9)
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerows(rows)
    assert _differences(buf.getvalue(), text) != []


def test_every_csv_in_the_folder_has_a_generator():
    on_disk = {f for f in os.listdir(FIXTURES) if f.endswith(".csv")}
    assert on_disk == set(GENERATED)
