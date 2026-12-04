"""The CSVs the R reference scripts read are what their generator writes.

tests/r/fixtures/write_fixtures.py regenerates each fixture from the same
seeded generators the pinning tests use. If a committed CSV drifts from what
it would write now, an R script would be checking the app against different
data from the data the Python pin uses, and both could pass while disagreeing.
Line endings are normalized, since a checkout may convert them.
"""
import importlib.util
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


@pytest.mark.parametrize("name", sorted(GENERATED))
def test_committed_fixture_equals_the_generated_one(name):
    with open(os.path.join(FIXTURES, name), encoding="utf-8", newline="") as fh:
        committed = fh.read().replace("\r\n", "\n")
    assert committed == GENERATED[name]


def test_every_csv_in_the_folder_has_a_generator():
    on_disk = {f for f in os.listdir(FIXTURES) if f.endswith(".csv")}
    assert on_disk == set(GENERATED)
