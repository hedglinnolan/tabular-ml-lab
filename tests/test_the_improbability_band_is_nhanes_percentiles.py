"""The improbability band is NHANES's 1st and 99th percentiles, as it says.

The app and its documentation describe `p01`/`p99` in
`ml/physiology_reference.py` as the 1st and 99th percentiles of NHANES, so that
about 2% of a population's values fall outside the band by design. The bundle
did not hold that. Its source read "NHANES (reference population, demo
defaults)" and its values were round numbers entered by hand: a height p99 of
210 cm, an HbA1c p99 of 15%.

The values are now built by `scripts/build_nhanes_bands.py` from the NHANES
public-use files, and written with their provenance to
`scripts/nhanes_bands.json`. These tests hold the bundle to that file, hold the
file to the facts its provenance states, and hold the percentile definition to
cases whose answer is known by hand.
"""
from __future__ import annotations

import importlib.util
import json
import pathlib

import numpy as np
import pytest

from ml.physiology_reference import (DEFAULT_NHANES_REFERENCE,
                                     impossibility_contains_improbability)

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "build_nhanes_bands.py"
BUILT = ROOT / "scripts" / "nhanes_bands.json"

CYCLES = ["2001-2002", "2003-2004", "2005-2006", "2007-2008", "2009-2010",
          "2011-2012", "2013-2014", "2015-2016", "2017-2018"]

# The impossibility band, as its sources state it
# (`tests/test_every_hard_limit_names_its_source.py`). Rebuilding p01/p99 must
# not move a floor or a ceiling.
FLOORS_AND_CEILINGS = {
    "glucose": (10, 1456), "bmi": (8, 200), "hba1c": (3.1, 19.5),
    "cholesterol": (0.25, 25.9), "triglyceride": (9, 4868),
    "weight": (2.13, 635), "height": (54.6, 272), "waist": (38.1, 350),
    "bp_sys": (40, 300), "bp_di": (15, 300), "kcal": (0, 30000),
}


def _script():
    spec = importlib.util.spec_from_file_location("build_nhanes_bands", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def built():
    with open(BUILT, encoding="utf-8") as fh:
        return json.load(fh)


# ── the definition, on cases worked by hand ─────────────────────────────

def test_equal_weights_give_the_order_statistic():
    """1..100 with equal weights: F(1) = 0.01 and F(99) = 0.99."""
    wp = _script().weighted_percentile
    x = np.arange(1, 101, dtype=float)
    w = np.ones_like(x)
    assert wp(x, w, 0.01) == 1
    assert wp(x, w, 0.99) == 99


def test_a_heavy_weight_moves_the_percentile():
    """Weights 97, 1, 1, 1 give F = 0.97, 0.98, 0.99, 1.00, so p99 is 3.

    Unweighted, the 99th percentile of four values is the fourth.
    """
    wp = _script().weighted_percentile
    x = np.array([4.0, 2.0, 1.0, 3.0])
    w = np.array([1.0, 1.0, 97.0, 1.0])
    assert wp(x, w, 0.99) == 3
    assert wp(x, np.ones_like(x), 0.99) == 4
    assert wp(x, w, 0.01) == 1


def test_the_smallest_value_reaching_p_wins_a_boundary():
    """Weights 1, 1, 2 give F = 0.25, 0.50, 1.00: p = 0.5 is reached at 20."""
    wp = _script().weighted_percentile
    x = np.array([10.0, 20.0, 30.0])
    w = np.array([1.0, 1.0, 2.0])
    assert wp(x, w, 0.25) == 10
    assert wp(x, w, 0.5) == 20
    assert wp(x, w, 0.51) == 30


def test_tied_values_share_one_cumulative_weight():
    wp = _script().weighted_percentile
    x = np.array([5.0, 9.0, 5.0, 5.0])
    w = np.ones_like(x)
    assert wp(x, w, 0.5) == 5
    assert wp(x, w, 0.76) == 9


def test_dividing_every_weight_by_nine_changes_nothing():
    """Pooling nine cycles divides each 2-year weight by 9; a percentile of
    normalized weights cannot see a common factor."""
    wp = _script().weighted_percentile
    rng = np.random.default_rng(7)
    x = rng.normal(100, 15, 500)
    w = rng.uniform(1_000, 90_000, 500)
    for p in (0.01, 0.99):
        assert wp(x, w, p) == wp(x, w / 9, p)


def test_a_band_edge_is_rounded_away_from_the_center():
    """A diastolic mean of 110/3 rounded to nearest is 36.67, which would put
    the 1st-percentile participant outside the band that participant defines.
    Rounded outward, p01 goes down and p99 goes up; a value already at two
    decimals does not move, even when scaling it by 100 lands a hair below."""
    ro = _script().round_outward
    assert ro(110 / 3, 0.01) == 36.66
    assert ro(298 / 3, 0.99) == 99.34
    assert ro(50.3, 0.01) == 50.3
    assert ro(50.3, 0.99) == 50.3
    assert ro(7.99, 0.99) == 7.99
    assert ro(92.0, 0.01) == 92.0


# ── a recorded diastolic of 0 is missing, not a value ───────────────────

def _bpx_fixture():
    import pandas as pd
    nan = float("nan")
    bpx = pd.DataFrame({
        "SEQN": [1, 2, 3],
        "BPXDI1": [0.0, 0.0, 80.0], "BPXDI2": [70.0, 0.0, nan],
        "BPXDI3": [72.0, 0.0, 84.0], "BPXDI4": [nan, nan, nan],
        "BPXSY1": [120.0, 0.0, 130.0], "BPXSY2": [124.0, 110.0, nan],
        "BPXSY3": [nan, 112.0, 134.0], "BPXSY4": [nan, nan, nan],
    })
    people = pd.DataFrame({"SEQN": [1, 2, 3], "WTMEC2YR": [1000.0, 2000.0, 3000.0]})
    return {"bpx": bpx}, people


def test_a_zero_diastolic_reading_is_dropped_before_averaging():
    """Readings 0, 70, 72 average to 71, not 47.3; readings 0, 0, 0 leave no
    diastolic value at all; 80 and 84 average to 82, untouched."""
    frames, people = _bpx_fixture()
    rows, dropped = _script()._values("bp_di", "J", frames, people)
    assert dict(zip(rows["SEQN"], rows["value"])) == {1: 71.0, 3: 82.0}
    assert dropped == {"readings": 4, "people_with_a_zero": 2,
                       "people_with_no_value": 1}


def test_the_zero_rule_is_the_diastolic_rule_only():
    """The owner ruled on diastolic readings; a systolic 0 is still averaged."""
    frames, people = _bpx_fixture()
    rows, dropped = _script()._values("bp_sys", "J", frames, people)
    assert dropped is None
    assert dict(zip(rows["SEQN"], rows["value"]))[2] == pytest.approx(74.0)


def test_the_build_states_the_zero_diastolic_rule_and_its_counts(built):
    prov = built["provenance"]
    assert "missing" in prov["blood_pressure"]
    zero = prov["diastolic_zero"]
    assert "missing" in zero["rule"]
    assert list(zero["by_cycle"]) == CYCLES
    total = zero["excluded"]
    assert set(total) == {"readings", "people_with_a_zero", "people_with_no_value"}
    assert total["readings"] >= total["people_with_a_zero"] >= total["people_with_no_value"] > 0
    for field, count in total.items():
        assert count == sum(c[field] for c in zero["by_cycle"].values()), field


# ── the built file states what it was built from ────────────────────────

def test_the_build_covers_the_nine_cycles(built):
    assert built["provenance"]["cycles"] == CYCLES


def test_the_build_names_its_population_and_method(built):
    prov = built["provenance"]
    assert "20" in prov["population"]
    assert any("RIDEXPRG" in e for e in prov["exclusions"])
    assert "smallest" in prov["definition"]
    assert "/ 9" in prov["pooling"]
    assert prov["blood_pressure"]
    assert prov["built"]


def test_the_fasting_analytes_use_the_fasting_weight(built):
    for key in ("glucose", "triglyceride"):
        assert built["variables"][key]["weight"] == "WTSAF2YR", key
    for key in ("bmi", "hba1c", "cholesterol", "weight", "height", "waist",
                "bp_sys", "bp_di"):
        assert built["variables"][key]["weight"] == "WTMEC2YR", key


def test_every_cycle_is_mapped_to_a_file_and_a_variable(built):
    for key, payload in built["variables"].items():
        assert list(payload["nhanes"]) == CYCLES, key
        for cycle, where in payload["nhanes"].items():
            assert where["file"] and where["variables"], (key, cycle)
            assert payload["n_by_cycle"][cycle] > 0, (key, cycle)
        assert payload["n"] == sum(payload["n_by_cycle"].values()), key


def test_the_mapping_names_the_files_cdc_publishes(built):
    """File names change across cycles; these are read off the CDC listings."""
    v = built["variables"]
    assert v["glucose"]["nhanes"]["2001-2002"] == {
        "file": "L10AM_B", "variables": ["LBXGLU"]}
    assert v["glucose"]["nhanes"]["2017-2018"] == {
        "file": "GLU_J", "variables": ["LBXGLU"]}
    assert v["hba1c"]["nhanes"]["2003-2004"] == {
        "file": "L10_C", "variables": ["LBXGH"]}
    assert v["hba1c"]["nhanes"]["2005-2006"] == {
        "file": "GHB_D", "variables": ["LBXGH"]}
    assert v["cholesterol"]["nhanes"]["2009-2010"] == {
        "file": "TCHOL_F", "variables": ["LBDTCSI"]}
    assert v["triglyceride"]["nhanes"]["2001-2002"] == {
        "file": "L13AM_B", "variables": ["LBXTR"]}
    assert v["bp_sys"]["nhanes"]["2011-2012"] == {
        "file": "BPX_G", "variables": ["BPXSY1", "BPXSY2", "BPXSY3", "BPXSY4"]}
    assert v["kcal"]["nhanes"]["2001-2002"]["file"] == "DRXTOT_B"
    assert v["kcal"]["nhanes"]["2003-2004"]["file"] == "DR1TOT_C"


def test_the_weighted_band_is_ordered(built):
    for key, payload in built["variables"].items():
        for kind in ("weighted", "unweighted"):
            band = payload[kind]
            assert band["p01"] < band["p99"], (key, kind)


# ── the bundle is the build ─────────────────────────────────────────────

def test_the_bundle_and_the_build_name_the_same_variables(built):
    bundle = set(DEFAULT_NHANES_REFERENCE["variables"])
    assert bundle == set(built["variables"]) | set(built["no_counterpart"])


def test_every_bundled_band_is_the_built_weighted_percentile(built):
    for key, payload in DEFAULT_NHANES_REFERENCE["variables"].items():
        if key in built["no_counterpart"]:
            continue
        row = built["variables"][key]
        assert payload["unit"] == row["unit"], key
        assert payload["p01"] == row["weighted"]["p01"], key
        assert payload["p99"] == row["weighted"]["p99"], key


def test_the_impossibility_band_did_not_move():
    for key, (floor, ceiling) in FLOORS_AND_CEILINGS.items():
        payload = DEFAULT_NHANES_REFERENCE["variables"][key]
        assert (payload["floor"], payload["ceiling"]) == (floor, ceiling), key


def test_the_impossibility_band_still_contains_the_improbability_band():
    for key in DEFAULT_NHANES_REFERENCE["variables"]:
        assert impossibility_contains_improbability(DEFAULT_NHANES_REFERENCE, key), (
            f"{key}'s impossibility band is narrower than its improbability band")


def test_the_source_names_cycles_population_and_method():
    source = DEFAULT_NHANES_REFERENCE["source"]
    for phrase in ("NHANES", "2001", "2018", "9 cycles", "adults aged 20+",
                   "non-pregnant", "survey-weighted", "1st and 99th percentiles",
                   "scripts/build_nhanes_bands.py"):
        assert phrase in source, (phrase, source)
    assert "demo" not in source.lower()
    assert "demo" not in DEFAULT_NHANES_REFERENCE["version"].lower()
