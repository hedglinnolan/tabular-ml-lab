"""Every hard limit names the source it comes from.

The impossibility band (`floor` / `ceiling` in `ml/physiology_reference.py`)
used to rest on one comment calling it "deliberately generous". Each limit now
carries its source beside it: the reportable range of the NHANES 2017-2018 assay
that produced the number, a measurement on record, a data-capture rule, or a
definition. A limit with no defensible source says `convention` and why.

The numbers below are read off the sources by hand, so these tests hold the
bundle to the sources rather than to itself.
"""
from __future__ import annotations

import pytest

from ml.physiology_reference import (DEFAULT_NHANES_REFERENCE,
                                     get_hard_limit_sources,
                                     get_impossibility_band)

VARIABLES = DEFAULT_NHANES_REFERENCE["variables"]
BASES = {"instrument", "record", "capture rule", "definition", "convention"}

# (floor, ceiling) as each source states it, in the bundle's unit.
SOURCED = {
    # GLU_J manual, section 9: analytic range 2-728 mg/dL, and a two-fold
    # dilution, the maximum, above it. The floor is a convention kept above the
    # 2 mg/dL limit of detection, so that a value entered in mmol/L in a mg/dL
    # column is flagged rather than passing as low glucose.
    "glucose": (10, 728 * 2),
    # GHB_J (Tosoh G8) manual: linearity limits 3.1-19.5% as of 1 March 2017.
    "hba1c": (3.1, 19.5),
    # TCHOL_J manual, section 9: clinically reportable range 10-1000 mg/dL,
    # held in mmol/L and rounded outward.
    "cholesterol": (0.25, 25.9),
    # TRIGLY_J manual, section 9: technical range 9-885 mg/dL; a 1:5.5 dilution
    # gives a reportable range to 4868 mg/dL.
    "triglyceride": (9, 4868),
    # Guinness World Records: lightest person 2.13 kg; heaviest man 635 kg.
    "weight": (2.13, 635),
    # Guinness World Records: shortest man ever 54.6 cm; tallest 272 cm.
    "height": (54.6, 272),
    # Guinness: smallest waist on a living person 38.1 cm; ceiling a convention.
    "waist": (38.1, 350),
    # BPX_J: systolic cannot exceed 300 mmHg and must exceed the diastolic, so
    # the diastolic ceiling is 300 mmHg too; the diastolic floor is a convention.
    "bp_sys": (40, 300),
    "bp_di": (15, 300),
    # An intake cannot be negative; the ceiling is a convention.
    "kcal": (0, 30000),
    "bmi": (8, 200),
}

# The limits no source could be found for. Pinned, so that a new convention is
# a decision someone sees rather than a default nobody chose.
CONVENTIONS = {("glucose", "floor"), ("bmi", "floor"), ("bmi", "ceiling"),
               ("waist", "ceiling"), ("bp_sys", "floor"), ("bp_di", "floor"),
               ("kcal", "ceiling")}


def test_the_diastolic_ceiling_is_the_bpx_capture_rule():
    """A diastolic must be below its systolic, which cannot exceed 300 mmHg
    (NHANES BPX_J): the ceiling is the systolic's, cited the same way."""
    di = get_hard_limit_sources(DEFAULT_NHANES_REFERENCE, "bp_di")["ceiling"]
    sys_ = get_hard_limit_sources(DEFAULT_NHANES_REFERENCE, "bp_sys")["ceiling"]
    assert di["basis"] == "capture rule"
    assert di["url"] == sys_["url"] and "BPX_J" in di["url"]
    assert VARIABLES["bp_di"]["ceiling"] == VARIABLES["bp_sys"]["ceiling"] == 300


def test_every_variable_is_covered_here():
    assert set(SOURCED) == set(VARIABLES)


@pytest.mark.parametrize("key", sorted(SOURCED))
def test_each_limit_is_the_value_its_source_states(key):
    floor, ceiling = SOURCED[key]
    payload = VARIABLES[key]
    assert payload["floor"] == pytest.approx(floor), key
    assert payload["ceiling"] == pytest.approx(ceiling), key


@pytest.mark.parametrize("key", sorted(SOURCED))
@pytest.mark.parametrize("side", ["floor", "ceiling"])
def test_each_limit_carries_a_source_and_a_note(key, side):
    sources = get_hard_limit_sources(DEFAULT_NHANES_REFERENCE, key)
    assert sources is not None, key
    entry = sources[side]
    assert entry["basis"] in BASES, (key, side, entry["basis"])
    assert entry["source"].strip(), (key, side)
    assert entry["note"].strip(), (key, side)
    assert "\n" not in entry["note"], "the note is one line"
    if entry["basis"] in {"instrument", "record", "capture rule"}:
        assert entry["url"].startswith("http"), (key, side)


def test_the_conventions_are_the_ones_named():
    found = set()
    for key in VARIABLES:
        sources = get_hard_limit_sources(DEFAULT_NHANES_REFERENCE, key)
        for side in ("floor", "ceiling"):
            if sources[side]["basis"] == "convention":
                found.add((key, side))
    assert found == CONVENTIONS


def test_a_convention_says_so_in_its_source():
    for key, side in CONVENTIONS:
        entry = get_hard_limit_sources(DEFAULT_NHANES_REFERENCE, key)[side]
        assert entry["source"].lower().startswith("convention"), (key, side)


def test_the_lab_limits_cite_the_nhanes_manual_for_their_assay():
    manuals = {"glucose": "GLU-J-MET-508.pdf", "hba1c": "GHB-J-G8-508.pdf",
               "cholesterol": "TCHOL-J-MET-508.pdf",
               "triglyceride": "TRIGLY-J-MET-508.pdf"}
    for key, pdf in manuals.items():
        sources = get_hard_limit_sources(DEFAULT_NHANES_REFERENCE, key)
        for side in ("floor", "ceiling"):
            if (key, side) in CONVENTIONS:
                continue
            assert sources[side]["basis"] == "instrument", (key, side)
            assert sources[side]["url"].endswith(pdf), (key, side)


def test_the_cholesterol_limits_hold_the_reportable_range_under_either_factor():
    """10 and 1000 mg/dL must stay inside, whether converted by NHANES's
    divisor of 38.67 or by the app's factor of 0.0259."""
    floor, ceiling, unit = get_impossibility_band(DEFAULT_NHANES_REFERENCE,
                                                  "cholesterol")
    assert unit == "mmol/L"
    for mgdl in (10, 1000):
        for converted in (mgdl / 38.67, mgdl * 0.0259):
            assert floor <= converted <= ceiling, (mgdl, converted)
    # and no wider than one rounding step outside it
    assert 10 / 38.67 - floor < 0.01
    assert ceiling - 1000 * 0.0259 < 0.05


def test_the_triglyceride_ceiling_is_the_diluted_range_rounded_up():
    assert 885 * 5.5 <= VARIABLES["triglyceride"]["ceiling"] < 885 * 5.5 + 1


def test_a_reference_without_sources_reads_as_none():
    """A remote reference may carry bands without sources; the getter says so
    rather than inventing one."""
    bare = {"variables": {"glucose": {"unit": "mg/dL", "p01": 1, "p99": 2,
                                      "floor": 0.5, "ceiling": 3}}}
    assert get_hard_limit_sources(bare, "glucose") is None
    assert get_hard_limit_sources(DEFAULT_NHANES_REFERENCE, "no_such_key") is None
