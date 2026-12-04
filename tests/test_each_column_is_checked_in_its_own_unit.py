"""Each column is checked against its hard limits in its own unit.

`ml.clinical_units.infer_unit` holds, for each variable, the units it may be
recorded in, each with the range adult values plausibly take in THAT unit
(lb 66-440 is kg 30-200). It used to multiply the values into the canonical
unit first and then compare them with that range, so glucose in mmol/L (times
18) never fitted the mmol/L range, height in inches (times 2.54) never fitted
the inch range, and every column was read in its canonical unit. The Upload &
Audit card then compared 4-10 mmol/L glucose with the 10 mg/dL floor and
flagged every row.

The card now converts the limits into the column's unit, and a column whose
unit cannot be told apart is reported as unit unclear with no row flagged.
The Preprocess plausibility filter decides with the same rule.
"""
from __future__ import annotations

import pathlib
import re

import numpy as np
import pandas as pd
import pytest
import streamlit as st

from ml.clinical_units import (CLINICAL_VARIABLES, candidate_units, infer_unit,
                               unit_is_clear)
from ml.hard_limits import read_hard_limits, readings_table
from ml.physiology_reference import (DEFAULT_NHANES_REFERENCE,
                                     get_impossibility_band)
from ml.pipeline import (apply_plausibility_filter, build_plausibility_bounds,
                         build_unit_harmonization_config)

ROOT = pathlib.Path(__file__).resolve().parent.parent
REF = DEFAULT_NHANES_REFERENCE
N = 400


@pytest.fixture(autouse=True)
def clean():
    st.session_state.clear()
    yield
    st.session_state.clear()


def _alternative_units() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "glucose": rng.uniform(4, 10, N),        # mmol/L
        "height": rng.uniform(60, 75, N),        # inches
        "kcal": rng.uniform(6000, 12000, N),     # kJ
    })


def _primary_units() -> pd.DataFrame:
    rng = np.random.default_rng(1)
    return pd.DataFrame({
        "glucose": rng.uniform(72, 180, N),      # mg/dL
        "height": rng.uniform(150, 195, N),      # cm
        "kcal": rng.uniform(1400, 2900, N),      # kcal
    })


ALTERNATIVE = {"glucose": ("mmol/L", 18.0), "height": ("inches", 2.54),
               "kcal": ("kJ", 0.239)}
PRIMARY = {"glucose": "mg/dL", "height": "cm", "kcal": "kcal"}


# ── the unit is read right ─────────────────────────────────────────────────

@pytest.mark.parametrize("column", sorted(ALTERNATIVE))
def test_a_column_in_an_alternative_unit_is_read_in_that_unit(column):
    info = infer_unit(column, _alternative_units()[column])
    unit, factor = ALTERNATIVE[column]
    assert info["inferred_unit"] == unit, info["explanation"]
    assert info["conversion_factor"] == pytest.approx(factor)
    assert unit_is_clear(info), info["explanation"]


@pytest.mark.parametrize("column", sorted(PRIMARY))
def test_a_column_in_the_primary_unit_is_still_read_in_it(column):
    info = infer_unit(column, _primary_units()[column])
    assert info["inferred_unit"] == PRIMARY[column], info["explanation"]
    assert info["conversion_factor"] == 1.0
    assert unit_is_clear(info), info["explanation"]


def test_glucose_with_diabetic_values_is_read_with_confidence_in_either_unit():
    """The glucose ranges used to be the normal-to-prediabetes band (to 125
    mg/dL), so a cohort with diabetes fitted no glucose unit well."""
    rng = np.random.default_rng(2)
    mg = pd.Series(rng.uniform(130, 250, N))
    assert infer_unit("glucose", mg)["confidence"] == "high"
    assert infer_unit("glucose", mg / 18.0)["inferred_unit"] == "mmol/L"
    assert infer_unit("glucose", mg / 18.0)["confidence"] == "high"


def test_two_units_that_fit_equally_are_not_told_apart():
    """2,100-5,000 is a plausible intake in kcal and in kJ alike."""
    info = infer_unit("kcal", pd.Series(np.linspace(2200, 4900, 100)))
    assert info["confidence"] == "low"
    assert not unit_is_clear(info)
    assert "cannot be told apart" in info["explanation"]


# ── the card compares each value with limits in the column's unit ──────────

def test_no_alternative_unit_column_is_flagged():
    readings = read_hard_limits(_alternative_units())
    assert [r.n_outside for r in readings] == [0, 0, 0]
    assert all(r.checked for r in readings)
    table = readings_table(readings)
    assert list(table["Unit (inferred)"]) == ["mmol/L", "inches", "kJ"]
    assert list(table["Confidence"]) == ["high", "high", "high"]
    assert list(table["Outside limits"]) == [f"0 of {N}"] * 3


def test_the_limits_are_expressed_in_the_columns_unit():
    df = _alternative_units()
    (glucose, height, kcal) = read_hard_limits(df)
    g = REF["variables"]["glucose"]
    lo, hi, unit = glucose.column_limits
    assert unit == "mmol/L"
    assert (lo, hi) == (pytest.approx(g["floor"] / 18.0),
                        pytest.approx(g["ceiling"] / 18.0))
    assert glucose.limits_text() == "0.5556–80.89 mmol/L (10–1456 mg/dL)"
    assert height.column_limits[2] == "inches"
    assert kcal.column_limits[2] == "kJ"


def test_an_impossible_value_in_an_alternative_unit_is_still_flagged():
    df = _alternative_units()
    df.loc[5, "glucose"] = 0.3        # below 10 mg/dL = 0.556 mmol/L
    df.loc[6, "glucose"] = 85.0       # above 1456 mg/dL = 80.9 mmol/L
    df.loc[7, "glucose"] = 0.6        # inside
    (glucose, _h, _k) = read_hard_limits(df)
    assert list(glucose.flagged["Row"]) == [5, 6]
    assert list(glucose.flagged["Limit broken"]) == ["below 0.5556", "above 80.89"]


# ── a unit that cannot be told apart: only what is impossible in every unit ─

def test_hba1c_in_mmol_per_mol_is_unit_unclear_and_flags_no_row():
    """IFCC HbA1c (mmol/mol) is not a unit the app knows; read as %, every
    value is above the 19.5% ceiling."""
    rng = np.random.default_rng(3)
    df = pd.DataFrame({"hba1c": rng.uniform(30, 90, 200)})
    (reading,) = read_hard_limits(df)
    assert reading.unit_unclear and not reading.checked
    assert reading.n_outside == 0
    row = readings_table([reading]).iloc[0]
    assert row["Unit (inferred)"] == "unclear"
    assert row["Confidence"] == "low"
    assert row["Outside limits"] == "not checked"


def _two_unit_weight() -> pd.DataFrame:
    """70-130 is a plausible adult weight in kg and in lb. 900 is impossible
    in kg (above 635) but a possible 408 kg in lb; 0 and 9999 are impossible
    in both."""
    return pd.DataFrame({"weight": np.r_[np.linspace(70, 130, 97), [0.0, 900.0, 9999.0]]})


def test_the_inference_names_the_units_a_column_could_be_in():
    info = infer_unit("weight", _two_unit_weight()["weight"])
    assert info["confidence"] == "low"
    assert [u for u, _ in candidate_units(info)] == ["kg", "lb"]
    assert dict(candidate_units(info))["lb"] == pytest.approx(0.453592)
    rng = np.random.default_rng(3)
    assert candidate_units(infer_unit("hba1c", pd.Series(rng.uniform(30, 90, 50)))) == []


def test_a_column_that_fits_two_units_flags_only_values_impossible_in_both():
    df = _two_unit_weight()
    (reading,) = read_hard_limits(df)
    assert reading.unit_unclear and reading.checked
    assert reading.candidates == ["kg", "lb"]
    w = REF["variables"]["weight"]
    lo, hi, units = reading.column_limits
    assert units == "kg or lb"
    assert lo == pytest.approx(w["floor"])                       # kg's floor is the lower
    assert hi == pytest.approx(w["ceiling"] / 0.453592)          # lb's ceiling, ~1,400
    assert list(reading.flagged["Row"]) == [97, 99], "900 is possible as lb"
    assert list(reading.flagged["Limit broken"]) == ["below 2.13", "above 1400"]
    row = readings_table([reading]).iloc[0]
    assert row["Unit (inferred)"] == "unclear (kg or lb)"
    assert row["Outside limits"] == "2 of 100"
    assert reading.limits_text() == "2.13–1400 in kg or lb (2.13–635 kg)"


def test_the_card_says_only_impossible_values_are_flagged():
    from ml.hard_limits import unclear_note
    (reading,) = read_hard_limits(_two_unit_weight())
    note = unclear_note(reading)
    assert "Unit unclear (kg or lb): only values impossible in either unit are flagged." in note
    assert "cannot be told apart" in note
    assert "not checked" not in note


def test_an_unclear_column_is_never_flagged_past_half():
    """Each candidate holds at least half the values in its plausible range,
    which lies inside the hard limits."""
    rng = np.random.default_rng(9)
    mixed = np.r_[rng.uniform(80, 200, 60), rng.uniform(4, 9, 40)]   # mg/dL with mmol/L entries
    (reading,) = read_hard_limits(pd.DataFrame({"glucose": mixed}))
    assert reading.unit_unclear and reading.candidates == ["mg/dL"]
    assert 0 < reading.n_outside <= len(mixed) / 2


@pytest.mark.parametrize("key", sorted(CLINICAL_VARIABLES))
def test_no_column_is_ever_flagged_whole(key):
    """Every value outside the limits in the canonical unit: not one row."""
    floor, ceiling, _ = get_impossibility_band(REF, key)
    df = pd.DataFrame({key: np.full(50, ceiling * 50 + 1000.0)})
    (reading,) = read_hard_limits(df)
    assert reading.n_outside == 0 and reading.unit_unclear


@pytest.mark.parametrize("key", sorted(CLINICAL_VARIABLES))
def test_each_units_plausible_range_lies_inside_the_hard_limits(key):
    """Why a clearly read column is never flagged whole: a clear unit has at
    least 70% of values inside its plausible range, and that range, put in
    the limits' unit, lies inside the hard limits, so at most 30% of the
    column can be outside them."""
    floor, ceiling, _ = get_impossibility_band(REF, key)
    for unit, factor, (lo, hi) in CLINICAL_VARIABLES[key]["hypotheses"]:
        assert floor <= lo * factor and hi * factor <= ceiling, (key, unit)


# ── the Preprocess filter uses the same reasoning ──────────────────────────

def _mixed() -> pd.DataFrame:
    rng = np.random.default_rng(4)
    df = _alternative_units()
    df["bp_sys"] = rng.uniform(100, 160, N)
    df["hba1c"] = rng.uniform(30, 90, N)          # mmol/mol: unclear
    df.loc[0, "bp_sys"] = 900.0                   # one impossible entry
    return df


def test_the_filter_gates_exactly_the_columns_the_card_checked():
    df = _mixed()
    cols = list(df.columns)
    card = {r.column: r for r in read_hard_limits(df)}
    config = build_unit_harmonization_config(df, cols)
    bounds = build_plausibility_bounds(cols, config["conversion_factors"],
                                       unit_clear=config["unit_clear"])
    for col, factor in zip(cols, config["conversion_factors"]):
        gated = bounds["bounds_by_feature"][col] is not None
        assert gated == card[col].checked, col
        if card[col].checked:
            assert factor == pytest.approx(card[col].factor), col
    assert bounds["unclear_units"] == ["hba1c"]


def test_the_filter_removes_the_rows_the_card_flags_and_no_other():
    df = _mixed()
    cols = list(df.columns)
    config = build_unit_harmonization_config(df, cols)
    bounds = build_plausibility_bounds(cols, config["conversion_factors"],
                                       unit_clear=config["unit_clear"])
    kept = apply_plausibility_filter(df, cols, bounds,
                                     config["conversion_factors"])
    flagged = {row for r in read_hard_limits(df) for row in r.flagged.get("Row", [])}
    assert flagged == {0}
    assert set(df.index) - set(kept.index) == flagged


def test_the_filter_gates_an_unclear_column_on_the_same_limits_as_the_card():
    df = _two_unit_weight()
    df["hba1c"] = np.random.default_rng(3).uniform(30, 90, len(df))   # no candidate
    cols = list(df.columns)
    config = build_unit_harmonization_config(df, cols)
    assert config["unit_clear"] == {"weight": False, "hba1c": False}
    bounds = build_plausibility_bounds(cols, config["conversion_factors"],
                                       unit_clear=config["unit_clear"],
                                       unit_candidates=config["unit_candidates"])
    (card_w, card_h) = read_hard_limits(df)
    f = config["conversion_factors"][0]
    gate = bounds["bounds_by_feature"]["weight"]
    lo, hi, _ = card_w.column_limits
    assert (gate["lower"], gate["upper"]) == (pytest.approx(lo * f), pytest.approx(hi * f))
    assert gate["unit_unclear_between"] == ["kg", "lb"]
    assert bounds["bounds_by_feature"]["hba1c"] is None and not card_h.checked
    assert bounds["unclear_units"] == ["hba1c"]
    kept = apply_plausibility_filter(df, cols, bounds, config["conversion_factors"])
    assert set(df.index) - set(kept.index) == set(card_w.flagged["Row"]) == {97, 99}


# ── the card puts what to check before the citations ──────────────────────

def test_the_card_shows_the_flagged_rows_before_the_sources(monkeypatch):
    import utils.hard_limit_card as card
    calls = []
    for name in ("caption", "dataframe", "info", "success", "warning",
                 "markdown", "download_button", "code"):
        monkeypatch.setattr(card.st, name,
                            lambda *a, _n=name, **k: calls.append((_n, str(a[0]) if a else "")))
    df = _mixed()
    card.render_hard_limit_card(df, list(df.columns))
    kinds = [n for n, _ in calls]
    sources = next(i for i, (n, t) in enumerate(calls)
                   if n == "markdown" and "Where each limit comes from" in t)
    assert kinds.index("info") < kinds.index("warning") < sources
    assert any(n == "info" and "hba1c" in t and "not checked" in t for n, t in calls)


# ── no text points to a unit control the app does not have ────────────────

def _user_text_files():
    for folder in ("pages", "ml", "utils"):
        yield from (ROOT / folder).rglob("*.py")
    yield ROOT / "app.py"


def test_no_text_sends_the_user_to_unit_overrides():
    pattern = re.compile(r"[\"'][^\"']*(unit overrides?|providing override)[^\"']*[\"']",
                         re.IGNORECASE)
    hits = []
    for path in _user_text_files():
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if pattern.search(line) and "findings.append" not in line:
                hits.append(f"{path.relative_to(ROOT)}:{n}: {line.strip()}")
    assert not hits, "\n".join(hits)


def test_preprocess_does_not_read_a_unit_override_nothing_writes():
    page = (ROOT / "pages" / "05_Preprocess.py").read_text(encoding="utf-8")
    assert '"unit_overrides"' not in page and "'unit_overrides'" not in page
    assert "unit_clear=unit_config" in page


def test_the_unit_explanations_name_no_override():
    rng = np.random.default_rng(5)
    for values in (rng.uniform(30, 90, 50), rng.uniform(4.0, 6.5, 50),
                   np.r_[rng.uniform(4.0, 6.5, 40), rng.uniform(20, 40, 10)]):
        text = infer_unit("hba1c", pd.Series(values))["explanation"]
        assert "override" not in text.lower(), text
