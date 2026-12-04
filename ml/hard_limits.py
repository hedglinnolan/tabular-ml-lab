"""Each numeric column read against its hard limits, with the rows outside them.

The Upload & Audit card is built on this. For every numeric column it says
what the app takes the column to be (the reference variable it matches, the
unit `ml.clinical_units.infer_unit` infers and how sure it is), the hard limits
`ml.physiology_reference` holds for that variable with their sources, and the
rows whose values fall outside them: suspected entry errors, listed so the
researcher can check each one against the source records.

It reads; it changes nothing. It is a fixed rule applied to every row, so
running it before the split leaks nothing about held-out rows. Matching is
Classic's: `match_variable_key`, exact key or declared alias, never by
substring. A column it does not recognize gets no limits and no flags.

Each column is checked in its own unit: the limits, written in the unit their
sources state, are converted into the unit inferred for the column. When that
unit cannot be told apart with confidence (`clinical_units.unit_is_clear`), a
check in a guessed unit would flag rows for the guess, not for the values. So
an unclear column is checked against what is impossible in EVERY unit it could
be in (`clinical_units.candidate_units`): a value is flagged only when it lies
below the lowest floor or above the highest ceiling of those units, each put in
the column's recorded numbers (`recorded_limits`). A weight that could be kg or
lb flags only values below 2.13 or above about 1,400. A column no unit fits has
no candidate and is not checked. The Preprocess plausibility filter applies the
same limits.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

from ml.clinical_units import candidate_units, infer_unit, unit_is_clear
from ml.physiology_reference import (get_hard_limit_sources,
                                     get_impossibility_band,
                                     load_reference_bundle, match_variable_key)


def recorded_limits(floor: float, ceiling: float, unit_info: Optional[Dict[str, Any]]
                    ) -> Optional[Tuple[float, float, List[str]]]:
    """The hard limits in the column's recorded numbers, and the units behind them.

    A clear unit: the limits divided by its conversion factor. An unclear one:
    the widest limits across its candidate units (the lowest floor and the
    highest ceiling, each divided by that unit's factor), so a value outside
    them is impossible whichever candidate the column is in. None when the
    unit is unclear and no unit is a candidate. One rule for the Upload & Audit
    card and the Preprocess plausibility filter.
    """
    if unit_is_clear(unit_info):
        f = float(unit_info["conversion_factor"])
        return floor / f, ceiling / f, [unit_info.get("inferred_unit") or ""]
    cands = candidate_units(unit_info)
    if not cands:
        return None
    return (min(floor / float(f) for _, f in cands),
            max(ceiling / float(f) for _, f in cands),
            [u for u, _ in cands])


def units_phrase(units: Sequence[str], joiner: str = "or") -> str:
    """'kg or lb', 'kg, lb or g'."""
    units = [str(u) for u in units]
    if len(units) <= 1:
        return "".join(units)
    return ", ".join(units[:-1]) + f" {joiner} {units[-1]}"

ROW_LABEL = "Row"
VALUE_LABEL = "Value"
LIMIT_LABEL = "Limit broken"
COLUMN_LABEL = "Column"

CONFIDENCE_WORDS = {"high": "high", "med": "medium", "low": "low"}

#: What the card prints where a unit cannot be told apart.
UNCLEAR_UNIT = "unclear"


def fmt_limit(x: float) -> str:
    """A limit as the card prints it, rounded the way a reader writes it.

    Two decimals below 10, one below 1,000, none above: a converted limit
    reads 0.56-80.9 mmol/L or 21.5-107.1 inches, and every limit the bundle
    states (2.13, 54.6, 1456) keeps its own digits. The comparison itself
    uses the exact limit; this is only how it is shown.
    """
    x = float(x)
    a = abs(x)
    if a >= 1000:
        return f"{x:.0f}"
    s = f"{x:.1f}" if a >= 10 else f"{x:.2f}"
    s = s.rstrip("0").rstrip(".")
    return "0" if s in ("", "-0") else s


@dataclass
class HardLimitReading:
    """One numeric column, as the hard-limit check read it.

    `floor`, `ceiling` and `unit` are the hard limits as the bundle and its
    sources state them. `column_limits` is the same pair in the column's own
    inferred unit, or, when that unit is unclear, the widest pair across the
    units it could be in (`recorded_limits`): what the values were compared with.
    """
    column: str
    variable: Optional[str] = None
    inferred_unit: Optional[str] = None
    confidence: Optional[str] = None
    factor: Optional[float] = None
    unit_clear: bool = False
    unit_explanation: Optional[str] = None
    floor: Optional[float] = None
    ceiling: Optional[float] = None
    unit: Optional[str] = None
    sources: Optional[Dict[str, Dict[str, str]]] = None
    n_present: int = 0
    flagged: pd.DataFrame = field(default_factory=pd.DataFrame)
    #: `recorded_limits` for this column: (low, high, units) or None.
    recorded: Optional[Tuple[float, float, List[str]]] = None

    @property
    def recognized(self) -> bool:
        return self.variable is not None

    @property
    def has_limits(self) -> bool:
        return self.floor is not None and self.ceiling is not None

    @property
    def checked(self) -> bool:
        """True when the values were compared with the limits."""
        return self.has_limits and self.n_present > 0 and self.recorded is not None

    @property
    def candidates(self) -> List[str]:
        """The units an unclear column could be in ([] when clear or none fits)."""
        if self.unit_clear or self.recorded is None:
            return []
        return list(self.recorded[2])

    @property
    def unit_unclear(self) -> bool:
        """A recognized column with values whose unit could not be told apart."""
        return self.has_limits and self.n_present > 0 and not self.unit_clear

    @property
    def n_outside(self) -> int:
        return int(len(self.flagged))

    @property
    def converted(self) -> bool:
        """True when the column's unit is not the one the limits are written in."""
        return self.factor is not None and abs(self.factor - 1.0) > 1e-12

    @property
    def column_limits(self) -> Optional[Tuple[float, float, str]]:
        """The limits the values were compared with, in the recorded numbers,
        and the unit (or the units, when unclear) they are written in."""
        if not self.has_limits or self.recorded is None:
            return None
        lo, hi, units = self.recorded
        if not self.unit_clear:
            return lo, hi, units_phrase(units)
        if not self.converted:
            return self.floor, self.ceiling, self.unit
        return lo, hi, self.inferred_unit

    def stated_limits_text(self) -> str:
        """The limits as the bundle and its sources state them."""
        if not self.has_limits:
            return ""
        return f"{fmt_limit(self.floor)}–{fmt_limit(self.ceiling)} {self.unit}"

    def limits_text(self) -> str:
        """The limits the values were compared with, in the column's unit,
        with the stated limits beside them when they were converted."""
        stated = self.stated_limits_text()
        own = self.column_limits
        if own is None:
            return stated
        lo, hi, unit = own
        if not self.unit_clear:
            return f"{fmt_limit(lo)}–{fmt_limit(hi)} in {unit} ({stated})"
        if not self.converted:
            return stated
        return f"{fmt_limit(lo)}–{fmt_limit(hi)} {unit} ({stated})"

    def summary(self) -> str:
        """The one line the decision log records for a flagged column."""
        read = (f"read in {self.inferred_unit}" if self.unit_clear else
                f"unit unclear, {units_phrase(self.candidates)}")
        return (f"{self.column} has values outside its hard limits: "
                f"{self.n_outside:,} of {self.n_present:,} recorded values fall "
                f"outside {self.limits_text()} ({self.variable}, {read}); "
                f"flagged at upload for checking against source records, and no "
                f"value was changed.")


def _limit_broken(value: float, floor: float, ceiling: float) -> str:
    return (f"below {fmt_limit(floor)}" if value < floor
            else f"above {fmt_limit(ceiling)}")


def read_hard_limits(df: pd.DataFrame,
                     columns: Optional[Sequence[str]] = None,
                     id_col: Optional[str] = None,
                     reference: Optional[Dict[str, Any]] = None
                     ) -> List[HardLimitReading]:
    """Every numeric column of `df` read against its hard limits.

    Values are compared in the column's own unit: the limits are divided by
    the conversion factor of the unit `infer_unit` reads the column in (the
    factor the Preprocess unit harmonization multiplies the column by). A
    value equal to a limit is inside it. A column whose unit is not clear
    (`unit_is_clear`) is compared with the limits that hold in every unit it
    could be in (`recorded_limits`), and not at all when no unit is a
    candidate. The flagged table lists every row outside, with the row label,
    the `id_col` value when one is given, the value as recorded and the limit
    it broke, in the column's recorded numbers.
    """
    ref = reference if reference is not None else load_reference_bundle()["nhanes"]
    cols = list(columns) if columns is not None else [
        c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    id_ok = id_col is not None and id_col in df.columns

    readings: List[HardLimitReading] = []
    for col in cols:
        if col not in df.columns:
            continue
        series = df[col]
        if isinstance(series, pd.DataFrame) or not pd.api.types.is_numeric_dtype(series):
            continue
        present = series.dropna()
        reading = HardLimitReading(column=str(col), n_present=int(len(present)))
        readings.append(reading)

        var_key = match_variable_key(str(col), ref)
        if not var_key:
            continue
        reading.variable = var_key
        band = get_impossibility_band(ref, var_key)
        if band is not None:
            reading.floor, reading.ceiling, reading.unit = band
            reading.sources = get_hard_limit_sources(ref, var_key)
        if present.empty:
            continue
        unit_info = infer_unit(str(col), present) or {}
        reading.inferred_unit = unit_info.get("inferred_unit")
        reading.confidence = CONFIDENCE_WORDS.get(unit_info.get("confidence"))
        factor = unit_info.get("conversion_factor")
        reading.factor = float(factor) if factor else None
        reading.unit_clear = unit_is_clear(unit_info)
        reading.unit_explanation = unit_info.get("explanation")
        if band is not None:
            reading.recorded = recorded_limits(reading.floor, reading.ceiling, unit_info)
        own = reading.column_limits
        if own is None:
            continue

        lo, hi, _unit = own
        values = present.astype(float)
        outside = (values < lo) | (values > hi)
        if not outside.any():
            continue
        hit = values[outside]
        table: Dict[str, Any] = {ROW_LABEL: list(hit.index)}
        if id_ok:
            table[str(id_col)] = list(df.loc[hit.index, id_col])
        table[VALUE_LABEL] = list(present.loc[hit.index])
        table[LIMIT_LABEL] = [_limit_broken(v, lo, hi) for v in hit]
        reading.flagged = pd.DataFrame(table)
    return readings


def flagged_rows(readings: Sequence[HardLimitReading]) -> pd.DataFrame:
    """Every flagged row across columns, one table, for copying or download."""
    frames = []
    for r in readings:
        if r.n_outside:
            frame = r.flagged.copy()
            frame.insert(0, COLUMN_LABEL, r.column)
            frame.insert(1, "Read as", r.variable)
            frame.insert(len(frame.columns), "Hard limits", r.limits_text())
            frames.append(frame)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True, sort=False)


def readings_table(readings: Sequence[HardLimitReading]) -> pd.DataFrame:
    """One row per numeric column: what it was read as and what was found."""
    rows = []
    for r in readings:
        if not r.recognized:
            rows.append({COLUMN_LABEL: r.column, "Read as": "not recognized",
                         "Unit (inferred)": "", "Confidence": "",
                         "Hard limits": "none apply", "Outside limits": "",
                         "Source": ""})
            continue
        if r.checked:
            outside = f"{r.n_outside:,} of {r.n_present:,}"
        elif r.unit_unclear:
            outside = "not checked"
        else:
            outside = ""
        if r.unit_unclear:
            unit_shown = (f"{UNCLEAR_UNIT} ({units_phrase(r.candidates)})"
                          if r.candidates else UNCLEAR_UNIT)
        else:
            unit_shown = r.inferred_unit or ""
        rows.append({
            COLUMN_LABEL: r.column,
            "Read as": r.variable,
            "Unit (inferred)": unit_shown,
            "Confidence": r.confidence or "",
            "Hard limits": r.limits_text() or "none recorded",
            "Outside limits": outside,
            "Source": source_text(r),
        })
    return pd.DataFrame(rows)


# ── the brief card: one row per variable worth a look, one list to copy ──────

def _where(units: Sequence[str]) -> str:
    return ("either unit" if len(units) == 2 else
            "any of these units" if len(units) > 2 else units[0])


def read_as_text(r: HardLimitReading) -> str:
    """'glucose, mmol/L', 'weight, unit unclear (kg or lb)', 'hba1c, unit unclear'."""
    if not r.unit_unclear:
        unit = r.inferred_unit or r.unit or ""
        return f"{r.variable}, {unit}" if unit else str(r.variable)
    if r.candidates:
        return f"{r.variable}, unit unclear ({units_phrase(r.candidates)})"
    return f"{r.variable}, unit unclear"


def short_limits_text(r: HardLimitReading) -> str:
    """The limits the values were compared with, in short form."""
    own = r.column_limits
    if own is None:
        return r.stated_limits_text()
    lo, hi, unit = own
    if r.unit_unclear:
        return f"{fmt_limit(lo)}–{fmt_limit(hi)} in {unit}"
    return f"{fmt_limit(lo)}–{fmt_limit(hi)} {unit}"


def flagged_text(r: HardLimitReading) -> str:
    """How many values were flagged, and what an unclear unit did to the check."""
    if not r.checked:
        return "not checked: no unit the app knows fits these values"
    count = f"{r.n_outside:,} of {r.n_present:,}"
    if r.unit_unclear:
        return f"{count}; only values impossible in {_where(r.candidates)} are flagged"
    return count


def count_table(readings: Sequence[HardLimitReading]) -> pd.DataFrame:
    """One row per column with a flagged value or an unclear unit."""
    rows = [{COLUMN_LABEL: r.column, "Read as": read_as_text(r),
             "Flagged": flagged_text(r), "Hard limits": short_limits_text(r)}
            for r in readings if r.n_outside or r.unit_unclear]
    return pd.DataFrame(rows, columns=[COLUMN_LABEL, "Read as", "Flagged", "Hard limits"])


def _value_text(v: Any) -> str:
    try:
        return f"{float(v):g}"
    except (TypeError, ValueError):
        return str(v)


def copy_text(readings: Sequence[HardLimitReading], id_col: Optional[str] = None) -> str:
    """Every flagged entry, one line per variable, for pasting into a query.

    glucose (mmol/L), 2 values: row 7 = 95 (above 80.9); row 31 = 0.2 (below 0.56)
    """
    lines = []
    for r in readings:
        if not r.n_outside:
            continue
        unit = (r.inferred_unit or r.unit) if not r.unit_unclear else (
            f"unit unclear: {units_phrase(r.candidates)}")
        entries = []
        for _, row in r.flagged.iterrows():
            who = f"row {row[ROW_LABEL]}"
            if id_col and id_col in r.flagged.columns:
                who += f" ({id_col} {row[id_col]})"
            entries.append(f"{who} = {_value_text(row[VALUE_LABEL])} ({row[LIMIT_LABEL]})")
        n = r.n_outside
        lines.append(f"{r.column} ({unit}), {n:,} value{'' if n == 1 else 's'}: "
                     + "; ".join(entries))
    return "\n".join(lines)


def quiet_summary(readings: Sequence[HardLimitReading]) -> str:
    """The columns the table leaves out: checked with nothing flagged, and not recognized."""
    quiet = [f"{r.column} ({read_as_text(r)})" for r in readings
             if r.checked and not r.n_outside and not r.unit_unclear]
    unknown = [r.column for r in readings if not r.recognized]
    parts = []
    if quiet:
        parts.append("Checked, nothing flagged: " + ", ".join(quiet) + ".")
    if unknown:
        parts.append("Not recognized, so not checked: " + ", ".join(unknown) + ".")
    return " ".join(parts)


#: Where each door sends a suspected entry error in the outcome. The Guided
#: door (TurboTab) has a plausibility card that repairs entries; Classic does
#: not. Its Upload & Audit card lists them, and its Preprocess filter reaches
#: only the predictors.
REPAIR_HINTS = {
    "guided": "repair them on the plausibility card",
    "classic": ("check them against the source records (Upload & Audit lists "
                "each one with its row; Preprocess's plausibility filtering "
                "applies the same limits to the predictors, not to the "
                "outcome)"),
}


def repair_hint(door: str) -> str:
    """The clause for `door`, the Guided one when the door is not known."""
    return REPAIR_HINTS.get(door, REPAIR_HINTS["guided"])


def limits_named(lo: float, hi: float, unit: str, var: Optional[str]) -> str:
    """The limits and which of them cite a source: never "published" for all."""
    prov = limits_provenance(var) if var else "no source recorded"
    return f"{lo:g}–{hi:g} {unit}, the hard limits for {var} ({prov})"


def limits_provenance(var_key: str,
                      reference: Optional[Dict[str, Any]] = None) -> str:
    """Which of a variable's hard limits cite a source, in a few words.

    For a sentence that names the limits: it may call them sourced only where
    they are, and a convention says so.
    """
    ref = reference if reference is not None else load_reference_bundle()["nhanes"]
    sources = get_hard_limit_sources(ref, var_key)
    if not sources:
        return "no source recorded"
    conventions = [side for side in ("floor", "ceiling")
                   if sources[side].get("basis") == "convention"]
    if not conventions:
        return "both limits cited"
    if len(conventions) == 2:
        return "both limits conventions"
    other = "ceiling" if conventions[0] == "floor" else "floor"
    return f"the {conventions[0]} a convention, the {other} cited"


def source_text(reading: HardLimitReading) -> str:
    """The floor's and the ceiling's sources, once when they are the same."""
    if not reading.sources:
        return ""
    lo = reading.sources["floor"]["source"]
    hi = reading.sources["ceiling"]["source"]
    if lo == hi:
        return lo
    return f"floor: {lo}; ceiling: {hi}"
