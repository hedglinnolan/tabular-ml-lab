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
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

from ml.clinical_units import infer_unit
from ml.physiology_reference import (get_hard_limit_sources,
                                     get_impossibility_band,
                                     load_reference_bundle, match_variable_key)

ROW_LABEL = "Row"
VALUE_LABEL = "Value"
LIMIT_LABEL = "Limit broken"
COLUMN_LABEL = "Column"

CONFIDENCE_WORDS = {"high": "high", "med": "medium", "low": "low"}


@dataclass
class HardLimitReading:
    """One numeric column, as the hard-limit check read it."""
    column: str
    variable: Optional[str] = None
    inferred_unit: Optional[str] = None
    confidence: Optional[str] = None
    factor: Optional[float] = None
    floor: Optional[float] = None
    ceiling: Optional[float] = None
    unit: Optional[str] = None
    sources: Optional[Dict[str, Dict[str, str]]] = None
    n_present: int = 0
    flagged: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def recognized(self) -> bool:
        return self.variable is not None

    @property
    def has_limits(self) -> bool:
        return self.floor is not None and self.ceiling is not None

    @property
    def n_outside(self) -> int:
        return int(len(self.flagged))

    @property
    def converted(self) -> bool:
        """True when values were rescaled to the limits' unit before checking."""
        return self.factor is not None and abs(self.factor - 1.0) > 1e-12

    def limits_text(self) -> str:
        if not self.has_limits:
            return ""
        return f"{self.floor:g}–{self.ceiling:g} {self.unit}"

    def summary(self) -> str:
        """The one line the decision log records for a flagged column."""
        return (f"{self.column} has values outside its hard limits: "
                f"{self.n_outside:,} of {self.n_present:,} recorded values fall "
                f"outside {self.limits_text()} ({self.variable}); flagged at "
                f"upload for checking against source records, and no value "
                f"was changed.")


def _limit_broken(value: float, floor: float, ceiling: float) -> str:
    return f"below {floor:g}" if value < floor else f"above {ceiling:g}"


def read_hard_limits(df: pd.DataFrame,
                     columns: Optional[Sequence[str]] = None,
                     id_col: Optional[str] = None,
                     reference: Optional[Dict[str, Any]] = None
                     ) -> List[HardLimitReading]:
    """Every numeric column of `df` read against its hard limits.

    Values are compared in the limits' unit: each recognized column is
    multiplied by the conversion factor its inferred unit carries, the same
    rescaling the Preprocess unit harmonization applies. A value equal to a
    limit is inside it. The flagged table lists every row outside, with the
    row label, the `id_col` value when one is given, and the value as recorded
    (and in the limits' unit when it was rescaled).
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
        if band is None or not reading.factor:
            continue

        converted = present.astype(float) * reading.factor
        outside = (converted < reading.floor) | (converted > reading.ceiling)
        if not outside.any():
            continue
        hit = converted[outside]
        table: Dict[str, Any] = {ROW_LABEL: list(hit.index)}
        if id_ok:
            table[str(id_col)] = list(df.loc[hit.index, id_col])
        table[VALUE_LABEL] = list(present.loc[hit.index])
        if reading.converted:
            table[f"{VALUE_LABEL} in {reading.unit}"] = list(hit)
        table[LIMIT_LABEL] = [_limit_broken(v, reading.floor, reading.ceiling)
                              for v in hit]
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
        rows.append({
            COLUMN_LABEL: r.column,
            "Read as": r.variable,
            "Unit (inferred)": r.inferred_unit or "",
            "Confidence": r.confidence or "",
            "Hard limits": r.limits_text() or "none recorded",
            "Outside limits": (f"{r.n_outside:,} of {r.n_present:,}"
                               if r.has_limits and r.factor else ""),
            "Source": source_text(r),
        })
    return pd.DataFrame(rows)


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
