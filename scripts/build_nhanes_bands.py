#!/usr/bin/env python
"""Build the improbability bands in `ml/physiology_reference.py` from NHANES.

For every variable in the bundled NHANES reference this computes the
survey-weighted 1st and 99th percentiles (`p01`/`p99`) from the NHANES
public-use files, and writes them with their provenance to a JSON file. The
bundle's `p01`/`p99` are copied from that file, and
`tests/test_the_improbability_band_is_nhanes_percentiles.py` holds them equal.

What is computed
----------------
- **Cycles:** the nine two-year cycles 2001-2002 through 2017-2018.
- **Population:** participants aged 20 and over (`RIDAGEYR >= 20`), excluding
  those pregnant at the exam (`RIDEXPRG == 1`).
- **Weights:** the MEC exam weight `WTMEC2YR` for exam and MEC laboratory
  variables; the fasting-subsample weight `WTSAF2YR` for fasting glucose and
  triglycerides; the dietary day-one weight `WTDRD1` for energy intake, which is
  a day-one 24-hour recall. Only participants with a positive weight and a
  non-missing value count.
- **Pooling:** each participant's pooled weight is the 2-year weight / 9.
- **Blood pressure:** each participant's value is the mean of the available
  readings (up to four, `BPXSY1`-`BPXSY4` / `BPXDI1`-`BPXDI4`). A recorded
  diastolic of 0 is missing, not a reading: it is dropped before averaging, so
  a participant whose diastolic readings are all 0 has no diastolic value. The
  output counts the readings and participants this drops. A participant with
  no reading left is excluded.
- **Energy intake:** only day-one recalls coded reliable (`DR1DRSTZ == 1`,
  `DRDDRSTZ == 1` in 2001-2002).
- **Percentile definition:** for probability p, the smallest observed value x
  whose cumulative normalized weight, sum(w_i for x_i <= x) / sum(w_i), is at
  least p. With equal weights this is R's `quantile(type = 1)`. The unweighted
  percentiles are reported beside the weighted ones as a sanity check.
- **Rounding:** each percentile is rounded outward to 2 decimals, p01 down and
  p99 up, so the participant at the percentile stays inside the band. Only the
  blood pressure means, which can be thirds, are moved by it.

Usage
-----
    python -I scripts/build_nhanes_bands.py --cache <dir> [--download]
        [--out scripts/nhanes_bands.json] [--extract <dir>]

`--cache` is the folder holding the XPT files. With `--download`, any file
missing from it is fetched from the CDC NHANES site first. Keep the cache
outside the repository. `--extract` writes the per-participant values and
weights each percentile was computed from, one CSV per variable, so the
percentiles can be recomputed independently.

Needs only the standard library, numpy and pandas (`pd.read_sas` reads XPT).
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import pathlib
import sys
import urllib.request

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "scripts" / "nhanes_bands.json"

URL = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{file}.xpt"
USER_AGENT = "nhanes-band-builder/1.0"
XPT_MAGIC = b"HEADER RECORD*******LIBRARY HEADER RECORD!!!!!!!"

#: (cycle label, file-name suffix, first year of the cycle)
CYCLES = [
    ("2001-2002", "B", 2001), ("2003-2004", "C", 2003), ("2005-2006", "D", 2005),
    ("2007-2008", "E", 2007), ("2009-2010", "F", 2009), ("2011-2012", "G", 2011),
    ("2013-2014", "H", 2013), ("2015-2016", "I", 2015), ("2017-2018", "J", 2017),
]
N_CYCLES = len(CYCLES)

PERCENTILES = (0.01, 0.99)

#: Values are rounded to this many decimals after reading, which removes the
#: conversion residue of the XPT format (a recorded 0 can read back as 5.4e-79)
#: and changes no recorded value: NHANES publishes these at 2 decimals or fewer.
READ_DECIMALS = 6

#: The published bands are rounded OUTWARD to this many decimals, p01 down and
#: p99 up, so the observed percentile value stays inside its own band; rounding
#: to nearest would put the diastolic p99, a mean of 99.333..., above 99.33. Every
#: single-reading variable is recorded at 2 decimals or fewer, so this changes
#: only the blood pressure means, which can be thirds.
OUT_DECIMALS = 2


def _table(name: str, suffix: str) -> str:
    """The NHANES file holding `name` in the cycle with this suffix."""
    early = suffix in ("B", "C")
    return {
        "demo": f"DEMO_{suffix}",
        "bmx": f"BMX_{suffix}",
        "bpx": f"BPX_{suffix}",
        "ghb": f"L10_{suffix}" if early else f"GHB_{suffix}",
        "tchol": f"L13_{suffix}" if early else f"TCHOL_{suffix}",
        "glu": f"L10AM_{suffix}" if early else f"GLU_{suffix}",
        "trigly": f"L13AM_{suffix}" if early else f"TRIGLY_{suffix}",
        "diet": "DRXTOT_B" if suffix == "B" else f"DR1TOT_{suffix}",
    }[name]


#: Bundle variable -> where it lives in NHANES. `columns` is a function of the
#: cycle suffix because variable names change across cycles.
VARIABLES = {
    "glucose": {"unit": "mg/dL", "table": "glu", "weight": "WTSAF2YR",
                "columns": lambda s: ["LBXGLU"]},
    "bmi": {"unit": "kg/m²", "table": "bmx", "weight": "WTMEC2YR",
            "columns": lambda s: ["BMXBMI"]},
    "hba1c": {"unit": "%", "table": "ghb", "weight": "WTMEC2YR",
              "columns": lambda s: ["LBXGH"]},
    "cholesterol": {"unit": "mmol/L", "table": "tchol", "weight": "WTMEC2YR",
                    "columns": lambda s: ["LBDTCSI"]},
    "triglyceride": {"unit": "mg/dL", "table": "trigly", "weight": "WTSAF2YR",
                     "columns": lambda s: ["LBXTR"]},
    "weight": {"unit": "kg", "table": "bmx", "weight": "WTMEC2YR",
               "columns": lambda s: ["BMXWT"]},
    "height": {"unit": "cm", "table": "bmx", "weight": "WTMEC2YR",
               "columns": lambda s: ["BMXHT"]},
    "waist": {"unit": "cm", "table": "bmx", "weight": "WTMEC2YR",
              "columns": lambda s: ["BMXWAIST"]},
    "bp_sys": {"unit": "mmHg", "table": "bpx", "weight": "WTMEC2YR",
               "columns": lambda s: [f"BPXSY{i}" for i in range(1, 5)]},
    # A recorded diastolic of 0 is missing, not a value (the owner's ruling).
    "bp_di": {"unit": "mmHg", "table": "bpx", "weight": "WTMEC2YR",
              "columns": lambda s: [f"BPXDI{i}" for i in range(1, 5)],
              "zero_is_missing": True},
    "kcal": {"unit": "kcal", "table": "diet", "weight": "WTDRD1",
             "columns": lambda s: ["DRXTKCAL" if s == "B" else "DR1TKCAL"],
             "reliable": lambda s: "DRDDRSTZ" if s == "B" else "DR1DRSTZ"},
}

#: Bundle variables with no NHANES counterpart keep their hand-entered band.
NO_COUNTERPART: list = []

WEIGHT_NAMES = {
    "WTMEC2YR": "MEC exam 2-year weight",
    "WTSAF2YR": "fasting-subsample 2-year weight",
    "WTDRD1": "dietary day-one 2-year weight",
}


def weighted_percentile(values, weights, p: float) -> float:
    """The smallest x whose cumulative normalized weight is at least p.

    F(x) = sum(w_i for x_i <= x) / sum(w_i). Ties share one F because the
    first sorted position to reach p lies inside the run of tied values.
    """
    x = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    if x.shape != w.shape or x.size == 0:
        raise ValueError("values and weights must be non-empty and the same length")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(w)) and np.all(w > 0)):
        raise ValueError("values must be finite and weights finite and positive")
    order = np.argsort(x, kind="mergesort")
    x, w = x[order], w[order]
    cumulative = np.cumsum(w) / w.sum()
    return float(x[np.searchsorted(cumulative, p, side="left")])


def round_outward(value: float, p: float, decimals: int = OUT_DECIMALS) -> float:
    """`value` rounded away from the band's center: down for p < 0.5, up above.

    The scaled value is first rounded to 6 decimals so a recorded 50.3, which
    is 5029.999... after scaling, is not floored to 50.29.
    """
    scale = 10 ** decimals
    scaled = round(value * scale, 6)
    edge = math.floor(scaled) if p < 0.5 else math.ceil(scaled)
    return edge / scale


# ── reading ─────────────────────────────────────────────────────────────

def _download(path: pathlib.Path, year: int, name: str) -> None:
    url = URL.format(year=year, file=name)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=300) as response:
        body = response.read()
    if not body.startswith(XPT_MAGIC):
        raise RuntimeError(f"{url} did not return an XPT file")
    path.write_bytes(body)
    print(f"  downloaded {name}.xpt ({len(body):,} bytes)", file=sys.stderr)


def _read(cache: pathlib.Path, year: int, name: str, download: bool) -> pd.DataFrame:
    path = cache / f"{name}.xpt"
    if not path.exists():
        if not download:
            raise FileNotFoundError(f"{path} is missing; pass --download to fetch it")
        _download(path, year, name)
    frame = pd.read_sas(path, format="xport", encoding="latin-1")
    numeric = frame.select_dtypes("number").columns
    frame[numeric] = frame[numeric].round(READ_DECIMALS)
    return frame


def _population(demo: pd.DataFrame) -> pd.DataFrame:
    """Adults aged 20 and over who were not pregnant at the exam."""
    adults = demo[demo["RIDAGEYR"] >= 20]
    return adults[adults["RIDEXPRG"] != 1][["SEQN", "WTMEC2YR"]]


def _zero_readings(readings: pd.DataFrame) -> dict:
    """How many recorded zeros, and whom they touch, among these readings."""
    zero = readings == 0
    recorded = readings.notna()
    return {
        "readings": int(zero.sum().sum()),
        "people_with_a_zero": int(zero.any(axis=1).sum()),
        # Every recorded reading is 0, so dropping them leaves no value.
        "people_with_no_value": int((recorded.any(axis=1)
                                     & (zero | ~recorded).all(axis=1)).sum()),
    }


def _values(key: str, suffix: str, frames: dict, people: pd.DataFrame):
    """SEQN, value and 2-year weight for one variable in one cycle.

    Returns the rows and, for a variable whose zero readings are missing, the
    counts of what that rule dropped among the rows' participants (else None).
    """
    spec = VARIABLES[key]
    table = frames[spec["table"]]
    columns = spec["columns"](suffix)
    missing = [c for c in columns if c not in table.columns]
    if missing:
        raise KeyError(f"{key}: {_table(spec['table'], suffix)} has no {missing}")
    if "reliable" in spec:
        table = table[table[spec["reliable"](suffix)] == 1]
    readings = table[columns]
    if spec.get("zero_is_missing"):
        readings = readings.mask(readings == 0)
    out = table[["SEQN"]].copy()
    # The mean of the available readings; a single column is its own mean.
    out["value"] = readings.mean(axis=1, skipna=True)
    if spec["weight"] == "WTMEC2YR":
        out = out.merge(people, on="SEQN", how="inner")
        out = out.rename(columns={"WTMEC2YR": "weight2yr"})
    else:
        out["weight2yr"] = table[spec["weight"]]
        out = out[out["SEQN"].isin(people["SEQN"])]
    weighted = out["weight2yr"].notna() & (out["weight2yr"] > 0)
    dropped = None
    if spec.get("zero_is_missing"):
        counted = table["SEQN"].isin(out.loc[weighted, "SEQN"])
        dropped = _zero_readings(table.loc[counted, columns])
    out = out[out["value"].notna() & weighted]
    return out[["SEQN", "value", "weight2yr"]], dropped


# ── building ────────────────────────────────────────────────────────────

def build(cache: pathlib.Path, download: bool, extract: pathlib.Path | None) -> dict:
    pooled = {key: [] for key in VARIABLES}
    mapping = {key: {} for key in VARIABLES}
    counts = {key: {} for key in VARIABLES}
    zeros_by_cycle = {}
    population = {}

    for label, suffix, year in CYCLES:
        print(f"{label}", file=sys.stderr)
        names = {t: _table(t, suffix) for t in
                 {"demo"} | {spec["table"] for spec in VARIABLES.values()}}
        frames = {t: _read(cache, year, n, download) for t, n in names.items()}
        demo = frames["demo"]
        adults = demo[demo["RIDAGEYR"] >= 20]
        people = _population(demo)
        population[label] = {
            "aged_20_plus": int(len(adults)),
            "pregnant_excluded": int((adults["RIDEXPRG"] == 1).sum()),
            "in_population": int(len(people)),
        }
        for key, spec in VARIABLES.items():
            rows, dropped = _values(key, suffix, frames, people)
            if dropped is not None:
                zeros_by_cycle[label] = dropped
            rows = rows.assign(cycle=label, weight=rows["weight2yr"] / N_CYCLES)
            pooled[key].append(rows)
            counts[key][label] = int(len(rows))
            where = {"file": names[spec["table"]], "variables": spec["columns"](suffix)}
            if "reliable" in spec:
                where["reliable_if"] = f"{spec['reliable'](suffix)} == 1"
            mapping[key][label] = where

    variables = {}
    for key, spec in VARIABLES.items():
        rows = pd.concat(pooled[key], ignore_index=True)
        if extract is not None:
            extract.mkdir(parents=True, exist_ok=True)
            rows[["cycle", "SEQN", "value", "weight"]].to_csv(
                extract / f"{key}.csv", index=False, float_format="%.17g")
        x = rows["value"].to_numpy()
        w = rows["weight"].to_numpy()
        ones = np.ones_like(x)
        variables[key] = {
            "unit": spec["unit"],
            "weight": spec["weight"],
            "nhanes": mapping[key],
            "n": int(len(rows)),
            "n_by_cycle": counts[key],
            "weighted": {f"p{round(p * 100):02d}": round_outward(weighted_percentile(x, w, p), p)
                         for p in PERCENTILES},
            "unweighted": {f"p{round(p * 100):02d}": round_outward(weighted_percentile(x, ones, p), p)
                           for p in PERCENTILES},
        }

    return {
        "provenance": {
            "built": datetime.date.today().isoformat(),
            "script": "scripts/build_nhanes_bands.py",
            "source": URL,
            "cycles": [label for label, _, _ in CYCLES],
            "population": "NHANES participants aged 20 and over (RIDAGEYR >= 20)",
            "exclusions": [
                "pregnant at the exam (RIDEXPRG == 1)",
                "a missing value or a missing or zero weight for the variable",
                "energy intake: a day-one recall not coded reliable "
                "(DRDDRSTZ / DR1DRSTZ != 1)",
            ],
            "weights": {name: WEIGHT_NAMES[name] for name in
                        sorted({spec["weight"] for spec in VARIABLES.values()})},
            "pooling": f"pooled weight = 2-year weight / {N_CYCLES}",
            "definition": ("weighted p-th percentile = the smallest observed x whose "
                           "cumulative normalized weight, sum(w_i for x_i <= x) / "
                           "sum(w_i), is at least p; unweighted = the same with equal "
                           "weights, which is R's quantile(type = 1)"),
            "blood_pressure": ("each participant's value is the mean of the available "
                               "readings (BPXSY1-BPXSY4, BPXDI1-BPXDI4); a recorded "
                               "diastolic of 0 is missing, not a reading, and is dropped "
                               "before averaging; a participant with no reading left is "
                               "excluded"),
            "diastolic_zero": {
                "rule": ("a recorded diastolic reading of 0 is missing, not a value: "
                         "it is dropped before each participant's readings are "
                         "averaged, and a participant whose readings are all 0 has "
                         "no diastolic value; systolic readings are not filtered"),
                "counted_among": ("participants in the population with a positive "
                                  "WTMEC2YR and a BPX record"),
                "excluded": {field: sum(c[field] for c in zeros_by_cycle.values())
                             for field in ("readings", "people_with_a_zero",
                                           "people_with_no_value")},
                "by_cycle": zeros_by_cycle,
            },
            "rounding": (f"values rounded to {READ_DECIMALS} decimals on reading; "
                         f"percentiles rounded outward to {OUT_DECIMALS} decimals "
                         "(p01 down, p99 up), so the observed percentile value "
                         "stays inside the band"),
            "population_by_cycle": population,
        },
        "no_counterpart": NO_COUNTERPART,
        "variables": variables,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--cache", required=True, type=pathlib.Path,
                        help="folder holding the NHANES XPT files")
    parser.add_argument("--download", action="store_true",
                        help="fetch any file missing from --cache from the CDC site")
    parser.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT,
                        help=f"where to write the bands (default {DEFAULT_OUT.relative_to(ROOT)})")
    parser.add_argument("--extract", type=pathlib.Path, default=None,
                        help="also write the per-participant values and weights here")
    args = parser.parse_args(argv)
    args.cache.mkdir(parents=True, exist_ok=True)
    result = build(args.cache, args.download, args.extract)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8")
    for key, row in result["variables"].items():
        print(f"{key:13s} n={row['n']:6d}  weighted {row['weighted']}  "
              f"unweighted {row['unweighted']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
