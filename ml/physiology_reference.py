"""
Physiologic plausibility reference framework.

Empirical plausibility intervals are the survey-weighted 1st and 99th percentiles
of NHANES 2001-2018 adults (`scripts/build_nhanes_bands.py`) and are distinct
from clinical guideline thresholds, which are informational only.

**Two tiers, not one.** An improbability band says a value is unusual for the
reference population; an impossibility band says it cannot describe a living
person. A diastolic blood pressure of 1e-15 is not an outlier at the low end of
a distribution, it is an entry error, and treating both as the same violation
set means the advisory drowns the repair. So each variable may also carry
`floor` / `ceiling` — hard bounds, wider than the improbability band by
construction, outside which the value is a data-entry artifact rather than a
rare patient. Each names its source beside it (`floor_source` /
`ceiling_source`): the reportable range of the NHANES 2017-2018 assay, a
measurement on record, a data-capture rule, a definition, or, where no source
could be read, a convention that says so.

The two tiers get different treatments downstream: outside the improbability
band is advisory and stays advisory; outside the impossibility band gets a
repair proposal (set the entry to missing) with the affected rows shown.

**Neither tier is a REFERENCE INTERVAL, and the word is not used for them here
any more (`MISC-018`).** A reference interval is the central 95% of a healthy
reference population — the 2.5th to 97.5th percentile, CLSI EP28-A3c, minimum
reference sample n=120. `p01`/`p99` is the central 98% and is a different
quantity; for `bp_sys` it gives 92-180 mmHg where the published adult reference
interval is 90-120. Calling it one asserted a clinical term of art this file
does not hold, to both doors.

Finding: GUIDED-004.
"""
from __future__ import annotations

import json
import os
import re
from typing import Dict, Optional, Tuple, Any
from functools import lru_cache
from urllib.request import urlopen
from urllib.error import URLError, HTTPError

from ml.clinical_units import CLINICAL_VARIABLES


#: The bundle key holding the sentence that says whom the hard limits are for.
HARD_LIMIT_POPULATION_KEY = "hard_limit_population"


def _limit(basis: str, source: str, url: str, note: str) -> Dict[str, str]:
    """The source of one hard limit, kept beside the value it supports."""
    return {"basis": basis, "source": source, "url": url, "note": note}


#: What a hard limit may rest on. `convention` is the honest answer when no
#: source could be read, and its note says why.
HARD_LIMIT_BASES = ("instrument", "record", "capture rule", "definition",
                    "convention")

_NHANES_LAB = "https://wwwn.cdc.gov/nchs/data/nhanes/public/2017/labmethods/"
_GLU_MANUAL = ("NHANES 2017-2018 Laboratory Procedure Manual, Plasma Fasting "
               "Glucose (GLU_J; Roche/Hitachi cobas c311), section 9")
_GLU_URL = _NHANES_LAB + "GLU-J-MET-508.pdf"
_GHB_MANUAL = ("NHANES 2017-2018 Laboratory Procedure Manual, Glycohemoglobin "
               "(GHB_J; Tosoh G8), Reporting Format")
_GHB_URL = _NHANES_LAB + "GHB-J-G8-508.pdf"
_TCHOL_MANUAL = ("NHANES 2017-2018 Laboratory Procedure Manual, Total "
                 "Cholesterol (TCHOL_J; Roche/Hitachi Cobas 6000), section 9")
_TCHOL_URL = _NHANES_LAB + "TCHOL-J-MET-508.pdf"
_TRIG_MANUAL = ("NHANES 2017-2018 Laboratory Procedure Manual, Triglycerides "
                "(TRIGLY_J; Roche/Hitachi Cobas 6000), section 9")
_TRIG_URL = _NHANES_LAB + "TRIGLY-J-MET-508.pdf"
_BPX_DOC = ("NHANES 2017-2018 Blood Pressure (BPX_J) documentation, "
            "Data Processing and Editing")
_BPX_URL = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/BPX_J.htm"
_GWR = "https://www.guinnessworldrecords.com/world-records/"
_NO_SOURCE = "Convention: no published limit could be read"


DEFAULT_NHANES_REFERENCE: Dict[str, Any] = {
    "version": "nhanes_2001_2018_weighted_p01_p99_v4",
    "source": ("NHANES 2001–2018 (9 cycles), adults aged 20+, non-pregnant, "
               "survey-weighted 1st and 99th percentiles; "
               "built by scripts/build_nhanes_bands.py"),
    # Who the hard limits are for. Rendered on the Upload & Audit card and in
    # the Technical FAQ from here (`HARD_LIMIT_POPULATION_KEY`), so the two say
    # the same thing.
    "hard_limit_population": (
        "These limits assume adults. The weight and height limits come from adult "
        "records, so data on infants or children, such as a preterm baby's weight or "
        "a newborn's length, can fall outside them and would be flagged."),
    # `aliases` is how a column earns this variable's bounds. Matching is exact
    # against the key or one of these, after case and separators are stripped —
    # never by substring, which would let `hba1c_proxy` inherit HbA1c's floor
    # and its licence to propose deleting entries. A name that is not here gets
    # no bounds and no flags: silence is a gap, and a wrong bound is a claim.
    "variables": {
        # p01/p99  — the improbability band: unusual for this population.
        #   NOT a reference interval, which is the central 95% (`MISC-018`).
        #   Copied from scripts/nhanes_bands.json, which
        #   scripts/build_nhanes_bands.py writes with its provenance; a test
        #   holds them equal, so change them by rebuilding, not by hand.
        # floor/ceiling — the impossibility band: outside what the assay that
        #   produced the number can report, or outside any measurement of a
        #   person on record. Each limit names its source beside it, in
        #   `floor_source` / `ceiling_source`: a `basis` from HARD_LIMIT_BASES,
        #   the `source`, its `url` and a one-line `note`. A limit no source
        #   could be read for says `convention` and why.
        #   `tests/test_every_hard_limit_names_its_source.py` holds each value
        #   to its source.
        "glucose":      {"unit": "mg/dL", "p01": 77.0, "p99": 254.0, "floor": 10, "ceiling": 1456,
                         "floor_source": _limit(
                             "convention", _NO_SOURCE, "",
                             "Above the assay's 2 mg/dL limit of detection (GLU_J manual), so a "
                             "value entered in mmol/L in a mg/dL column is flagged rather than "
                             "passing as low glucose."),
                         "ceiling_source": _limit(
                             "instrument", _GLU_MANUAL, _GLU_URL,
                             "Analytic range 2-728 mg/dL; above it a two-fold dilution, the "
                             "maximum, makes 1456 mg/dL the highest result this NHANES assay "
                             "reports. It is not a physiological limit: higher values occur, "
                             "in hyperosmolar states for example, and other laboratories can "
                             "report them."),
                         "aliases": ["blood_glucose", "serum_glucose", "plasma_glucose",
                                     "fasting_glucose", "glucose_mgdl", "glu", "lbxglu"]},
        "bmi":          {"unit": "kg/m²", "p01": 18.0, "p99": 50.3, "floor": 8,    "ceiling": 200,
                         "floor_source": _limit(
                             "convention", _NO_SOURCE, "",
                             "BMI is computed from weight and height, so no assay range "
                             "applies, and no published lower limit for it could be read."),
                         "ceiling_source": _limit(
                             "convention", _NO_SOURCE, "",
                             "BMI is computed from weight and height, and the heaviest people "
                             "on record are not reported with a measured BMI."),
                         "aliases": ["body_mass_index", "bmxbmi"]},
        "hba1c":        {"unit": "%",     "p01": 4.5, "p99": 10.0, "floor": 3.1,  "ceiling": 19.5,
                         "floor_source": _limit(
                             "instrument", _GHB_MANUAL, _GHB_URL,
                             "Linearity limits were 3.1-19.5% as of 1 March 2017; results "
                             "outside them are reported as < or >, not as values."),
                         "ceiling_source": _limit(
                             "instrument", _GHB_MANUAL, _GHB_URL,
                             "Linearity limits were 3.1-19.5% as of 1 March 2017; results "
                             "outside them are reported as < or >, not as values."),
                         "aliases": ["a1c", "hemoglobin_a1c", "glycated_hemoglobin",
                                     "hgba1c", "lbxgh"]},
        "cholesterol":  {"unit": "mmol/L", "p01": 2.95, "p99": 7.99, "floor": 0.25, "ceiling": 25.9,
                         "floor_source": _limit(
                             "instrument", _TCHOL_MANUAL, _TCHOL_URL,
                             "Clinically reportable range 10-1000 mg/dL; 10 mg/dL is 0.26 "
                             "mmol/L (divided by 38.67), rounded down."),
                         "ceiling_source": _limit(
                             "instrument", _TCHOL_MANUAL, _TCHOL_URL,
                             "Clinically reportable range 10-1000 mg/dL; 1000 mg/dL is 25.86 "
                             "mmol/L (divided by 38.67), rounded up."),
                         "aliases": ["total_cholesterol", "chol", "tc", "lbxtc"]},
        "triglyceride": {"unit": "mg/dL", "p01": 31.0, "p99": 511.0, "floor": 9,  "ceiling": 4868,
                         "floor_source": _limit(
                             "instrument", _TRIG_MANUAL, _TRIG_URL,
                             "The technical range of the triglyceride assay is 9-885 mg/dL."),
                         "ceiling_source": _limit(
                             "instrument", _TRIG_MANUAL, _TRIG_URL,
                             "Values above 885 mg/dL are diluted 1:5.5 by the analyzer, giving "
                             "a reportable range to 4868 mg/dL."),
                         "aliases": ["triglycerides", "trig", "tg", "lbxtr"]},
        "weight":       {"unit": "kg",    "p01": 46.2, "p99": 149.0, "floor": 2.13, "ceiling": 635,
                         "floor_source": _limit(
                             "record", "Guinness World Records, Lightest person "
                                       "(Lucia Xarate, 1889)",
                             _GWR + "67485-lightest-person",
                             "Weighed 2.13 kg at age 17, the lightest person Guinness lists."),
                         "ceiling_source": _limit(
                             "record", "Guinness World Records, Heaviest man ever "
                                       "(Jon Brower Minnoch, 1978)",
                             _GWR + "heaviest-man",
                             "An estimate, not a weighing: his physician put him at more "
                             "than 635 kg. It is the heaviest person on record."),
                         "aliases": ["body_weight", "wt", "weight_kg", "bmxwt"]},
        "height":       {"unit": "cm",    "p01": 147.0, "p99": 191.1, "floor": 54.6, "ceiling": 272,
                         "floor_source": _limit(
                             "record", "Guinness World Records, Shortest man ever "
                                       "(Chandra Bahadur Dangi, 2012)",
                             _GWR + "67521-shortest-man-ever",
                             "Measured 54.6 cm in 2012, the shortest adult Guinness has "
                             "verified."),
                         "ceiling_source": _limit(
                             "record", "Guinness World Records, Tallest man ever "
                                       "(Robert Wadlow, 1940)",
                             _GWR + "tallest-man-ever",
                             "Measured 272 cm in 1940, the tallest person in medical history."),
                         "aliases": ["standing_height", "ht", "height_cm", "bmxht"]},
        "waist":        {"unit": "cm",    "p01": 68.7, "p99": 144.7, "floor": 38.1, "ceiling": 350,
                         "floor_source": _limit(
                             "record", "Guinness World Records, Smallest waist on a living "
                                       "person (Cathie Jung, 1999)",
                             _GWR + "smallest-waist-living-person",
                             "38.1 cm corseted (53.34 cm uncorseted), the smallest waist on "
                             "record."),
                         "ceiling_source": _limit(
                             "convention", _NO_SOURCE, "",
                             "Guinness no longer publishes a largest-waist record online and "
                             "no other source could be read."),
                         "aliases": ["waist_circumference", "waist_cm", "bmxwaist"]},
        "bp_sys":       {"unit": "mmHg",  "p01": 92.0, "p99": 180.0, "floor": 40,  "ceiling": 300,
                         "floor_source": _limit(
                             "convention", _NO_SOURCE, "",
                             "NHANES's capture rules bound systolic pressure only from above, "
                             "and no published floor could be read."),
                         "ceiling_source": _limit(
                             "capture rule", _BPX_DOC, _BPX_URL,
                             "\"Systolic BP and maximum inflation level cannot be greater "
                             "than 300 mmHg.\""),
                         "aliases": ["systolic", "systolic_bp", "sbp", "bp_systolic",
                                     "bpxsy1"]},
        "bp_di":        {"unit": "mmHg",  "p01": 43.33, "p99": 99.34, "floor": 15, "ceiling": 300,
                         "floor_source": _limit(
                             "convention", _NO_SOURCE, "",
                             "NHANES records a diastolic of 0, which the band build treats as "
                             "missing, and no published floor above 0 could be read."),
                         "ceiling_source": _limit(
                             "capture rule", _BPX_DOC, _BPX_URL,
                             "\"Systolic blood pressure must be greater than diastolic BP\" and "
                             "\"Systolic BP ... cannot be greater than 300 mmHg\", so a diastolic "
                             "reading stays below 300 mmHg."),
                         "aliases": ["diastolic", "diastolic_bp", "dbp", "bp_diastolic",
                                     "bpxdi1"]},
        "kcal":         {"unit": "kcal",  "p01": 549.0, "p99": 5314.0, "floor": 0, "ceiling": 30000,
                         "floor_source": _limit(
                             "definition", "Definition: an energy intake cannot be negative", "",
                             "NHANES 2001-2018 holds day-one recalls of 0 kcal coded reliable, "
                             "so 0 itself is not flagged."),
                         "ceiling_source": _limit(
                             "convention", _NO_SOURCE, "",
                             "No published maximum for one day's recalled intake could be read; "
                             "Willett's cutoffs mark implausible habitual intake, not one day."),
                         "aliases": ["energy", "calories", "kilocalories", "energy_kcal",
                                     "dr1tkcal"]},
    },
}


# ── When a column's share outside the improbability band gets it flagged ──────
#
# The improbability band is the reference's `p01`/`p99` pair: its middle 98%,
# so about 2% of values from the reference population fall outside it by
# design. A column is flagged when MORE than the chosen share of its values
# falls outside. A clinical cohort can exceed 2% legitimately (a diabetes
# clinic's glucose), which is why the share is a setting and not a constant
# buried in three modules. The impossibility band
# (`floor`/`ceiling`) does not move with it.
#
# These three presets are the only values the app offers. To use another
# value, edit this dict — it is the one place the share is held; every check
# and every sentence that states it reads it from here.
PLAUSIBILITY_PRESETS: Dict[str, float] = {
    "Sensitive": 0.03,
    "Standard": 0.05,
    "Lenient": 0.10,
}
DEFAULT_PLAUSIBILITY_PRESET = "Standard"
# Session-state key holding the chosen preset. Never bound to a widget, so it
# survives page switches; pages/02_EDA.py claims it into its control.
PLAUSIBILITY_PRESET_KEY = "plausibility_preset"

# The percentiles the band is built from, so the "98%" and "2%" printed beside
# the control are computed rather than retyped.
IMPROBABILITY_BAND_PERCENTILES: Tuple[int, int] = (1, 99)


def plausibility_flag_share(preset: Optional[str] = None) -> float:
    """The out-of-band share above which a column is flagged.

    `None` means the default preset. An unknown name raises instead of falling
    back, because a silently substituted cutoff is a different analysis.
    """
    name = DEFAULT_PLAUSIBILITY_PRESET if preset is None else preset
    if name not in PLAUSIBILITY_PRESETS:
        raise ValueError(
            f"Unknown plausibility preset {preset!r}; "
            f"expected one of {', '.join(PLAUSIBILITY_PRESETS)}.")
    return float(PLAUSIBILITY_PRESETS[name])


def plausibility_preset_name(preset: Optional[str] = None) -> str:
    """The preset's name, with `None` read as the default (validated)."""
    name = DEFAULT_PLAUSIBILITY_PRESET if preset is None else preset
    plausibility_flag_share(name)
    return name


def plausibility_band_exceeded(out_rate: float, preset: Optional[str] = None) -> bool:
    """True when `out_rate` is strictly above the preset's share."""
    return float(out_rate) > plausibility_flag_share(preset)


def plausibility_preset_label(preset: Optional[str] = None) -> str:
    """`Sensitive (flag a column above 3%)` — the option label and the log entry."""
    name = plausibility_preset_name(preset)
    return f"{name} (flag a column above {plausibility_flag_share(name):.0%})"


def _ordinal(n: int) -> str:
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def plausibility_preset_help() -> str:
    """Hover text for the preset control. Every number is read from a constant."""
    low, high = IMPROBABILITY_BAND_PERCENTILES
    middle = (high - low) / 100.0
    outside = 1.0 - middle
    settings = "; ".join(plausibility_preset_label(n) for n in PLAUSIBILITY_PRESETS)
    return (
        f"A column is flagged when more than the chosen share of its values falls "
        f"outside the NHANES improbability band. The band is the reference's "
        f"{_ordinal(low)} to {_ordinal(high)} percentile (its middle {middle:.0%}), so about "
        f"{outside:.0%} of values from the reference population fall outside it "
        f"by design. Clinical cohorts can exceed that legitimately. Settings: "
        f"{settings}. The hard physiological limits on impossible values do not "
        f"change with this setting."
    )


def _build_clinical_guidelines() -> Dict[str, Any]:
    guidelines: Dict[str, Any] = {}
    for var_name, var_config in CLINICAL_VARIABLES.items():
        if "thresholds" in var_config:
            guidelines[var_name] = {
                "canonical_unit": var_config.get("canonical_unit"),
                "thresholds_by_unit": var_config.get("thresholds", {}),
                "fasting_note": var_config.get("fasting_note", False),
                "source": "Clinical guidelines (informational only)"
            }
    return guidelines


@lru_cache(maxsize=1)
def load_nhanes_reference(reference_url: Optional[str] = None) -> Dict[str, Any]:
    """
    Load NHANES-based empirical plausibility reference.
    Attempts a dynamic pull when NHANES_REFERENCE_URL is set.
    Falls back to bundled defaults if unavailable.
    """
    url = reference_url or os.getenv("NHANES_REFERENCE_URL")
    if url:
        try:
            with urlopen(url, timeout=5) as response:
                raw = response.read().decode("utf-8")
                data = json.loads(raw)
                if _validate_reference(data):
                    return data
        except (URLError, HTTPError, ValueError):
            pass
    return DEFAULT_NHANES_REFERENCE


@lru_cache(maxsize=4)
def load_reference_bundle(reference_url: Optional[str] = None) -> Dict[str, Any]:
    """Return both empirical NHANES reference and clinical guideline overlays. Cached per process."""
    return {
        "nhanes": load_nhanes_reference(reference_url),
        "clinical": _build_clinical_guidelines()
    }


def _validate_reference(data: Dict[str, Any]) -> bool:
    if not isinstance(data, dict):
        return False
    if "variables" not in data:
        return False
    if not isinstance(data["variables"], dict) or len(data["variables"]) == 0:
        return False
    for _, payload in data["variables"].items():
        if not isinstance(payload, dict):
            return False
        if "unit" not in payload or "p01" not in payload or "p99" not in payload:
            return False
    return True


def _normalize_name(name: str) -> str:
    """A column or alias reduced to comparable form: lowercase, no separators."""
    return re.sub(r"[^0-9a-z]+", "", str(name).lower())


def match_variable_key(col_name: str, reference: Dict[str, Any]) -> Optional[str]:
    """The reference variable this column *is*, or None.

    **Exact key or declared alias. Nothing else.**

    This used to match by substring — `if key in col_lower` — which answered an
    allowlist question with an accident. `hba1c_proxy`, `bp_sys_delta` and
    `weight_change` inherited their parent variable's improbability bands and,
    once the impossibility band landed, its licence to propose deleting entries.
    L9b contained that with a closed list of modifier words, which was the wrong
    shape for the same reason: it catches `hba1c_proxy` because `proxy` is
    listed and misses `hba1c_v2`, `hba1c_imputed` and `hba1c_lab2` because they
    are not. A denylist cannot answer "is this that variable?".

    So an unrecognized name gets **no bounds and no flags**. That is the
    governing rule's *may be silent* branch, taken deliberately: saying nothing
    about `hba1c_lab2` is a gap, and applying HbA1c's floor to it is the app
    asserting something it does not know. Aliases are how a real column earns
    its bounds — declared in the reference, per variable, and readable.
    """
    target = _normalize_name(col_name)
    if not target:
        return None
    variables = reference.get("variables", {})
    for key, payload in variables.items():
        names = [key]
        if isinstance(payload, dict):
            names += list(payload.get("aliases") or [])
        if any(_normalize_name(n) == target for n in names):
            return key
    return None


def get_improbability_band(reference: Dict[str, Any],
                           var_key: str) -> Optional[Tuple[float, float, str]]:
    """The `p01`/`p99` pair, which is the **improbability** band.

    **`MISC-018`. This was called `get_reference_interval` and it never
    returned one.** A reference interval is a defined quantity — the central
    95% of a healthy reference population, the 2.5th to 97.5th percentile, per
    CLSI EP28-A3c, which also sets a minimum reference sample of n=120
    (`research/CLINICAL_SURVEY_PACK.md` §A1.2). What this returns is the
    central **98%**, from a percentile pair, and for `bp_sys` that is
    `92–180 mmHg` where §A1.2's own table gives the typical adult reference
    interval as `90–120`. The upper bound was wrong by a **category**, not by
    calibration.

    The old name asserted a clinical term of art to both doors, and
    `get_impossibility_band`'s docstring below still had the right sentence
    with the wrong noun in it. **The code knew what it held; the name did
    not** — which is the governing rule failing in an identifier.

    **Renamed rather than aliased.** An alias would leave the false name
    importable and let a future reader trust it, and `GUIDED-120`'s and
    `GUIDED-124`'s precedent is that a shared-core defect is corrected once in
    core rather than papered over per door.

    **What this is NOT.** It is not a licence to call the band a reference
    interval anywhere else, and it is not a substitute for one. Whether a real
    `p025`/`p975` pair is worth carrying is a separate decision under D4: it is
    reference data and must be read from primary sources, because a wrong
    reference interval is worse than none — a clinician reads that name and
    believes it.
    """
    var_data = reference.get("variables", {}).get(var_key)
    if not var_data:
        return None
    return float(var_data["p01"]), float(var_data["p99"]), var_data["unit"]


def get_impossibility_band(reference: Dict[str, Any],
                           var_key: str) -> Optional[Tuple[float, float, str]]:
    """Hard floor and ceiling for a variable, or None when none is published.

    Distinct from `get_improbability_band` in what it licenses. A value outside
    the improbability band is *improbable* and stays advisory. A value outside
    this band is *impossible* — no living person, or no working instrument —
    and earns a repair proposal.

    Returns None rather than falling back to the improbability band. A missing
    band means the tier is unknown for that variable, and answering "unknown"
    with the weaker bound would silently promote improbable values to
    impossible ones and propose deleting real data.
    """
    var_data = reference.get("variables", {}).get(var_key)
    if not var_data:
        return None
    if "floor" not in var_data or "ceiling" not in var_data:
        return None
    floor, ceiling = float(var_data["floor"]), float(var_data["ceiling"])
    if not floor < ceiling:
        return None
    return floor, ceiling, var_data["unit"]


def get_hard_limit_sources(reference: Dict[str, Any],
                           var_key: str) -> Optional[Dict[str, Dict[str, str]]]:
    """Where the floor and the ceiling come from, or None when not recorded.

    Returns ``{"floor": {...}, "ceiling": {...}}``, each with `basis`, `source`,
    `url` and `note`, exactly as the bundle holds them beside the values. A
    reference fetched from `NHANES_REFERENCE_URL` may carry limits without
    sources; that reads as None, never as a source this module made up.
    """
    var_data = reference.get("variables", {}).get(var_key)
    if not var_data:
        return None
    floor_src = var_data.get("floor_source")
    ceiling_src = var_data.get("ceiling_source")
    if not isinstance(floor_src, dict) or not isinstance(ceiling_src, dict):
        return None
    return {"floor": dict(floor_src), "ceiling": dict(ceiling_src)}


def impossibility_contains_improbability(reference: Dict[str, Any],
                                         var_key: str) -> bool:
    """The tiers must nest: impossible ⊃ improbable, never the other way.

    An impossibility band narrower than the improbability band would call
    ordinary values impossible and propose deleting them. Checked rather than
    assumed — `test_the_impossibility_band_contains_the_improbability_band`
    runs this over every variable in the bundled reference.

    **`MISC-018`: renamed with the thing it compares.** It was
    `band_is_wider_than_interval`, and the *interval* in that name was the
    percentile pair above, which is not an interval. A predicate that names its
    operands wrongly is the same defect as a getter that does, one call deep.
    """
    improbable = get_improbability_band(reference, var_key)
    band = get_impossibility_band(reference, var_key)
    if improbable is None or band is None:
        return True
    low, high, _ = improbable
    floor, ceiling, _ = band
    return floor <= low and ceiling >= high

