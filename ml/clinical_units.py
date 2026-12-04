"""
Clinical unit inference and conversion utilities.
"""
import re

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Literal


# Clinical variable patterns and unit hypotheses.
#
# `aliases` is how a column earns this variable's unit hypotheses. Matching
# is EXACT against the key or one of these, after case and separators are
# stripped — never by substring, which let `weight_change` match `weight`
# and be silently rescaled inside the fitted pipeline (T0-BUILD-004). The
# list is the same vocabulary `ml/physiology_reference.py` publishes, and a
# test asserts the two registries agree, because two name tables for eleven
# variables will otherwise drift.
#
# Each hypothesis is (unit_name, conversion_factor, plausible_range). The
# factor converts that unit to the canonical one. The range is where adult
# values plausibly sit, written in the hypothesis's OWN unit (lb 66-440 is
# kg 30-200), and `infer_unit` compares the values as recorded with it.
CLINICAL_VARIABLES = {
    'weight': {
        'aliases': ['body_weight', 'wt', 'weight_kg', 'bmxwt'],
        'canonical_unit': 'kg',
        'hypotheses': [
            ('kg', 1.0, (30, 200)),  # (unit_name, conversion_factor, plausible_range_in_this_unit)
            ('lb', 0.453592, (66, 440))  # lb to kg
        ]
    },
    'height': {
        'aliases': ['standing_height', 'ht', 'height_cm', 'bmxht'],
        'canonical_unit': 'cm',
        'hypotheses': [
            ('cm', 1.0, (100, 220)),
            ('inches', 2.54, (39, 87)),  # inches to cm
            ('meters', 100.0, (1.0, 2.2))  # meters to cm
        ]
    },
    'waist': {
        'aliases': ['waist_circumference', 'waist_cm', 'bmxwaist'],
        'canonical_unit': 'cm',
        'hypotheses': [
            ('cm', 1.0, (50, 150)),
            ('inches', 2.54, (20, 59))
        ]
    },
    'glucose': {
        'aliases': ['blood_glucose', 'serum_glucose', 'plasma_glucose', 'fasting_glucose', 'glucose_mgdl', 'glu', 'lbxglu'],
        'canonical_unit': 'mg/dL',
        # Plausible adult values, diabetes included: NHANES adults' p99 is
        # 254 mg/dL. These were the fasting normal-to-prediabetes band
        # (70-125 mg/dL), which put a cohort with diabetes outside every
        # glucose unit; the clinical cut points are in `thresholds` below.
        'hypotheses': [
            ('mg/dL', 1.0, (70, 300)),
            ('mmol/L', 18.0, (3.9, 16.7))  # mmol/L to mg/dL: multiply by 18
        ],
        'thresholds': {
            'mg/dL': {
                'normal': (70, 99),
                'prediabetes': (100, 125),
                'diabetes': (126, None)  # >= 126
            },
            'mmol/L': {
                'normal': (3.9, 5.5),
                'prediabetes': (5.6, 6.9),
                'diabetes': (7.0, None)  # >= 7.0
            }
        },
        'fasting_note': True
    },
    'cholesterol': {
        'aliases': ['total_cholesterol', 'chol', 'tc', 'lbxtc'],
        'canonical_unit': 'mmol/L',
        'hypotheses': [
            ('mmol/L', 1.0, (2.0, 10.0)),
            ('mg/dL', 0.0259, (80, 400))  # mg/dL to mmol/L: divide by 38.67
        ]
    },
    'triglyceride': {
        'aliases': ['triglycerides', 'trig', 'tg', 'lbxtr'],
        'canonical_unit': 'mg/dL',
        'hypotheses': [
            ('mg/dL', 1.0, (50, 499)),  # Normal: <150, Borderline: 150-199, High: 200-499, Very high: >=500
            ('mmol/L', 88.57, (0.57, 5.64))  # mmol/L to mg/dL: multiply by 88.57
        ],
        'thresholds': {
            'mg/dL': {
                'normal': (0, 149),  # < 150
                'borderline_high': (150, 199),
                'high': (200, 499),
                'very_high': (500, None)  # >= 500
            },
            'mmol/L': {
                'normal': (0, 1.68),  # < 1.69
                'borderline_high': (1.69, 2.25),
                'high': (2.26, 5.64),
                'very_high': (5.65, None)  # >= 5.65
            }
        },
        'fasting_note': True
    },
    'bp_sys': {
        'aliases': ['systolic', 'systolic_bp', 'sbp', 'bp_systolic', 'bpxsy1'],
        'canonical_unit': 'mmHg',
        'hypotheses': [
            ('mmHg', 1.0, (80, 200))
        ]
    },
    'bp_di': {
        'aliases': ['diastolic', 'diastolic_bp', 'dbp', 'bp_diastolic', 'bpxdi1'],
        'canonical_unit': 'mmHg',
        'hypotheses': [
            ('mmHg', 1.0, (40, 120))
        ]
    },
    'bmi': {
        'aliases': ['body_mass_index', 'bmxbmi'],
        'canonical_unit': 'kg/m²',
        'hypotheses': [
            ('kg/m²', 1.0, (15, 50))
        ]
    },
    'hba1c': {
        'aliases': ['a1c', 'hemoglobin_a1c', 'glycated_hemoglobin', 'hgba1c', 'lbxgh'],
        'canonical_unit': '%',
        'hypotheses': [
            ('%', 1.0, (4.0, 15.0))
        ]
    },
    'kcal': {
        'aliases': ['energy', 'calories', 'kilocalories', 'energy_kcal', 'dr1tkcal'],
        'canonical_unit': 'kcal',
        'hypotheses': [
            ('kcal', 1.0, (500, 5000)),
            ('kJ', 0.239, (2100, 21000))  # kJ to kcal
        ]
    }
}


def _normalize_name(name: str) -> str:
    """A column or alias reduced to comparable form: lowercase, no separators."""
    return re.sub(r"[^0-9a-z]+", "", str(name).lower())


def match_clinical_variable(col_name: str) -> Optional[str]:
    """The clinical variable this column *is*, or None.

    **Exact key or declared alias. Nothing else.**

    This used to match by substring — `if var_name in col_lower` — and unlike
    the same defect in `ml/physiology_reference.py`, which merely flagged
    values falsely, this one *converts them*. `ml/pipeline.py:60` feeds the
    returned `conversion_factor` to `UnitHarmonizer`, which multiplies the
    column by it inside the fitted pipeline. So `weight_change` matched
    `weight`, came back as kg at **high** confidence, and a column already in
    kilograms was silently rescaled — a wrong number with no error, in the data
    that gets modeled.

    An unrecognized name gets **no unit and no conversion**. Silence is a gap;
    an inherited conversion is a corrupted column.

    Aliases are declared per variable in `CLINICAL_VARIABLES` and are the same
    vocabulary `ml/physiology_reference.py` publishes, because two registries
    naming the same eleven variables must not drift apart (`T0-BUILD-004`).
    """
    target = _normalize_name(col_name)
    if not target:
        return None
    for var_name, var_config in CLINICAL_VARIABLES.items():
        names = [var_name] + list(var_config.get("aliases") or [])
        if any(_normalize_name(n) == target for n in names):
            return var_name
    return None


#: Two units whose fits differ by less than this share of the values are not
#: told apart: the inference is reported as low confidence.
UNIT_TIE_MARGIN = 0.05

#: The confidences at which a column's unit counts as known.
CLEAR_CONFIDENCES = ('high', 'med')

#: A unit is a candidate for a column only when at least this share of its
#: values falls in the unit's plausible range. So a column checked under its
#: candidates has at least half its values inside the hard limits, and a column
#: no unit fits (HbA1c in mmol/mol) has no candidate and is not checked.
CANDIDATE_MIN_FIT = 0.5


def candidate_units(info: Optional[Dict[str, any]]) -> list:
    """[(unit, conversion factor), ...] the column could be in; [] when none."""
    return list((info or {}).get('candidates') or [])


def unit_is_clear(info: Optional[Dict[str, any]]) -> bool:
    """Whether `infer_unit` told the column's unit apart with confidence.

    True for a unit chosen at high or medium confidence with a conversion
    factor. A low-confidence unit is a guess, and a hard limit checked in a
    guessed unit flags rows for the guess rather than for the values (mmol/L
    glucose read as mg/dL put every row below the 10 mg/dL floor). An unclear
    column is checked only against what is impossible in every candidate unit
    (`candidate_units`). The Upload & Audit card and the Preprocess
    plausibility filter both decide with these rules.
    """
    if not info:
        return False
    return bool(info.get('conversion_factor')) and info.get('confidence') in CLEAR_CONFIDENCES


def infer_unit(
    col_name: str,
    values: pd.Series
) -> Dict[str, any]:
    """
    Infer the most likely unit for a clinical variable.
    
    Args:
        col_name: Column name
        values: Series of values
        
    Returns:
        Dict with:
            - inferred_unit: str or None
            - canonical_unit: str or None
            - confidence: 'high'|'med'|'low'|None
            - explanation: str
            - conversion_factor: float or None
    """
    matched_var = match_clinical_variable(col_name)

    if not matched_var:
        return {
            'inferred_unit': None,
            'canonical_unit': None,
            'confidence': None,
            'explanation': 'No reference range available for this variable',
            'conversion_factor': None
        }
    
    var_config = CLINICAL_VARIABLES[matched_var]
    canonical_unit = var_config['canonical_unit']
    hypotheses = var_config['hypotheses']
    
    # Remove NaN values
    clean_values = values.dropna()
    if len(clean_values) == 0:
        return {
            'inferred_unit': None,
            'canonical_unit': canonical_unit,
            'confidence': None,
            'explanation': 'No valid values to analyze',
            'conversion_factor': None
        }
    
    # Test each hypothesis. The range is written in the hypothesis's own unit,
    # so it is compared with the values as recorded. (Multiplying them into
    # the canonical unit first, as this once did, tested mmol/L glucose times
    # 18 against a range in mmol/L: no alternative unit could ever fit, and
    # every column was read in the canonical unit.)
    best_hypothesis = None
    best_score = -1
    best_fit_pct = 0
    fits = []

    for unit_name, conversion_factor, (min_val, max_val) in hypotheses:
        # Compute fit score: % within range + penalty for extreme outliers
        within_range = ((clean_values >= min_val) & (clean_values <= max_val)).sum()
        fit_pct = within_range / len(clean_values)

        # Penalty for extreme outliers (beyond 2x range)
        range_width = max_val - min_val
        extreme_low = (clean_values < min_val - 2 * range_width).sum()
        extreme_high = (clean_values > max_val + 2 * range_width).sum()
        extreme_penalty = (extreme_low + extreme_high) / len(clean_values) * 0.5

        score = fit_pct - extreme_penalty
        fits.append((unit_name, fit_pct, conversion_factor))

        if score > best_score:
            best_score = score
            best_hypothesis = (unit_name, conversion_factor, min_val, max_val)
            best_fit_pct = fit_pct

    if best_hypothesis is None:
        return {
            'inferred_unit': None,
            'canonical_unit': canonical_unit,
            'confidence': 'low',
            'explanation': 'Could not determine unit with confidence',
            'conversion_factor': None
        }

    unit_name, conversion_factor, min_val, max_val = best_hypothesis

    # The closest other unit. Where two units' ranges overlap (kg and lb share
    # 66-200), a column that sits inside both fits each about equally, and
    # naming either one is a guess, however many values fit it.
    rival_unit, rival_fit = max(
        ((u, f) for u, f, _ in fits if u != unit_name),
        key=lambda uf: uf[1], default=(None, 0.0))
    tied = rival_unit is not None and best_fit_pct - rival_fit < UNIT_TIE_MARGIN

    # The units the column could be in: the chosen one and any the values fit
    # about as well, each holding at least half the values. When the unit is
    # unclear, a value is still impossible if it is impossible in every one of
    # them (`ml.hard_limits.recorded_limits`); with none, nothing is checked.
    # In the variable's own order (its primary unit first), so the card reads
    # "kg or lb" whichever of the two the scores happened to favor.
    candidates = [(u, f) for u, fit, f in fits
                  if fit >= CANDIDATE_MIN_FIT and fit >= best_fit_pct - UNIT_TIE_MARGIN]

    # Determine confidence
    if tied:
        confidence = 'low'
    elif best_fit_pct >= 0.9:
        confidence = 'high'
    elif best_fit_pct >= 0.7:
        confidence = 'med'
    else:
        confidence = 'low'

    # The explanation is shown on the EDA page. The app has no control for
    # setting a unit by hand, so it says where to look, not what to override.
    if tied and best_fit_pct >= 0.7:
        explanation = (
            f"Unit unclear: {best_fit_pct:.0%} of values fit {unit_name} and "
            f"{rival_fit:.0%} fit {rival_unit}, so the two cannot be told apart. "
            f"Check the unit in your source records."
        )
    elif confidence == 'high':
        explanation = (
            f"Inferred unit: {unit_name} (confidence: high). "
            f"Rationale: {best_fit_pct:.0%} of values fall within the range "
            f"plausible for adults in {unit_name}."
        )
    elif confidence == 'med':
        explanation = (
            f"Inferred unit: {unit_name} (confidence: medium). "
            f"Rationale: {best_fit_pct:.0%} of values fall within the range "
            f"plausible for adults in {unit_name}. Check the unit in your source "
            f"records if unsure."
        )
    else:
        units = [h[0] for h in hypotheses]
        known = (f"the only unit the app knows for {matched_var}" if len(units) == 1
                 else f"the closest of the units the app knows ({', '.join(units)})")
        share = "none" if best_fit_pct == 0 else f"only {best_fit_pct:.0%}"
        explanation = (
            f"Unit unclear: {share} of the values fall in the range plausible "
            f"for adults in {unit_name}, {known}. Check the unit in your source "
            f"records."
        )
    
    # Check if this variable has fasting note requirement
    fasting_note = var_config.get('fasting_note', False)
    
    return {
        'inferred_unit': unit_name,
        'canonical_unit': canonical_unit,
        'confidence': confidence,
        'explanation': explanation,
        'conversion_factor': conversion_factor,
        'candidates': candidates,
        'thresholds': var_config.get('thresholds', {}).get(unit_name),
        'fasting_note': fasting_note
    }
