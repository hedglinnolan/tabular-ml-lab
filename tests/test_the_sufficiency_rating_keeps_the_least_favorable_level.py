"""The data-sufficiency rating is the least favorable of its three checks.

`assess_data_sufficiency` rates the rows, then lets the predictor-to-row ratio
and (for a class outcome) events per candidate parameter lower the rating. It
combined them with `min` over the list abundant ... critical, which keeps the
MORE favorable level: 2,000 predictors on 1,000 rows read "adequate", an EPV of
1.2 on 2,000 rows read "adequate", and 40 rows with p/n of 0.75 were raised
from critical to scarce. Every reader of the rating (the EDA card and
insights, TRIPOD+AI item 10, the sample-size sentence that is a Strength only
for abundant or adequate) inherited the wrong level.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ml.dataset_profile import DataSufficiencyLevel, assess_data_sufficiency  # noqa: E402
from ml.sample_size_claim import sample_size_claim  # noqa: E402


def _level(*args, **kw) -> str:
    return assess_data_sufficiency(*args, **kw)[0].value


@pytest.mark.parametrize("args, kw, expected", [
    # The counterexamples: a worse ratio or EPV can no longer be outvoted by n.
    ((1000, 2000, "regression"), {}, "critical"),
    ((2000, 10, "classification"), {"minority_class_size": 12, "n_parameters": 10}, "critical"),
    ((40, 30, "regression"), {}, "critical"),
    ((120, 15, "classification"), {"minority_class_size": 30, "n_parameters": 18}, "critical"),
    # Lowered: the secondary check is worse than the row count.
    ((1000, 600, "regression"), {}, "scarce"),
    ((6000, 10, "classification"), {"minority_class_size": 70, "n_parameters": 10}, "scarce"),
    # Unchanged: the secondary checks are no worse than the row count.
    ((1000, 10, "classification"), {"minority_class_size": 300, "n_parameters": 10}, "adequate"),
    ((6000, 50, "regression"), {}, "abundant"),
    ((60, 40, "regression"), {}, "scarce"),
])
def test_the_rating_is_the_least_favorable_check(args, kw, expected):
    assert _level(*args, **kw) == expected


def test_a_lowered_rating_says_what_set_it():
    level, narrative = assess_data_sufficiency(1000, 2000, "regression")
    assert level is DataSufficiencyLevel.CRITICAL
    assert "for most model types" not in narrative
    assert "the rating is critical, set by more predictors than rows" in narrative
    assert "would rate it adequate" in narrative
    assert "n=1,000" in narrative


def test_an_unchanged_rating_keeps_its_row_count_sentence():
    level, narrative = assess_data_sufficiency(1000, 10, "classification",
                                               minority_class_size=300, n_parameters=10)
    assert level is DataSufficiencyLevel.ADEQUATE
    assert narrative.startswith("Adequate sample size (n=1,000) for most model types.")


def test_the_population_still_follows_the_count():
    _, narrative = assess_data_sufficiency(2000, 10, "classification", minority_class_size=12,
                                           n_parameters=10,
                                           population="observations with a recorded outcome")
    assert "n=2,000 observations with a recorded outcome" in narrative


def test_the_sample_size_sentence_is_not_a_strength_when_a_check_fails():
    level = _level(1000, 2000, "regression")
    claim = sample_size_claim(1000, sufficiency=level, n_candidate_predictors=2000)
    assert claim is not None and not claim.is_strength
    good = sample_size_claim(1000, sufficiency=_level(1000, 10, "regression"),
                             n_candidate_predictors=10)
    assert good is not None and good.is_strength


def test_tripod_item_10_reports_the_fixed_rating():
    from ml.tripod_ai import _check_sample_size
    level = assess_data_sufficiency(2000, 10, "classification", minority_class_size=12,
                                    n_parameters=10)[0]
    profile = SimpleNamespace(n_analysis_rows=2000, n_rows=2000, events_per_variable=1.2,
                              data_sufficiency=level)
    found = _check_sample_size({"dataset_profile": profile})
    assert "'critical'" in found.note


def test_the_eda_card_says_how_the_rating_is_made():
    src = (ROOT / "pages" / "02_EDA.py").read_text(encoding="utf-8")
    assert "based on samples-per-feature ratio" not in src
    assert "The least favorable of three" in src
