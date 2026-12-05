"""Sample-size sentences state the analysis cohort and its partition.

Owner decision (Dec 2026): every sample-size sentence that can reach the
manuscript reports the full analysis cohort AND the train/validation/test
partition, e.g. "6,297 observations in the analysis cohort: 4,408 training,
944 validation and 945 test". The EDA page used to say "N training
observations", where N was every unsealed row, training and validation
together, since validation rows are divided off only on Train & Compare.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.sample_size_claim import cohort_partition_phrase  # noqa: E402


def test_the_owners_example_word_for_word():
    assert cohort_partition_phrase(6297, test_n=945, train_n=4408, val_n=944) == (
        "6,297 observations in the analysis cohort: 4,408 training, 944 validation and 945 test")


def test_before_the_split_training_and_validation_are_stated_together():
    assert cohort_partition_phrase(6297, test_n=945) == (
        "6,297 observations in the analysis cohort: 5,352 training and validation "
        "combined and 945 test")


def test_a_split_that_does_not_add_up_to_this_cohort_is_not_quoted():
    """A split recorded for an earlier version of the data is stale."""
    assert cohort_partition_phrase(6297, test_n=945, train_n=4000, val_n=944) == (
        "6,297 observations in the analysis cohort: 5,352 training and validation "
        "combined and 945 test")


def test_no_partition_states_the_cohort_alone():
    assert cohort_partition_phrase(6297) == "6,297 observations in the analysis cohort"
    assert cohort_partition_phrase(6297, test_n=0) == "6,297 observations in the analysis cohort"


def test_rows_without_an_outcome_are_named():
    assert cohort_partition_phrase(6297, test_n=945, with_outcome=True).startswith(
        "6,297 observations with a recorded outcome in the analysis cohort: ")


def test_no_closing_parenthesis_so_the_narrative_rewrite_still_captures_it():
    import re
    phrase = cohort_partition_phrase(6297, test_n=945, train_n=4408, val_n=944)
    finding = (f"Large sample-to-feature ratio (198:1 — 5,352 training and validation "
               f"observations over 27 predictors; {phrase}) — plenty of data relative "
               f"to complexity.")
    out = re.sub(r"Large sample-to-feature ratio \(([^)]+)\) — plenty of data "
                 r"relative to complexity\.",
                 r"The sample-to-feature ratio was \1, supporting model estimation "
                 r"relative to predictor dimensionality.", finding)
    assert out.startswith("The sample-to-feature ratio was 198:1")
    assert phrase in out


def test_the_eda_page_uses_it_for_every_sample_size_sentence():
    src = (ROOT / "pages" / "02_EDA.py").read_text(encoding="utf-8")
    assert "training observations" not in src
    assert "cohort_partition_phrase(" in src
    # the three insights that carry a sample size into the manuscript
    for insight_id in ("eda_sufficiency_insufficient", "eda_sufficiency_borderline",
                       "eda_opportunity_high_np"):
        block = src[src.index(f'id="{insight_id}"'):]
        block = block[:block.index("))")]
        assert "_ANALYSIS_POP_PROSE" in block, insight_id
