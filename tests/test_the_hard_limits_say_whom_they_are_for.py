"""The hard limits say they assume adults, which limit is an estimate, and what
the glucose ceiling is.

- The weight and height floors are adult records, so a preterm baby's weight or
  a newborn's length would be flagged as impossible. The card and the
  Technical FAQ now say the limits assume adults.
- The weight ceiling is a physician's estimate, not a weighing.
- The glucose ceiling is the highest result the NHANES assay reports, not a
  physiological limit.

All three live in the limits bundle (`ml.physiology_reference`) that the card
and the FAQ both render from, so there is one copy.
"""
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def _ref():
    from ml.physiology_reference import DEFAULT_NHANES_REFERENCE
    return DEFAULT_NHANES_REFERENCE


def test_the_bundle_says_the_limits_assume_adults():
    from ml.physiology_reference import HARD_LIMIT_POPULATION_KEY
    note = _ref()[HARD_LIMIT_POPULATION_KEY]
    assert note.startswith("These limits assume adults.")
    assert "infants or children" in note and "would be flagged" in note


def test_the_weight_ceiling_is_called_an_estimate():
    from ml.physiology_reference import get_hard_limit_sources
    note = get_hard_limit_sources(_ref(), "weight")["ceiling"]["note"]
    assert note.startswith("An estimate, not a weighing")


def test_the_glucose_ceiling_is_the_assays_highest_result_not_a_physiological_limit():
    from ml.physiology_reference import get_hard_limit_sources
    note = get_hard_limit_sources(_ref(), "glucose")["ceiling"]["note"]
    assert "1456 mg/dL the highest result this NHANES assay reports" in note
    assert "It is not a physiological limit" in note


def test_the_faq_renders_all_three_from_the_bundle():
    from streamlit.testing.v1 import AppTest

    def faq():
        from utils.hard_limit_card import render_hard_limit_sources_section
        render_hard_limit_sources_section()

    at = AppTest.from_function(faq, default_timeout=60)
    at.run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "These limits assume adults." in text
    assert "An estimate, not a weighing" in text
    assert "It is not a physiological limit" in text
    assert "or no assay reports" not in text


def test_the_card_says_the_limits_assume_adults():
    from streamlit.testing.v1 import AppTest

    def card():
        import pandas as pd
        from utils.hard_limit_card import render_hard_limit_card
        df = pd.DataFrame({"weight": [70.0, 82.5, 1.2], "glucose": [95.0, 110.0, 101.0]})
        render_hard_limit_card(df, ["weight", "glucose"])

    at = AppTest.from_function(card, default_timeout=60)
    at.run()
    assert not at.exception, [str(e.value)[:200] for e in at.exception]
    assert any("These limits assume adults." in c.value for c in at.caption)


def test_there_is_one_copy_of_each_sentence():
    with open(os.path.join(ROOT, "utils", "hard_limit_card.py"), encoding="utf-8") as fh:
        card_src = fh.read()
    for phrase in ("assume adults", "not a weighing", "not a physiological limit"):
        assert phrase not in card_src, phrase
