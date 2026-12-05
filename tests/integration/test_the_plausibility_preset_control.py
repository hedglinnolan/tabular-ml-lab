"""The EDA page offers the plausibility presets beside the check, and keeps the choice.

Unit tests in `tests/test_the_plausibility_cutoff_has_presets.py` pin what each
preset flags. This pins the control: three options, Standard selected when
nothing was chosen, the hover text that explains the band, and a choice that is
written to the key no widget owns (so it survives a page switch and a save).
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from streamlit.testing.v1 import AppTest
from tests.integration.conftest import build_test_dataframe, inject_data_state


def _radio(at, key):
    return next((r for r in at.radio if getattr(r, "key", None) == key), None)


def test_the_page_offers_three_presets_and_keeps_the_choice():
    from ml.physiology_reference import (PLAUSIBILITY_PRESETS, PLAUSIBILITY_PRESET_KEY,
                                         plausibility_preset_help, plausibility_preset_label)

    at = AppTest.from_file("pages/02_EDA.py", default_timeout=180)
    inject_data_state(at, build_test_dataframe())   # glucose, bmi, cholesterol match the reference
    at.run()
    if at.exception:
        pytest.fail("EDA raised: " + "; ".join(str(e.value)[:300] for e in at.exception))

    radio = _radio(at, "plausibility_preset_choice")
    assert radio is not None, "the plausibility preset control is missing"
    assert list(radio.options) == [plausibility_preset_label(n) for n in PLAUSIBILITY_PRESETS]
    assert radio.value == "Standard"
    assert radio.help == plausibility_preset_help()
    assert at.session_state[PLAUSIBILITY_PRESET_KEY] == "Standard"

    radio.set_value("Lenient").run()
    assert not at.exception
    assert at.session_state[PLAUSIBILITY_PRESET_KEY] == "Lenient"
    assert _radio(at, "plausibility_preset_choice").value == "Lenient"
