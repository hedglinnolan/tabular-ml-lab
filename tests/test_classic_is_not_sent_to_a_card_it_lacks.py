"""The outlier advice sends a Classic user to controls Classic has.

`ml/eda_recommender.outlier_tier_advice` told Classic users to "repair them on
the plausibility card", a Guided (TurboTab) feature Classic does not have, and
called every limit "the published plausibility band" although some are
conventions. In Classic it now names the Upload & Audit card, which lists the
rows, and the Preprocess option, and says which limits are cited. The Guided
door keeps its own sentence: its card exists, and `turbotab/` tests pin it.
"""
from __future__ import annotations

import pathlib

from ml.eda_recommender import outlier_tier_advice
from ml.hard_limits import limits_provenance
from ml.physiology_reference import (DEFAULT_NHANES_REFERENCE,
                                     get_impossibility_band)

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _reading(var, n_imp):
    return {"physio_read": "matched", "physio_variable": var,
            "impossible_count": n_imp, "impossible_rate": 0.01,
            "impossibility_band": get_impossibility_band(DEFAULT_NHANES_REFERENCE, var)}


def _all_text(advice):
    return " ".join(advice.values())


def test_classic_names_upload_and_audit_and_not_the_card():
    said = _all_text(outlier_tier_advice(0.08, _reading("bp_sys", 4), door="classic"))
    assert "plausibility card" not in said
    assert "Upload & Audit" in said
    assert "Preprocess" in said
    assert "suspected entry errors" in said


def test_classic_says_the_preprocess_option_does_not_reach_the_outcome():
    """The filter gates the predictors only; the advice is about the outcome."""
    said = _all_text(outlier_tier_advice(0.08, _reading("bp_sys", 4), door="classic"))
    assert "not to the outcome" in said


def test_the_guided_door_keeps_its_card():
    said = _all_text(outlier_tier_advice(0.08, _reading("bp_sys", 4)))
    assert "repair them on the plausibility card" in said


def test_no_door_calls_every_limit_published():
    for door in ("classic", "guided"):
        for n in (4, 0):
            said = _all_text(outlier_tier_advice(0.08, _reading("glucose", n), door=door))
            assert "published" not in said, (door, n, said)
        unknown = _all_text(outlier_tier_advice(
            0.08, {"physio_read": "unrecognized", "physio_variable": None}, door=door))
        assert "published" not in unknown, unknown


def test_the_provenance_says_which_limits_are_cited():
    assert limits_provenance("hba1c") == "both limits cited"
    assert limits_provenance("glucose") == "the floor a convention, the ceiling cited"
    assert limits_provenance("bmi") == "both limits conventions"
    assert limits_provenance("no_such_variable") == "no source recorded"


def test_the_advice_states_the_provenance_beside_the_limits():
    said = _all_text(outlier_tier_advice(0.08, _reading("glucose", 3), door="classic"))
    floor, ceiling, unit = get_impossibility_band(DEFAULT_NHANES_REFERENCE, "glucose")
    assert (f"{floor:g}–{ceiling:g} {unit}, the hard limits for glucose "
            f"(the floor a convention, the ceiling cited)") in said, said


def test_the_eda_page_asks_for_the_classic_sentence():
    page = (ROOT / "pages" / "02_EDA.py").read_text(encoding="utf-8")
    assert 'recommend_eda(signals, door="classic")' in page


# ── the Model Coach on Preprocess, which Classic does render ───────────────

def _target_profile(var, n_imp):
    from types import SimpleNamespace
    return SimpleNamespace(outlier_rate=0.08, physio_read="matched",
                           impossible_count=n_imp, physio_variable=var,
                           name=var,
                           impossibility_band=get_impossibility_band(
                               DEFAULT_NHANES_REFERENCE, var))


def test_the_classic_coach_names_upload_and_audit_and_not_the_card():
    from ml.model_coach import _huber_why
    said = _huber_why(_target_profile("bp_sys", 4), "classic")
    assert "plausibility card" not in said
    assert "Upload & Audit" in said and "not to the outcome" in said
    assert "published" not in said


def test_the_guided_coach_keeps_its_card_and_drops_published():
    from ml.model_coach import _huber_why
    said = _huber_why(_target_profile("bp_sys", 4))
    assert "repair them on the plausibility card" in said
    for n in (4, 0):
        assert "published" not in _huber_why(_target_profile("bp_sys", n)), n


def test_the_preprocess_page_asks_the_coach_for_the_classic_sentence():
    page = (ROOT / "pages" / "05_Preprocess.py").read_text(encoding="utf-8")
    assert 'select_top_picks(\n            _profile, probe=_probe_result, door="classic")' in page
