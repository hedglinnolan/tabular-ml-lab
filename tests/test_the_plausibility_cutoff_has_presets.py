"""The share of out-of-band values that flags a column is one setting with three presets.

A reader asked how the plausibility cutoff works. It was `out_rate > 0.05`
typed three times (`ml/eda_actions.py`, `ml/eda_recommender.py`,
`ml/dataset_profile.py`), with no way to change it and nothing that said why
5%. The band it applies to is the reference's 1st-to-99th percentile, so about
2% of values fall outside it in the reference population by design, and a
clinical cohort can exceed that legitimately.

Every expected flag below comes from construction: a column of 200 values with
k of them placed outside the band has an out-of-band share of exactly k/200.
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

N = 200
# Columns named for reference variables, each with a known share outside the
# improbability band (glucose 70-200 mg/dL, bmi 15-50 kg/m², cholesterol 2-10 mmol/L).
OUT_SHARE = {"glucose": 8 / N, "bmi": 14 / N, "cholesterol": 10 / N}   # 4%, 7%, exactly 5%

# preset -> the columns it must flag, read off the shares above.
EXPECTED = {
    "Sensitive": {"glucose", "bmi", "cholesterol"},   # 4%, 7%, 5% all > 3%
    "Standard": {"bmi"},                              # only 7% > 5%; 5% is not above 5%
    "Lenient": set(),                                 # nothing above 10%
}


def _frame() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    glucose = np.full(N, 100.0)
    glucose[:8] = 300.0
    bmi = np.full(N, 25.0)
    bmi[:14] = 60.0
    chol = np.full(N, 5.0)
    chol[:10] = 12.0
    df = pd.DataFrame({
        "glucose": glucose,
        "bmi": bmi,
        "cholesterol": chol,
        "y": rng.normal(size=N),
    })
    for col, share in OUT_SHARE.items():
        assert abs(((df[col] < {"glucose": 70, "bmi": 15, "cholesterol": 2}[col])
                    | (df[col] > {"glucose": 200, "bmi": 50, "cholesterol": 10}[col])).mean()
                   - share) < 1e-12
    return df


def _flagged(flags):
    return {str(f).split(":")[0] for f in flags}


def _signals(df, preset=None):
    from ml.eda_recommender import compute_dataset_signals
    kw = {} if preset is None else {"plausibility_preset": preset}
    return compute_dataset_signals(df, "y", "regression", "cross_sectional", None, **kw)


def _from_recommender(df, preset):
    return _flagged(_signals(df, preset).physio_plausibility_flags)


def _from_profile(df, preset):
    from ml.dataset_profile import compute_dataset_profile
    kw = {} if preset is None else {"plausibility_preset": preset}
    profile = compute_dataset_profile(df, "y", ["glucose", "bmi", "cholesterol"],
                                      "regression", **kw)
    return _flagged(profile.physio_plausibility_flags)


def _from_action(df, preset):
    from ml.eda_actions import plausibility_check
    from ml.physiology_reference import PLAUSIBILITY_PRESET_KEY
    # Signals at the most lenient setting add no flags of their own, so the
    # warnings below are the action's own comparison.
    signals = _signals(df, "Lenient")
    session = {} if preset is None else {PLAUSIBILITY_PRESET_KEY: preset}
    result = plausibility_check(df, "y", ["glucose", "bmi", "cholesterol"], signals, session)
    return _flagged(result["warnings"])


SITES = {"eda_actions": _from_action, "eda_recommender": _from_recommender,
         "dataset_profile": _from_profile}


def test_the_presets_are_the_three_named_settings():
    from ml.physiology_reference import (DEFAULT_PLAUSIBILITY_PRESET,
                                         PLAUSIBILITY_PRESETS)
    assert PLAUSIBILITY_PRESETS == {"Sensitive": 0.03, "Standard": 0.05, "Lenient": 0.10}
    assert DEFAULT_PLAUSIBILITY_PRESET == "Standard"


@pytest.mark.parametrize("site", sorted(SITES))
@pytest.mark.parametrize("preset", sorted(EXPECTED))
def test_each_site_flags_by_the_chosen_preset(site, preset):
    assert SITES[site](_frame(), preset) == EXPECTED[preset]


@pytest.mark.parametrize("site", sorted(SITES))
def test_with_no_preset_named_the_behavior_is_the_old_five_percent(site):
    """The default is Standard, so a caller that names nothing is unchanged."""
    assert SITES[site](_frame(), None) == EXPECTED["Standard"]


def test_an_unknown_preset_is_refused_rather_than_guessed():
    from ml.physiology_reference import plausibility_flag_share
    with pytest.raises(ValueError):
        plausibility_flag_share("Strict")


def test_the_words_on_screen_are_read_from_the_constants(monkeypatch):
    """Change a constant and the sentence changes: nothing is retyped."""
    from ml import physiology_reference as pr
    help_text = pr.plausibility_preset_help()
    for name, share in pr.PLAUSIBILITY_PRESETS.items():
        assert f"{share:.0%}" in pr.plausibility_preset_label(name)
    assert "98%" in help_text and "2%" in help_text
    assert "do not change" in help_text

    monkeypatch.setitem(pr.PLAUSIBILITY_PRESETS, "Sensitive", 0.04)
    assert "4%" in pr.plausibility_preset_label("Sensitive")
    assert "4%" in pr.plausibility_preset_help()


def test_the_choice_reaches_the_decision_log_and_the_report():
    from ml.eda_actions import plausibility_check
    from ml.physiology_reference import PLAUSIBILITY_PRESET_KEY
    from ml.publication import _summarize_audit_details

    df = _frame()
    result = plausibility_check(df, "y", ["glucose", "bmi", "cholesterol"],
                                _signals(df, "Sensitive"),
                                {PLAUSIBILITY_PRESET_KEY: "Sensitive"})
    details = result["log_details"]
    assert details == {"plausibility_preset": "Sensitive (flag a column above 3%)"}

    # The report's decision appendix renders these details.
    summary = _summarize_audit_details(
        {"analysis": "plausibility_check", "refused": False, **details})
    assert "Sensitive (flag a column above 3%)" in summary

    # The finding filed to the ledger carries the setting into the manuscript.
    insight = next(i for i in result["insights"] if i.id == "eda_plausibility_out_of_range")
    assert insight.metadata["plausibility_preset"] == "Sensitive"
    assert insight.metadata["plausibility_flag_share"] == 0.03
    assert "more than 3%" in insight.manuscript_text
