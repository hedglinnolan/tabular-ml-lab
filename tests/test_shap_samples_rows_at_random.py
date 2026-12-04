"""SHAP's background and explained rows are a seeded random sample, not the first rows.

The page took `X[:n_background]` and `X[:n_eval]`, so a test set stored in
any order (by date, by site, by outcome after a sort) handed SHAP its first
block. The rows are now drawn with the session's seed, in random order, so
any prefix the row guard or the Kernel cap later keeps is itself random.
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def test_the_sample_is_seeded_random_and_not_the_first_rows():
    from ml.regime import shap_row_sample

    bg, ev = shap_row_sample(1000, 100, 200, seed=42)
    assert len(bg) == 100 and len(ev) == 200
    assert len(set(bg)) == 100 and len(set(ev)) == 200
    assert not np.array_equal(np.sort(ev), np.arange(200))
    # spread over the whole frame, not a block at its head
    assert ev.max() > 900 and ev.min() < 100
    # reproducible for a seed, different for another
    bg2, ev2 = shap_row_sample(1000, 100, 200, seed=42)
    assert np.array_equal(bg, bg2) and np.array_equal(ev, ev2)
    assert not np.array_equal(ev, shap_row_sample(1000, 100, 200, seed=7)[1])


def test_a_prefix_of_the_sample_is_still_random():
    """The row guard and the Kernel cap keep a prefix; it must not be the earliest rows."""
    from ml.regime import shap_row_sample

    _, ev = shap_row_sample(1000, 100, 200, seed=42)
    assert not np.all(np.diff(ev[:50]) > 0), "draws are sorted, so a prefix is the earliest rows"


def test_small_frames_use_every_row():
    from ml.regime import shap_row_sample

    bg, ev = shap_row_sample(30, 100, 200, seed=1)
    assert sorted(bg) == list(range(30)) and sorted(ev) == list(range(30))


def test_the_page_draws_with_the_helper_and_the_session_seed():
    with open(os.path.join(ROOT, "pages", "07_Explainability.py"), encoding="utf-8") as fh:
        src = fh.read()
    assert "[:min(shap_background," not in src and "[:min(shap_eval_size," not in src
    assert "shap_row_sample(" in src
    assert "st.session_state.get('random_seed', 42)" in src[src.index("shap_row_sample("):][:400]


def test_the_methods_sentence_says_the_rows_were_a_random_sample(monkeypatch):
    import ml.publication as pub

    monkeypatch.setattr(pub, "generate_methods_from_log", lambda: {
        "Explainability": [{"details": {"models": ["rf"],
                                        "models_by_analysis": {"shap": ["rf"]},
                                        "shap_n_eval_rows": [200]}}]})
    text = pub.generate_methods_section(
        data_config={"feature_cols": ["a"], "target_col": "y"},
        preprocessing_config={}, model_configs={"rf": {}}, split_config={},
        n_total=1000, n_train=700, n_val=0, n_test=300,
        feature_names=["a"], target_name="y", task_type="regression",
        metrics_used=["RMSE"], explainability_methods=["shap"],
        selected_model_results={"rf": {"metrics": {"RMSE": 1.0}}},
    )
    assert "a random sample of 200 of the 300 test observations" in text, text[-900:]
