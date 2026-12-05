"""Smart Defaults leave tree models unscaled, and the GLM's scale note matches its scaler.

The Preprocess page promises "tree models → minimal preprocessing" under Smart
Defaults, but every model the recipe table did not require a scaler for fell
back to the data's choice (robust scaling when the EDA found outliers, standard
otherwise), trees included. Rescaling a column cannot move a tree's split, so
it changed no prediction, but the pipeline did not do what the page said.
Trees now get no scaling; linear models keep theirs.

For the GLM, the scaler sets the units of its coefficients. Under robust
scaling (median removed, divided by the interquartile range) a coefficient is
per interquartile range of the predictor, not per standard deviation; the
test fits the GLM both ways and checks the coefficient and the note agree.
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def test_tree_models_get_no_scaling_and_the_rest_keep_the_datas_choice():
    from ml.model_registry import get_registry
    from ml.pipeline import TREE_MODEL_GROUPS, smart_default_scaling
    reg = get_registry()
    trees = [k for k, s in reg.items() if s.group in TREE_MODEL_GROUPS]
    assert {"rf", "extratrees_reg", "histgb_clf"} <= set(trees)
    for k in trees:
        assert smart_default_scaling(k, "robust", reg) == "none", k
    for k in ("glm", "huber", "gaussian_nb", "ridge"):
        assert smart_default_scaling(k, "robust", reg) == "robust", k


def test_the_preprocess_page_builds_trees_unscaled_and_linear_models_scaled():
    """Driven through Smart Defaults on the Preprocess page."""
    from streamlit.testing.v1 import AppTest
    from tests.integration.conftest import (HARNESS_ONLY_EXCEPTIONS, build_test_dataframe,
                                            inject_data_state)

    at = AppTest.from_file(os.path.join(ROOT, "pages", "05_Preprocess.py"), default_timeout=240)
    inject_data_state(at, build_test_dataframe())
    for k in ("rf", "histgb_reg", "glm", "ridge"):
        at.session_state[f"train_model_{k}"] = True
    at.run()
    assert not at.exception, [str(e.value)[:300] for e in at.exception]
    scaling = {k: at.session_state[f"preprocess_{k}_numeric_scaling"]
               for k in ("rf", "histgb_reg", "glm", "ridge")}
    assert scaling["rf"] == "none" and scaling["histgb_reg"] == "none", scaling
    assert scaling["glm"] in ("robust", "standard") and scaling["ridge"] == "standard", scaling
    text = " ".join(m.value for m in at.markdown)
    assert "**none** for tree models" in text

    at.button(key="preprocess_build_button").click().run()
    real = [str(e.value)[:300] for e in at.exception
            if not any(h in str(e.value) for h in HARNESS_ONLY_EXCEPTIONS)]
    assert not real, real

    def scaler(k):
        pre = at.session_state["preprocessing_pipelines_by_model"][k].named_steps["preprocessor"]
        return pre.named_transformers_["numeric"].named_steps.get("scaler")

    assert scaler("rf") is None and scaler("histgb_reg") is None
    assert scaler("glm") is not None and scaler("ridge") is not None


def _glm_coef(scaling):
    from ml.pipeline import build_preprocessing_pipeline
    from models.glm import GLMWrapper
    rng = np.random.RandomState(7)
    x = np.concatenate([rng.gamma(2.0, 3.0, 95), [60.0, 75.0, 80.0, 90.0, 120.0]])
    df = pd.DataFrame({"x": x})
    y = 4.0 + 0.25 * x + rng.normal(0, 1, len(x))
    pipe = build_preprocessing_pipeline(["x"], [], numeric_scaling=scaling).fit(df)
    m = GLMWrapper(task_type="regression")
    m.fit(pipe.transform(df), y)
    return float(m.model.coef_[0]), pipe, x


def test_under_robust_scaling_a_glm_coefficient_is_per_interquartile_range():
    from ml.pipeline import coefficient_scale_note
    raw, _, x = _glm_coef("none")
    robust, pipe, _ = _glm_coef("robust")
    q1, q3 = np.percentile(x, [25, 75])        # R's quantile(type = 7)
    assert robust == pytest.approx(raw * (q3 - q1), rel=1e-10)
    assert robust != pytest.approx(raw * np.std(x, ddof=1), rel=1e-3)
    note = coefficient_scale_note(pipe)
    assert "per one interquartile range" in note and "standard deviation" not in note


def test_under_standard_scaling_a_glm_coefficient_is_per_standard_deviation():
    from ml.pipeline import coefficient_scale_note
    raw, _, x = _glm_coef("none")
    std, pipe, _ = _glm_coef("standard")
    # StandardScaler divides by the SD with denominator n, as the note's
    # "(mean 0, SD 1 in the training rows)" describes.
    assert std == pytest.approx(raw * np.std(x, ddof=0), rel=1e-10)
    assert "per one standard deviation" in coefficient_scale_note(pipe)


def test_the_theory_reference_says_trees_are_left_unscaled():
    from tests.test_the_theory_reference_says_what_the_code_does import _chapter
    mf = _chapter("render_model_families")
    pp = _chapter("render_preprocessing")
    assert "Smart Defaults on the Preprocess page still scale them" not in mf
    assert "Smart Defaults on the Preprocess page leave them unscaled" in mf
    assert "Every other model (the trees, the GLM" not in pp
    assert "Tree models get no scaling." in pp
    assert "per interquartile range under robust scaling" in pp
