"""The unpenalized GLM gets a reference level for every categorical feature.

One-hot encoding kept every level, dropping one only for a two-level feature.
With an intercept, the columns of a three-level feature sum to the intercept
column, so the unpenalized GLM's design matrix was singular and its level
coefficients and odds ratios had no unique values.

An unpenalized linear model (the GLM, and the Huber GLM, whose default penalty
is 0) now drops one reference level per categorical feature: the first level in
sorted order, the level the encoder already dropped for a two-level feature and
the one R's treatment contrasts use. Penalized models keep every level. The
exported coefficient table names the reference ("smoke_former (vs current)").

R's numbers come from tests/r/glm_reference_level_reference.R (R 4.6.0).
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# coef(lm(y ~ x + sex + smoke)): (Intercept), x, sexM, smokeformer, smokenever
R_OLS = [0.93243351744730718, 0.77419150366713396, 2.5262526106181884,
         -0.62666743915435885, 1.4488789338505819]
# coef(glm(yb ~ x + sex + smoke, binomial, epsilon = 1e-12)), same order
R_LOGIT = [-1.3932274170767167, 0.38444013039377029, 0.40532858951418893,
           -1.7147997752063677, 1.5689541851784323]


def _data() -> pd.DataFrame:
    """The 36 rows of the R script, by the same integer arithmetic."""
    i = np.arange(36)
    x = ((i * 7) % 11) + 0.5 * ((i * 3) % 5)
    sex = np.where(i % 3 == 0, "F", "M")
    smoke = np.array(["current", "former", "never"])[((i * 5) % 7) % 3]
    noise = (((i * 13) % 9) - 4) / 3
    eff = pd.Series(smoke).map({"current": 0.0, "former": -1.2, "never": 0.7}).to_numpy()
    y = 1.5 + 0.8 * x + 2 * (sex == "M") + eff + noise
    eff_b = pd.Series(smoke).map({"current": 0.0, "former": -0.8, "never": 0.6}).to_numpy()
    z = 0.4 * x - 2 + 1.0 * (sex == "M") + eff_b + (((i * 11) % 13) - 6) / 2.5
    return pd.DataFrame({"x": x, "sex": sex, "smoke": smoke, "y": y,
                         "yb": (z > 0).astype(int)})


def _pipeline(model_key: str, scaling: str = "none"):
    from ml.pipeline import build_preprocessing_pipeline, onehot_drop_for
    return build_preprocessing_pipeline(["x"], ["sex", "smoke"], numeric_scaling=scaling,
                                        onehot_drop=onehot_drop_for(model_key))


def _dense(a):
    return a.toarray() if hasattr(a, "toarray") else np.asarray(a)


def test_only_unpenalized_linear_models_drop_a_reference_level():
    from ml.pipeline import onehot_drop_for
    assert onehot_drop_for("glm") == "first" and onehot_drop_for("huber") == "first"
    for penalized in ("ridge", "lasso", "elasticnet", "logreg", "rf", "xgb_reg"):
        assert onehot_drop_for(penalized) == "if_binary"


def test_the_design_was_singular_with_every_level_kept():
    """What the GLM was fitted on before: rank 5 for 6 columns."""
    from ml.pipeline import build_preprocessing_pipeline
    d = _data()
    pipe = build_preprocessing_pipeline(["x"], ["sex", "smoke"], numeric_scaling="none")
    X = np.column_stack([np.ones(len(d)), _dense(pipe.fit_transform(d))])
    assert (X.shape[1], np.linalg.matrix_rank(X)) == (6, 5)


def test_the_glm_design_has_full_rank_and_names_its_reference_levels():
    from ml.pipeline import (get_feature_names_after_transform, label_reference_levels,
                             reference_levels)
    d = _data()
    pipe = _pipeline("glm").fit(d)
    X = np.column_stack([np.ones(len(d)), _dense(pipe.transform(d))])
    assert np.linalg.matrix_rank(X) == X.shape[1] == 5
    names = get_feature_names_after_transform(pipe, ["x", "sex", "smoke"])
    assert names == ["x", "sex_M", "smoke_former", "smoke_never"]
    assert reference_levels(pipe) == {"sex": "F", "smoke": "current"}
    assert label_reference_levels(names, pipe) == [
        "x", "sex_M (vs F)", "smoke_former (vs current)", "smoke_never (vs current)"]


def test_ols_coefficients_match_r_lm_with_treatment_contrasts():
    from models.glm import GLMWrapper
    d = _data()
    pipe = _pipeline("glm")
    m = GLMWrapper(task_type="regression")
    m.fit(_dense(pipe.fit_transform(d)), d["y"].to_numpy())
    got = [float(m.model.intercept_)] + [float(c) for c in m.model.coef_]
    np.testing.assert_allclose(got, R_OLS, rtol=0, atol=1e-9)


def test_logistic_coefficients_match_r_glm_with_treatment_contrasts():
    from models.glm import GLMWrapper
    d = _data()
    pipe = _pipeline("glm")
    m = GLMWrapper(task_type="classification")
    m.fit(_dense(pipe.fit_transform(d)), d["yb"].to_numpy())
    assert m.fit_warnings == []
    got = [float(m.model.intercept_[0])] + [float(c) for c in m.model.coef_[0]]
    np.testing.assert_allclose(got, R_LOGIT, rtol=0, atol=1e-6)
    # Odds ratios, as a reader would compute them, now have unique values.
    np.testing.assert_allclose(np.exp(got[1:]), np.exp(R_LOGIT[1:]), rtol=1e-5)


def test_an_unseen_level_is_scored_as_the_reference():
    d = _data()
    pipe = _pipeline("glm").fit(d)
    new = d.head(1).copy()
    new["smoke"] = "occasional"
    with pytest.warns(UserWarning):
        row = _dense(pipe.transform(new))[0]
    assert list(row[2:]) == [0.0, 0.0]


def test_the_scale_note_says_the_indicators_are_contrasts():
    from ml.pipeline import coefficient_scale_note
    d = _data()
    assert "reference level" in coefficient_scale_note(_pipeline("glm").fit(d))
    assert "reference level" in coefficient_scale_note(_pipeline("ridge").fit(d)), (
        "the two-level sex has a dropped reference level for every model")


def test_the_export_labels_the_table_with_the_models_pipeline():
    with open(os.path.join(ROOT, "pages", "10_Report_Export.py"), encoding="utf-8") as fh:
        src = fh.read()
    fn = src[src.index("def extract_model_coefficients"):]
    fn = fn[:fn.index("\ndef ")]
    assert "label_reference_levels(" in fn
    call = src[src.index("coef_df = extract_model_coefficients("):][:300]
    assert "pipeline=_coef_pipe" in call


def test_the_preprocess_page_builds_the_glm_with_a_reference_level():
    """Driven: the Build Pipelines button gives the GLM a reference level, not ridge."""
    from streamlit.testing.v1 import AppTest
    from tests.integration.conftest import build_test_dataframe, inject_data_state

    at = AppTest.from_file(os.path.join(ROOT, "pages", "05_Preprocess.py"),
                           default_timeout=240)
    inject_data_state(at, build_test_dataframe())
    at.session_state["train_model_glm"] = True
    at.session_state["train_model_ridge"] = True
    at.run()
    assert not at.exception, [str(e.value)[:300] for e in at.exception]
    at.button(key="preprocess_build_button").click().run()
    from tests.integration.conftest import HARNESS_ONLY_EXCEPTIONS
    real = [str(e.value)[:300] for e in at.exception
            if not any(h in str(e.value) for h in HARNESS_ONLY_EXCEPTIONS)]
    assert not real, real

    def encoder(model_key):
        pre = at.session_state["preprocessing_pipelines_by_model"][model_key].named_steps["preprocessor"]
        return pre.named_transformers_["categorical"].named_steps["encoder"]

    assert encoder("glm").drop == "first"
    assert encoder("ridge").drop == "if_binary"
    notes = " ".join(at.session_state["preprocessing_config_by_model"]["glm"]["overrides"])
    assert "reference level per categorical feature (the first level in sorted order)" in notes
