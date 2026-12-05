"""The exported coefficient table says what it is and what scale it is on.

1. It is a description of the fitted model, with no standard errors or
   p-values, because the predictors and the model were chosen from the same
   data, so classical intervals would be too narrow.
2. The note used to say "Coefficients are on the scale of standardized
   features" for every model. It now reads the model's own fitted pipeline:
   standardized only when a StandardScaler ran, and the scale that applies
   otherwise. One-hot indicator columns are never scaled, so they are named
   separately.
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def _fitted(scaling, categorical=True, **kw):
    from ml.pipeline import build_preprocessing_pipeline

    rng = np.random.RandomState(0)
    df = pd.DataFrame({"age": rng.normal(50, 10, 60), "bmi": rng.normal(27, 4, 60),
                       "sex": rng.choice(["F", "M"], 60)})
    pipe = build_preprocessing_pipeline(["age", "bmi"], ["sex"] if categorical else [],
                                        numeric_scaling=scaling, **kw)
    return pipe.fit(df)


def test_standard_scaling_says_standardized():
    from ml.pipeline import coefficient_scale_note
    note = coefficient_scale_note(_fitted("standard"))
    assert "standardized" in note and "one standard deviation" in note
    assert "One-hot indicator columns are 0/1" in note


def test_no_scaling_does_not_say_standardized():
    from ml.pipeline import coefficient_scale_note
    note = coefficient_scale_note(_fitted("none"))
    assert "standardized" not in note
    assert "not scaled" in note and "one unit" in note


def test_robust_and_minmax_name_their_scale():
    from ml.pipeline import coefficient_scale_note
    assert "interquartile range" in coefficient_scale_note(_fitted("robust", categorical=False))
    assert "0–1" in coefficient_scale_note(_fitted("minmax", categorical=False))
    assert "One-hot" not in coefficient_scale_note(_fitted("robust", categorical=False))


def test_a_log_transform_is_named():
    from ml.pipeline import coefficient_scale_note
    note = coefficient_scale_note(_fitted("standard", numeric_power_transform="log1p"))
    assert "log" in note


def test_an_unrecorded_pipeline_states_no_scale():
    from ml.pipeline import coefficient_scale_note
    note = coefficient_scale_note(None)
    assert "not recorded" in note and "standardized" not in note


def test_the_export_labels_the_table_and_reads_the_models_pipeline():
    with open(os.path.join(ROOT, "pages", "10_Report_Export.py"), encoding="utf-8") as fh:
        src = fh.read()
    assert "Coefficients are on the scale of standardized features" not in src
    block = src[src.index("**Model Coefficients"):][:2500]
    assert "description of the fitted model" in block
    assert "no standard errors" in block and "too narrow" in block
    assert "import coefficient_scale_note" in block
    assert "fitted_preprocessing_pipelines" in block
