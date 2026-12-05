"""Each TRIPOD+AI status says what the session holds, and no more (audit T1–T17).

An independent check of `ml/tripod_ai.py` against the published checklist and
real sessions found seventeen places where a status or its sentence did not
follow the session. Each is pinned here in both directions where there are two:
the session that should change the status changes it, and the session that
should not leaves it alone.

Sessions are built by the app's own code (`_build` in
`tests/test_the_reporting_checklist_is_tripod_ai.py`: the upload seal, the real
split engine `ml.splits.make_split` with its target trim and event encoding,
the provenance writers, the registry estimator, `open_test_set` and the
intervals and calibration after it). Pages 05 and 06 are run in AppTest to prove
that the records the checklist reads are written by the pages themselves.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from ml import tripod_ai as T  # noqa: E402
from tests.test_the_reporting_checklist_is_tripod_ai import (  # noqa: E402
    EVENT, _build, _row, _tracker)


@pytest.fixture(autouse=True, scope="module")
def _clean_session_state():
    import streamlit as st
    before = dict(st.session_state)
    yield
    st.session_state.clear()
    st.session_state.update(before)


@pytest.fixture(scope="module")
def plain():
    """A classification session with nothing unusual in it."""
    return _tracker(_build())


@pytest.fixture(scope="module")
def trimmed():
    """A regression session whose training rows lost the target's outer 10%."""
    return _tracker(_build("regression", trim=True))


# ── T1: the summary counts main sub-items, and only full ones fill the bar ───

def test_the_count_is_over_main_sub_items_and_counts_only_full_ones(plain):
    covered, helped = plain.get_progress()
    main = plain.summary(T.MAIN)
    assert covered == main[T.COVERED], "a partly sub-item counted as done"
    assert helped == main[T.COVERED] + main[T.PARTLY] + main[T.NOT_YET]
    assert helped + main[T.YOURS] == 52, "abstract rows leaked into the main count"
    assert covered < helped, "the bar would read as 100% with partly items in it"


def test_the_abstract_items_are_tallied_apart(plain):
    abstract = plain.summary(T.ABSTRACT)
    assert sum(abstract.values()) == 13
    assert abstract[T.COVERED] == 0
    assert abstract[T.PARTLY] == 7


def test_the_page_says_what_it_counts():
    page = open(os.path.join(ROOT, "pages", "10_Report_Export.py"), encoding="utf-8").read()
    assert "Main checklist, 52 sub-items." in page
    assert "Abstract, 13 items." in page
    assert "sub-items covered in full" in page
    assert "recorded its part of {done} of the {total} items" not in page


# ── T2: item 16 follows the session ──────────────────────────────────────────

def test_item_16_names_a_training_only_trim(trimmed):
    row = _row(trimmed, "training_vs_evaluation")
    assert row.status == T.PARTLY
    assert "defined the same way" not in row.from_app
    assert "target trim" in row.from_app and "sealed test rows were kept" in row.from_app
    assert "difference in eligibility" in row.from_app


def test_item_16_names_a_training_only_plausibility_filter():
    row = _row(_tracker(_build(rows_filtered=7, train=False)), "training_vs_evaluation")
    assert "plausibility filter" in row.from_app and "−7" in row.from_app
    assert "defined the same way" not in row.from_app


def test_item_16_without_either_says_the_definitions_match(plain):
    assert "defined the same way" in _row(plain, "training_vs_evaluation").from_app


def test_item_16_claims_no_shared_setting_after_a_grouped_split():
    row = _row(_tracker(_build(strategy_label="grouped", train=False)), "training_vs_evaluation")
    assert "setting, eligibility" not in row.from_app
    assert "groups in the test set differ" in row.from_app
    assert "setting" in row.you_add


# ── T3: item 12b's record is complete, and old records are only partly ───────

PREP_OPTIONS = {"unit_harmonization": True, "plausibility_gating": True,
                "plausibility_mode": "filter", "use_kmeans_features": True,
                "kmeans_n_clusters": 4, "kmeans_add_distances": True, "use_pca": True,
                "pca_n_components": 3, "pca_whiten": True}


def test_item_12b_records_every_option_the_pipeline_applied():
    row = _row(_tracker(_build(prep_options=PREP_OPTIONS, train=False)), "predictor_handling")
    for said in ("unit harmonization", "plausibility gating, training rows with a value "
                 "outside its hard limits removed", "k-means cluster features (k=4; distances)",
                 "PCA (3 components, whitened)"):
        assert said in row.from_app, (said, row.from_app)
    assert row.status == T.COVERED


def test_item_12b_lists_every_engineered_step_and_column():
    row = _row(_tracker(_build(engineered=True, train=False)), "predictor_handling")
    assert "Mathematical transforms: +1 features; Ratio features: +1 features" in row.from_app
    assert "log1p_bmi, bmi_div_age" in row.from_app
    assert row.status == T.COVERED


def test_item_12b_is_partly_when_the_engineered_columns_were_not_recorded():
    row = _row(_tracker(_build(engineered="old", train=False)), "predictor_handling")
    assert row.status == T.PARTLY
    assert "engineered columns' names" in row.you_add


def test_item_12b_is_partly_for_a_record_older_than_its_options():
    from utils.workflow_provenance import WorkflowProvenance
    state = _build(train=False)
    old = state["workflow_provenance"].to_dict()
    for key in ("records_every_option", "rows_filtered", "filter_test_rows_exempt"):
        old["preprocessing"].pop(key, None)
    state["workflow_provenance"] = WorkflowProvenance.from_dict(old)
    row = _row(_tracker(state), "predictor_handling")
    assert row.status == T.PARTLY
    assert "unit harmonization" in row.you_add


def test_page_05_writes_the_options_and_the_filtered_rows():
    """The writer, through the page: Build Pipelines with every option on."""
    from streamlit.testing.v1 import AppTest
    import streamlit as st
    from utils.session_state import DataConfig, set_data
    from utils.test_lockbox import ensure_lockbox
    from tests.integration.conftest import HARNESS_ONLY_EXCEPTIONS

    rng = np.random.default_rng(5)
    n = 300
    df = pd.DataFrame({"age": rng.integers(20, 80, n).astype(float),
                       "bmi": np.round(rng.normal(28, 5, n), 1),
                       "systolic_bp": np.round(rng.normal(125, 15, n), 0)})
    df.loc[df.index[:12], "bmi"] = 400.0          # outside any hard limit for BMI
    df["y"] = ((df["age"] - 50) * 0.05 + rng.normal(0, 1, n) > 0).astype(int)
    st.session_state.clear()
    set_data(df)
    st.session_state["task_mode"] = "prediction"
    st.session_state["data_config"] = DataConfig(target_col="y", feature_cols=["age", "bmi", "systolic_bp"],
                                                 task_type="classification")
    st.session_state["selected_features"] = ["age", "bmi", "systolic_bp"]
    ensure_lockbox(df, "y", "classification")
    st.session_state["train_model_logreg"] = True
    st.session_state["_coach_applied"] = True
    state = dict(st.session_state)
    st.session_state.clear()

    at = AppTest.from_file("pages/05_Preprocess.py", default_timeout=300)
    for k, v in state.items():
        at.session_state[k] = v
    at.run()
    from utils import replay as R
    at.radio(key="preprocess_config_mode").set_value(R.ADVANCED_MODE_LABEL).run()
    for key, value in (("unit_harmonization", True), ("plausibility_gating", True)):
        at.checkbox(key=f"preprocess_logreg_{key}").set_value(value).run()
    at.radio(key="preprocess_logreg_plausibility_mode").set_value("filter").run()
    at.checkbox(key="preprocess_logreg_use_kmeans").set_value(True).run()
    at.checkbox(key="preprocess_logreg_use_pca").set_value(True).run()
    at.checkbox(key="preprocess_logreg_pca_whiten").set_value(True).run()
    at.button(key="preprocess_build_button").click().run()
    real = [str(e.value)[:300] for e in at.exception
            if not any(p in str(e.value) for p in HARNESS_ONLY_EXCEPTIONS)]
    assert not real, real

    prep = at.session_state["workflow_provenance"].preprocessing
    cfg = prep.per_model["logreg"]
    assert prep.records_every_option is True
    assert cfg.unit_harmonization and cfg.plausibility_gating
    assert cfg.plausibility_mode == "filter"
    assert cfg.use_kmeans and cfg.kmeans_n_clusters == 5
    assert cfg.use_pca and cfg.pca_whiten
    assert prep.rows_filtered > 0, "the filter removed rows and the record did not count them"
    assert prep.filter_test_rows_exempt is True


def test_page_06_records_the_trim_it_applied():
    """The writer, through the page: Prepare Splits with the target trim on."""
    from streamlit.testing.v1 import AppTest
    from tests.integration.conftest import build_test_dataframe, inject_data_state
    from tests.integration.test_characterization_split import (
        _inject_pipeline, _prepare, _seal_lockbox)

    df = build_test_dataframe(n=200)
    at = AppTest.from_file("pages/06_Train_and_Compare.py", default_timeout=300)
    inject_data_state(at, df, target_col="glucose", task_type="regression")
    _inject_pipeline(at, df)
    rng = np.random.RandomState(42)
    _seal_lockbox(at, df, sorted(rng.choice(df.index.values, size=30, replace=False).tolist()))
    at.session_state["train_target_trim_enabled"] = True
    _prepare(at)
    split = at.session_state["workflow_provenance"].split
    assert split.target_trim_enabled is True
    assert split.n_trimmed > 0
    assert split.trim_test_rows_exempt is True
    row = _row(T.TRIPODTracker.from_session(dict(at.session_state.filtered_state)),
               "training_vs_evaluation")
    assert "target trim" in row.from_app


# ── T4: item 11 states every omission and is only partly when there are any ──

def test_item_11_with_a_trim_is_partly_and_counts_the_rows(trimmed):
    row = _row(trimmed, "missing_data")
    assert row.status == T.PARTLY
    assert "rows left out: the target trim" in row.from_app
    assert "Why the rows listed were left out" in row.you_add


def test_item_11_with_a_filter_is_partly():
    row = _row(_tracker(_build(rows_filtered=7, train=False)), "missing_data")
    assert row.status == T.PARTLY
    assert "the plausibility filter (a value outside its hard limits) (−7; training rows only" in row.from_app


def test_item_11_with_no_omission_is_covered(plain):
    row = _row(plain, "missing_data")
    assert row.status == T.COVERED and "rows left out" not in row.from_app


# ── T5: item 12a is partly, and says what the validation set did ─────────────

def test_item_12a_is_partly_and_leaves_sample_size_to_the_researcher(plain):
    row = _row(plain, "data_partitioning")
    assert row.status == T.PARTLY
    assert "comparing the models (cross-validation was off)" in row.from_app
    assert "sample size requirements" in row.you_add


def test_item_12a_names_tuning_on_the_validation_set_and_the_trim():
    row = _row(_tracker(_build("regression", trim=True, hyperopt=True, open_test=False)),
               "data_partitioning")
    assert "scoring the Optuna hyperparameter trials" in row.from_app
    assert "before training: the target trim" in row.from_app


# ── T6: class counts are the cohort's, with the partition ────────────────────

def test_items_8a_and_20a_count_the_whole_cohort_with_its_partition():
    state = _build(named_classes=True)
    state["flow_diagram"] = "graph TD"          # page 10 writes it; see the AppTest file
    tracker = _tracker(state)
    for key in ("outcome_defined", "participant_flow", "abs_outcome"):
        note = _row(tracker, key).from_app
        assert "observations in the analysis cohort:" in note, (key, note)
        assert f"event {EVENT}:" in note, (key, note)
    n = sum(len(state[k]) for k in ("y_train", "y_val", "y_test"))
    assert f"{n:,} observations in the analysis cohort" in _row(tracker, "outcome_defined").from_app


def test_without_the_split_arrays_the_counts_name_the_profiled_rows():
    state = _build(train=False)
    for key in ("y_train", "y_val", "y_test"):
        state.pop(key)
    note = _row(_tracker(state), "outcome_defined").from_app
    assert "non-test rows" in note and "analysis cohort" not in note


# ── T7: item 22 says what the exported objects cannot do ─────────────────────

def test_item_22_says_the_export_cannot_score_raw_inputs_after_feature_engineering():
    row = _row(_tracker(_build(engineered=True, open_test=False)), "full_model")
    assert row.status == T.PARTLY
    assert "cannot score raw inputs" in row.from_app
    assert "Feature Engineering recipe" in row.you_add


def test_item_22_without_feature_engineering_makes_no_such_claim(plain):
    row = _row(plain, "full_model")
    assert "cannot score raw inputs" not in row.from_app
    assert "intercept and the largest coefficients (10 rows)" in row.from_app


# ── T8: item 21 names the event and the external evaluation ──────────────────

def test_item_21_names_the_event_class():
    note = _row(_tracker(_build(named_classes=True, open_test=False)), "sample_counts").from_app
    assert f"outcome events ({EVENT}):" in note


def test_item_21_with_external_data_is_partly():
    row = _row(_tracker(_build(external=True)), "sample_counts")
    assert row.status == T.PARTLY
    assert "external evaluation data: 90 rows" in row.from_app
    assert "external evaluation data" in row.you_add


def test_item_21_without_external_data_is_covered(plain):
    assert _row(plain, "sample_counts").status == T.COVERED


# ── T9, T10: subgroups, prediction calculation, missing inputs in use ────────

def test_item_23a_points_to_the_subgroup_analysis(plain):
    assert "Subgroup Analysis" in _row(plain, "performance_ci").you_add


def test_item_12g_is_partly_after_an_external_evaluation_and_yours_otherwise(plain):
    row = _row(_tracker(_build(external=True)), "prediction_calculation")
    assert row.status == T.PARTLY and "fitted preprocessing pipelines" in row.from_app
    assert _row(plain, "prediction_calculation").status == T.YOURS


def test_item_27a_gives_the_pipelines_rule_for_a_missing_input(plain):
    row = _row(plain, "input_data_handling")
    assert row.status == T.PARTLY
    assert "a missing numeric value is replaced by the training-set median" in row.from_app
    empty = _row(_tracker({}), "input_data_handling")
    assert empty.status == T.YOURS


# ── T11: item 12c names the selection and the primary model ──────────────────

def test_item_12c_names_the_primary_model_and_widens_what_you_add(plain):
    row = _row(plain, "model_building")
    assert "primary model Logistic Regression" in row.from_app
    assert "outside the app" in row.you_add


# ── T12: one meaning of "training rows" ──────────────────────────────────────

def test_the_profile_counts_say_non_test_rows(plain):
    assert "non-test rows, training and validation together" in _row(plain, "sample_size").from_app
    assert "Training n=" in _row(plain, "data_partitioning").from_app


# ── T13: several files name the files ────────────────────────────────────────

def test_item_5a_with_combined_files_quotes_the_combine_step():
    from utils.table_ledger import Step
    state = _build(train=False)
    state["working_table_ledger"] = [Step(
        action="Combined 2 files", kind="combine", rows_before=240, rows_after=240,
        cols_before=8, cols_after=9,
        detail="Joined labs.csv to visits.csv on patient_id.")]
    assert "labs.csv to visits.csv" in _row(_tracker(state), "study_design").from_app


# ── T14, T15: what the diagram and the EDA Table 1 do not show ───────────────

def test_item_20a_names_exclusions_the_diagram_does_not_show():
    state = _build("regression", trim=True)
    state["flow_diagram"] = "graph TD"
    row = _row(_tracker(state), "participant_flow")
    assert "does not show the rows removed by the target trim" in row.you_add


def test_item_20a_without_unshown_exclusions_adds_no_such_sentence(plain):
    state = dict(_build())
    state["flow_diagram"] = "graph TD"
    assert "does not show" not in _row(_tracker(state), "participant_flow").you_add


def test_item_20b_eda_table_says_it_covers_the_non_test_rows():
    state = _build(train=False)
    state["table1_df"] = pd.DataFrame({"Variable": ["age"], "Overall": ["50 (10)"]})
    assert "non-test rows only" in _row(_tracker(state), "table1").from_app


# ── T16: paraphrases follow the published wording ────────────────────────────

def test_the_drifted_paraphrases_are_restored():
    items = T.ITEMS_BY_KEY
    assert "secondary care" in items["setting"].text
    assert "key elements" in items["setting"].text
    assert "separately for development and for evaluation" in items["study_design"].text
    assert "considering any sample size requirements" in items["data_partitioning"].text
    for key in ("input_data_handling", "user_interaction", "next_steps"):
        assert items[key].topic == "Usability of the model in the context of current care"


# ── T17: item 13 speaks for this app only ────────────────────────────────────

def test_item_13_says_in_this_app(plain):
    assert _row(plain, "class_imbalance").from_app == "No class-imbalance method was used in this app."
