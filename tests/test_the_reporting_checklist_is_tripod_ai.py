"""The reporting checklist is TRIPOD+AI, and every tick rests on a real record.

TRIPOD+AI (Collins et al., BMJ 2024;385:e078378) replaced the 2015 TRIPOD
checklist the Report Export page used to track. `ml/tripod_ai.py` holds the
items, who supplies each one, and the record behind every tick.

Three kinds of test:

1. The item list matches the published checklist: every sub-item, in order,
   with its official number and its development/evaluation designation.
2. Every record the mapping names is real: the session key is written by the
   file the mapping names, the workflow-record field exists and is written by
   its `record_<section>` call, the decision-log predicate exists, the output
   function exists.
3. Each item's status, both ways, from sessions built by the app's own code:
   the upload, split, preprocessing and training writers, the real model
   registry, `utils.paper_marks.open_test_set` and the intervals and
   calibration that `utils.train_results_ui._after_opening` computes; and
   page 10 itself, run in AppTest, for the records only that page writes
   (Table 1, the LaTeX abstract, the flow diagram). With the record, the item
   is covered or partly covered; without it, it is not.
"""
from __future__ import annotations

import dataclasses
import importlib
import os
import re
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from ml import tripod_ai as T  # noqa: E402


def _src(rel: str) -> str:
    with open(os.path.join(ROOT, rel), encoding="utf-8") as fh:
        return fh.read()


# ── 1. the published checklist ───────────────────────────────────────────────

#: Table 2 of the BMJ article and the official checklist (version 11 January
#: 2024): item number and development (D) / evaluation (E) designation.
OFFICIAL_MAIN = [
    ("1", "D;E"), ("2", "D;E"), ("3a", "D;E"), ("3b", "D;E"), ("3c", "D;E"),
    ("4", "D;E"), ("5a", "D;E"), ("5b", "D;E"), ("6a", "D;E"), ("6b", "D;E"),
    ("6c", "D;E"), ("7", "D;E"), ("8a", "D;E"), ("8b", "D;E"), ("8c", "D;E"),
    ("9a", "D"), ("9b", "D;E"), ("9c", "D;E"), ("10", "D;E"), ("11", "D;E"),
    ("12a", "D"), ("12b", "D"), ("12c", "D"), ("12d", "D;E"), ("12e", "D;E"),
    ("12f", "E"), ("12g", "E"), ("13", "D;E"), ("14", "D;E"), ("15", "D"),
    ("16", "D;E"), ("17", "D;E"), ("18a", "D;E"), ("18b", "D;E"), ("18c", "D;E"),
    ("18d", "D;E"), ("18e", "D;E"), ("18f", "D;E"), ("19", "D;E"), ("20a", "D;E"),
    ("20b", "D;E"), ("20c", "E"), ("21", "D;E"), ("22", "D"), ("23a", "D;E"),
    ("23b", "D;E"), ("24", "E"), ("25", "D;E"), ("26", "D;E"), ("27a", "D"),
    ("27b", "D"), ("27c", "D;E"),
]

#: Items the app cannot know. Each stays the researcher's whatever the session.
RESEARCHER_ONLY = {
    "1", "3a", "3b", "3c", "4", "5b", "6a", "6c", "8b", "8c", "9c", "12d", "12f",
    "14", "17", "18a", "18b", "18c", "18d", "18e", "18f", "19", "20c",
    "23b", "24", "25", "27b", "27c",
}


def test_the_main_checklist_is_the_published_one():
    main = [(i.id, i.applies) for i in T.ITEMS if i.checklist == T.MAIN]
    assert main == OFFICIAL_MAIN
    assert len(main) == 52
    assert len({re.match(r"\d+", i).group() for i, _ in main}) == 27


def test_the_abstract_checklist_is_the_published_one():
    abstract = [i for i in T.ITEMS if i.checklist == T.ABSTRACT]
    assert [i.id for i in abstract] == [str(n) for n in range(1, 14)]
    assert [i.section for i in abstract] == [
        "Title", "Background", "Objectives", "Methods", "Methods", "Methods",
        "Methods", "Methods", "Results", "Results", "Results", "Discussion",
        "Registration"]


def test_keys_are_unique_and_the_2015_keys_survive_for_saved_sessions():
    keys = [i.key for i in T.ITEMS]
    assert len(keys) == len(set(keys)) == 65
    # Decision-log entries saved by earlier versions carry these keys.
    for k in ("missing_data", "full_model", "model_building", "predictor_handling",
              "sample_size", "study_design", "predictors_defined", "outcome_defined"):
        assert k in T.ITEMS_BY_KEY, k


def test_the_items_the_app_cannot_know_are_the_researchers():
    for item in T.ITEMS:
        if item.checklist == T.MAIN and item.id in RESEARCHER_ONLY:
            assert item.owner == T.RESEARCHER, item.id
            assert item.key not in T.EVIDENCE, item.id
    # Funding, ethics, data sharing and patient involvement, by name.
    for key in ("funding", "ethics", "data_sharing", "patient_involvement"):
        assert T.ITEMS_BY_KEY[key].owner == T.RESEARCHER


def test_only_the_two_items_the_app_can_record_in_full_are_the_apps():
    """12a joined the shared items: its sample-size consideration is the researcher's."""
    assert {i.id for i in T.ITEMS if i.owner == T.APP} == {"11", "12b"}


def test_every_item_the_app_helps_with_has_a_mapping_and_no_other_does():
    helped = {i.key for i in T.ITEMS if i.owner != T.RESEARCHER}
    assert helped == set(T.EVIDENCE)


def test_the_source_is_cited_and_the_wording_is_american():
    assert "BMJ 2024;385:e078378" in T.SOURCE_CITATION
    assert T.SOURCE_DOI_URL.endswith("10.1136/bmj-2023-078378")
    text = " ".join(i.text for i in T.ITEMS)
    # Spelled in pieces so the repository's own spelling gate does not flag this list.
    for british in ("standard" + "is", "summar" + "is", "general" + "isab",
                    "random" + "is", "cent" + "re"):
        assert british not in text, british


# ── 2. every record the mapping names is real ────────────────────────────────

_PROVENANCE_WRITER = {
    "upload": "record_upload(", "split": "record_split(", "training": "record_training(",
    "preprocessing": "record_preprocessing(",
    "feature_engineering": "record_feature_engineering(",
    "feature_selection": "record_feature_selection(",
    "external_validation": "record_external_validation(",
}


def _all_records():
    for key, ev in T.EVIDENCE.items():
        for rec in ev.records:
            yield key, rec


@pytest.mark.parametrize("key,rec", list(_all_records()),
                         ids=[f"{k}:{r.kind}:{r.name}" for k, r in _all_records()])
def test_each_mapped_record_is_real(key, rec):
    assert os.path.exists(os.path.join(ROOT, rec.producer)), rec.producer
    producer = _src(rec.producer)
    if rec.kind == "session":
        named = re.search(r"""["']%s["']|session_state\.%s\b""" % (rec.name, rec.name),
                          producer)
        assert named, f"{rec.producer} never names the session key {rec.name!r}"
        assert re.search(r"session_state", producer), rec.producer
    elif rec.kind == "provenance":
        from utils import workflow_provenance as wp
        section, fld = rec.name.split(".")
        section_type = {f.name: f for f in dataclasses.fields(wp.WorkflowProvenance)}[section]
        cls_name = re.search(r"Optional\[(\w+)\]", str(section_type.type)).group(1)
        cls = getattr(wp, cls_name)
        assert fld in {f.name for f in dataclasses.fields(cls)}, rec.name
        assert _PROVENANCE_WRITER[section] in producer, (
            f"{rec.producer} does not call {_PROVENANCE_WRITER[section]}")
    elif rec.kind == "decision_log":
        from utils.insight_ledger import TRIPOD_EVIDENCE
        assert rec.name in TRIPOD_EVIDENCE
        assert rec.name in T.DECISION_LOG_KEYS
    elif rec.kind == "output":
        target, name = rec.name.split(":")
        if target.endswith(".py"):
            assert f"def {name}(" in _src(target)
        else:
            obj = importlib.import_module(target)
            for part in name.split("."):
                obj = getattr(obj, part)
            assert callable(obj)
    else:
        pytest.fail(f"unknown record kind {rec.kind}")


def test_every_mapping_says_what_the_researcher_adds_unless_the_app_has_it_all():
    for key, ev in T.EVIDENCE.items():
        item = T.ITEMS_BY_KEY[key]
        assert ev.app_part, key
        if item.owner == T.SHARED:
            assert ev.you_add, key
        else:
            assert ev.you_add == "", key


# ── 3. sessions built by the app's own code ──────────────────────────────────

TARGET_CLS, TARGET_REG = "target_class", "glucose"


EVENT = "high glucose"


def _frame(task: str, missing: bool, named_classes: bool = False) -> pd.DataFrame:
    from tests.conftest import build_classification_df, build_regression_df
    df = build_classification_df(n=240) if task == "classification" else build_regression_df(n=240)
    if not missing:
        df = df.fillna(df.median(numeric_only=True))
    if named_classes and task == "classification":
        df[TARGET_CLS] = np.where(df[TARGET_CLS] == 1, EVENT, "normal glucose")
    return df


def _build(task: str = "classification", *, missing: bool = True, imputation: str = "median",
           train: bool = True, open_test: bool = True, proba: bool = True,
           class_weight: bool = False, lossy_step: bool = False,
           warning_insight: bool = False, named_classes: bool = False,
           trim: bool = False, rows_filtered: int = 0, prep_options: dict = None,
           engineered: bool = False, hyperopt: bool = False, external: bool = False,
           strategy_label: str = None) -> dict:
    """One session, written by the code the pages call, returned as a snapshot."""
    import streamlit as st
    from tests.conftest import inject_uploaded_state
    from utils import table_ledger
    from utils.session_state import log_methodology
    from utils.workflow_provenance import get_provenance

    st.session_state.clear()
    ss = st.session_state
    target = TARGET_CLS if task == "classification" else TARGET_REG
    df = _frame(task, missing, named_classes)

    # Upload & Audit: the working table's account, the configuration, the record.
    table_ledger.record(action="Started from study.csv", kind=table_ledger.ADD,
                        before=None, after=df)
    if lossy_step:
        kept = df.iloc[10:]
        table_ledger.record(action="Removed 10 duplicate rows", kind=table_ledger.CLEAN,
                            before=df, after=kept)
        df = kept
    data_config = inject_uploaded_state(ss, df, target, task)
    features = list(data_config.feature_cols)
    ss["selected_features"] = features
    get_provenance().record_upload(target, task, features, len(df), data_source="")
    log_methodology("Upload & Audit", f"Configured {task} task with {len(features)} features",
                    {"target": target, "n_features": len(features)})
    log_methodology("EDA", "Ran correlation analysis", {"analysis": "correlation"})
    if warning_insight:
        from utils.insight_ledger import Insight, get_ledger
        get_ledger().upsert(Insight(
            id="eda_small_sample", source_page="02_EDA", category="sufficiency",
            severity="warning", finding="The sample is small for the number of predictors",
            implication="Estimates may be unstable",
            manuscript_text="The sample was small relative to the number of candidate predictors."))

    # The test set sealed at upload, and the profile rescoped to training rows,
    # by the functions page 01 and every later page call.
    from utils.session_state import ensure_dataset_profile
    from utils.test_lockbox import ensure_lockbox
    lockbox = ensure_lockbox(df, target, task)
    assert lockbox and lockbox.get("labels"), "the seal was not drawn"
    ensure_dataset_profile(quiet=True)

    # Feature Engineering, as page 03 records it.
    if engineered:
        get_provenance().record_feature_engineering(
            transforms=["Mathematical transforms: +1 features", "Ratio features: +1 features"],
            n_created=2, n_before=len(features), n_after=len(features) + 2,
            features_created=(["log1p_bmi", "bmi_div_age"] if engineered != "old" else None))
        ss["engineered_feature_names"] = ["log1p_bmi", "bmi_div_age"]

    # The split, by the engine page 06 calls, and recorded as page 06 records it.
    from ml.splits import SplitSpec, make_split
    spec = SplitSpec(stratify=task == "classification", random_state=42,
                     target_trim_enabled=trim, target_trim_lower=0.05 if trim else 0.0,
                     target_trim_upper=0.95 if trim else 1.0,
                     event_class=EVENT if named_classes else None)
    sp = make_split(df, features, target, task, spec, list(lockbox["labels"]))
    ss.update({"X_train": sp.X_train, "X_val": sp.X_val, "X_test": sp.X_test,
               "y_train": sp.y_train, "y_val": sp.y_val, "y_test": sp.y_test,
               "train_row_labels": list(sp.train_labels), "val_row_labels": list(sp.val_labels),
               "test_row_labels": list(sp.test_labels), "feature_names": features,
               "split_trim_record": sp.trim_record})
    if sp.class_encoding:
        ss["target_class_encoding"] = sp.class_encoding
    label = strategy_label or {"stratified": "stratified random", "random": "random",
                               "lockbox": "stratified random" if task == "classification"
                               else "random"}.get(sp.strategy, sp.strategy)
    if sp.lockbox_applied and not strategy_label:
        label += " (test set locked at upload, before feature engineering/selection)"
    get_provenance().record_split(
        strategy=label, train_n=len(sp.X_train), val_n=len(sp.X_val), test_n=len(sp.X_test),
        random_seed=42, target_trim_enabled=trim,
        target_trim_lower=spec.target_trim_lower, target_trim_upper=spec.target_trim_upper,
        n_trimmed=sp.n_trimmed_rows,
        trim_test_rows_exempt=bool((sp.trim_record or {}).get("test_rows_exempt")))

    # Preprocess: the per-model configuration and the record of it.
    numeric = [c for c in features if pd.api.types.is_numeric_dtype(df[c])]
    categorical = [c for c in features if c not in numeric]
    model = "logreg" if task == "classification" else "ridge"
    cfg = {"numeric_features": numeric, "categorical_features": categorical,
           "numeric_imputation": imputation, "numeric_scaling": "standard",
           "numeric_log_transform": False, "numeric_power_transform": "none",
           "numeric_missing_indicators": False, "numeric_outlier_treatment": "none",
           "numeric_outlier_params": {},
           "categorical_imputation": "most_frequent" if imputation != "none" else "none",
           "categorical_encoding": "onehot", "use_pca": False}
    cfg.update(prep_options or {})
    ss["preprocessing_config_by_model"] = {model: cfg}
    ss["preprocessing_config"] = {"numeric_features": numeric, "categorical_features": categorical}
    get_provenance().record_preprocessing(configs_by_model={model: cfg},
                                          imputation_method=imputation,
                                          rows_filtered=rows_filtered,
                                          filter_test_rows_exempt=bool(rows_filtered))
    log_methodology("Preprocessing", "Configured preprocessing pipeline",
                    {"imputation": imputation, "scaling": "standard"})
    if not train:
        return dict(ss)

    from ml.model_registry import get_registry
    from ml.pipeline import build_preprocessing_pipeline
    from models.registry_wrappers import RegistryModelWrapper
    pipe = build_preprocessing_pipeline(
        numeric_features=numeric, categorical_features=categorical,
        numeric_imputation=imputation, numeric_scaling="standard",
        categorical_imputation="most_frequent", categorical_encoding="onehot")
    pipe.fit(ss["X_train"], ss["y_train"])
    if proba:
        spec = get_registry()[model]
        estimator = spec.factory(task, 42)
        if class_weight:
            estimator.class_weight = "balanced"
        name = spec.name
    else:
        from sklearn.svm import LinearSVC    # no predict_proba: no calibration
        estimator, name, model = LinearSVC(random_state=42), "Linear SVM", "linsvc"
        ss["preprocessing_config_by_model"] = {model: cfg}
    wrapper = RegistryModelWrapper(estimator, name)
    wrapper.fit(np.asarray(pipe.transform(ss["X_train"])), np.asarray(ss["y_train"]))
    ss["trained_models"] = {model: wrapper}
    ss["fitted_estimators"] = {model: wrapper}
    ss["fitted_preprocessing_pipelines"] = {model: pipe}
    ss["preprocessing_pipelines_by_model"] = {model: pipe}
    ss["model_results"] = {model: {"metrics": {}}}
    get_provenance().record_training(models_trained=[model], use_cv=False,
                                     class_weight_balanced=class_weight,
                                     use_hyperopt=hyperopt,
                                     hyperopt_trials=20 if hyperopt else None,
                                     hyperparameters={model: {}})
    log_methodology("Model Training", f"Trained {model}", {"models": [model]})

    if open_test:
        from ml import unseen_performance as up
        from utils import paper_marks as pm
        from utils.train_results_ui import _after_opening
        basis = up.Basis(up.VALIDATION, "validation set", "validation rows")
        out = pm.open_test_set([model], ss["model_results"], ss["trained_models"],
                               ss["fitted_preprocessing_pipelines"], ss["X_test"],
                               ss["y_test"], task, basis_label=basis.label)
        assert out["opened"] == [model], out
        _after_opening(ss["model_results"], task, basis)
        pm.record_opening_in_provenance(ss["model_results"], basis.label, task, basis)
    if external:
        get_provenance().record_external_validation(
            dataset_name="second_site.csv", n_rows=90, n_features=len(features),
            models_validated=[model], metrics={model: {"AUC": 0.7}}, n_bootstrap=500)
    return dict(ss)


def _tracker(state: dict) -> T.TRIPODTracker:
    return T.TRIPODTracker.from_session(state)


def _status(tracker, key):
    return tracker.status(key)


def _row(tracker, key):
    return next(r for r in tracker.rows() if r.item.key == key)


@pytest.fixture(scope="module")
def full():
    return _tracker(_build())


@pytest.fixture(scope="module")
def sealed():
    return _tracker(_build(open_test=False))


@pytest.fixture(autouse=True, scope="module")
def _clean_session_state():
    import streamlit as st
    before = dict(st.session_state)
    yield
    st.session_state.clear()
    st.session_state.update(before)


class TestAFullClassificationSession:
    """Trained, test set opened for the marked model, intervals and calibration."""

    def test_the_fully_recorded_items_are_covered(self, full):
        for key in ("missing_data", "predictor_handling"):
            assert _status(full, key) == T.COVERED, (key, _row(full, key).from_app)
        assert "numeric median imputation" in _row(full, "missing_data").from_app
        assert "test n=" in _row(full, "data_partitioning").from_app
        assert "standard scaling" in _row(full, "predictor_handling").from_app

    def test_the_shared_items_are_partly_covered_and_name_what_to_add(self, full):
        for key in ("study_design", "data_preparation", "outcome_defined",
                    "initial_predictors", "predictors_defined", "sample_size",
                    "model_building", "performance_measures", "model_output",
                    "training_vs_evaluation", "full_model", "performance_ci",
                    "data_partitioning"):
            row = _row(full, key)
            assert row.status == T.PARTLY, (key, row.status, row.from_app)
            assert row.you_add, key
        assert "study.csv" in _row(full, "study_design").from_app
        assert "at least 0.5" in _row(full, "model_output").from_app
        assert "Bootstrap 95% confidence intervals" in _row(full, "performance_ci").from_app
        assert "subgroups" in _row(full, "performance_ci").you_add
        assert "reason" in _row(full, "model_building").you_add

    def test_calibration_is_claimed_because_it_was_computed(self, full):
        assert "calibration assessed for 1 model(s)" in _row(full, "performance_measures").from_app

    def test_events_are_counted_in_every_split(self, full):
        row = _row(full, "sample_counts")
        assert row.status == T.COVERED, row.from_app
        assert "outcome events (1): training" in row.from_app

    def test_no_class_imbalance_method_is_a_complete_answer(self, full):
        assert _status(full, "class_imbalance") == T.COVERED
        assert "No class-imbalance method" in _row(full, "class_imbalance").from_app

    def test_the_researchers_items_stay_the_researchers(self, full):
        for item in T.ITEMS:
            if item.owner == T.RESEARCHER:
                assert _status(full, item.key) == T.YOURS, item.key

    def test_records_only_page_10_writes_are_not_yet_recorded_here(self, full):
        for key in ("abstract", "participant_flow", "table1"):
            assert _status(full, key) == T.NOT_YET, key

    def test_no_restriction_and_no_lost_rows_leave_eligibility_to_the_researcher(self, full):
        assert _status(full, "eligibility") == T.YOURS

    def test_the_abstract_items_are_never_more_than_partly(self, full):
        for item in T.ITEMS:
            if item.checklist == T.ABSTRACT and item.owner == T.SHARED:
                assert _status(full, item.key) == T.PARTLY, item.key

    def test_the_score_counts_only_the_items_the_app_can_help_with(self, full):
        done, total = full.get_progress()
        tally = full.summary(T.MAIN)
        assert total == tally[T.COVERED] + tally[T.PARTLY] + tally[T.NOT_YET]
        assert done == tally[T.COVERED], "a partly item is not done"
        assert tally[T.YOURS] >= len(RESEARCHER_ONLY)
        assert total + tally[T.YOURS] == 52, "the abstract items are counted apart"


def test_the_profile_counts_name_the_rows_they_describe(full):
    """With a sealed test set the profile is computed on training rows only."""
    note = _row(full, "sample_size").from_app
    assert "non-test rows, training and validation together" in note, note
    assert "non-test rows" in _row(full, "missing_data").from_app


class TestTheTestSetNotOpened:
    """Trained, but no model marked and no test row read."""

    def test_no_performance_item_is_covered(self, sealed):
        for key in ("performance_measures", "performance_ci", "abs_measures",
                    "abs_performance"):
            assert _status(sealed, key) == T.NOT_YET, key
        assert "open the test set" in _row(sealed, "performance_ci").from_app

    def test_the_items_that_do_not_need_the_test_set_are_unchanged(self, sealed):
        assert _status(sealed, "model_building") == T.PARTLY
        assert _status(sealed, "data_partitioning") == T.PARTLY


def test_without_calibration_the_measures_item_does_not_claim_it():
    tracker = _tracker(_build(proba=False))
    row = _row(tracker, "performance_measures")
    assert row.status == T.PARTLY
    assert "calibration" not in row.from_app
    assert "no calibration result" in row.you_add
    # The intervals were still computed, from the class labels.
    assert _status(tracker, "performance_ci") == T.PARTLY


def test_missing_values_left_unhandled_do_not_cover_the_missing_data_item():
    tracker = _tracker(_build(imputation="none", train=False))
    assert _status(tracker, "missing_data") == T.NOT_YET


def test_no_missing_values_in_the_profiled_rows_says_which_rows():
    """The profile covers the non-test rows, so the test rows are not vouched for."""
    tracker = _tracker(_build(missing=False, imputation="none", train=False))
    row = _row(tracker, "missing_data")
    assert row.status == T.PARTLY, row.from_app
    assert "No predictor or outcome values were missing (counted on the" in row.from_app
    assert "rows the profile does not cover" in row.you_add


def test_untrained_sessions_leave_the_model_items_not_recorded():
    tracker = _tracker(_build(train=False))
    for key in ("model_building", "class_imbalance", "model_output", "full_model",
                "performance_measures", "performance_ci"):
        assert _status(tracker, key) == T.NOT_YET, key


def test_balanced_class_weights_are_partly_covered_with_the_why_left_to_you():
    tracker = _tracker(_build(class_weight=True, open_test=False))
    row = _row(tracker, "class_imbalance")
    assert row.status == T.PARTLY
    assert "Balanced class weights" in row.from_app
    assert "Why" in row.you_add


def test_a_regression_session():
    tracker = _tracker(_build("regression"))
    assert _status(tracker, "class_imbalance") == T.COVERED
    assert "Not applicable" in _row(tracker, "class_imbalance").from_app
    assert _status(tracker, "model_output") == T.COVERED
    assert _status(tracker, "sample_counts") == T.COVERED
    assert "events" not in _row(tracker, "sample_counts").from_app


def test_rows_the_app_removed_make_eligibility_partly_covered():
    tracker = _tracker(_build(lossy_step=True, train=False))
    row = _row(tracker, "eligibility")
    assert row.status == T.PARTLY
    assert "Removed 10 duplicate rows (−10)" in row.from_app


def test_limitations_the_app_recorded_make_item_26_partly_covered():
    with_one = _tracker(_build(warning_insight=True, train=False))
    assert _status(with_one, "limitations") == T.PARTLY
    without = _tracker(_build(train=False))
    assert _status(without, "limitations") == T.YOURS


def test_an_empty_session_covers_nothing():
    tracker = _tracker({})
    assert tracker.get_progress()[0] == 0
    assert not [r for r in tracker.rows() if r.status in (T.COVERED, T.PARTLY)]


# ── the 2015 rules that were wrong, and stay gone ────────────────────────────

class TestTheOldRulesDoNotReturn:

    def test_an_eda_log_entry_ticks_neither_model_building_nor_the_measures(self):
        """`methodology` (every EDA and preprocessing log entry) ticked both."""
        tracker = _tracker(_build(train=False))
        assert _status(tracker, "model_building") == T.NOT_YET
        assert _status(tracker, "performance_measures") == T.NOT_YET

    def test_a_t_test_or_a_seed_check_ticks_no_performance_item(self):
        import streamlit as st
        from utils.session_state import log_methodology
        state = _build(train=False)
        st.session_state.clear()
        st.session_state.update(state)
        log_methodology("Statistical Validation", "t-test on age by outcome (p<0.001)",
                        {"test": "t-test", "variable": "age", "p_value": 0.001})
        log_methodology("Sensitivity Analysis", "Seed stability across 5 seeds",
                        {"method": "seed_stability", "n_seeds": 5})
        tracker = _tracker(dict(st.session_state))
        assert _status(tracker, "performance_measures") == T.NOT_YET
        assert _status(tracker, "performance_ci") == T.NOT_YET

    def test_the_test_set_seal_does_not_tick_the_data_source_item(self):
        from utils.insight_ledger import Insight, InsightLedger
        ledger = InsightLedger()
        ledger.upsert(Insight(
            id="upload_test_lockbox", source_page="01_Upload_and_Audit",
            category="study_design", severity="info",
            finding="A 15% test set (n=36) was held out at upload.",
            implication="", tripod_keys=["study_design", "model_building"],
            resolved=True, resolved_by="Quarantined automatically at upload (seed 42)",
            resolved_on_page="01_Upload_and_Audit",
            resolution_details={"action_type": "test_lockbox"}))
        tracker = T.TRIPODTracker.from_session({"insight_ledger": ledger})
        assert _status(tracker, "study_design") == T.NOT_YET
        assert _status(tracker, "model_building") == T.NOT_YET

    def test_a_column_name_is_not_an_outcome_definition(self):
        """2015 ticked 'Clearly define the outcome' from `data_config.target_col`."""
        tracker = _tracker(_build(train=False))
        row = _row(tracker, "outcome_defined")
        assert row.status == T.PARTLY
        assert "time horizon" in row.you_add

    def test_a_declared_researcher_item_is_never_ticked(self):
        from utils.insight_ledger import Insight, InsightLedger
        ledger = InsightLedger()
        ledger.upsert(Insight(
            id="x", source_page="07_Explainability", category="explainability",
            severity="info", finding="Ran SHAP", implication="",
            tripod_keys=["interpretation", "funding"], resolved=True,
            resolved_by="Ran SHAP", resolved_on_page="07_Explainability",
            resolution_details={"interpretation": "Age matters most."}))
        tracker = T.TRIPODTracker.from_session({"insight_ledger": ledger})
        assert _status(tracker, "interpretation") == T.YOURS
        assert _status(tracker, "funding") == T.YOURS

    def test_the_decision_log_can_still_certify_missing_data_from_its_own_record(self):
        from utils.insight_ledger import Insight, InsightLedger
        ledger = InsightLedger()
        ledger.upsert(Insight(
            id="m", source_page="05_Preprocess", category="methodology", severity="info",
            finding="Configured preprocessing pipeline", implication="",
            resolved=True, resolved_by="Median imputation for numeric predictors",
            resolved_on_page="05_Preprocess", resolution_details={"imputation": "median"}))
        tracker = T.TRIPODTracker.from_session({"insight_ledger": ledger})
        row = _row(tracker, "missing_data")
        assert row.status == T.COVERED
        assert row.from_app.startswith("Decision log:")


def test_page_10_no_longer_carries_the_2015_tick_rules():
    page = _src("pages/10_Report_Export.py")
    assert "items addressed** (auto-completed from your workflow)" not in page
    assert 'tracker.mark_complete("outcome_defined"' not in page
    assert "TRIPODTracker.from_session(st.session_state, _report_ledger)" in page
    assert "SOURCE_CITATION" in page and "CHECKLIST_VERSION" in page


# ── page 10 itself, in AppTest ───────────────────────────────────────────────

def _run_page_10(state: dict):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file("pages/10_Report_Export.py", default_timeout=240)
    for k, v in state.items():
        at.session_state[k] = v
    at.run()
    assert not at.exception, [str(e.value)[:400] for e in at.exception]
    return at


@pytest.fixture(scope="module")
def page_10_full():
    return _run_page_10(_build())


class TestPageTen:

    def test_the_page_writes_table_1_and_the_abstract_and_the_checklist_sees_them(self, page_10_full):
        tracker = page_10_full.session_state["tripod_tracker"]
        assert tracker.status("table1") == T.PARTLY
        assert tracker.status("abstract") == T.PARTLY
        assert tracker.status("missing_data") == T.COVERED
        assert tracker.status("funding") == T.YOURS

    def test_the_flow_diagram_counts_once_it_is_generated(self, page_10_full):
        at = page_10_full
        assert at.session_state["tripod_tracker"].status("participant_flow") == T.NOT_YET
        at.button(key="gen_flow").click().run()
        assert not at.exception, [str(e.value)[:400] for e in at.exception]
        assert at.session_state["tripod_tracker"].status("participant_flow") == T.PARTLY

    def test_the_count_is_honest_and_the_source_is_cited(self, page_10_full):
        text = " ".join(m.value for m in page_10_full.markdown)
        assert "Main checklist, 52 sub-items." in text
        assert "Abstract, 13 items." in text
        assert "are yours alone" in text
        assert "recorded its part of" not in text
        assert "BMJ 2024;385:e078378" in text
        assert "items addressed" not in text

    def test_with_the_test_set_sealed_the_page_claims_no_performance(self):
        at = _run_page_10(_build(open_test=False))
        tracker = at.session_state["tripod_tracker"]
        assert tracker.status("performance_measures") == T.NOT_YET
        assert tracker.status("performance_ci") == T.NOT_YET
