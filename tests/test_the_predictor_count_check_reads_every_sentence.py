"""Report Export's "Final predictor count" check reads the sentences the app writes.

A browser walk showed the pre-export check "Final predictor count is
consistent across abstract and methods" as FAIL. The generated text did not
disagree: the validator could not read the Methods sentence. It knew three
phrasings, and a run without feature selection writes "All 7 candidate
predictors were retained for final modeling", which it read as no count, so the
check failed although both sections said 7.

Each case below drafts the abstract and the Methods with the app's own
producers from the same counts, and the check must pass; a draft whose two
sections disagree must still fail.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def _prov(n_raw, fe=None, fs=None):
    from utils.workflow_provenance import WorkflowProvenance
    p = WorkflowProvenance()
    p.record_upload("y", "regression", [f"p{i}" for i in range(n_raw)], 200)
    if fe:
        p.record_feature_engineering(transforms=["polynomial"], n_created=fe,
                                     n_before=n_raw, n_after=n_raw + fe)
    if fs is not None:
        before, after = fs
        p.record_feature_selection(method="consensus", n_before=before, n_after=after,
                                   features_kept=[f"p{i}" for i in range(after)],
                                   consensus_methods=["lasso", "rfe"])
    return p


CASES = [
    # name, raw, engineered, selection (before, after), feature_counts
    ("no selection", 7, None, None, {"original": 7, "selected": 7}),
    ("no selection, wide", 20, None, None, {"original": 20, "selected": 20}),
    ("selection kept all", 10, None, (10, 10), {"original": 10, "candidate": 10, "selected": 10}),
    ("selection reduced", 10, None, (10, 6), {"original": 10, "candidate": 10, "selected": 6}),
    ("engineering, no selection", 10, 3, None,
     {"original": 10, "candidate": 13, "selected": 13, "engineered": 3}),
    ("engineering and selection", 10, 3, (13, 8),
     {"original": 10, "candidate": 13, "selected": 8, "engineered": 3}),
]


def _drafts(raw, fe, fs, fc):
    from ml.latex_report import _format_abstract_predictor_sentence
    from ml.narrative_engine import NarrativeEngine
    methods = NarrativeEngine(_prov(raw, fe, fs), None,
                              manuscript_context={"feature_counts": fc})._gen_predictor_variables()
    names = [f"p{i}" for i in range(fc["selected"])]
    abstract = _format_abstract_predictor_sentence(fc, names)
    return abstract, methods, names


def _check(fc, names, abstract, methods):
    from ml.manuscript_validator import validate_manuscript_bundle
    report = validate_manuscript_bundle(
        manuscript_context={"feature_counts": fc, "feature_names_for_manuscript": names},
        methods_text=f"## Methods\n### Predictor Variables\n{methods}\n",
        report_text=f"## Abstract (Draft)\n**Methods:** {abstract}\n",
        latex_text="", task_type="regression")
    return next(c for c in report.checks
                if c.name == "Final predictor count is consistent across abstract and methods")


@pytest.mark.parametrize("name,raw,fe,fs,fc", CASES, ids=[c[0] for c in CASES])
def test_the_apps_own_drafts_pass(name, raw, fe, fs, fc):
    abstract, methods, names = _drafts(raw, fe, fs, fc)
    check = _check(fc, names, abstract, methods)
    assert check.status == "PASS", (check.detail, abstract, methods)


def test_a_real_disagreement_still_fails():
    abstract, methods, names = _drafts(10, None, (10, 6), {"original": 10, "candidate": 10,
                                                             "selected": 6})
    wrong_abstract = abstract.replace("retained 6 predictors", "retained 7 predictors")
    assert wrong_abstract != abstract
    check = _check({"original": 10, "candidate": 10, "selected": 6}, names, wrong_abstract, methods)
    assert check.status == "FAIL" and "abstract=7" in check.detail


def test_the_fallback_methods_list_is_counted():
    from ml.manuscript_validator import _extract_final_predictor_count
    assert _extract_final_predictor_count(
        "The following predictor variables were included: age, bmi, sex.") == 3
    assert _extract_final_predictor_count(
        "A total of 24 predictor variables were included (see Supplementary Table S1).") == 24
    assert _extract_final_predictor_count(
        "Feature selection retained none of the 19 candidate predictors it screened.") == 0


def test_the_abstract_says_neither_retained_more_than_began_nor_n():
    from ml.latex_report import _format_abstract_predictor_sentence
    fe = _format_abstract_predictor_sentence(
        {"original": 10, "candidate": 13, "selected": 13, "engineered": 3}, None)
    assert "began with 10 predictor variables and retained 13" not in fe
    assert "yielded 13 candidate predictors, all of which were retained" in fe
    zero = _format_abstract_predictor_sentence({"original": 10, "selected": 0}, [])
    assert "contained N predictors" not in zero and "retained no predictors" in zero
