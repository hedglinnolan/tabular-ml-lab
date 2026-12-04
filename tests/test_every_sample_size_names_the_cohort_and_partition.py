"""Every stated sample size reports the analysis cohort and its partition.

Owner decision (Dec 2026): a sentence that states the study's sample size
reports the full analysis cohort AND the train/validation/test partition,
"6,297 observations in the analysis cohort: 4,408 training, 944 validation
and 945 test", through `ml.sample_size_claim.cohort_partition_phrase`. The EDA
page did; the report's Strengths sentence, the narrative's study-design line,
the LaTeX abstract, results and strengths, the fallback Methods text and the
report's data-sufficiency verdict did not.
"""
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.sample_size_claim import (cohort_partition_phrase, partition_clause,  # noqa: E402
                                  sample_size_claim, split_cohort_phrase)

PHRASE_950 = ("950 observations in the analysis cohort: 700 training, "
              "150 validation and 100 test")


def test_a_split_without_a_validation_set_is_stated_without_one():
    assert partition_clause(900, test_n=200, train_n=700, val_n=0) == "700 training and 200 test"
    assert cohort_partition_phrase(900, test_n=200, train_n=700, val_n=0) == (
        "900 observations in the analysis cohort: 700 training and 200 test")


def test_the_split_counts_are_the_cohort():
    assert split_cohort_phrase(700, 150, 100) == PHRASE_950
    assert split_cohort_phrase(None, None, None, 950) == "950 observations in the analysis cohort"
    assert split_cohort_phrase(0, 0, 0) == ""


def test_the_report_strengths_sentence_states_the_partition():
    claim = sample_size_claim(950, sufficiency="adequate", train_n=700, val_n=150,
                              test_n=100)
    assert claim.is_strength
    assert claim.text.startswith(f"Sample size of {PHRASE_950}")


def test_a_restricted_cohort_names_its_group_before_the_partition():
    claim = sample_size_claim(950, sufficiency="limited", cohort_column="sex",
                              cohort_value="Female", train_n=700, val_n=150,
                              test_n=100)
    assert claim.text.startswith(
        "Sample size of 950 observations in the analysis cohort within sex = Female "
        "(the analysis was restricted to this group): 700 training, 150 validation "
        "and 100 test")


def test_the_report_passes_the_split_to_the_strengths_sentence():
    src = (ROOT / "pages" / "10_Report_Export.py").read_text(encoding="utf-8")
    block = src[src.index("def _export_sample_size_claim("):]
    block = block[block.index("claim = _size_claim("):]
    block = block[:block.index("if claim is None")]
    for kw in ("train_n=", "val_n=", "test_n="):
        assert kw in block, kw


def test_the_report_dataset_summary_and_sufficiency_verdict_state_the_cohort():
    src = (ROOT / "pages" / "10_Report_Export.py").read_text(encoding="utf-8")
    assert '| Analysis cohort | {_cohort_summary} |' in src
    assert 'report_lines.append(f"> {profile.sufficiency_narrative}")' not in src
    assert src.count("_sufficiency_narrative_with_cohort(") == 3  # def + two sites


def _provenance():
    from utils.workflow_provenance import WorkflowProvenance
    prov = WorkflowProvenance()
    prov.record_upload("glucose", "regression", ["age", "bmi"], 950)
    prov.record_split(strategy="random", train_n=700, val_n=150, test_n=100)
    return prov


def test_the_narrative_study_design_states_the_cohort_and_partition():
    from ml.narrative_engine import NarrativeEngine
    draft = NarrativeEngine(_provenance()).generate()
    assert f"A regression analysis was performed on {PHRASE_950}." in draft.study_design


def test_the_validator_still_reads_the_analysis_n_from_the_narrative():
    from ml.manuscript_validator import _extract_analysis_n
    assert _extract_analysis_n(
        f"A regression analysis was performed on {PHRASE_950}.") == 950
    assert _extract_analysis_n(
        "A regression analysis was performed on 6,297 observations with a recorded "
        "outcome in the analysis cohort: 5,352 training and validation combined and "
        "945 test.") == 6297


def _latex(**over):
    from ml.latex_report import generate_latex_report
    args = dict(
        title="T", authors="A", affiliation="X",
        model_results={"ridge": {"metrics": {"RMSE": 1.0, "R2": 0.5, "MAE": 0.8}}},
        task_type="regression", feature_names=["age", "bmi"], target_name="glucose",
        table1_df=pd.DataFrame({"Overall": ["1"]}, index=["age"]),
        n_total=1000, n_train=700, n_val=150, n_test=100,
        manuscript_context={"population_counts": {"upload_total": 1000,
                                                  "analysis_total": 950}},
    )
    args.update(over)
    return generate_latex_report(**args)


def test_the_latex_abstract_states_the_partition_once():
    latex = _latex()
    assert ("Of 1,000 observations, 950 remained for analysis after trimming/exclusion "
            "criteria were applied prior to splitting: 700 training, 150 validation "
            "and 100 test.") in latex
    assert "These observations were split into training" not in latex


def test_the_latex_abstract_without_exclusions_uses_the_phrase():
    latex = _latex(manuscript_context={"population_counts": {"upload_total": 950,
                                                             "analysis_total": 950}})
    assert f"The analysis used {PHRASE_950}." in latex


def test_the_latex_results_and_strengths_state_the_cohort_and_partition():
    latex = _latex()
    assert f"The analysis included {PHRASE_950}." in latex
    assert f"Sample size of {PHRASE_950}" in latex
    assert "participants were included in the analysis" not in latex


def _section(latex, start, end):
    i = latex.index(start)
    return latex[i:latex.index(end, i)]


def test_latex_lists_the_sample_size_as_a_strength_only_when_the_check_rated_it():
    claim = sample_size_claim(950, sufficiency="adequate", train_n=700, val_n=150, test_n=100)
    ctx = {"population_counts": {"upload_total": 1000, "analysis_total": 950},
           "sample_size_claim": {"text": claim.text, "is_strength": claim.is_strength}}
    latex = _latex(manuscript_context=ctx)
    strengths = _section(latex, r"\paragraph{Strengths}", r"\paragraph{Limitations}")
    limitations = _section(latex, r"\paragraph{Limitations}", r"\subsection{Conclusion}")
    assert f"Sample size of {PHRASE_950}" in strengths
    assert "Sample size of" not in limitations


def test_latex_moves_an_unfavorable_sample_size_to_limitations_as_the_report_does():
    claim = sample_size_claim(950, sufficiency="critical", train_n=700, val_n=150, test_n=100)
    ctx = {"population_counts": {"upload_total": 1000, "analysis_total": 950},
           "sample_size_claim": {"text": claim.text, "is_strength": claim.is_strength}}
    latex = _latex(manuscript_context=ctx)
    strengths = _section(latex, r"\paragraph{Strengths}", r"\paragraph{Limitations}")
    limitations = _section(latex, r"\paragraph{Limitations}", r"\subsection{Conclusion}")
    assert "Sample size of" not in strengths
    assert f"Sample size of {PHRASE_950}" in limitations
    assert "not claimed as a methodological strength" in limitations


def test_latex_without_a_sufficiency_verdict_makes_no_strength_claim():
    latex = _latex()   # no claim in the context: no check is known to have run
    strengths = _section(latex, r"\paragraph{Strengths}", r"\paragraph{Limitations}")
    limitations = _section(latex, r"\paragraph{Limitations}", r"\subsection{Conclusion}")
    assert "Sample size of" not in strengths
    assert "No sample-size criterion was evaluated" in limitations


def test_both_exports_read_one_claim_from_the_manuscript_context():
    src = (ROOT / "pages" / "10_Report_Export.py").read_text(encoding="utf-8")
    ctx_fn = src[src.index("def _build_manuscript_context("):]
    ctx_fn = ctx_fn[:ctx_fn.index("\ndef ")]
    assert "'sample_size_claim': _export_sample_size_claim(" in ctx_fn
    assert "_claim_d = manuscript_context.get('sample_size_claim')" in src
    assert "manuscript_context=_cached_bundle['manuscript_context']" in src


def test_the_ai_context_states_the_cohort_and_labels_the_rows_of_the_result():
    from utils.llm_ui import build_llm_context
    ctx = build_llm_context("residuals", "r=0.1", sample_size=100,
                            cohort_phrase=PHRASE_950)
    assert f"Study sample size: {PHRASE_950}." in ctx
    assert "Rows behind this result: 100" in ctx
    assert "n=100" not in ctx


def test_the_session_context_sends_the_cohort_not_the_working_table_rows(monkeypatch):
    import streamlit as st
    from types import SimpleNamespace
    import utils.workflow_provenance as wp
    from utils import llm_ui

    monkeypatch.setattr(wp, "get_provenance",
                        lambda: SimpleNamespace(split=SimpleNamespace(
                            train_n=700, val_n=150, test_n=100)))
    st.session_state["working_df"] = pd.DataFrame({"x": range(5000)})
    try:
        ctx = llm_ui.gather_session_context()
    finally:
        del st.session_state["working_df"]
    assert ctx.get("cohort_phrase") == PHRASE_950
    assert "sample_size" not in ctx, "the working table's row count is not the sample size"


def test_before_the_split_the_session_context_states_the_sealed_partition(monkeypatch):
    import numpy as np
    import streamlit as st
    from types import SimpleNamespace
    import utils.workflow_provenance as wp
    import utils.session_state as ss
    import utils.test_lockbox as lb
    from utils import llm_ui

    df = pd.DataFrame({"y": np.r_[np.arange(950.0), [np.nan] * 50], "x": 1.0})
    monkeypatch.setattr(wp, "get_provenance", lambda: SimpleNamespace(split=None))
    monkeypatch.setattr(ss, "get_data", lambda: df)
    monkeypatch.setattr(lb, "train_row_mask",
                        lambda idx: pd.Series(np.arange(len(idx)) >= 100, index=idx))
    st.session_state["data_config"] = SimpleNamespace(target_col="y")
    try:
        phrase = llm_ui.session_cohort_phrase()
    finally:
        del st.session_state["data_config"]
    assert phrase == ("950 observations with a recorded outcome in the analysis cohort: "
                      "850 training and validation combined and 100 test")


def test_the_fallback_methods_text_states_the_cohort_and_partition():
    from ml.publication import generate_methods_section
    text = generate_methods_section(
        data_config={"feature_cols": ["age", "bmi"], "target_col": "glucose"},
        preprocessing_config={}, model_configs={"ridge": {}}, split_config={},
        n_total=1000, n_train=700, n_val=150, n_test=100,
        feature_names=["age", "bmi"], target_name="glucose", task_type="regression",
        metrics_used=["RMSE"])
    assert f"This workflow-derived draft documents {PHRASE_950}, with 2 predictors" in text
