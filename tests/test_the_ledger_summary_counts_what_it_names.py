"""The ledger summary in the report counts what it names.

The report said "Exploratory analysis identified 7 data observations. 1 were
addressed ..." over entries from every page (the test-set seal, the
preprocessing build, overfitting notes from training, interval notes from the
test set), with "1 were" and a ".:" where a finding ending in a period met its
implication. Its Strengths said "Systematic data quality audit: 2 observation(s)
identified and addressed", and the two were the test-set seal and the pipeline
build: steps, not findings about the data.
"""
from __future__ import annotations

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.insight_ledger import Insight, InsightLedger  # noqa: E402


def _ledger():
    ledger = InsightLedger()
    ledger.upsert(Insight(
        id="upload_test_lockbox", source_page="01_Upload_and_Audit",
        category="study_design", severity="info",
        finding="A 15% test set (n=90) was held out at upload.",
        implication="Held-out evaluation is protected.", recommended_action="",
        resolved=True, resolved_by="Quarantined automatically at upload (seed 42)",
        resolved_on_page="01_Upload_and_Audit",
        resolution_details={"action_type": "test_lockbox", "params": {"fraction": 0.15}}))
    ledger.upsert(Insight(
        id="preprocess_summary", source_page="05_Preprocess", category="methodology",
        severity="info", finding="Preprocessing was tuned for 4 models.",
        implication="Use Train & Compare.", recommended_action="", resolved=True,
        resolved_by="Built 4 preprocessing pipelines", resolved_on_page="05_Preprocess",
        resolution_details={"action_type": "preprocessing", "models_trained": ["a"]}))
    ledger.upsert(Insight(
        id="train_overfit", source_page="06_Train_and_Compare", category="model_selection",
        severity="warning", finding="Gradient boosting shows signs of overfitting (gap 0.22).",
        implication="The training-row score overstates performance.",
        recommended_action=""))
    return ledger


def test_the_lead_names_the_workflow_not_exploratory_analysis():
    text = _ledger().narrative_for_report()
    assert "Exploratory analysis identified" not in text, text
    assert text.startswith("The analysis ledger records 3 observations made across the workflow"), text
    assert "2 were acted on during the workflow; 1 was recorded and accepted." in text, text
    assert "1 were" not in text, text


def test_a_finding_ending_in_a_period_meets_its_implication_without_a_colon():
    text = _ledger().narrative_for_report()
    assert ".:" not in text, text
    assert "(gap 0.22). The training-row score overstates performance." in text, text


def test_workflow_steps_are_not_counted_as_data_findings():
    ledger = _ledger()
    assert ledger.data_findings_acted_on() == 0
    ledger.upsert(Insight(
        id="eda_skew", source_page="02_EDA", category="distribution", severity="warning",
        finding="`glucose` is heavily skewed", implication="Linear models will be biased",
        recommended_action="Log-transform", resolved=True, resolved_by="Applied log1p",
        resolved_on_page="05_Preprocess",
        resolution_details={"action_type": "transform", "columns_affected": ["glucose"]}))
    assert ledger.data_findings_acted_on() == 1
