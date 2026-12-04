"""The coach's low-discrimination rule reads the AUC the app actually stores.

`ml/eval.py` writes the metric as 'ROC-AUC'. The rule read 'AUC', found
nothing, defaulted to 0 and returned early, so it never fired on a real run.
Guarded both ways: it fires below 0.60 and stays quiet at or above it.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ml.model_coach import _detect_low_overall_performance  # noqa: E402


def _ids(results):
    return [f["id"] for f in _detect_low_overall_performance(results, "classification")]


def test_fires_on_the_key_eval_writes():
    results = {"rf": {"metrics": {"ROC-AUC": 0.55, "Accuracy": 0.6}},
               "lr": {"metrics": {"ROC-AUC": 0.58, "Accuracy": 0.61}}}
    findings = _detect_low_overall_performance(results, "classification")
    assert [f["id"] for f in findings] == ["train_low_performance"]
    assert "0.580" in findings[0]["finding"]


def test_quiet_when_the_best_auc_is_adequate():
    results = {"rf": {"metrics": {"ROC-AUC": 0.55}}, "lr": {"metrics": {"ROC-AUC": 0.74}}}
    assert _ids(results) == []


def test_the_legacy_key_still_works():
    assert _ids({"lr": {"metrics": {"AUC": 0.52}}}) == ["train_low_performance"]


def test_a_model_without_auc_does_not_count_as_zero():
    """No AUC at all (no predict_proba) is not evidence of weak discrimination."""
    assert _ids({"svm": {"metrics": {"Accuracy": 0.9}}}) == []
    assert _ids({"svm": {"metrics": {"Accuracy": 0.9, "ROC-AUC": float("nan")}},
                 "lr": {"metrics": {"ROC-AUC": 0.81}}}) == []
