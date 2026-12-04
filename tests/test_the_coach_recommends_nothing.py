"""The coach states facts and recommends nothing (K7).

It names the best performer on unseen rows, or a tie; lists the models with no
validity warnings, or says none clear them all, without naming a single
best-validity model (D13); states the trade-off as numbers; and gives
family-specific overfitting advice only while the test set is closed.
"""
from __future__ import annotations

import re

import numpy as np

from ml import model_validity as mv
from ml.model_coach import (_detect_low_overall_performance, _detect_overfit,
                            compose_coach_summary, overfit_levers)

_RECOMMENDING = re.compile(r"\b(recommend|we suggest|you should|prefer|choose|select)\w*",
                           re.IGNORECASE)


# ── the overfitting finding ─────────────────────────────────────────────────

def _gap(train, unseen, key):
    return {key: {"metrics": {"R2": unseen}, "train_metrics": {"R2": train}}}


def test_overfitting_is_read_against_unseen_rows_and_says_which():
    f = _detect_overfit(_gap(0.95, 0.60, "xgb_reg"), "regression", basis="5-fold cross-validation")
    assert len(f) == 1
    assert "out-of-fold" in f[0]["finding"] and "test" not in f[0]["finding"].lower()
    assert f[0]["metadata"]["unseen_score"] == 0.60


def test_a_forest_gets_no_overfitting_finding_at_all():
    assert _detect_overfit(_gap(0.99, 0.55, "rf"), "regression") == []
    assert overfit_levers("rf") is None


def test_the_advice_is_the_models_own_family():
    xgb = _detect_overfit(_gap(0.95, 0.60, "xgb_reg"), "regression")[0]["recommended_action"]
    assert "learning rate" in xgb and "dropout" not in xgb
    knn = _detect_overfit(_gap(0.95, 0.60, "knn_reg"), "regression")[0]["recommended_action"]
    assert "neighbors" in knn
    nn = _detect_overfit(_gap(0.95, 0.60, "nn"), "regression")[0]["recommended_action"]
    assert "dropout" in nn
    for text in (xgb, knn, nn):
        assert "before the test set is opened" in text


def test_classification_overfitting_reads_auc_with_its_own_limit():
    res = {"lgbm_clf": {"metrics": {"AUC": 0.80}, "train_metrics": {"ROC-AUC": 0.88}}}
    f = _detect_overfit(res, "classification")
    assert f and f[0]["metadata"]["metric_name"] == "AUC"
    assert f[0]["metadata"]["limit"] == mv.GAP_LIMITS["AUC"]


def test_low_performance_names_the_rows_it_was_read_on():
    res = {"glm": {"metrics": {"R2": 0.08}}}
    cv = _detect_low_overall_performance(res, "regression", basis="5-fold cross-validation")[0]
    assert "cross-validation" in cv["finding"] and "test set" not in cv["finding"]
    test = _detect_low_overall_performance(res, "regression")[0]
    assert "on the test set" in test["finding"]


def test_low_auc_is_found_under_either_key():
    for key in ("AUC", "ROC-AUC"):
        out = _detect_low_overall_performance({"m": {"metrics": {key: 0.55}}}, "classification")
        assert out and out[0]["metadata"]["best_auc"] == 0.55


# ── the summary ─────────────────────────────────────────────────────────────

def _row(model, primary, folds=None):
    return {"model": model, "primary": primary, "sd": 0.1 if folds else None,
            "fold_values": folds, "secondary": {}, "missing": ""}


def _cell(status, reason="r"):
    return mv.Check("x", status, "c", reason)


_LABELS = {k: v for k, v in mv.REGRESSION_CHECKS}


def test_summary_names_the_best_and_the_clean_models_and_the_trade_off():
    rows = [_row("rf", 4.0, [4.0, 3.9, 4.1, 4.0, 4.0]),
            _row("glm", 4.3, [4.2, 4.3, 4.4, 4.3, 4.3]),
            _row("ridge", 4.4, [4.4, 4.4, 4.4, 4.4, 4.4])]
    matrix = {"rf": {"spread": _cell(mv.WARN), "pattern": _cell(mv.PASS)},
              "glm": {"spread": _cell(mv.PASS), "pattern": _cell(mv.PASS)},
              "ridge": {"spread": _cell(mv.PASS), "pattern": _cell(mv.PASS)}}
    items = dict(compose_coach_summary("regression", "5-fold cross-validation", rows, ["rf"],
                                       matrix, _LABELS))
    assert "**RF**" in items["best"] and "4.000" in items["best"]
    assert "5 of 5 folds" in items["best"]
    assert "**GLM** and **RIDGE**" in items["clean"]
    assert "spread vs fitted" in items["tradeoff"]
    assert "0.300 higher" in items["tradeoff"]           # 4.3 - 4.0, interpolated
    for text in items.values():
        assert not _RECOMMENDING.search(text), text


def test_tied_runners_up_are_named_together():
    rows = [_row("rf", 0.621, [0.6, 0.6, 0.6, 0.65, 0.65]),
            _row("ridge", 1.004, [1.0, 1.0, 1.0, 1.01, 1.01]),
            _row("glm", 1.004, [1.0, 1.0, 1.0, 1.01, 1.01])]
    items = dict(compose_coach_summary("regression", "5-fold cross-validation", rows, ["rf"],
                                       {}, _LABELS))
    assert "RIDGE and GLM, tie at 1.004" in items["best"]
    assert "5 of 5 folds" in items["best"]


def test_a_tie_is_stated_as_a_tie():
    rows = [_row("ridge", 4.0), _row("lasso", 4.0), _row("rf", 4.5)]
    items = dict(compose_coach_summary("regression", "5-fold cross-validation", rows,
                                       ["ridge", "lasso"], {}, _LABELS))
    assert "a tie" in items["best"] and "**RIDGE** and **LASSO**" in items["best"]


def test_when_none_is_clean_no_single_model_is_named_for_validity():
    rows = [_row("rf", 4.0), _row("glm", 4.3)]
    matrix = {"rf": {"spread": _cell(mv.WARN)}, "glm": {"pattern": _cell(mv.WARN)}}
    items = dict(compose_coach_summary("regression", "5-fold cross-validation", rows, ["rf"],
                                       matrix, _LABELS))
    assert "No model clears every validity check" in items["clean"]
    assert "GLM" not in items["clean"] and "RF" not in items["clean"]
    assert "tradeoff" not in items


def test_overfitting_advice_disappears_once_the_test_set_is_open():
    rows = [_row("xgb_reg", 4.0)]
    matrix = {"xgb_reg": {"overfit": _cell(mv.WARN, "R2 is 0.95 on the training rows.")}}
    closed = dict(compose_coach_summary("regression", "5-fold cross-validation", rows,
                                        ["xgb_reg"], matrix, _LABELS))
    assert "learning rate" in closed["overfit"]
    opened = dict(compose_coach_summary("regression", "5-fold cross-validation", rows,
                                        ["xgb_reg"], matrix, _LABELS, test_open=True))
    assert "learning rate" not in opened["overfit"]
    assert "no change is suggested" in opened["overfit"]
