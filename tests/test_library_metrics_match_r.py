"""The performance metrics the app reports match base R recomputed from the predictions.

Expected values are printed by tests/r/library_metrics_reference.R (R 4.6.0,
``Rscript --vanilla``), which writes each metric out from its definition:
RMSE, MAE, R^2 = 1 - SSE/SST and the median absolute error; accuracy; F1 as
2TP / (2TP + FP + FN) for the positive class, and macro F1; ROC AUC by the
Mann-Whitney identity, and its unweighted one-vs-rest mean; average precision
as the step-wise sum of (change in recall) x precision; log loss; Brier.

Probabilities are dyadic fractions, so rows sum to exactly 1 and every metric
is closed-form: tolerance 1e-12.

Two tests wait for branches that change the metric. F1 on main is the
support-weighted F1, which the owner replaced with positive-class F1 (binary)
and macro F1 (fix/f1-means-the-positive-class); main's log loss raises when the
evaluated rows lack one of the model's classes (fix/log-loss-knows-its-classes).
Each runs once its function exists.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import ml.eval as ev  # noqa: E402

TOL = 1e-12

OBS = np.array([3.2, 5.1, 2.7, 8.4, 6.0, 4.4, 7.9, 5.5, 3.8, 6.7, 9.1, 4.9])
PRED = np.array([3.0, 5.6, 3.1, 7.7, 6.2, 4.0, 8.5, 5.1, 4.3, 6.9, 8.2, 5.0])
R_REG = {"RMSE": 0.48045117684665256, "MAE": 0.4250000000000001,
         "R2": 0.94021045058008812, "MedianAE": 0.40000000000000036}

Y = np.array([0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1])
P = np.array([0.125, 0.25, 0.625, 0.375, 0.875, 0.5, 0.5, 0.75, 0.0625, 0.9375,
              0.375, 0.6875, 0.8125, 0.3125, 0.1875, 0.5625])
LAB = (P >= 0.5).astype(int)
R_BIN = {"Accuracy": 0.8125, "ROC-AUC": 0.90625, "PR-AUC": 0.89944083694083699,
         "LogLoss": 0.42544512367237375}
R_BIN_F1 = 0.82352941176470584
R_BRIER = 0.135498046875

Y3 = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2])
P3 = np.array([[0.5, 0.25, 0.25], [0.25, 0.625, 0.125], [0.125, 0.25, 0.625],
               [0.375, 0.5, 0.125], [0.1875, 0.5, 0.3125], [0.25, 0.25, 0.5],
               [0.6875, 0.1875, 0.125], [0.5, 0.375, 0.125], [0.125, 0.4375, 0.4375],
               [0.75, 0.125, 0.125], [0.3125, 0.375, 0.3125], [0.0625, 0.1875, 0.75]])
LAB3 = np.array([0, 1, 2, 1, 1, 2, 0, 0, 1, 0, 1, 2])
R_MULTI = {"Accuracy": 0.75, "ROC-AUC": 0.9375, "LogLoss": 0.64488939389466049}
R_MACRO_F1 = 0.75793650793650791
R_LOGLOSS_CLASS_ABSENT = 0.68264515891174948


def test_regression_metrics_match_r():
    m = ev.calculate_regression_metrics(OBS, PRED)
    for key, value in R_REG.items():
        assert m[key] == pytest.approx(value, abs=TOL), key


def test_binary_metrics_match_r():
    m = ev.calculate_classification_metrics(Y, LAB, np.column_stack([1 - P, P]))
    for key, value in R_BIN.items():
        assert m[key] == pytest.approx(value, abs=TOL), key


def test_brier_matches_r():
    from ml.calibration import calibration_classification
    assert calibration_classification(Y, P).brier_score == pytest.approx(R_BRIER, abs=TOL)


def test_three_class_metrics_match_r():
    m = ev.calculate_classification_metrics(Y3, LAB3, P3)
    for key, value in R_MULTI.items():
        assert m[key] == pytest.approx(value, abs=TOL), key


@pytest.mark.skipif(not hasattr(ev, "f1_metric"),
                    reason="positive-class and macro F1 arrive with fix/f1-means-the-positive-class")
def test_f1_matches_r():
    assert ev.f1_metric(Y, LAB) == pytest.approx(R_BIN_F1, abs=TOL)
    assert ev.f1_metric(Y3, LAB3) == pytest.approx(R_MACRO_F1, abs=TOL)
    assert ev.calculate_classification_metrics(Y, LAB)["F1"] == pytest.approx(R_BIN_F1, abs=TOL)


@pytest.mark.skipif(not hasattr(ev, "_proba_classes"),
                    reason="log loss over the model's classes arrives with "
                    "fix/log-loss-knows-its-classes")
def test_log_loss_with_a_class_absent_matches_r():
    keep = Y3 != 2
    m = ev.calculate_classification_metrics(Y3[keep], LAB3[keep], P3[keep])
    assert m["LogLoss"] == pytest.approx(R_LOGLOSS_CLASS_ABSENT, abs=TOL)
