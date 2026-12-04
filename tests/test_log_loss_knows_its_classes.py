"""Log loss knows the model's classes, and one failed metric hides no other.

`log_loss` was called without `labels=`, so a test set missing one of the
model's classes raised; the bare `except` around ROC-AUC, LogLoss and PR-AUC
then dropped every metric after the one that failed. Each metric is now
computed on its own, and LogLoss is given the classes the probability columns
stand for.

Expected log loss is the definition: -mean(log p[i, true class of i]).
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

Y = np.array([0, 1, 0, 1, 1])                 # class 2 absent from this test set
P = np.array([[0.7, 0.2, 0.1],
              [0.2, 0.6, 0.2],
              [0.5, 0.3, 0.2],
              [0.1, 0.8, 0.1],
              [0.3, 0.4, 0.3]])
EXPECTED = -np.mean(np.log([0.7, 0.6, 0.5, 0.8, 0.4]))


def test_log_loss_is_computed_when_a_class_is_absent_from_the_test_set():
    from ml.eval import calculate_classification_metrics

    m = calculate_classification_metrics(Y, P.argmax(axis=1), P, classes=[0, 1, 2])
    assert m["LogLoss"] == pytest.approx(EXPECTED, rel=1e-12)


def test_without_classes_the_columns_are_read_as_encoded_labels():
    """Classic encodes a class target 0..k-1, so k probability columns are classes 0..k-1."""
    from ml.eval import calculate_classification_metrics

    m = calculate_classification_metrics(Y, P.argmax(axis=1), P)
    assert m["LogLoss"] == pytest.approx(EXPECTED, rel=1e-12)


def test_a_failed_metric_does_not_take_the_others_with_it(monkeypatch):
    import ml.eval as ev

    def boom(*a, **k):
        raise ValueError("forced")

    monkeypatch.setattr(ev, "roc_auc_score", boom)
    y = np.array([0, 1, 0, 1, 1, 0])
    p1 = np.array([0.2, 0.7, 0.4, 0.9, 0.6, 0.1])
    proba = np.column_stack([1 - p1, p1])
    m = ev.calculate_classification_metrics(y, (p1 > 0.5).astype(int), proba)
    assert "ROC-AUC" not in m
    assert "LogLoss" in m and "PR-AUC" in m
