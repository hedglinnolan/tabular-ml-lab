"""The exported confusion matrix names its classes and the event.

The Report Export ZIP drew each model's confusion matrix with axes 0 and 1,
and the Markdown report printed a bare array, so a reader had to know that 1 is
the event (the class chosen at upload, `ml.event_class`). Train & Compare's
matrix already used the outcome's class names. The export now does too, and
names the event for a two-class outcome.
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def _encoded():
    from ml.event_class import EventEncoder
    enc = EventEncoder(other="control", event="case")
    y_true = enc.transform(["case", "control", "case", "control", "control", "case"])
    y_pred = enc.transform(["case", "control", "control", "control", "case", "case"])
    return enc, y_true, y_pred


def test_the_figure_names_both_axes_and_the_event():
    from ml.eval import confusion_matrix_figure
    enc, yt, yp = _encoded()
    fig = confusion_matrix_figure(yt, yp, "RF - Confusion matrix, test set",
                                  label_encoder=enc, event="case")
    trace = fig.data[0]
    assert list(trace.x) == ["control", "case"] and list(trace.y) == ["control", "case"]
    assert np.array_equal(np.asarray(trace.z), [[2, 1], [1, 2]])
    assert "Event: case" in fig.layout.title.text
    assert fig.layout.xaxis.title.text == "Predicted" and fig.layout.yaxis.title.text == "Actual"


def test_the_markdown_table_names_the_classes():
    from ml.eval import confusion_matrix_markdown
    enc, yt, yp = _encoded()
    lines = confusion_matrix_markdown(yt, yp, label_encoder=enc, event="case")
    assert lines[0] == "| Actual \\ Predicted | control | case |"
    assert "| control | 2 | 1 |" in lines and "| case | 1 | 2 |" in lines
    assert lines[-1] == "Event: case."


def test_three_classes_are_named_without_an_event():
    from sklearn.preprocessing import LabelEncoder
    from ml.eval import confusion_matrix_figure
    enc = LabelEncoder().fit(["high", "low", "medium"])
    yt = enc.transform(["low", "medium", "high", "low"])
    yp = enc.transform(["low", "high", "high", "medium"])
    fig = confusion_matrix_figure(yt, yp, "T", label_encoder=enc, event="high")
    assert list(fig.data[0].x) == ["high", "low", "medium"]
    assert "Event" not in fig.layout.title.text


def test_the_export_uses_them():
    with open(os.path.join(ROOT, "pages", "10_Report_Export.py"), encoding="utf-8") as fh:
        src = fh.read()
    assert "cm = sk_confusion_matrix(y_true, y_pred)" not in src
    assert "confusion_matrix_figure(" in src and "confusion_matrix_markdown(" in src
    assert "report_lines.append(str(cm))" not in src
