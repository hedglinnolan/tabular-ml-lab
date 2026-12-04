"""One PR-AUC (average precision) and one multiclass AUC (macro one-vs-rest).

PR-AUC: the metrics table held `average_precision_score` (step-wise) under
"PR-AUC", while the precision-recall figure titled itself with
`auc(recall, precision)` (trapezoidal, which is optimistic), so two different
numbers carried one name. Every surface now shows average precision, named
"Average precision (PR-AUC)".

Multiclass AUC: Train & Compare used macro one-vs-rest (scikit-learn's
default) and the Sensitivity page weighted one-vs-rest, under one label. Both
are now macro one-vs-rest.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _src(*parts):
    return (ROOT.joinpath(*parts)).read_text(encoding="utf-8")


def test_the_two_pr_numbers_really_differ_so_the_name_matters():
    from sklearn.metrics import auc, average_precision_score, precision_recall_curve

    y = np.array([0, 0, 1, 1, 0, 1, 0, 1, 1, 0])
    p = np.array([0.1, 0.4, 0.35, 0.8, 0.2, 0.7, 0.6, 0.3, 0.9, 0.5])
    prec, rec, _ = precision_recall_curve(y, p)
    assert abs(auc(rec, prec) - average_precision_score(y, p)) > 0.01


def test_the_metric_has_one_display_name():
    from ml.eval import METRIC_DISPLAY_NAMES
    assert METRIC_DISPLAY_NAMES["PR-AUC"] == "Average precision (PR-AUC)"


def test_no_page_titles_a_pr_curve_with_the_trapezoidal_area():
    # Train & Compare draws its per-model curves in utils/train_results_ui.py.
    for parts in (("utils", "train_results_ui.py"), ("pages", "10_Report_Export.py")):
        src = _src(*parts)
        assert "auc(rec, prec)" not in src, parts
        assert "average_precision_score(" in src, parts


def test_the_tables_use_the_display_name():
    # `metric_display_names()` is `METRIC_DISPLAY_NAMES` naming the event.
    assert "comparison_df.rename(columns=metric_display_names())" in _src("pages", "10_Report_Export.py")
    # Train & Compare's tables (utils/train_results_ui.py) show no PR-AUC
    # column, so none can carry the bare key.
    ui = _src("utils", "train_results_ui.py")
    assert "'PR-AUC'" not in ui and '"PR-AUC"' not in ui


def test_the_methods_sentence_names_average_precision():
    from ml.publication import generate_methods_section

    text = generate_methods_section(
        data_config={"feature_cols": ["a"], "target_col": "y"},
        preprocessing_config={}, model_configs={"rf": {}}, split_config={},
        n_total=100, n_train=70, n_val=0, n_test=30,
        feature_names=["a"], target_name="y", task_type="classification",
        metrics_used=["Accuracy", "ROC-AUC", "PR-AUC"],
    )
    assert "Average precision (PR-AUC)" in text


def test_multiclass_auc_is_macro_one_vs_rest_on_both_pages():
    from sklearn.metrics import roc_auc_score
    from ml.eval import calculate_classification_metrics

    rng = np.random.RandomState(0)
    y = np.repeat([0, 1, 2], [60, 25, 15])
    proba = rng.dirichlet([1, 1, 1], size=100)
    # the rare class gets no signal, so macro (1/3 weight) and weighted (15%) differ
    proba[np.arange(100), y] += np.where(y == 2, 0.0, 0.6)
    proba /= proba.sum(axis=1, keepdims=True)
    m = calculate_classification_metrics(y, proba.argmax(axis=1), proba)
    macro = roc_auc_score(y, proba, multi_class="ovr", average="macro")
    weighted = roc_auc_score(y, proba, multi_class="ovr", average="weighted")
    assert abs(macro - weighted) > 1e-3
    assert m["ROC-AUC"] == pytest.approx(macro, abs=1e-12)

    sens = _src("pages", "08_Sensitivity_Analysis.py")
    assert 'multi_class="ovr", average="weighted"' not in sens
    assert 'multi_class="ovr", average="macro"' in sens
