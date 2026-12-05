"""F1 is the positive class's F1 for a binary outcome and macro F1 for more classes.

It was `f1_score(average="weighted")` everywhere: for a binary outcome that is
the support-weighted mean of BOTH classes' F1, dominated by the majority class,
and not the number a reader means by "F1". The owner's decision: binary F1 is
the positive class's, the class every other metric in the app is about (the
level that sorts last, `ml/splits.py`'s `classes[-1]`); more than two classes
is macro F1, the unweighted mean of the per-class F1s.

Every expected value is worked by hand from F1 = 2TP / (2TP + FP + FN).
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# Binary, imbalanced: 10 positives, 90 negatives.
# Positives: 6 predicted positive (TP = 6), 4 predicted negative (FN = 4).
# Negatives: 3 predicted positive (FP = 3), 87 predicted negative.
# Positive-class F1 = 12 / (12 + 3 + 4) = 12/19.
Y_BIN = np.array([1] * 10 + [0] * 90)
P_BIN = np.array([1] * 6 + [0] * 4 + [1] * 3 + [0] * 87)
F1_POSITIVE = 12 / 19

# Three classes.
#   class 0: TP 2 (rows 0,1), FP 1 (row 6), FN 2 (rows 2,3)  -> 4/7
#   class 1: TP 2 (rows 4,5), FP 2 (rows 2,9), FN 1 (row 6)  -> 4/7
#   class 2: TP 2 (rows 7,8), FP 1 (row 3), FN 1 (row 9)     -> 4/6
# Macro F1 = (4/7 + 4/7 + 2/3) / 3 = 38/63.
Y_3 = np.array([0, 0, 0, 0, 1, 1, 1, 2, 2, 2])
P_3 = np.array([0, 0, 1, 2, 1, 1, 0, 2, 2, 1])
F1_MACRO = 38 / 63


def test_binary_f1_is_the_positive_class():
    from ml.eval import f1_metric
    assert f1_metric(Y_BIN, P_BIN) == pytest.approx(F1_POSITIVE, abs=1e-12)


def test_text_labels_use_the_level_that_sorts_last():
    """Same rule as ml/splits.py: 'yes' is class 1 because it sorts after 'no'."""
    from ml.eval import f1_metric, positive_class_of
    yt = np.where(Y_BIN == 1, "yes", "no")
    yp = np.where(P_BIN == 1, "yes", "no")
    assert positive_class_of(yt) == "yes"
    assert f1_metric(yt, yp) == pytest.approx(F1_POSITIVE, abs=1e-12)


def test_three_classes_is_macro_f1():
    from ml.eval import f1_metric
    assert f1_metric(Y_3, P_3) == pytest.approx(F1_MACRO, abs=1e-12)


def test_the_reported_metric_is_the_new_one():
    from ml.eval import calculate_classification_metrics
    assert calculate_classification_metrics(Y_BIN, P_BIN)["F1"] == pytest.approx(F1_POSITIVE, abs=1e-12)
    assert calculate_classification_metrics(Y_3, P_3)["F1"] == pytest.approx(F1_MACRO, abs=1e-12)


def test_the_bootstrap_estimate_is_the_new_one():
    from ml.bootstrap import bootstrap_all_classification_metrics
    res = bootstrap_all_classification_metrics(Y_BIN, P_BIN, n_resamples=60)
    assert res["F1"].estimate == pytest.approx(F1_POSITIVE, abs=1e-12)


def test_a_majority_class_baseline_scores_zero_positive_class_f1():
    """Predicting all negatives: TP = 0, so F1 = 0 (the weighted F1 was about 0.85)."""
    from ml.baseline_models import train_baseline_models
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 1))
    y = np.array(([1] + [0] * 9) * 20)          # 10% positive in both halves
    out = train_baseline_models(X[:100], y[:100], X[100:], y[100:],
                                task_type="classification", n_bootstrap=50)
    assert out["Baseline: Majority Class"]["metrics"]["F1"] == 0.0


def test_a_resample_missing_the_positive_class_is_not_scored_on_the_other_class():
    """The classes come from the whole sample, not from each resample.

    A resample with no positive row and no positive prediction would otherwise
    see one class, call it 'positive', and score the NEGATIVE class's F1 (1.0).
    """
    from ml.eval import f1_metric
    yt = np.array([0, 0, 0, 0])
    yp = np.array([0, 0, 0, 0])
    assert f1_metric(yt, yp, classes=[0, 1]) == 0.0


def test_the_label_names_the_class_or_says_macro():
    from ml.eval import f1_label
    assert f1_label(["no", "yes"], positive_name="yes") == "F1 (event: yes)"
    assert f1_label([0, 1]) == "F1 (event: 1)"
    assert f1_label([0, 1, 2]) == "Macro F1"


def test_the_eda_probe_names_its_f1():
    from ml.eda_actions import quick_probe_baselines
    from ml.eda_recommender import compute_dataset_signals
    rng = np.random.default_rng(1)
    n = 300
    x = rng.normal(size=n)
    df = pd.DataFrame({"x": x, "z": rng.normal(size=n),
                       "y": np.where(x + rng.normal(0, 1, n) > 1.0, "yes", "no")})
    signals = compute_dataset_signals(df, "y", "classification", "cross_sectional", None)
    result = quick_probe_baselines(df, "y", ["x", "z"], signals, {})
    tables = [f[1] for f in result.get("figures", []) if f[0] == "table"]
    cols = set().union(*[set(t.columns) for t in tables]) if tables else set()
    assert "F1 (weighted)" not in cols
    # 'yes' is the conventional event of a yes/no outcome, and the label says so.
    assert "F1 (event: yes)" in cols


def _source(*parts):
    with open(os.path.join(ROOT, *parts), encoding="utf-8") as fh:
        return fh.read()


def test_no_weighted_f1_is_left_in_classic():
    for parts in (("ml", "eval.py"), ("ml", "bootstrap.py"), ("ml", "baseline_models.py"),
                  ("ml", "eda_actions.py"), ("pages", "08_Sensitivity_Analysis.py")):
        calls = [line for line in _source(*parts).splitlines()
                 if "f1_score(" in line and "weighted" in line]
        assert not calls, (parts, calls)


# ── the name reaches every surface that prints F1 ───────────────────────────

@pytest.fixture
def labeled_session():
    import streamlit as st
    from ml.eval import F1_LABEL_KEY
    st.session_state.clear()
    st.session_state[F1_LABEL_KEY] = "F1 (positive class: yes)"
    yield "F1 (positive class: yes)"
    st.session_state.clear()


def test_without_a_session_label_the_generic_name_stands():
    import streamlit as st
    from ml.eval import f1_display_name
    st.session_state.clear()
    assert f1_display_name() == "F1"
    assert f1_display_name("F1 score") == "F1 score"


def test_the_manuscript_metric_list_and_latex_header_name_the_class(labeled_session):
    from ml.latex_report import _format_metrics_list, _metrics_to_latex_table
    results = {"logreg": {"metrics": {"Accuracy": 0.9, "F1": 0.6, "ROC-AUC": 0.8}}}
    assert labeled_session in _format_metrics_list(results, "classification")
    assert labeled_session in _metrics_to_latex_table(results, task_type="classification")


def test_the_coach_names_the_class_without_moving_its_threshold(labeled_session):
    # The detector this used to exercise (prefer-simpler) was retired in K7;
    # the overfitting finding is the coach's remaining F1 sentence, used when a
    # model gives no probabilities and so no AUC.
    from ml.model_coach import _detect_overfit
    results = {'svc': {'metrics': {'F1': 0.60}, 'train_metrics': {'F1': 0.90}}}
    f = _detect_overfit(results, 'classification', gap_threshold=0.10)
    assert len(f) == 1 and labeled_session in f[0]['finding']
    near = {'svc': {'metrics': {'F1': 0.85}, 'train_metrics': {'F1': 0.90}}}
    assert _detect_overfit(near, 'classification', gap_threshold=0.10) == []


def test_train_and_compare_records_the_label_and_names_its_columns():
    src = _source("pages", "06_Train_and_Compare.py")
    assert "st.session_state[_F1_LABEL_KEY] = _f1_label(" in src
    assert "classes=st.session_state.get('f1_classes')" in src
    # K7: the results tables are built in utils/train_results_ui.py, and every
    # F1 column there is headed by the recorded label.
    ui = _source("utils", "train_results_ui.py")
    assert 'up.metric_label(m, _f1_name())' in ui
    assert 'f"{_f1_name()} at 0.5 [95% CI]"' in ui
    report = _source("pages", "10_Report_Export.py")
    # The report's headline is composed by `ml.headline_metrics`, which
    # names F1 by the recorded label.
    assert "_report_headline(best_model_key)" in report
    assert "f1_display_name()" in _source("ml", "headline_metrics.py")
    assert "rename(columns={'F1': f1_display_name()})" in report
