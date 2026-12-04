"""Cross-validation fold scores are compared by their differences, never by a p-value.

A reader asked what "negligible loss" and model comparisons rest on. The app
ran a paired t-test or Wilcoxon test on the fold scores of two models and
printed `p` and `Significant: Yes/No`. The folds of one cross-validation share
most of their training rows, so the scores are not independent and those
p-values are too small (Nadeau & Bengio, 2003). The comparison now shows the
fold-by-fold differences and their spread, with no test.

Expected numbers are worked by hand from the fold scores below.
"""
import ast
import math
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

A = [0.80, 0.82, 0.78, 0.85, 0.81]
B = [0.79, 0.80, 0.80, 0.83, 0.80]
# A - B per fold: +0.01, +0.02, -0.02, +0.02, +0.01
# mean = 0.04 / 5 = 0.008
# deviations from the mean: 0.002, 0.012, -0.028, 0.012, 0.002
# sum of squares = 4e-6 + 1.44e-4 + 7.84e-4 + 1.44e-4 + 4e-6 = 1.08e-3
# sample SD = sqrt(1.08e-3 / 4) = sqrt(2.7e-4)
EXPECTED_DELTAS = [0.01, 0.02, -0.02, 0.02, 0.01]
EXPECTED_MEAN = 0.008
EXPECTED_SD = math.sqrt(2.7e-4)


def _results(**scores):
    return {k: {"cv_results": {"scores": np.asarray(v, dtype=float)}} for k, v in scores.items()}


def test_the_differences_are_the_fold_by_fold_subtraction():
    from ml.eval import cv_fold_differences
    d = cv_fold_differences(["a", "b"], _results(a=A, b=B))[("a", "b")]
    assert d["fold_deltas"] == pytest.approx(EXPECTED_DELTAS, abs=1e-12)
    assert d["mean_delta"] == pytest.approx(EXPECTED_MEAN, abs=1e-12)
    assert d["sd_delta"] == pytest.approx(EXPECTED_SD, abs=1e-12)
    assert d["min_delta"] == pytest.approx(-0.02, abs=1e-12)
    assert d["max_delta"] == pytest.approx(0.02, abs=1e-12)
    assert d["n_a_higher"] == 4
    assert d["n_folds"] == 5 and d["n_paired"] == 5


def test_no_test_statistic_or_p_value_comes_back():
    from ml.eval import cv_fold_differences
    d = cv_fold_differences(["a", "b"], _results(a=A, b=B))[("a", "b")]
    assert not {"p", "stat", "test_name", "significant"} & set(d)


def test_the_paired_test_on_fold_scores_is_gone_from_the_engine():
    import ml.eval as ev
    assert not hasattr(ev, "compare_models_paired_cv")


def test_an_unpaired_fold_withholds_the_summary_but_keeps_the_count():
    """Both ways: complete pairs are summarized, an incomplete one is not."""
    from ml.eval import cv_fold_differences
    holed = [0.81, np.nan, 0.79, 0.84, np.nan]
    d = cv_fold_differences(["a", "b", "c"], _results(a=A, b=B, c=holed))
    assert np.isfinite(d[("a", "b")]["mean_delta"])
    ac = d[("a", "c")]
    assert ac["n_folds"] == 5 and ac["n_paired"] == 3
    for key in ("mean_delta", "sd_delta", "min_delta", "max_delta"):
        assert not np.isfinite(ac[key]), key
    assert ac["n_a_higher"] is None


def test_the_rows_both_surfaces_print_carry_no_p_value():
    from ml.eval import cv_fold_differences, fold_difference_rows
    holed = [0.81, np.nan, 0.79, 0.84, np.nan]
    rows = fold_difference_rows(cv_fold_differences(["a", "b", "c"], _results(a=A, b=B, c=holed)))
    assert len(rows) == 3
    columns = set(rows[0])
    assert not any(c.strip().lower() in {"p", "p-value", "significant", "test"} for c in columns)
    ab = rows[0]
    assert ab["Model A"] == "A" and ab["Model B"] == "B"
    assert ab["Mean Δ (A − B)"] == "+0.0080"
    assert ab["SD of Δ"] == f"{EXPECTED_SD:.4f}"
    assert ab["Per-fold Δ"] == "+0.0100, +0.0200, -0.0200, +0.0200, +0.0100"
    assert ab["A scored higher"] == "4 of 5 folds"
    ac = next(r for r in rows if r["Model B"] == "C")
    assert ac["Mean Δ (A − B)"] == "—"
    assert ac["Folds paired"] == "3 / 5"
    assert "unpaired" in ac["Per-fold Δ"]


def _page_source(name):
    with open(os.path.join(ROOT, "pages", name), encoding="utf-8") as fh:
        return fh.read()


@pytest.mark.parametrize("name", ["06_Train_and_Compare.py", "10_Report_Export.py"])
def test_neither_surface_runs_or_prints_a_test_on_fold_scores(name):
    src = _page_source(name)
    ast.parse(src, filename=name)
    assert "compare_models_paired_cv" not in src
    assert "paired_location_test" not in src
    if name == "06_Train_and_Compare.py":
        # K7: Train & Compare's results live in utils/train_results_ui.py and
        # compare every model with the best one, fold by fold
        # (`ml.unseen_performance.differences_from_best`), with no test.
        with open(os.path.join(ROOT, "utils", "train_results_ui.py"), encoding="utf-8") as fh:
            src = fh.read()
        anchor = "differences_from_best"
    else:
        assert "cv_fold_differences" in src and "fold_difference_rows" in src
        anchor = "cv_fold_differences"
    assert "compare_models_paired_cv" not in src and "paired_location_test" not in src
    i = src.index(anchor)
    block = src[i:i + 4000]
    for marker in ("Significant", "p < 0.05", "_p_ok", "format_pvalue"):
        assert marker not in block, f"{name} still prints {marker!r} beside the fold comparison"


def test_the_landing_page_does_not_promise_a_statistical_comparison():
    with open(os.path.join(ROOT, "app.py"), encoding="utf-8") as fh:
        src = fh.read()
    assert "Cross-validation with statistical comparisons" not in src
    assert "fold-by-fold differences" in src


def test_the_hypothesis_page_keeps_its_paired_test():
    """Paired before/after measurements are really paired; that test stays."""
    src = _page_source("09_Hypothesis_Testing.py")
    assert "paired_location_test(" in src
    from ml.stats_tests import paired_location_test
    stat, p, name = paired_location_test(np.array([1.0, 2.0, 3.0, 4.0, 6.0]), parametric=True)
    assert name == "paired t-test" and 0 < p < 1
