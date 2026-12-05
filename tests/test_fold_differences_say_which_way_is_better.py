"""The fold-difference table says whether a higher score is the better one.

The exported report's table had a column "A scored higher" for every score,
so for RMSE it counted the folds where A did worse under a heading that reads
as praise. The column is now worded by the score's direction: "A's RMSE is
higher, i.e. worse", "A's accuracy is higher, i.e. better", and the note
under the heading says which sign of Δ favors A.
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RMSE_A = [4.1, 4.3, 3.9, 4.4, 4.2]
RMSE_B = [4.0, 4.1, 4.0, 4.2, 4.1]


def _results(metric, **scores):
    return {name: {"cv_results": {"scores": s, "metric": metric}}
            for name, s in scores.items()}


def test_rmse_says_a_higher_score_is_worse():
    from ml.eval import cv_fold_differences, fold_difference_rows
    rows = fold_difference_rows(cv_fold_differences(["a", "b"], _results("RMSE", a=RMSE_A, b=RMSE_B)))
    assert "A scored higher" not in rows[0]
    assert rows[0]["A's RMSE is higher, i.e. worse"] == "4 of 5 folds"


def test_accuracy_says_a_higher_score_is_better():
    from ml.eval import cv_fold_differences, fold_difference_rows
    rows = fold_difference_rows(cv_fold_differences(
        ["a", "b"], _results("Accuracy", a=[0.8, 0.9, 0.7], b=[0.7, 0.8, 0.9])))
    assert rows[0]["A's accuracy is higher, i.e. better"] == "2 of 3 folds"


def test_results_saved_without_a_metric_take_the_one_the_report_passes():
    from ml.eval import cv_fold_differences, fold_difference_rows
    bare = {n: {"cv_results": {"scores": s}} for n, s in (("a", RMSE_A), ("b", RMSE_B))}
    rows = fold_difference_rows(cv_fold_differences(["a", "b"], bare), metric="RMSE")
    assert "A's RMSE is higher, i.e. worse" in rows[0]


def test_the_note_says_which_sign_favors_a():
    from ml.eval import fold_difference_direction
    assert "lower is better, so a positive Δ means A did worse" in fold_difference_direction("RMSE")
    assert "higher is better, so a positive Δ means A did better" in fold_difference_direction("Accuracy")
    assert fold_difference_direction(None) == ""


def test_the_export_words_the_table_by_direction():
    with open(os.path.join(ROOT, "pages", "10_Report_Export.py"), encoding="utf-8") as fh:
        src = fh.read()
    assert "fold_difference_direction(_fd_metric)" in src
    assert "metric=_fd_metric" in src
