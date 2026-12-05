"""Overlap of two separate confidence intervals is not a test of their difference.

Two intervals can overlap while the difference between the estimates is
reliably non-zero, most of all when both models are scored on the same test
rows (the estimates are positively correlated, so the difference is more
precise than either score). Non-overlap is consistent with a difference but is
not itself a test of it. The text the user reads says what overlap does and
does not show; it no longer calls overlap "no statistically significant
difference" or non-overlap "significantly outperforms".
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class _CI:
    def __init__(self, lo, hi):
        self.ci_lower, self.ci_upper = lo, hi


def _coach_finding():
    from ml.model_coach import run_post_training_diagnostics

    boot = {"ridge": {"RMSE": _CI(1.8, 2.4)}, "rf": {"RMSE": _CI(1.9, 2.6)}}
    results = {"ridge": {"metrics": {"RMSE": 2.0}}, "rf": {"metrics": {"RMSE": 2.1}}}
    f = run_post_training_diagnostics(results, "regression", bootstrap_results=boot)
    return next(x for x in f if x["id"] == "train_ci_overlap_top_models")


def test_the_coach_says_overlap_is_not_a_test():
    hit = _coach_finding()
    text = " ".join(str(hit[k]) for k in ("finding", "implication", "recommended_action",
                                          "manuscript_text"))
    assert "not a test of their difference" in hit["finding"]
    assert "not a test of their difference" in hit["manuscript_text"]
    assert "[1.800, 2.400]" in hit["finding"]
    assert "over-interprets noise" not in text
    assert "significan" not in text.lower()


def test_the_train_page_does_not_read_overlap_as_a_test():
    # The Train page's results are built in utils/train_results_ui.py since the
    # Train & Compare redesign, which dropped the page's interval-comparison
    # verdicts altogether; the coach finding above is where overlap is read now.
    for src in ((ROOT / "pages" / "06_Train_and_Compare.py").read_text(encoding="utf-8"),
                (ROOT / "utils" / "train_results_ui.py").read_text(encoding="utf-8")):
        assert "no statistically significant performance difference" not in src
        assert "significantly outperforms" not in src
        assert "Models Perform Similarly" not in src
        assert "Clear Winner" not in src


def test_the_theory_text_does_not_either():
    page = (ROOT / "pages" / "11_Theory_Reference.py").read_text(encoding="utf-8")
    anchors = (ROOT / "utils" / "theory_anchors.py").read_text(encoding="utf-8")
    assert "overlap substantially, the difference between them is not reliable" not in page
    assert "the evidence that \"\n            \"one is truly better is weak" not in anchors
    assert "one is truly better is weak" not in anchors
    assert "means the difference may not be real" not in anchors
    assert "not a test of their difference" in page
    assert "not a test of their difference" in anchors
