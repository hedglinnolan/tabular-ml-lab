"""The Wilcoxon signed-rank and rank-sum tests follow R 4.6.0's wilcox.test.

Owner decision (Dec 2026): R 4.6.0's defaults, the R the app is verified
against. R 4.6.0 computes exact conditional p-values when there are ties
(NEWS 4.6.0: "wilcox.test() can now perform exact (conditional) inference in
case of ties"), where R 4.0-4.5 fell back to the normal approximation.

The rules, read from stats:::wilcox.test.default and its helpers in R 4.6.0
(exact = NULL, correct = TRUE), are written out above `RankTestResult` in
ml/stats_tests.py. In short:

  signed rank: exact when n < 50 (zeros counted); zeros ranked, then dropped
    from the sign permutation; conditional on ties; else normal approximation
    without zeros, tie-corrected, continuity-corrected. Statistic V.
  rank sum:    exact when both n < 50, conditional on ties; else normal
    approximation, tie-corrected, continuity-corrected. Statistic W.

Every number below is printed by tests/r/wilcoxon_reference.R (R 4.6.0) and
pinned at an absolute difference of 1e-12 or less.
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from ml.stats_tests import (paired_location_test, rank_statistic_name,  # noqa: E402
                            two_sample_location_test, wilcoxon_rank_sum_test,
                            wilcoxon_signed_rank_test)


def seq_mod(n, a, m, off, scale=1):
    """R: (((seq_len(n) * a) %% m) + off) / scale, in exact integer arithmetic."""
    i = np.arange(1, n + 1)
    return (((i * a) % m) + off) / scale


X9 = np.array([1.83, 0.50, 1.62, 2.48, 1.68, 1.88, 1.55, 3.06, 1.30])
Y9 = np.array([0.878, 0.647, 0.598, 2.05, 1.06, 1.29, 1.06, 3.14, 1.29])

SIGNED_DATA = {
    "depression_n9": X9 - Y9,
    "ties_n10": np.array([1, 2, 2, 3, -1, 4, 5, 5, -2, 6], float),
    "zeros_n10": np.array([0, 1.5, 2.1, -0.3, 0, 3.2, 1.1, 2.7, -0.8, 1.9]),
    "distinct_n49": seq_mod(49, 37, 101, -30.25),
    "distinct_n50": seq_mod(50, 37, 101, -30.25),
    "ties_n49": seq_mod(49, 37, 11, -4.5),
    "tieszeros_n49": seq_mod(49, 37, 11, -4),
    "zeros_n52_47_nonzero": np.r_[np.zeros(5), seq_mod(47, 37, 101, -30.25)],
    "tieszeros_n60": seq_mod(60, 37, 11, -4),
}
RANKSUM_DATA = {
    "example_10_5": (np.array([0.80, 0.83, 1.89, 1.04, 1.45, 1.38, 1.91, 1.64, 0.73, 1.46]),
                     np.array([1.15, 0.88, 0.90, 0.74, 1.21])),
    "ties_6_7": (np.array([1, 2, 2, 3, 4, 5], float), np.array([2, 3, 3, 6, 7, 7, 8], float)),
    "distinct_49_49": (seq_mod(49, 37, 101, 0.25), seq_mod(49, 53, 103, 0.5)),
    "ties_49_49": (seq_mod(49, 37, 13, 0), seq_mod(49, 53, 13, 1)),
    "distinct_50_30": (seq_mod(50, 37, 101, 0.25), seq_mod(30, 53, 103, 0.5)),
    "ties_10_60": (seq_mod(10, 37, 13, 0), seq_mod(60, 53, 13, 1)),
}

EX_V = "Wilcoxon signed rank exact test"
CC_V = "Wilcoxon signed rank test with continuity correction"
EX_W = "Wilcoxon rank sum exact test"
CC_W = "Wilcoxon rank sum test with continuity correction"

# (name, alternative): (statistic, p-value, R's method), R 4.6.0
R_SIGNED = {
    ("depression_n9", "two-sided"): (40, 0.0390625, EX_V),
    ("depression_n9", "less"): (40, 0.986328125, EX_V),
    ("depression_n9", "greater"): (40, 0.01953125, EX_V),
    ("ties_n10", "two-sided"): (49.5, 0.025390625, EX_V),
    ("ties_n10", "less"): (49.5, 0.9931640625, EX_V),
    ("ties_n10", "greater"): (49.5, 0.0126953125, EX_V),
    ("zeros_n10", "two-sided"): (45, 0.0546875, EX_V),
    ("zeros_n10", "less"): (45, 0.98046875, EX_V),
    ("zeros_n10", "greater"): (45, 0.02734375, EX_V),
    ("distinct_n49", "two-sided"): (1009, 3.7321372207799193e-05, EX_V),
    ("distinct_n49", "less"): (1009, 0.99998227360949166, EX_V),
    ("distinct_n49", "greater"): (1009, 1.8660686103899596e-05, EX_V),
    ("distinct_n50", "two-sided"): (1046, 8.1979714694924155e-05, CC_V),
    ("distinct_n50", "less"): (1046, 0.99996062801141228, CC_V),
    ("distinct_n50", "greater"): (1046, 4.0989857347513638e-05, CC_V),
    ("ties_n49", "two-sided"): (728, 0.25234871352372323, EX_V),
    ("ties_n49", "less"): (728, 0.8750039071802469, EX_V),
    ("ties_n49", "greater"): (728, 0.12617435676186162, EX_V),
    ("tieszeros_n49", "two-sided"): (817, 0.033694649050403314, EX_V),
    ("tieszeros_n49", "less"): (817, 0.98335432978666404, EX_V),
    ("tieszeros_n49", "greater"): (817, 0.016847324525201657, EX_V),
    ("zeros_n52_47_nonzero", "two-sided"): (912, 0.00023571562112634226, CC_V),
    ("zeros_n52_47_nonzero", "less"): (912, 0.99988693590458533, CC_V),
    ("zeros_n52_47_nonzero", "greater"): (912, 0.00011785781056312993, CC_V),
    ("tieszeros_n60", "two-sided"): (1020.5, 0.016433722792550842, CC_V),
    ("tieszeros_n60", "less"): (1020.5, 0.99197515173456219, CC_V),
    ("tieszeros_n60", "greater"): (1020.5, 0.0082168613962754072, CC_V),
}
R_RANKSUM = {
    ("example_10_5", "two-sided"): (35, 0.2544122544122544, EX_W),
    ("example_10_5", "less"): (35, 0.89676989676989671, EX_W),
    ("example_10_5", "greater"): (35, 0.1272061272061272, EX_W),
    ("ties_6_7", "two-sided"): (9, 0.087412587412587409, EX_W),
    ("ties_6_7", "less"): (9, 0.043706293706293704, EX_W),
    ("ties_6_7", "greater"): (9, 0.965034965034965, EX_W),
    ("distinct_49_49", "two-sided"): (1286, 0.54751439594303297, EX_W),
    ("distinct_49_49", "less"): (1286, 0.72859633356838938, EX_W),
    ("distinct_49_49", "greater"): (1286, 0.27375719797151649, EX_W),
    ("ties_49_49", "two-sided"): (1086, 0.41725666044915055, EX_W),
    ("ties_49_49", "less"): (1086, 0.20862833022457528, EX_W),
    ("ties_49_49", "greater"): (1086, 0.79239270649943472, EX_W),
    ("distinct_50_30", "two-sided"): (769, 0.8541276171260932, CC_W),
    ("distinct_50_30", "less"): (769, 0.57683084281686703, CC_W),
    ("distinct_50_30", "greater"): (769, 0.42706380856304654, CC_W),
    ("ties_10_60", "two-sided"): (321, 0.73002496736005118, CC_W),
    ("ties_10_60", "less"): (321, 0.64129636905918119, CC_W),
    ("ties_10_60", "greater"): (321, 0.36501248368002559, CC_W),
}


@pytest.mark.parametrize("key", sorted(R_SIGNED), ids=lambda k: f"{k[0]}-{k[1]}")
def test_signed_rank_matches_r_4_6(key):
    name, alt = key
    v, p, method = R_SIGNED[key]
    res = wilcoxon_signed_rank_test(SIGNED_DATA[name], alt)
    assert res.statistic == v
    assert res.statistic_name == "V"
    assert abs(res.p_value - p) <= 1e-12
    assert res.method == method


@pytest.mark.parametrize("key", sorted(R_RANKSUM), ids=lambda k: f"{k[0]}-{k[1]}")
def test_rank_sum_matches_r_4_6(key):
    name, alt = key
    w, p, method = R_RANKSUM[key]
    x, y = RANKSUM_DATA[name]
    res = wilcoxon_rank_sum_test(x, y, alt)
    assert res.statistic == w
    assert res.statistic_name == "W"
    assert abs(res.p_value - p) <= 1e-12
    assert res.method == method


def test_the_paired_test_is_the_signed_rank_test_of_the_differences():
    # R: wilcox.test(x, y, paired = TRUE) -> V = 40, p = 0.0390625
    stat, p, name = paired_location_test(X9 - Y9, parametric=False)
    assert (stat, p) == (40.0, 0.0390625)
    assert name == "Wilcoxon signed-rank, exact"


def test_the_exact_threshold_counts_zero_differences():
    """47 nonzero differences and 5 zeros: n = 52, so R uses the normal approximation."""
    res = wilcoxon_signed_rank_test(SIGNED_DATA["zeros_n52_47_nonzero"])
    assert not res.exact and res.zeros == 5 and res.n == 52


def test_the_labels_say_which_distribution_applied():
    assert wilcoxon_signed_rank_test(SIGNED_DATA["depression_n9"]).label == "Wilcoxon signed-rank, exact"
    assert wilcoxon_signed_rank_test(SIGNED_DATA["ties_n10"]).label == (
        "Wilcoxon signed-rank, exact conditional on ties")
    assert wilcoxon_signed_rank_test(SIGNED_DATA["tieszeros_n60"]).label == (
        "Wilcoxon signed-rank, normal approximation with continuity correction")
    assert wilcoxon_rank_sum_test(*RANKSUM_DATA["ties_6_7"]).label == (
        "Wilcoxon rank-sum (Mann-Whitney), exact conditional on ties")
    assert rank_statistic_name("Wilcoxon rank-sum (Mann-Whitney), exact") == "W"
    assert rank_statistic_name("Wilcoxon signed-rank, exact") == "V"
    assert rank_statistic_name("t-test (ind.)") == ""


def test_all_zero_differences_give_r_s_answer():
    res = wilcoxon_signed_rank_test(np.zeros(6))
    assert (res.statistic, res.p_value) == (0.0, 1.0)      # R: V = 0, p-value = 1


# ── every call site ────────────────────────────────────────────────────────

def test_the_two_group_comparison_is_r_s_rank_sum_test():
    """Hypothesis Testing's two-sample test and the missingness screen use this."""
    x, y = RANKSUM_DATA["ties_6_7"]
    stat, p, name = two_sample_location_test(x, y, parametric=False)
    assert stat == 9.0 and abs(p - 0.087412587412587409) <= 1e-12
    assert name == "Wilcoxon rank-sum (Mann-Whitney), exact conditional on ties"


def test_the_missingness_screen_reports_r_s_rank_sum_test():
    from ml.eda_actions import missingness_target_association

    rng = np.random.default_rng(0)
    n = 80
    df = pd.DataFrame({"y": np.exp(rng.normal(size=n)) * 10,
                       "a": rng.normal(size=n)})
    df.loc[df.index[:25], "a"] = np.nan
    out = missingness_target_association(df, "y", "regression", min_group_n=20)
    row = out["table"].iloc[0]
    missing = df.loc[df["a"].isna(), "y"].to_numpy()
    present = df.loc[df["a"].notna(), "y"].to_numpy()
    ref = wilcoxon_rank_sum_test(missing, present)
    assert row["Test"] == ref.label
    assert abs(row["p-value"] - ref.p_value) <= 1e-12


def test_the_cv_model_comparison_runs_no_signed_rank_test():
    """Fold scores get no p-values (fix/fold-scores-get-no-p-values).

    The models' cross-validation comparison reports fold-by-fold differences
    only. Fold scores share training rows, so a signed-rank test on them would
    give p-values that are too small; R's rule does not change that, so the
    comparison runs no Wilcoxon test at all.
    """
    import ml.eval as ev

    assert not hasattr(ev, "compare_models_paired_cv")
    a = np.full(10, 0.8)
    b = a - np.array([0.01, 0.01, 0.01, 0.01, 0.01, 0.02, 0.02, 0.02, -0.01, 0.5])
    res = ev.cv_fold_differences(
        ["m1", "m2"],
        {"m1": {"cv_results": {"scores": a}}, "m2": {"cv_results": {"scores": b}}})
    out = res[("m1", "m2")]
    assert not {"p", "stat", "test_name"} & set(out)
    assert out["fold_deltas"] == pytest.approx(list(a - b), abs=1e-12)


def test_table_one_uses_r_s_rank_sum_test_for_a_skewed_variable():
    from ml.table_one import Table1Config, generate_table1

    g1 = [1, 1, 1, 1, 2, 2, 3, 10, 20, 40, 1, 1]
    g2 = [1, 2, 2, 3, 3, 4, 30, 50, 60, 80, 2, 2]
    df = pd.DataFrame({"x": np.array(g1 + g2, float), "g": ["a"] * 12 + ["b"] * 12})
    _, meta = generate_table1(df, Table1Config(grouping_var="g", continuous_vars=["x"]))
    ref = wilcoxon_rank_sum_test(np.array(g1, float), np.array(g2, float))
    assert meta["tests_used"]["x"] == ref.label
    assert abs(meta["raw_p_values"]["x"] - ref.p_value) <= 1e-12


def test_the_hypothesis_page_shows_the_statistic_r_reports():
    src = open(os.path.join(ROOT, "pages", "09_Hypothesis_Testing.py"), encoding="utf-8").read()
    assert src.count("rank_statistic_name(results['test_name'])") == 2
    assert "Test Statistic ({_sn2})" in src


def test_no_page_or_module_calls_scipy_s_rank_tests_directly():
    import re
    hits = []
    for folder in ("ml", "pages", "utils"):
        for dirpath, _, files in os.walk(os.path.join(ROOT, folder)):
            for f in files:
                if f.endswith(".py"):
                    text = open(os.path.join(dirpath, f), encoding="utf-8").read()
                    if re.search(r"stats\.(mannwhitneyu|wilcoxon|ranksums)\(", text):
                        hits.append(os.path.join(dirpath, f))
    assert not hits, hits
