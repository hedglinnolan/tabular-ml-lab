"""The seed-sensitivity table's mean and range match base R.

tests/r/sample_sd_reference.R (R 4.6.0, ``Rscript --vanilla``) prints
mean(c(1.00, 1.99, 2.23, 5.56)) = 2.695 and range 1.00 to 5.56 for the four
non-baseline seeds below. The table prints four decimals, so the strings are
compared exactly. The SD column is pinned on
fix/standard-deviations-use-n-minus-1 (sd() = 1.9828; main divides by n).
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def test_seed_table_mean_range_and_baseline_match_r():
    from ml.sensitivity import sensitivity_random_seeds, sensitivity_summary_table

    analysis = sensitivity_random_seeds(
        train_fn=lambda seed: seed,
        eval_fn=lambda m: {"RMSE": {42: 2.00, 0: 1.00, 99: 1.99, 123: 2.23, 456: 5.56}[m]},
        seeds=[0, 99, 123, 456], baseline_seed=42)
    row = sensitivity_summary_table([analysis], "RMSE").iloc[0]
    assert row["Baseline"] == "2.0000"
    assert row["Mean"] == "2.6950"
    assert row["Range"] == "[1.0000, 5.5600]"
    assert row["N variations"] == 4
