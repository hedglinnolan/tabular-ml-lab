"""Importance rank agreement and the multiplicity arithmetic match base R.

Expected values are printed by tests/r/importance_rank_reference.R and
tests/r/multiplicity_reference.R (R 4.6.0, ``Rscript --vanilla``):

* Spearman's rho with mid-ranks and its p-value from
  ``cor.test(method = "spearman", exact = FALSE)``, the t approximation SciPy's
  spearmanr uses (R's default for an untied pair under n = 1290 is the exact
  null distribution, which gives a different p; the script prints both); the
  top-k overlap from ``order(decreasing = TRUE)``;
* alpha * n, 1 - (1 - alpha)^n, and ``p.adjust`` for "BH", "BY", "bonferroni"
  and "holm" on a family with tied p-values.

Tolerance 1e-12 (closed-form arithmetic; the Spearman p-value is a t tail
probability, compared at 1e-9 relative).
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

TOL = 1e-12

IMP_A = [0.120, 0.045, 0.300, 0.010, 0.045, 0.200, 0.002, 0.080]
IMP_B = [0.100, 0.060, 0.250, 0.030, 0.020, 0.150, 0.005, 0.110]
R_RHO = 0.93414848429234199
R_RHO_P = 0.00067910574523109694
R_TOP3_OVERLAP = 2


def test_importance_rank_agreement_matches_r():
    from ml.eval import compare_importance_ranks

    names = [f"f{i}" for i in range(8)]
    out = compare_importance_ranks(
        ["rf", "xgb"],
        {"rf": {"importances_mean": np.array(IMP_A)},
         "xgb": {"importances_mean": np.array(IMP_B)}},
        {"rf": names, "xgb": names}, top_k=3)
    pair = out[("rf", "xgb")]
    assert pair["spearman"] == pytest.approx(R_RHO, abs=TOL)
    assert pair["spearman_p"] == pytest.approx(R_RHO_P, rel=1e-9)
    assert pair["top_k_overlap"] == R_TOP3_OVERLAP


N = [1, 5, 20, 3000]
R_EXPECTED_05 = [0.050000000000000003, 0.25, 1, 150]
R_FWER_05 = [0.050000000000000044, 0.22621906250000023, 0.64151407759145807, 1]
R_FWER_01 = [0.010000000000000009, 0.049009950100000088, 0.18209306240276923,
             0.99999999999991951]

P = [0.001, 0.008, 0.039, 0.041, 0.041, 0.042, 0.06, 0.074, 0.205, 0.5]
R_ADJUSTED = {
    "fdr_bh": [0.01, 0.040000000000000001, 0.070000000000000007, 0.070000000000000007,
               0.070000000000000007, 0.070000000000000007, 0.085714285714285715,
               0.092499999999999999, 0.22777777777777777, 0.5],
    "fdr_by": [0.029289682539682539, 0.11715873015873016, 0.20502777777777778,
               0.20502777777777778, 0.20502777777777778, 0.20502777777777778,
               0.25105442176870746, 0.27092956349206349, 0.66715388007054666, 1],
    "bonferroni": [0.01, 0.080000000000000002, 0.39000000000000001, 0.41000000000000003,
                   0.41000000000000003, 0.42000000000000004, 0.59999999999999998,
                   0.73999999999999999, 1, 1],
    "holm": [0.01, 0.072000000000000008, 0.312, 0.312, 0.312, 0.312, 0.312, 0.312,
             0.40999999999999998, 0.5],
}


def test_expected_by_chance_and_family_wise_error_match_r():
    from ml.multiplicity import expected_by_chance, family_wise_error_rate

    np.testing.assert_allclose([expected_by_chance(n, 0.05) for n in N], R_EXPECTED_05,
                               rtol=0, atol=TOL)
    np.testing.assert_allclose([family_wise_error_rate(n, 0.05) for n in N], R_FWER_05,
                               rtol=0, atol=TOL)
    np.testing.assert_allclose([family_wise_error_rate(n, 0.01) for n in N], R_FWER_01,
                               rtol=0, atol=TOL)


@pytest.mark.parametrize("method", list(R_ADJUSTED))
def test_adjusted_p_values_match_p_adjust(method):
    from ml.multiplicity import adjust

    tests = [{"test_name": "t", "variable": f"v{i}", "p_value": p} for i, p in enumerate(P)]
    out = adjust(tests, method=method)
    q = [t["q_value"] for t in out["tests"]]
    np.testing.assert_allclose(q, R_ADJUSTED[method], rtol=0, atol=TOL)
    if method == "fdr_bh":
        assert out["n_significant"] == 2
        assert out["expected_by_chance"] == pytest.approx(0.5, abs=TOL)
