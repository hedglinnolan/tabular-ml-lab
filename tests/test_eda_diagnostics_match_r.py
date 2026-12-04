"""The EDA diagnostics the app computes itself match base R.

Expected values are printed by these scripts (R 4.6.0, ``Rscript --vanilla``):

* tests/r/missingness_screen_reference.R: per-column Fisher or chi-square
  p-values, the largest class-share gap, and the Benjamini-Hochberg q-values
  the app computes by hand, against ``p.adjust(p, "BH")``; for a numeric
  outcome, the missing and present means and their difference;
* tests/r/vif_reference.R: 1 / (1 - R^2_j) after median filling, as car::vif;
* tests/r/residual_normality_reference.R: ``shapiro.test(residuals(lm(...)))``;
* tests/r/influence_reference.R: ``hatvalues(lm(...))``.

The data are built from a low-discrepancy sequence that R and Python evaluate
with the same floating-point operations. Tolerances: 1e-12 for closed-form
arithmetic; 1e-9 relative for p-values (Fisher and chi-square tail sums, and
the BH q-values built from them); Shapiro-Wilk 1e-9 (both sides run Royston's
AS R94; see the test). The numeric outcome's p-values depend on whether the
t-test is Student's (main) or Welch's (fix/the-t-test-is-welch), so only its
means are pinned here; the script prints both p-values.
"""
import os
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

TOL = 1e-12


def _frac(v):
    return v - np.floor(v)


I60 = np.arange(60, dtype=float)
U = {k: _frac(I60 * g + c) for k, (g, c) in {
    1: (0.6180339887498949, 0.1), 2: (0.7548776662466927, 0.3),
    3: (0.5698402909980532, 0.2), 4: (0.4142135623730951, 0.05),
    5: (0.3247179572447460, 0.15), 6: (0.8191725133961645, 0.4)}.items()}
Y_BIN = (U[3] < 0.35).astype(int)
Y3 = np.where(U[4] < 0.3, 0, np.where(U[4] < 0.65, 1, 2))
T = 40 + 10 * (U[1] + U[2])


def _masks(signal):
    i = np.arange(60)
    return {"m1": (signal & (U[5] < 0.6)) | (~signal & (U[5] < 0.15)),
            "m2": U[6] < 0.3, "m3": i % 5 == 0, "m4": i % 5 == 2}


def _frame(target, masks):
    df = pd.DataFrame({"y": target})
    for name, m in masks.items():
        df[name] = np.where(m, np.nan, 1.0)
    return df


R_CLASS = {
    "binary": {
        "p": [0.011270041214095767, 0.77710728112731253, 0.75243495364179491, 0.99999999999999989],
        "q": [0.045080164856383068, 0.99999999999999989, 0.99999999999999989, 0.99999999999999989],
        "gap": [0.36263736263736268, 0.039671682626538973, 0.0625, 0.041666666666666685],
        "tests": ["Fisher"] * 4,
    },
    "3-class": {
        "p": [0.022746702188486866, 0.90095829627647883, 0.7725434370450428, 0.7725434370450428],
        "q": [0.090986808753947462, 0.90095829627647883, 0.90095829627647883, 0.90095829627647883],
        "gap": [0.35943517329910146, 0.054719562243502051, 0.10416666666666669, 0.10416666666666669],
        "tests": ["chi"] * 4,
    },
}


@pytest.mark.parametrize("kind", ["binary", "3-class"])
def test_missingness_screen_class_outcome_matches_r(kind):
    from ml.eda_actions import missingness_target_association

    y = Y_BIN if kind == "binary" else Y3
    df = _frame(y, _masks(y == (1 if kind == "binary" else 2)))
    out = missingness_target_association(df, "y", "classification", min_group_n=5)
    table = out["table"].set_index("Column").loc[["m1", "m2", "m3", "m4"]]
    ref = R_CLASS[kind]
    np.testing.assert_allclose(table["p-value"], ref["p"], rtol=1e-9, atol=0)
    np.testing.assert_allclose(table["q-value (BH)"], ref["q"], rtol=1e-9, atol=0)
    np.testing.assert_allclose(table["Max class-rate gap"], ref["gap"], rtol=0, atol=TOL)
    assert all(t.lower().startswith(ref["tests"][0].lower()) for t in table["Test"])


def test_hand_written_benjamini_hochberg_matches_p_adjust_on_ties():
    """Two columns tie at p = 0.7725 (3-class); R's p.adjust gives them one q."""
    from ml.eda_actions import missingness_target_association

    out = missingness_target_association(_frame(Y3, _masks(Y3 == 2)), "y", "classification",
                                         min_group_n=5)
    q = out["table"].set_index("Column")["q-value (BH)"]
    assert q["m3"] == q["m4"]
    assert out["n_significant"] == 0          # R: smallest q is 0.091


R_NUMERIC_MEANS = {
    "m1": (51.853448386943533, 48.405716679028934, 3.447731707914599),
    "m2": (49.79143877253982, 49.86236823968428, -0.070929467144459579),
    "m3": (49.050705124061608, 50.040163165642952, -0.98945804158134365),
    "m4": (49.842271557326683, 49.842271557326683, 0.0),
}


def test_missingness_screen_numeric_outcome_means_match_r():
    from ml.eda_actions import missingness_target_association

    out = missingness_target_association(_frame(T, _masks(T > 50)), "y", "regression",
                                         min_group_n=5)
    table = out["table"].set_index("Column")
    for col, (miss, present, diff) in R_NUMERIC_MEANS.items():
        assert table.loc[col, "Mean y | missing"] == pytest.approx(miss, abs=TOL)
        assert table.loc[col, "Mean y | present"] == pytest.approx(present, abs=TOL)
        assert table.loc[col, "Difference"] == pytest.approx(diff, abs=TOL)
    # Shapiro-Wilk on the whole outcome: R gives p = 0.0622, so the t-test applies.
    assert all("t-test" in t for t in table["Test"])


# ── VIF, residual normality, leverage ─────────────────────────────────────

I30 = np.arange(30, dtype=float)
X1 = 10 * _frac(I30 * 0.6180339887498949 + 0.1)
X2 = 5 * _frac(I30 * 0.7548776662466927 + 0.3)
X3 = 0.6 * X1 + 0.4 * X2 + _frac(I30 * 0.5698402909980532 + 0.2)
X4 = 8 * _frac(I30 * 0.4142135623730951 + 0.05)
Y30 = 2 + 0.5 * X1 - 0.3 * X2 + 0.2 * X4 + 2 * (_frac(I30 * 0.8191725133961645 + 0.4) - 0.5)
X1[[3, 17]] = np.nan
X4[8] = np.nan
Y30[25] = np.nan

R_VIF = [7.7097507331691348, 1.7823050154399318, 8.4769677440364077, 1.2784909389516077]
R_VIF_BASELINE = 1.1153846153846154
R_SHAPIRO_W = 0.81157372267378047
R_SHAPIRO_P = 0.00013565649779558061


def _signals(cols):
    return SimpleNamespace(task_type_final="regression", numeric_cols=list(cols))


def test_vif_matches_r_after_median_filling():
    from ml.eda_actions import multicollinearity_vif

    df = pd.DataFrame({"x1": X1, "x2": X2, "x3": X3, "x4": X4})
    out = multicollinearity_vif(df, None, ["x1", "x2", "x3", "x4"], _signals(df.columns), {})
    vifs = dict(out["stats"]["vif"])
    np.testing.assert_allclose([vifs[c] for c in ("x1", "x2", "x3", "x4")], R_VIF,
                               rtol=1e-12, atol=0)
    assert out["stats"]["vif_null_baseline"] == pytest.approx(R_VIF_BASELINE, abs=TOL)


def test_residual_shapiro_wilk_matches_r():
    """SciPy's shapiro and R's shapiro.test both implement Royston's AS R94;
    agreement here is to 1e-9 or better."""
    from ml.eda_actions import normality_residuals

    df = pd.DataFrame({"x1": X1, "x2": X2, "x4": X4, "y": Y30})
    out = normality_residuals(df, "y", ["x1", "x2", "x4"], _signals(df.columns), {})
    assert out["stats"]["shapiro_stat"] == pytest.approx(R_SHAPIRO_W, abs=1e-9)
    assert out["stats"]["shapiro_p"] == pytest.approx(R_SHAPIRO_P, rel=1e-9)


INF_X1 = [1.2, 2.5, 3.1, 4.8, 5.0, 6.3, 7.7, 8.1, 9.4, 10.2, 11.5, 15.0]
INF_X2 = [3.3, 1.9, 4.4, 2.8, 5.1, 3.7, 6.2, 4.0, 5.5, 7.1, 6.6, 2.0]
INF_Y = [5.1, 6.0, 8.2, 9.1, 11.3, 11.9, 15.2, 14.8, 17.9, 20.4, 21.7, 35.0]
R_HAT = [0.27783376678050953, 0.31709088047818429, 0.17956870433733543, 0.16659801798284921,
         0.13851234002044041, 0.097807468420929813, 0.18417326498590017, 0.097951236142827733,
         0.1354481512783994, 0.31337140499462857, 0.28143382308227322, 0.81021094149572215]


def test_leverage_matches_r_hatvalues():
    """Cook's distance is pinned on fix/cooks-distance-matches-r; leverage is
    the same on every branch."""
    from ml.eda_actions import influence_diagnostics

    df = pd.DataFrame({"x1": INF_X1, "x2": INF_X2, "y": INF_Y})
    out = influence_diagnostics(df, "y", ["x1", "x2"], _signals(df.columns), {})
    lev_fig = next(fig for kind, fig in out["figures"] if "Leverage" in fig.layout.title.text)
    np.testing.assert_allclose(np.asarray(lev_fig.data[0].y, dtype=float), R_HAT,
                               rtol=0, atol=TOL)
    assert out["stats"]["max_leverage"] == pytest.approx(max(R_HAT), abs=TOL)
    assert out["stats"]["leverage_threshold"] == pytest.approx(0.5, abs=TOL)
    assert out["stats"]["n_high_leverage"] == 1
