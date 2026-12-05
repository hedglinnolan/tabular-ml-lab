"""Every standard deviation the app reports is the sample SD, as R's sd() is.

Expected values were printed by base R 4.6.0 (``sd()``, ``scale()``), not
taken from the app. ``np.std`` defaults to ddof = 0 (divides by n), which is
smaller than R's sd() by sqrt((n - 1) / n): 0.913 at n = 6, 0.935 at n = 8.

Bland-Altman limits of agreement are a separate change and are not covered
here.
"""
import ast
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TOL = 1e-12


# ── residual statistics (Train & Compare, EDA OLS proxy) ─────────────────

Y = np.array([3.1, 4.7, 2.2, 5.9, 4.4, 3.8])
P = np.array([2.9, 5.1, 2.6, 5.0, 4.9, 3.1])
R_RESID_SD = 0.611282804164052  # sd(y - p); ddof 0 would give 0.558022301426107


def test_residual_sd_is_the_sample_sd():
    from ml.eval import analyze_residuals
    assert analyze_residuals(Y, P)["std_residual"] == pytest.approx(R_RESID_SD, abs=TOL)


def test_extended_residual_sd_is_the_sample_sd():
    from ml.eval import analyze_residuals_extended
    assert analyze_residuals_extended(Y, P)["std_residual"] == pytest.approx(R_RESID_SD, abs=TOL)


def test_residual_sd_is_the_sample_sd_for_pandas_input_too():
    """np.std(Series) passes ddof=0 to the Series, so the type does not save it."""
    from ml.eval import analyze_residuals
    res = analyze_residuals(pd.Series(Y), pd.Series(P))
    assert res["std_residual"] == pytest.approx(R_RESID_SD, abs=TOL)


# ── cross-validation spread ──────────────────────────────────────────────

def test_cv_fold_sd_is_the_sample_sd():
    """Derivation: sqrt(sum((s - mean(s))^2) / (k - 1)) over the k fold scores."""
    from sklearn.linear_model import LinearRegression
    from ml.eval import perform_cross_validation

    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.normal(size=(80, 3)), columns=["a", "b", "c"])
    y = X["a"] * 2 + rng.normal(size=80)
    res = perform_cross_validation(LinearRegression(), X, y, cv_folds=5, task_type="regression")
    s = np.asarray(res["scores"], dtype=float)
    expected = np.sqrt(np.sum((s - s.mean()) ** 2) / (len(s) - 1))
    assert res["std"] == pytest.approx(expected, rel=1e-12)


# ── seed sensitivity ─────────────────────────────────────────────────────

def test_seed_sensitivity_summary_sd_is_the_sample_sd():
    from ml.sensitivity import sensitivity_random_seeds, sensitivity_summary_table

    analysis = sensitivity_random_seeds(
        train_fn=lambda seed: seed,
        eval_fn=lambda m: {"RMSE": {42: 2.00, 0: 1.00, 99: 1.99, 123: 2.23, 456: 5.56}[m]},
        seeds=[0, 99, 123, 456], baseline_seed=42)
    table = sensitivity_summary_table([analysis], "RMSE")
    # sd(c(1.00, 1.99, 2.23, 5.56)) = 1.98280104902131
    assert table.iloc[0]["Std"] == "1.9828"


# ── missingness-outcome screen ───────────────────────────────────────────

def test_missingness_std_difference_divides_by_the_sample_sd():
    from ml.eda_actions import missingness_target_association

    t = [10, 12, 9, 15, 11, 14, 8, 13, 16, 7, 12, 10]
    x = [np.nan] * 5 + [1.0] * 7
    df = pd.DataFrame({"y": t, "x": x})
    out = missingness_target_association(df, "y", "regression", min_group_n=3)
    row = out["table"].iloc[0]
    # d <- mean(t[1:5]) - mean(t[6:12]); d / sd(t)
    assert row["Difference"] == pytest.approx(-0.0285714285714285, abs=TOL)
    assert row["Std. difference"] == pytest.approx(-0.0102832839785035, abs=TOL)


# ── clustering: shuffled-baseline band and profile z-units ───────────────

def test_cluster_null_band_is_the_sample_sd(monkeypatch):
    import ml.clustering as clus

    sweep = getattr(clus.sweep_k, "__wrapped__", clus.sweep_k)
    scores = iter([0.60, 0.21, 0.25, 0.19, 0.23, 0.22, 0.27, 0.20, 0.24])
    monkeypatch.setattr(clus, "_silhouette", lambda *a, **k: next(scores))
    X = np.random.RandomState(11).normal(size=(40, 2))
    row = sweep(X, (2,), null_reps=8)["table"][0]
    # nulls <- c(.21, .25, .19, .23, .22, .27, .20, .24); mean(nulls); sd(nulls)
    assert row["null_silhouette"] == pytest.approx(0.22625, abs=TOL)
    assert row["null_sd"] == pytest.approx(0.0266926956300783, abs=TOL)


def test_cluster_profile_z_units_match_r_scale():
    import ml.clustering as clus

    profile_fn = getattr(clus.cluster_profile, "__wrapped__", clus.cluster_profile)
    df = pd.DataFrame({"a": [1, 2, 3, 4, 10, 11, 12, 13],
                       "b": [5, 3, 4, 6, 2, 1, 3, 2]})
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    out = profile_fn(df, labels, np.arange(8), ["a", "b"], data_id="sd-test")
    cz = out["centroids_z"]
    # tapply(as.vector(scale(a)), lab, mean); the frame is rounded to 3 places
    assert cz.loc[0, "a"] == pytest.approx(-0.908, abs=5e-4)
    assert cz.loc[1, "a"] == pytest.approx(0.908, abs=5e-4)
    assert cz.loc[0, "b"] == pytest.approx(0.749, abs=5e-4)
    assert cz.loc[1, "b"] == pytest.approx(-0.749, abs=5e-4)


# ── every np.std the user can read passes ddof=1 ─────────────────────────

# np.std / np.nanstd calls that stay at ddof 0, each with the reason. Keyed by
# file and a fragment of the call's source line.
NOT_REPORTED = {
    ("ml/eval.py", "np.std(r) > 0 and np.std(p) > 0"): "only tests for zero spread",
    ("ml/eval.py", "np.std(yt) > 0 and np.std(yp) > 0"): "only tests for zero spread",
    ("ml/macro_shape.py", "stds = np.std(sub_X, axis=0)"): "internal DBSCAN eps heuristic",
    ("models/nn_whuber.py", "np.std(_y_flat)"): "internal loss scale, never shown",
    ("ml/coach_probe.py", "np.std(perm_scores)"): "internal signal threshold, never shown",
    ("utils/theory_demos.py", "a_s = (a - np.mean(a)) / max(np.std(a)"): "imitates StandardScaler, which uses ddof 0",
    ("utils/theory_demos.py", "b_s = (b - np.mean(b)) / max(np.std(b)"): "imitates StandardScaler, which uses ddof 0",
    # The residual-pattern check standardizes the prediction before fitting a
    # cubic in it; the fit's R² and F do not depend on the scale, so the SD is
    # never shown and its divisor changes nothing.
    ("ml/model_validity.py", "sd = float(np.std(yhat))"): "internal rescaling, never shown",
    ("ml/model_validity.py", "if np.std(r) == 0:"): "only tests for zero spread",
    # Bland-Altman is fixed on its own change.
    ("ml/eval.py", "std_diff = float(np.std(diff))"): "Bland-Altman, separate change",
    ("visualizations.py", "std_diff = float(np.nanstd(diff))"): "Bland-Altman, separate change",
}

APP_SOURCES = (
    sorted((ROOT / "ml").rglob("*.py")) + sorted((ROOT / "pages").glob("*.py"))
    + sorted((ROOT / "utils").rglob("*.py")) + sorted((ROOT / "models").rglob("*.py"))
    + [ROOT / "app.py", ROOT / "visualizations.py"]
)


def _std_calls_without_ddof_1():
    found = []
    for path in APP_SOURCES:
        rel = path.relative_to(ROOT).as_posix()
        src = path.read_text(encoding="utf-8")
        lines = src.splitlines()
        for node in ast.walk(ast.parse(src)):
            if not isinstance(node, ast.Call):
                continue
            f = node.func
            if not (isinstance(f, ast.Attribute) and f.attr in ("std", "nanstd")
                    and isinstance(f.value, ast.Name) and f.value.id == "np"):
                continue
            ddof = next((k.value for k in node.keywords if k.arg == "ddof"), None)
            if isinstance(ddof, ast.Constant) and ddof.value == 1:
                continue
            line = lines[node.lineno - 1]
            if any(file == rel and frag in line for (file, frag) in NOT_REPORTED):
                continue
            found.append(f"{rel}:{node.lineno}: {line.strip()}")
    return found


def test_no_reported_sd_divides_by_n():
    offenders = _std_calls_without_ddof_1()
    assert not offenders, "np.std without ddof=1 where the user reads it:\n" + "\n".join(offenders)
