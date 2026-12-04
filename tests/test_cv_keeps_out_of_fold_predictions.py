"""Cross-validation keeps each fold's predictions on the rows it held out.

Train & Compare reads its performance table and its validity checks from the
same out-of-fold predictions, so they have to be the predictions scikit-learn
itself would make with the same folds, and a fold that fails has to read as an
absence rather than a number. The second half of this file pins the residual
stratification change: rows grouped by their actual outcome show regression to
the mean as bias; rows grouped by the prediction do not.
"""
from __future__ import annotations

import numpy as np
import pytest

from ml.eval import analyze_residuals_stratified, perform_cross_validation


def _regression(n=300, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    y = X @ np.array([1.0, -0.5, 2.0]) + rng.normal(0, 1, n)
    return X, y


def test_regression_oof_predictions_are_scikit_learns():
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import KFold, cross_val_predict, cross_val_score
    X, y = _regression()
    res = perform_cross_validation(LinearRegression(), X, y, cv_folds=5,
                                   task_type="regression", return_predictions=True)
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    np.testing.assert_allclose(res["oof"]["pred"], cross_val_predict(LinearRegression(), X, y, cv=cv))
    # `scores` means what the score-only path's do: RMSE per fold, as
    # cross_val_score gives it, named, with the sample SD across folds.
    np.testing.assert_allclose(
        res["scores"], -cross_val_score(LinearRegression(), X, y, cv=cv,
                                        scoring="neg_root_mean_squared_error"))
    np.testing.assert_allclose(res["fold_metrics"]["RMSE"], res["scores"])
    assert res["metric"] == "RMSE"
    assert res["std"] == np.std(res["scores"], ddof=1)
    assert res["primary"] == "RMSE"
    assert set(np.unique(res["oof"]["fold_id"])) == {0, 1, 2, 3, 4}
    assert res["fold_failures"] is None


def test_classification_oof_probabilities_and_fold_auc():
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    rng = np.random.default_rng(1)
    X = rng.normal(size=(400, 2))
    y = (X[:, 0] + rng.normal(0, 1, 400) > 0.8).astype(int)
    res = perform_cross_validation(LogisticRegression(), X, y, cv_folds=5,
                                   task_type="classification", return_predictions=True)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    expected = cross_val_predict(LogisticRegression(), X, y, cv=cv, method="predict_proba")
    np.testing.assert_allclose(res["oof"]["proba"], expected)
    fid = res["oof"]["fold_id"]
    for k in range(5):
        m = fid == k
        assert res["fold_metrics"]["AUC"][k] == pytest.approx(roc_auc_score(y[m], expected[m, 1]))
    assert res["primary"] == "AUC"


def test_a_fold_that_fails_is_an_absence_with_its_reason():
    from sklearn.base import BaseEstimator, RegressorMixin

    class DiesOnBigRows(BaseEstimator, RegressorMixin):
        def fit(self, X, y):
            if np.max(X[:, 0]) < 3.0:      # only the fold that lost the extreme row
                raise ValueError("planted failure")
            self.mean_ = float(np.mean(y))
            return self

        def predict(self, X):
            return np.full(len(X), self.mean_)

    X, y = _regression()
    X[:, 0] = np.clip(X[:, 0], -2.5, 2.5)
    X[0, 0] = 10.0                          # the only row above 3
    res = perform_cross_validation(DiesOnBigRows(), X, y, cv_folds=5,
                                   task_type="regression", return_predictions=True)
    fail = res["fold_failures"]
    assert fail is not None and fail["n_failed"] == 1
    assert any("planted failure" in r for r in fail["reasons"])
    assert np.isnan(res["mean"])
    assert np.sum(res["oof"]["fold_id"] < 0) > 0          # its rows have no prediction


def test_without_the_flag_the_old_return_is_unchanged():
    from sklearn.linear_model import LinearRegression
    X, y = _regression()
    res = perform_cross_validation(LinearRegression(), X, y, cv_folds=5, task_type="regression")
    assert "oof" not in res and "fold_metrics" not in res


# ── stratified residuals: binned on the prediction ──────────────────────────

def _conditional_mean_model(n=40000, seed=2):
    """y = x + big noise, and a 'model' that predicts E[y | x] = x exactly.

    40,000 rows put each bin's mean error within about 0.02 of zero, a sixth of
    the 0.1 x MAE band `analyze_residuals_stratified` calls balanced.
    """
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 1, n)
    y = x + rng.normal(0, 2, n)
    return y, x


def test_binning_by_actual_outcome_shows_regression_to_the_mean_as_bias():
    y, pred = _conditional_mean_model()
    bins = analyze_residuals_stratified(y, pred, n_bins=5, by="actual")["bins"]
    assert bins[0]["bias_direction"] == "over"
    assert bins[-1]["bias_direction"] == "under"


def test_binning_by_prediction_shows_an_unbiased_model_as_unbiased():
    y, pred = _conditional_mean_model()
    out = analyze_residuals_stratified(y, pred, n_bins=5)
    assert out["by"] == "predicted"
    assert all(b["bias_direction"] == "balanced" for b in out["bins"])


def test_the_quintile_bias_of_predicted_vs_actual_is_binned_on_the_prediction():
    from ml.eval import analyze_pred_vs_actual
    y, pred = _conditional_mean_model()
    bias = analyze_pred_vs_actual(y, pred)["bias_by_quintile"]
    assert max(abs(b) for b in bias) < 0.1, (
        "an unbiased model read as biased: the quintiles were drawn on the outcome")


def test_the_narrative_names_the_predicted_range():
    from ml.plot_narrative import narrative_residuals_stratified
    y, pred = _conditional_mean_model()
    text = narrative_residuals_stratified(analyze_residuals_stratified(y, pred))
    assert "predicted range" in text
    assert "target range" not in text
