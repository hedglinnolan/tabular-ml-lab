"""
Feature selection methods for publication-grade variable selection.

Provides LASSO path, RFE-CV, univariate screening with FDR correction,
and stability selection.
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field


@dataclass
class FeatureSelectionResult:
    """Result from a feature selection method."""
    method: str
    selected_features: List[str]
    all_features: List[str]
    scores: Dict[str, float]  # feature -> importance/score
    details: Dict  # method-specific details
    description: str


# `STATE-010`. Every penalized selector below compares coefficients against a
# single penalty, so on raw columns the ranking is a function of the unit each
# variable happens to be recorded in: the same analyte in mg/dL and in mmol/L
# differs by ~18x in coefficient scale and is shrunk accordingly. Which
# predictors reach the published model must not depend on that choice, so the
# design matrix is standardized before the penalty and the coefficients these
# methods report are standardized coefficients. The caller has already scoped X
# to training rows (the lockbox), so fitting the scaler here leaks nothing.
_STANDARDIZED_NOTE = (
    "Features are standardized before fitting, so the penalty is comparable "
    "across columns and the coefficients are standardized ones."
)


def _standardized(X: np.ndarray) -> np.ndarray:
    """Zero-mean, unit-variance copy of X (constant columns left at zero)."""
    from sklearn.preprocessing import StandardScaler
    return StandardScaler().fit_transform(np.asarray(X, dtype=float))


def lasso_path_selection(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: List[str],
    task_type: str = "regression",
    n_alphas: int = 100,
    cv_folds: int = 5,
    random_state: int = 42,
) -> FeatureSelectionResult:
    """LASSO path analysis with CV for optimal regularization.

    Shows how feature coefficients change with increasing regularization,
    identifying the most robust predictors.
    """
    X = _standardized(X)

    if task_type == "regression":
        import inspect
        from sklearn.linear_model import LassoCV, lasso_path
        # sklearn >=1.9 removed n_alphas in favor of alphas accepting an int
        if 'n_alphas' in inspect.signature(LassoCV.__init__).parameters:
            model = LassoCV(cv=cv_folds, n_alphas=n_alphas, random_state=random_state, max_iter=10000)
        else:
            model = LassoCV(cv=cv_folds, alphas=n_alphas, random_state=random_state, max_iter=10000)
    else:
        from sklearn.linear_model import LogisticRegressionCV
        model = LogisticRegressionCV(
            cv=cv_folds, penalty='l1', solver='saga',
            Cs=n_alphas, random_state=random_state, max_iter=10000,
        )

    model.fit(X, y)

    if task_type == "regression":
        coefs = model.coef_
        optimal_alpha = model.alpha_
        # Get the path — alphas must be array-like or None
        alpha_max = np.abs(X.T @ y).max() / (2.0 * X.shape[0])
        eps = 1e-3
        alphas_grid = np.logspace(np.log10(alpha_max), np.log10(alpha_max * eps), n_alphas)
        alphas, path_coefs, _ = lasso_path(X, y, alphas=alphas_grid)
    else:
        coefs = model.coef_.ravel() if model.coef_.ndim > 1 else model.coef_
        optimal_alpha = 1.0 / model.C_[0] if hasattr(model, 'C_') else 0.0
        alphas, path_coefs = None, None

    # Selected features (non-zero coefficients)
    selected_mask = np.abs(coefs) > 1e-10
    selected = [f for f, s in zip(feature_names, selected_mask) if s]
    scores = {f: abs(c) for f, c in zip(feature_names, coefs)}

    details = {
        "optimal_alpha": float(optimal_alpha),
        "n_selected": len(selected),
        "coefficients": {f: float(c) for f, c in zip(feature_names, coefs)},
        "standardized": True,
    }
    if alphas is not None:
        details["alphas"] = alphas.tolist()
        details["path_coefs"] = path_coefs.tolist()

    return FeatureSelectionResult(
        method="LASSO",
        selected_features=selected,
        all_features=feature_names,
        scores=scores,
        details=details,
        description=f"LASSO selected {len(selected)}/{len(feature_names)} features "
                    f"at optimal α={optimal_alpha:.4f} ({cv_folds}-fold CV). "
                    f"{_STANDARDIZED_NOTE}",
    )


def rfe_cv_selection(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: List[str],
    task_type: str = "regression",
    cv_folds: int = 5,
    step: int = 1,
    random_state: int = 42,
) -> FeatureSelectionResult:
    """Recursive Feature Elimination with Cross-Validation.

    Iteratively removes least important features and selects the
    subset that maximizes CV performance.
    """
    from sklearn.feature_selection import RFECV

    # RFE ranks by coefficient magnitude under a penalized estimator, so it
    # carries the same unit dependence as the LASSO path (`STATE-010`).
    X = _standardized(X)

    if task_type == "regression":
        from sklearn.linear_model import Ridge
        estimator = Ridge(alpha=1.0, random_state=random_state)
        scoring = "neg_mean_squared_error"
    else:
        from sklearn.linear_model import LogisticRegression
        estimator = LogisticRegression(random_state=random_state, max_iter=1000)
        scoring = "accuracy"

    rfecv = RFECV(
        estimator=estimator, step=step, cv=cv_folds,
        scoring=scoring, min_features_to_select=1, n_jobs=-1,
    )
    rfecv.fit(X, y)

    selected = [f for f, s in zip(feature_names, rfecv.support_) if s]
    rankings = {f: int(r) for f, r in zip(feature_names, rfecv.ranking_)}
    scores = {f: 1.0 / r for f, r in rankings.items()}

    details = {
        "rankings": rankings,
        "n_features_optimal": int(rfecv.n_features_),
        "cv_scores": rfecv.cv_results_['mean_test_score'].tolist() if hasattr(rfecv, 'cv_results_') else [],
    }

    return FeatureSelectionResult(
        method="RFE-CV",
        selected_features=selected,
        all_features=feature_names,
        scores=scores,
        details=details,
        description=f"RFE-CV selected {len(selected)}/{len(feature_names)} features "
                    f"as the optimal subset ({cv_folds}-fold CV). "
                    f"{_STANDARDIZED_NOTE}",
    )


def univariate_screening(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: List[str],
    task_type: str = "regression",
    alpha: float = 0.05,
    correction: str = "fdr_bh",
) -> FeatureSelectionResult:
    """Univariate feature screening with multiple testing correction.

    Tests each feature individually against the target and applies
    FDR correction (Benjamini-Hochberg) or Bonferroni.
    """
    from scipy.stats import pearsonr, spearmanr, f_oneway, chi2_contingency
    from statsmodels.stats.multitest import multipletests

    p_values = []
    test_stats = []
    test_names = []

    for i, fname in enumerate(feature_names):
        xi = X[:, i] if isinstance(X, np.ndarray) else X.iloc[:, i]
        mask = ~np.isnan(xi) & ~np.isnan(y) if np.issubdtype(type(xi[0]) if len(xi) > 0 else float, np.floating) else np.ones(len(xi), dtype=bool)

        try:
            if task_type == "regression":
                stat, p = pearsonr(xi[mask], y[mask])
                test_names.append("Pearson r")
            else:
                stat, p = spearmanr(xi[mask], y[mask])
                test_names.append("Spearman ρ")
            p_values.append(p)
            test_stats.append(abs(stat))
        except Exception:
            p_values.append(1.0)
            test_stats.append(0.0)
            test_names.append("failed")

    p_values = np.array(p_values)

    # Multiple testing correction
    reject, corrected_p, _, _ = multipletests(p_values, alpha=alpha, method=correction)

    selected = [f for f, r in zip(feature_names, reject) if r]
    scores = {f: float(s) for f, s in zip(feature_names, test_stats)}

    details = {
        "raw_p_values": {f: float(p) for f, p in zip(feature_names, p_values)},
        "corrected_p_values": {f: float(p) for f, p in zip(feature_names, corrected_p)},
        "test_statistics": {f: float(s) for f, s in zip(feature_names, test_stats)},
        "test_names": {f: t for f, t in zip(feature_names, test_names)},
        "correction_method": correction,
        "alpha": alpha,
        "rejected": {f: bool(r) for f, r in zip(feature_names, reject)},
    }

    correction_name = "Benjamini-Hochberg FDR" if correction == "fdr_bh" else correction
    return FeatureSelectionResult(
        method=f"Univariate ({correction_name})",
        selected_features=selected,
        all_features=feature_names,
        scores=scores,
        details=details,
        description=f"Univariate screening selected {len(selected)}/{len(feature_names)} features "
                    f"at α={alpha} with {correction_name} correction.",
    )


# The penalty of the selection-frequency screen, on the mean-loss scale, for
# every outcome type. See "One penalty for every outcome" in
# `stability_selection`.
STABILITY_ALPHA = 0.01

# What the screen is, in the words every surface uses. It is in the spirit of
# stability selection (Meinshausen & Bühlmann, 2010) but it is not that method:
# the penalty is fixed rather than tuned per subsample, the 0.6 threshold is a
# convention, and nothing bounds the number of false selections, so a feature
# unrelated to the outcome can pass. Error-controlled stability selection is
# future work (issue #178).
STABILITY_SCREEN_NOTE = (
    "This is a selection-frequency screen in the spirit of stability selection. "
    "A lasso with one fixed penalty is fitted to many random halves of the rows "
    "(100 by default). A feature is kept if the lasso chooses it in at least a "
    "set share of the halves (60% by default). The screen does not control false "
    "selections, so a feature unrelated to the outcome can pass. In simulations "
    "it often let such features through (Theory Reference, Selection Methods)."
)


def stability_selection(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: List[str],
    task_type: str = "regression",
    n_bootstrap: int = 100,
    threshold: float = 0.6,
    sample_fraction: float = 0.5,
    random_state: int = 42,
    min_success_fraction: float = 0.5,
) -> FeatureSelectionResult:
    """Selection-frequency screen in the spirit of stability selection.

    Fits a lasso (an L1-penalized logistic regression for a class outcome) at
    one fixed penalty to random half-subsamples, and keeps the features chosen
    in at least `threshold` of them. Unlike Meinshausen & Bühlmann's (2010)
    stability selection, the penalty is not tuned per subsample and the
    threshold does not bound the number of false selections, so a feature
    unrelated to the outcome can pass (`STABILITY_SCREEN_NOTE`).

    One penalty for every outcome. Features are standardized once, on all
    rows (mean 0, SD with divisor n); the outcome is not. On a subsample of
    n_s rows, scikit-learn's Lasso minimizes

        (1 / (2 n_s)) * sum_i (y_i - b0 - x_i'b)^2 + alpha * ||b||_1,

    and its L1 LogisticRegression minimizes C * sum_i loss_i + ||b||_1, with
    loss_i the log loss (the multinomial log loss for three or more classes,
    whose penalty sums |b| over every class's coefficients) and the
    intercepts unpenalized. Dividing the second by C * n_s gives

        (1 / n_s) * sum_i loss_i + (1 / (C * n_s)) * ||b||_1,

    so C = 1 / (alpha * n_s) puts the same weight alpha on the penalty against
    the mean loss in both. Both then share the rule for when a feature enters
    the empty model: the gradient of the mean loss at b = 0 is
    -(1/n_s) * sum_i x_ij (y_i - mean(y)), so feature j enters when the
    absolute covariance of x_j with the outcome exceeds alpha (with a class
    outcome, with any class's 0/1 indicator). The outcome is not standardized,
    so for a numeric outcome that covariance is in the outcome's units.

    A feature counts as selected on a subsample when its coefficient is non-zero
    (|b| > 1e-10); with three or more classes, when any class's coefficient
    for it is non-zero.

    Raises
    ------
    RuntimeError
        When fewer than ``min_success_fraction`` of the subsample fits
        succeed. Subsample fits do not fail at random — a rare outcome class
        excluded from a subsample fails every time it is excluded — so the
        surviving fits are not a fair sample of the resampling distribution
        and no probability computed from them would mean what it says.
    """
    from sklearn.linear_model import Lasso, LogisticRegression

    rng = np.random.RandomState(random_state)
    n, p = X.shape
    selection_counts = np.zeros(p)
    # `MINE-011`. A fit that never ran is not evidence that a feature was not
    # selected, and the denominator has to say so: counts were divided by the
    # ATTEMPTED bootstraps while failures were skipped, so every probability
    # came back deflated by the failure rate and the threshold then dropped
    # features the run had never actually voted on.
    n_succeeded = 0
    n_failed = 0
    first_error = ""

    # `STATE-010`. Fixed absolute alphas on raw columns make the selection a
    # function of measurement units.
    X = _standardized(X)

    for i in range(n_bootstrap):
        # Random subsample
        idx = rng.choice(n, size=int(n * sample_fraction), replace=False)
        X_sub, y_sub = X[idx], y[idx]

        # One penalty on the mean-loss scale for every outcome (docstring).
        if task_type == "regression":
            model = Lasso(alpha=STABILITY_ALPHA, max_iter=10000,
                          random_state=rng.randint(10000))
        else:
            model = LogisticRegression(
                penalty='l1', solver='saga', C=1.0 / (STABILITY_ALPHA * len(idx)),
                max_iter=10000, random_state=rng.randint(10000),
            )

        try:
            model.fit(X_sub, y_sub)
            # (p,) for the lasso, (1, p) for two classes, (K, p) for K >= 3:
            # a feature is selected when any row's coefficient is non-zero.
            # Flattening the K x p matrix onto p counts raised on every
            # subsample, so three or more classes were always refused.
            coefs = np.atleast_2d(model.coef_)
            selection_counts += np.any(np.abs(coefs) > 1e-10, axis=0).astype(float)
            n_succeeded += 1
        except Exception as exc:
            n_failed += 1
            if not first_error:
                first_error = f"{type(exc).__name__}: {exc}"
            continue

    if n_succeeded < max(1, int(np.ceil(min_success_fraction * n_bootstrap))):
        raise RuntimeError(
            f"Stability selection refused: only {n_succeeded} of {n_bootstrap} "
            f"subsample fits succeeded ({n_failed} failed). Selection "
            f"probabilities computed from this many fits would not be the "
            f"fraction of subsamples they are read as — the failures are not "
            f"random (a subsample missing a rare outcome class fails every "
            f"time). First failure: {first_error or 'unknown'}."
        )

    # Selection probability over the fits that ACHIEVED a result, never over
    # the ones attempted.
    selection_probs = selection_counts / n_succeeded
    selected = [f for f, p in zip(feature_names, selection_probs) if p >= threshold]
    scores = {f: float(p) for f, p in zip(feature_names, selection_probs)}

    details = {
        "selection_probabilities": scores,
        "threshold": threshold,
        "n_bootstrap": n_bootstrap,  # attempted
        "n_fits_succeeded": n_succeeded,
        "n_fits_failed": n_failed,
        "first_fit_error": first_error,
        "sample_fraction": sample_fraction,
        "standardized": True,
        "penalty_alpha": STABILITY_ALPHA,
        "selected_if": ("its coefficient is non-zero" if task_type == "regression" else
                        "any class's coefficient is non-zero"),
        "false_selection_control": False,
    }

    failure_note = ""
    if n_failed:
        failure_note = (
            f" {n_failed} of {n_bootstrap} subsample fits failed and are "
            f"excluded from the denominator (first failure: "
            f"{first_error or 'unknown'})."
        )

    return FeatureSelectionResult(
        method="Stability Selection",
        selected_features=selected,
        all_features=feature_names,
        scores=scores,
        details=details,
        description=f"The selection-frequency screen kept {len(selected)} of "
                    f"{len(feature_names)} features: those chosen in at least "
                    f"{threshold:.0%} of {n_succeeded} completed subsamples (random "
                    f"halves of the rows), at one fixed penalty.{failure_note} It does not control "
                    f"false selections, so a feature unrelated to the outcome can "
                    f"pass. {_STANDARDIZED_NOTE}",
    )


def consensus_features(results: List[FeatureSelectionResult], min_methods: int = 2) -> List[str]:
    """Find features selected by multiple methods.

    Args:
        results: List of FeatureSelectionResult from different methods
        min_methods: Minimum number of methods that must select a feature.
            Floored at 2: agreement between methods is what the word
            "consensus" claims, and a threshold of 1 returns the union of
            every method's picks under that name.

    Returns:
        List of consensus features
    """
    from collections import Counter

    min_methods = max(2, int(min_methods))

    counts = Counter()
    for r in results:
        for f in r.selected_features:
            counts[f] += 1

    return [f for f, c in counts.most_common() if c >= min_methods]
