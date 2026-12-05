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
        # L1 spelled the scikit-learn >= 1.8 way (`penalty=` goes in 1.10), and
        # `scoring` pinned to accuracy, today's default, which becomes
        # neg_log_loss in 1.11. Fits the same model as before.
        model = LogisticRegressionCV(
            cv=cv_folds, l1_ratios=(1.0,), solver='saga',
            Cs=n_alphas, random_state=random_state, max_iter=10000,
            scoring='accuracy', use_legacy_attributes=False,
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
        # `C_` is a float without the legacy attributes, an array with them.
        optimal_alpha = 1.0 / float(np.atleast_1d(model.C_)[0]) if hasattr(model, 'C_') else 0.0
        alphas, path_coefs = None, None

    by_class = None
    if task_type == "regression":
        selected_mask = np.abs(coefs) > 1e-10
        score_label = "|Standardized coefficient|"
    else:
        C = np.atleast_2d(np.asarray(model.coef_, dtype=float))
        if C.shape[0] == 1:
            # Two classes: one row of coefficients.
            coefs = C[0]
            selected_mask = np.abs(coefs) > 1e-10
            score_label = "|Standardized coefficient|"
        else:
            # Three or more classes: one row per class. Flattening the rows and
            # pairing them with the names read only the first class's row, so a
            # predictor that separated only the other classes was never kept. A
            # predictor is selected when any class's coefficient is non-zero
            # (the rule stability selection uses), and it is summarized by its
            # largest absolute coefficient across classes, kept with its sign.
            selected_mask = np.any(np.abs(C) > 1e-10, axis=0)
            coefs = C[np.argmax(np.abs(C), axis=0), np.arange(C.shape[1])]
            score_label = "Largest |standardized coefficient| across classes"
            by_class = {str(k): {f: float(c) for f, c in zip(feature_names, row)}
                        for k, row in zip(getattr(model, "classes_", range(C.shape[0])), C)}

    selected = [f for f, s in zip(feature_names, selected_mask) if s]
    scores = {f: abs(float(c)) for f, c in zip(feature_names, coefs)}

    details = {
        "optimal_alpha": float(optimal_alpha),
        "n_selected": len(selected),
        "coefficients": {f: float(c) for f, c in zip(feature_names, coefs)},
        "score_label": score_label,
        "standardized": True,
    }
    if by_class is not None:
        details["coefficients_by_class"] = by_class
        details["selected_if"] = "any class's coefficient is non-zero"
    if alphas is not None:
        details["alphas"] = alphas.tolist()
        details["path_coefs"] = path_coefs.tolist()

    multiclass_note = (" With three or more classes a feature is kept when any class's "
                       "coefficient is non-zero, and its score is its largest absolute "
                       "coefficient across classes." if by_class is not None else "")
    return FeatureSelectionResult(
        method="LASSO",
        selected_features=selected,
        all_features=feature_names,
        scores=scores,
        details=details,
        description=f"LASSO selected {len(selected)}/{len(feature_names)} features "
                    f"at optimal α={optimal_alpha:.4f} ({cv_folds}-fold CV). "
                    f"{_STANDARDIZED_NOTE}{multiclass_note}",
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

    Classification: with two classes, Spearman's rho against the 0/1 outcome.
    That is a fixed multiple of the rank-biserial correlation,
    rho = r_rb * sqrt(3 n1 n0 / (n^2 - 1)), so it ranks features as the
    rank-biserial association (Mann-Whitney U) does. With three or more
    classes the codes have no order, so rho against them is meaningless;
    Kruskal-Wallis is used instead, scored by epsilon-squared, H / (n - 1).
    """
    from scipy.stats import pearsonr, spearmanr, kruskal
    from statsmodels.stats.multitest import multipletests

    p_values = []
    test_stats = []
    test_names = []

    # Class labels written as text ("yes"/"no") are compared as integer codes,
    # as numeric labels already are; np.isnan below cannot read text.
    y = np.asarray(y)
    if task_type != "regression" and not np.issubdtype(y.dtype, np.number):
        codes = pd.factorize(y)[0].astype(float)
        codes[codes < 0] = np.nan
        y = codes

    for i, fname in enumerate(feature_names):
        xi = X[:, i] if isinstance(X, np.ndarray) else X.iloc[:, i]
        mask = ~np.isnan(xi) & ~np.isnan(y) if np.issubdtype(type(xi[0]) if len(xi) > 0 else float, np.floating) else np.ones(len(xi), dtype=bool)

        try:
            if task_type == "regression":
                stat, p = pearsonr(xi[mask], y[mask])
                test_names.append("Pearson r")
            elif len(np.unique(y[mask])) > 2:
                xm, ym = np.asarray(xi[mask]), np.asarray(y[mask])
                h, p = kruskal(*[xm[ym == c] for c in np.unique(ym)])
                stat = h / (len(xm) - 1)          # epsilon-squared
                test_names.append("Kruskal-Wallis")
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


# ── Stability selection (Meinshausen & Bühlmann, 2010) ───────────────────────
#
# Error control, as the R package stabs computes it (stabs 0.7-1,
# `stabsel_parameters` with the original sampling scheme, sampling.type = "MB",
# which uses assumption = "none"):
#
#   * B = 100 subsamples, each floor(n / 2) rows drawn without replacement;
#   * on each, the lasso is fitted until q variables have entered;
#   * the stable set is every variable selected in at least a share `cutoff`
#     of the subsamples, cutoff in [0.5, 1];
#   * the expected number of falsely selected variables, E(V), is at most
#         q^2 / ((2 * cutoff - 1) * p)                         (MB, Theorem 1)
#     where p is the number of candidate variables. Two of q, cutoff and the
#     bound (PFER, the per-family error rate) are chosen; the third follows:
#         q      = floor(sqrt(PFER * (2 * cutoff - 1) * p))
#         cutoff = min(1, (q^2 / (PFER * p) + 1) / 2)
#         PFER   = q^2 / ((2 * cutoff - 1) * p)
#     and the bound actually achieved, q^2 / ((2 * cutoff - 1) * p), is
#     reported (stabs rounds it to three significant digits).
#
# The bound rests on two assumptions of Meinshausen & Bühlmann's theorem: the
# variables unrelated to the outcome are equally likely to be selected, and the
# lasso does no worse than random guessing. It needs no assumption about the
# distribution of the data, the number of variables or the penalty.
#
# Defaults follow stabs' examples: cutoff 0.75 and PFER 1.
STABILITY_DEFAULT_CUTOFF = 0.75
STABILITY_DEFAULT_PFER = 1.0
STABILITY_N_SUBSAMPLES = 100

# The penalty grid for the logistic paths: from the penalty at which the first
# variable enters, down three decades, 50 points per decade (`_l1_logistic_path`).
_LOGISTIC_GRID_PER_DECADE = 50
_LOGISTIC_GRID_DECADES = 3

STABILITY_NOTE = (
    "Stability selection (Meinshausen and Bühlmann, 2010). The lasso is fitted "
    "to 100 random halves of the rows, each time until a fixed number of "
    "features (q) has entered. A feature is kept if it is among them in at least "
    "a set share of the halves (the cutoff). The cutoff and q fix an upper bound "
    "on the expected number of kept features that are unrelated to the outcome."
)


def stability_parameters(p: int, cutoff: Optional[float] = None, q: Optional[int] = None,
                         pfer: Optional[float] = None) -> Dict[str, float]:
    """Two of `cutoff`, `q` and `pfer` given, the third derived, as stabs does.

    Returns {"p", "q", "cutoff", "pfer_requested", "pfer_bound"}: `pfer_bound`
    is q^2 / ((2 * cutoff - 1) * p), the bound the chosen q and cutoff achieve
    (at most `pfer_requested` when q was derived, because q is rounded down).
    Raises ValueError, in words a reader can act on, where stabs stops, and
    where q would be 0 (no variable could be selected).
    """
    given = [v is not None for v in (cutoff, q, pfer)]
    if sum(given) != 2:
        raise ValueError("Choose exactly two of the cutoff, q and the error bound; "
                         "the third is derived from them.")
    if p < 1:
        raise ValueError("Stability selection needs at least one candidate feature.")
    if pfer is not None and pfer <= 0:
        raise ValueError("The error bound (expected number of false selections) must be "
                         "greater than 0.")
    if cutoff is not None and not (0.5 <= cutoff <= 1.0):
        raise ValueError("The cutoff must be between 0.5 and 1.")
    if q is not None:
        q = int(q)
        if q < 1:
            raise ValueError("q, the number of features each half may select, must be at "
                             "least 1.")
        if q > p:
            raise ValueError(f"q ({q}) cannot exceed the number of candidate features ({p}).")
    if cutoff is None:
        cutoff = min(1.0, (q ** 2 / (pfer * p) + 1) / 2)
    if q is None:
        q = int(np.floor(np.sqrt(pfer * (2 * cutoff - 1) * p)))
        if q < 1:
            raise ValueError(
                f"With {p} candidate feature(s), a cutoff of {cutoff:g} and an error bound "
                f"of {pfer:g}, no feature could be selected in a half (q would be 0). "
                f"Raise the error bound or lower the cutoff.")
    if cutoff <= 0.5:
        raise ValueError("The cutoff must be above 0.5 for the error bound to exist.")
    bound = q ** 2 / ((2 * cutoff - 1) * p)
    return {"p": int(p), "q": int(q), "cutoff": float(cutoff),
            "pfer_requested": float(pfer) if pfer is not None else float(bound),
            "pfer_bound": float(bound)}


def stability_bound_sentence(pfer_bound: float) -> str:
    """The error bound in words a reader can use."""
    v = float(f"{pfer_bound:.3g}")
    verb = "is" if v <= 1 else "are"
    return (f"On average, at most {v:g} of the selected features {verb} expected to be "
            f"unrelated to the outcome (Meinshausen-Bühlmann error bound).")


def _standardize_subsample(X: np.ndarray) -> np.ndarray:
    """Center each column and divide by its SD (divisor n) on these rows.

    glmnet (standardize = TRUE) and lars both standardize within the rows they
    are given, so stabs' fit functions do too. A column that is constant on
    these rows is left at zero and can never enter.
    """
    Xc = X - X.mean(axis=0)
    sd = np.sqrt(np.mean(Xc ** 2, axis=0))
    out = np.zeros_like(Xc)
    ok = sd > 0
    out[:, ok] = Xc[:, ok] / sd[ok]
    return out


def _first_q_on_path(nonzero_sets: List[frozenset], q: int) -> frozenset:
    """The selected set under stabs' conservative rule (glmnet `pmax = q`).

    `nonzero_sets` are the non-zero variables at successive points of a lasso
    path, in order of decreasing penalty, with points at the same penalty
    already merged. Walking down the path, at most q variables may ever have
    been non-zero; the selected set is the non-zero set at the last point
    before a (q+1)-th variable would enter. Variables entering at the same
    point enter together: if together they would exceed q, none of them is
    selected. A variable that left the path still counts toward q, as in
    glmnet.
    """
    ever: set = set()
    selected = frozenset()
    for nz in nonzero_sets:
        if len(ever | nz) > q:
            break
        ever |= nz
        selected = nz
    return selected


def _lars_selected(X: np.ndarray, y: np.ndarray, q: int) -> frozenset:
    """First q variables on the exact lasso path (LARS with the lasso step)."""
    from sklearn.linear_model import lars_path

    Z = _standardize_subsample(X)
    yc = np.asarray(y, dtype=float) - float(np.mean(y))
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        alphas, _, coefs = lars_path(Z, yc, method="lasso")
    sets: List[frozenset] = []
    last_alpha = None
    for k in range(coefs.shape[1]):
        nz = frozenset(np.flatnonzero(coefs[:, k] != 0).tolist())
        # Breakpoints at the same penalty are one point of the path.
        if last_alpha is not None and abs(alphas[k] - last_alpha) <= 1e-12 * max(alphas[0], 1e-300):
            sets[-1] = nz
        else:
            sets.append(nz)
        last_alpha = alphas[k]
    return _first_q_on_path(sets, q)


def _logistic_parts(Z, Yf, binary, B, b0):
    """Linear predictors and fitted probabilities for the free parameters."""
    eta = Z @ B + b0
    if binary:
        P = 1.0 / (1.0 + np.exp(-eta))
    else:
        e = np.exp(eta - eta.max(axis=1, keepdims=True))
        P = e / e.sum(axis=1, keepdims=True)
    return eta, P


def _logistic_objective(Z, Yf, binary, B, b0, lam):
    eta, _ = _logistic_parts(Z, Yf, binary, B, b0)
    if binary:
        loss = np.mean(np.logaddexp(0.0, eta[:, 0]) - Yf[:, 0] * eta[:, 0])
    else:
        m = eta.max(axis=1)
        lse = m + np.log(np.exp(eta - m[:, None]).sum(axis=1))
        loss = np.mean(lse - (Yf * eta).sum(axis=1))
    return float(loss + lam * np.abs(B).sum())


def _l1_logistic_solve(Z, Yf, binary, lam, B, b0, max_outer=500):
    """Exact solution of the L1-penalized logistic problem at one penalty.

    mean log loss + lam * sum |B|, intercepts unpenalized; binary: one
    coefficient column, three or more classes: the symmetric multinomial with
    one column per class (the first class's intercept fixed at 0, which loses
    nothing because the intercepts are unpenalized). Active-set Newton: the
    smooth problem over the non-zero coefficients, with their signs fixed, is
    solved by Newton steps with a line search on the full objective; a
    coefficient that would cross zero stops at zero and leaves; then the
    Karush-Kuhn-Tucker conditions are checked for the zero coefficients and the
    most violating one enters. Returns (B, b0, largest KKT violation).
    """
    n, p = Z.shape
    K = Yf.shape[1]
    B = B.copy()
    b0 = b0.copy()
    free_b0 = [0] if binary else list(range(1, K))
    for _ in range(max_outer):
        # Newton on the current active set, signs fixed.
        for _newton in range(100):
            act = list(zip(*np.nonzero(B)))
            eta, P = _logistic_parts(Z, Yf, binary, B, b0)
            R = P - Yf
            G = Z.T @ R / n
            g0 = R.mean(axis=0)
            cols = [None] * len(free_b0) + [j for j, _ in act]
            cls = free_b0 + [k for _, k in act]
            V = np.column_stack([np.ones(n) if c is None else Z[:, c] for c in cols])
            grad = np.concatenate([g0[free_b0],
                                   [G[j, k] + lam * np.sign(B[j, k]) for j, k in act]])
            if np.max(np.abs(grad)) < 1e-13:
                break
            if binary:
                w = (P[:, 0] * (1 - P[:, 0]))
                H = (V * w[:, None]).T @ V / n
            else:
                Pc = P[:, cls]
                Vp = V * Pc
                same = (np.asarray(cls)[:, None] == np.asarray(cls)[None, :])
                H = (same * (Vp.T @ V) - Vp.T @ Vp) / n
            H = H + 1e-12 * np.eye(len(cols))
            try:
                step = -np.linalg.solve(H, grad)
            except np.linalg.LinAlgError:
                step = -np.linalg.lstsq(H, grad, rcond=None)[0]
            theta_act = np.array([B[j, k] for j, k in act])
            st_act = step[len(free_b0):]
            t_max, leaving = 1.0, None
            for a, (th, sa) in enumerate(zip(theta_act, st_act)):
                if th * sa < 0 and -th / sa < t_max:
                    t_max, leaving = -th / sa, a
            f0 = _logistic_objective(Z, Yf, binary, B, b0, lam)
            dir_deriv = float(grad @ step)
            t = t_max
            while True:
                B_new, b0_new = B.copy(), b0.copy()
                b0_new[free_b0] = b0[free_b0] + t * step[:len(free_b0)]
                for a, (j, k) in enumerate(act):
                    B_new[j, k] = B[j, k] + t * st_act[a]
                if leaving is not None and t == t_max:
                    j, k = act[leaving]
                    B_new[j, k] = 0.0
                if (_logistic_objective(Z, Yf, binary, B_new, b0_new, lam)
                        <= f0 + 1e-4 * t * dir_deriv + 1e-15 or t < 1e-12):
                    break
                t /= 2
            moved = np.max(np.abs(t * step)) if len(step) else 0.0
            B, b0 = B_new, b0_new
            if moved < 1e-15 and (leaving is None or t != t_max):
                break
        # KKT for the zero coefficients.
        eta, P = _logistic_parts(Z, Yf, binary, B, b0)
        G = Z.T @ (P - Yf) / n
        viol = np.where(B == 0, np.abs(G) - lam, 0.0)
        j, k = np.unravel_index(int(np.argmax(viol)), viol.shape)
        if viol[j, k] <= 1e-12:
            break
        # The most violating coefficient enters with the sign its gradient
        # gives it (a value of the smallest normal magnitude marks it active;
        # the next Newton step moves it in that direction).
        B[j, k] = -np.sign(G[j, k]) * np.finfo(float).tiny
    eta, P = _logistic_parts(Z, Yf, binary, B, b0)
    G = Z.T @ (P - Yf) / n
    kkt_active = np.where(B != 0, np.abs(G + lam * np.sign(B)), 0.0)
    kkt_zero = np.where(B == 0, np.maximum(np.abs(G) - lam, 0.0), 0.0)
    kkt_b0 = np.abs((P - Yf).mean(axis=0))[free_b0]
    worst = float(max(kkt_active.max(), kkt_zero.max(), kkt_b0.max() if len(kkt_b0) else 0.0))
    return B, b0, worst


def _logistic_selected(X: np.ndarray, y: np.ndarray, q: int) -> frozenset:
    """First q variables on the L1-penalized logistic path, on a fine penalty grid.

    Two classes: one coefficient vector. Three or more: the multinomial, and a
    variable is on the path once any class's coefficient for it is non-zero.
    The grid runs from the penalty at which the first variable enters,
    lambda_max = max over variables and classes of |mean(x_j * (y_k - mean(y_k)))|
    on standardized x, down `_LOGISTIC_GRID_DECADES` decades at
    `_LOGISTIC_GRID_PER_DECADE` points per decade, and stops once more than q
    variables have entered. Each point is solved exactly
    (`_l1_logistic_solve`, KKT-checked).
    """
    Z = _standardize_subsample(X)
    classes = np.unique(y)
    if len(classes) < 2:
        raise ValueError("this subsample holds a single outcome class")
    binary = len(classes) == 2
    Y = (np.asarray(y)[:, None] == classes[None, :]).astype(float)
    Yf = Y[:, [1]] if binary else Y
    n, p = Z.shape
    ybar = Yf.mean(axis=0)
    lam_max = float(np.max(np.abs(Z.T @ (Yf - ybar)) / n))
    if lam_max <= 0:
        return frozenset()
    B = np.zeros((p, Yf.shape[1]))
    if binary:
        b0 = np.array([np.log(ybar[0] / (1 - ybar[0]))])
    else:
        b0 = np.log(ybar) - np.log(ybar[0])
    n_grid = _LOGISTIC_GRID_PER_DECADE * _LOGISTIC_GRID_DECADES
    sets: List[frozenset] = []
    ever: set = set()
    for k in range(1, n_grid + 1):
        lam = lam_max * 10.0 ** (-k / _LOGISTIC_GRID_PER_DECADE)
        B, b0, worst = _l1_logistic_solve(Z, Yf, binary, lam, B, b0)
        if worst > 1e-8:
            raise RuntimeError(f"the L1 logistic fit did not reach its optimum "
                               f"(KKT violation {worst:.1e})")
        nz = frozenset(np.flatnonzero(np.any(B != 0, axis=1)).tolist())
        sets.append(nz)
        ever |= nz
        if len(ever) > q:
            break
    return _first_q_on_path(sets, q)


def _subsample_selection(X_sub: np.ndarray, y_sub: np.ndarray, q: int,
                         task_type: str) -> frozenset:
    """The variables one subsample selects: the first q on its lasso path."""
    if task_type == "regression":
        return _lars_selected(X_sub, y_sub, q)
    return _logistic_selected(X_sub, y_sub, q)


def stability_selection(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: List[str],
    task_type: str = "regression",
    n_bootstrap: int = STABILITY_N_SUBSAMPLES,
    cutoff: Optional[float] = None,
    pfer: Optional[float] = None,
    q: Optional[int] = None,
    random_state: int = 42,
    min_success_fraction: float = 0.5,
    threshold: Optional[float] = None,
) -> FeatureSelectionResult:
    """Stability selection with error control (Meinshausen & Bühlmann, 2010).

    The parameters are those of the R package stabs (see the block comment
    above `stability_parameters`): give two of `cutoff`, `q` and `pfer`, or
    fewer and the defaults fill in (cutoff 0.75, PFER 1). `threshold` is the
    old name of `cutoff`.

    On each of `n_bootstrap` subsamples of floor(n / 2) rows, drawn without
    replacement, the features are standardized on those rows and the lasso
    path is followed until q variables have entered (`_first_q_on_path`):
    the exact LARS-lasso path for a numeric outcome, the L1-penalized logistic
    path for two classes, and the multinomial one for three or more, where a
    feature has entered once any class uses it. A feature's selection
    frequency is the share of completed subsamples that selected it, and the
    stable set is every feature at or above the cutoff. The expected number of
    stable features unrelated to the outcome is at most
    q^2 / ((2 * cutoff - 1) * p).

    Raises
    ------
    ValueError
        When the parameters admit no selection (see `stability_parameters`).
    RuntimeError
        When fewer than ``min_success_fraction`` of the subsample fits
        succeed. Subsample fits do not fail at random — a rare outcome class
        excluded from a subsample fails every time it is excluded — so the
        surviving fits are not a fair sample of the resampling distribution
        and no probability computed from them would mean what it says.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    rng = np.random.RandomState(random_state)
    n, p = X.shape

    if threshold is not None and cutoff is None:
        cutoff = threshold
    if sum(v is not None for v in (cutoff, q, pfer)) < 2:
        if cutoff is None and not (q is not None and pfer is not None):
            cutoff = STABILITY_DEFAULT_CUTOFF
        if sum(v is not None for v in (cutoff, q, pfer)) < 2:
            pfer = STABILITY_DEFAULT_PFER
    params = stability_parameters(p, cutoff=cutoff, q=q, pfer=pfer)
    q_used, cutoff_used = params["q"], params["cutoff"]

    selection_counts = np.zeros(p)
    # `MINE-011`. A fit that never ran is not evidence that a feature was not
    # selected, and the denominator has to say so: counts were divided by the
    # ATTEMPTED subsamples while failures were skipped, so every probability
    # came back deflated by the failure rate and the cutoff then dropped
    # features the run had never actually voted on.
    n_succeeded = 0
    n_failed = 0
    first_error = ""

    for i in range(n_bootstrap):
        idx = rng.choice(n, size=int(n * 0.5), replace=False)
        # Drawn to keep the subsample sequence of earlier versions of this
        # function, so the same seed gives the same halves.
        rng.randint(10000)
        try:
            chosen = _subsample_selection(X[idx], y[idx], q_used, task_type)
            selection_counts[list(chosen)] += 1.0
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
    selected = [f for f, pr in zip(feature_names, selection_probs) if pr >= cutoff_used]
    scores = {f: float(pr) for f, pr in zip(feature_names, selection_probs)}
    bound_sentence = stability_bound_sentence(params["pfer_bound"])

    details = {
        "selection_probabilities": scores,
        "cutoff": cutoff_used,
        "threshold": cutoff_used,
        "q": q_used,
        "pfer_requested": params["pfer_requested"],
        "pfer_bound": params["pfer_bound"],
        "bound_sentence": bound_sentence,
        "n_bootstrap": n_bootstrap,  # attempted
        "n_fits_succeeded": n_succeeded,
        "n_fits_failed": n_failed,
        "first_fit_error": first_error,
        "sample_fraction": 0.5,
        "standardized": True,
        "path": ("exact lasso path (LARS)" if task_type == "regression" else
                 "L1-penalized logistic path" if len(np.unique(y)) == 2 else
                 "L1-penalized multinomial path"),
        "selected_if": ("among the first q variables on the path" if task_type == "regression"
                        else "among the first q variables on the path, a variable "
                             "counting once any class's coefficient for it is non-zero"),
        "false_selection_control": True,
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
        description=f"Stability selection kept {len(selected)} of {len(feature_names)} "
                    f"features: those among the first {q_used} to enter the lasso path "
                    f"in at least {cutoff_used:.0%} of {n_succeeded} completed subsamples "
                    f"(random halves of the rows).{failure_note} {bound_sentence} "
                    f"Features are standardized within each half.",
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
