"""Is a trained model fit to be believed? Validity, kept apart from performance.

Train & Compare used to answer one question with one ranking: which model
scored best. Nothing in it could say what a "negligible loss in predictive
accuracy" means when a simpler model is chosen instead, and the owner's answer
was to stop letting one number carry both jobs. Performance says
how well a model predicts rows it has not seen. Validity says whether the model
behaves the way its numbers assume: errors without a shape, spread that does
not grow with the prediction, risks that mean what they say. A model can win
the first and fail the second.

Every check here is computed on rows the model did not train on — the
out-of-fold predictions of cross-validation, or the validation set when
cross-validation is off — and NEVER on the test set (owner decision D12). Three
checks are about the fitted coefficients rather than about predictions, and
those read the training rows the coefficients were fitted on: Cook's distance,
separation, and events per parameter. They describe the fit, not its
performance, and none of them reads a test row either.

Each check returns a `Check`: one of four statuses, a short cell text for the
matrix, one sentence a reader can act on, and the numbers its plot needs. A
check that cannot be computed says so (`NOT_COMPUTED`); a check that does not
apply to this kind of model says why (`NOT_APPLICABLE`). Nothing is silently
absent.

The cut points are module constants, named here and stated in every sentence
that uses them, so the page cannot print a threshold the code does not apply.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

PASS = "pass"
WARN = "warn"
NOT_APPLICABLE = "n/a"
NOT_COMPUTED = "not computed"

STATUSES = (PASS, WARN, NOT_APPLICABLE, NOT_COMPUTED)

# ── cut points ───────────────────────────────────────────────────────────────
#: Residual pattern: a cubic in the predicted value must explain at least this
#: share of the leftover error AND be unlikely under no pattern. The share is
#: the effect size (5% of the error variance is about a 2.5% cut in RMSE if the
#: curve were removed); the p-value stops a small sample's noise from warning.
PATTERN_MIN_SHARE = 0.05
PATTERN_MAX_P = 0.01
#: Spread vs fitted: the coach's existing rule, |Spearman rho| between the
#: absolute residual and the prediction (`model_coach._detect_heteroscedastic_residuals`).
SPREAD_MIN_RHO = 0.30
#: Below this many rows a residual check is not computed.
MIN_ROWS = 20
#: Overfitting gap, training-row score minus unseen-row score. R² keeps the
#: coach's 0.10. AUC's useful range (0.5 to 1) is half of R²'s, so its gap is
#: held to half as much; accuracy is treated the same way.
GAP_LIMITS = {"R2": 0.10, "AUC": 0.05, "Accuracy": 0.05}
#: Fold stability: the SD of the fold scores against the SD that fold size
#: alone produces (random subsets of the pooled out-of-fold rows, the same
#: size as a fold). Under no instability the ratio exceeds 2 with probability
#: 0.003 at 5 folds (chi-square with 4 df above 16).
STABILITY_MAX_RATIO = 2.0
STABILITY_DRAWS = 200
#: Cook's distance: Cook's own cut, the median of F(p, n - p). A row above it
#: moves the coefficient vector past the edge of its 50% confidence region.
COOK_F_QUANTILE = 0.5
#: Residual Q–Q: strong skew or heavy tails (Laplace errors sit at excess
#: kurtosis 3 and pass; t with 5 degrees of freedom sits at 6 and warns).
QQ_MAX_ABS_SKEW = 1.0
QQ_MAX_EXCESS_KURTOSIS = 3.0
#: Calibration slope and calibration-in-the-large warn only when the estimate
#: is both far from ideal (by more than this) and distinguishable from ideal
#: (its 95% confidence interval excludes the ideal value).
CAL_SLOPE_TOLERANCE = 0.20
CITL_TOLERANCE = 0.20
#: Events per parameter: Peduzzi et al. (1996), events in the rarer class per
#: predictor column after preprocessing.
EPP_MIN = 10.0
#: Separation is decided by a linear program over the training rows; above
#: this many matrix cells it is not attempted.
SEPARATION_MAX_CELLS = 5_000_000

# ── which models a check applies to ─────────────────────────────────────────
#: Bagged forests fit their own training rows almost exactly by construction,
#: so a training-versus-unseen gap measures the design, not overfitting.
FOREST_MODELS = frozenset({"rf", "extratrees_reg", "extratrees_clf"})
#: Models whose coefficients are reported with standard errors: unpenalized
#: least squares (`glm` for a continuous outcome).
INFERENCE_REGRESSORS = frozenset({"glm"})
PENALIZED_LINEAR = frozenset({"ridge", "lasso", "elasticnet"})
ROBUST_LINEAR = frozenset({"huber"})
#: Logistic models, for separation (`glm` is logistic for a binary outcome).
LOGISTIC_MODELS = frozenset({"logreg", "glm"})

REGRESSION_CHECKS: Tuple[Tuple[str, str], ...] = (
    ("pattern", "Residual pattern"),
    ("spread", "Spread vs fitted"),
    ("overfit", "Overfitting gap"),
    ("stability", "Fold stability"),
    ("influence", "Influential rows"),
    ("qq", "Residual Q–Q"),
)
CLASSIFICATION_CHECKS: Tuple[Tuple[str, str], ...] = (
    ("cal_slope", "Calibration slope"),
    ("citl", "Calibration-in-the-large"),
    ("overfit", "Overfitting gap"),
    ("stability", "Fold stability"),
    ("epp", "Events per parameter"),
    ("separation", "Separation"),
)
#: Checks that read the TRAINING rows (the fit), not unseen rows.
TRAINING_ROW_CHECKS = frozenset({"influence", "epp", "separation"})
#: Checks that bear on coefficient inference only, said beside them on screen.
INFERENCE_ONLY_CHECKS = frozenset({"influence", "qq"})


def checks_for(task_type: str) -> Tuple[Tuple[str, str], ...]:
    return REGRESSION_CHECKS if task_type == "regression" else CLASSIFICATION_CHECKS


@dataclass
class Check:
    """One cell of the validity matrix."""
    key: str
    status: str
    cell: str
    reason: str
    value: Optional[float] = None
    plot: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _na(key: str, cell: str, reason: str) -> Check:
    return Check(key, NOT_APPLICABLE, cell, reason)


def _not_computed(key: str, reason: str, cell: str = "not computed") -> Check:
    return Check(key, NOT_COMPUTED, cell, reason)


def _finite_pairs(y: Any, yhat: Any) -> Tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y, dtype=float).ravel()
    yhat = np.asarray(yhat, dtype=float).ravel()
    ok = np.isfinite(y) & np.isfinite(yhat)
    return y[ok], yhat[ok]


def _p_text(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"= {p:.3f}"


# ── regression: residuals against the prediction ────────────────────────────

def residual_pattern(y: Any, yhat: Any) -> Check:
    """Does the leftover error follow the predicted value?

    The residuals are regressed on a cubic in the standardized prediction. Its
    R² is the share of the leftover error a smooth curve in the prediction
    explains; a model that misses a bend in the data (a straight line through
    a quadratic truth) leaves a curve here.
    """
    key = "pattern"
    y, yhat = _finite_pairs(y, yhat)
    n = len(y)
    if n < MIN_ROWS:
        return _not_computed(key, f"Only {n} rows with a prediction; the check needs {MIN_ROWS}.")
    sd = float(np.std(yhat))
    if sd == 0:
        return _not_computed(key, "The predictions do not vary, so there is no curve to fit.")
    r = y - yhat
    z = (yhat - float(np.mean(yhat))) / sd
    X = np.column_stack([np.ones(n), z, z ** 2, z ** 3])
    beta, *_ = np.linalg.lstsq(X, r, rcond=None)
    fit = X @ beta
    ss_tot = float(np.sum((r - r.mean()) ** 2))
    if ss_tot == 0:
        return _not_computed(key, "The residuals do not vary.")
    share = max(0.0, 1.0 - float(np.sum((r - fit) ** 2)) / ss_tot)
    from scipy.stats import f as f_dist
    df2 = n - 4
    p = float(f_dist.sf((share / 3.0) / max((1.0 - share) / df2, 1e-300), 3, df2)) if df2 > 0 else 1.0
    grid = np.linspace(float(z.min()), float(z.max()), 60)
    curve = np.column_stack([np.ones_like(grid), grid, grid ** 2, grid ** 3]) @ beta
    plot = {"fitted": yhat, "residual": r,
            "curve_x": grid * sd + float(np.mean(yhat)), "curve_y": curve}
    if share >= PATTERN_MIN_SHARE and p < PATTERN_MAX_P:
        # A straight-line part and a bend mean different things. Residuals
        # that rise along the prediction say the predictions are squeezed
        # toward the mean (a heavily penalized fit does this); residuals that
        # fall say they are spread too far (overfitting does this). Only what
        # the straight line leaves is a shape the model missed.
        lin = np.column_stack([np.ones(n), z])
        b_lin, *_ = np.linalg.lstsq(lin, r, rcond=None)
        share_lin = max(0.0, 1.0 - float(np.sum((r - lin @ b_lin) ** 2)) / ss_tot)
        plot.update(linear_share=share_lin)
        if share_lin >= share / 2:
            if b_lin[1] > 0:
                how = ("the predictions are squeezed toward the mean: the outcome moves "
                       "more than they do")
            else:
                how = ("the predictions are spread too far: they move more than the "
                       "outcome does, the usual sign of overfitting")
            return Check(key, WARN, f"trend explains {share_lin:.0%}",
                         f"The leftover error follows the predicted value along a straight "
                         f"line, which explains {share_lin:.0%} of it (F test p "
                         f"{_p_text(p)}): {how}.", share, plot)
        return Check(key, WARN, f"curve explains {share:.0%}",
                     f"A smooth curve in the predicted value explains {share:.0%} of the "
                     f"leftover error (F test p {_p_text(p)}): the model misses a shape "
                     f"in the data.", share, plot)
    return Check(key, PASS, f"no curve ({share:.1%})",
                 f"A smooth curve in the predicted value explains {share:.1%} of the "
                 f"leftover error; the check warns at {PATTERN_MIN_SHARE:.0%} with "
                 f"p < {PATTERN_MAX_P}.", share, plot)


def spread_vs_fitted(y: Any, yhat: Any) -> Check:
    """Does the size of the error grow (or shrink) with the prediction?"""
    key = "spread"
    y, yhat = _finite_pairs(y, yhat)
    n = len(y)
    if n < MIN_ROWS:
        return _not_computed(key, f"Only {n} rows with a prediction; the check needs {MIN_ROWS}.")
    if np.ptp(yhat) == 0:
        return _not_computed(key, "The predictions do not vary.")
    from scipy.stats import spearmanr
    absr = np.abs(y - yhat)
    rho = float(spearmanr(absr, yhat)[0])
    if not np.isfinite(rho):
        return _not_computed(key, "The rank correlation is undefined for these residuals.")
    plot = {"fitted": yhat, "abs_residual": absr}
    if abs(rho) >= SPREAD_MIN_RHO:
        direction = "grows" if rho > 0 else "shrinks"
        return Check(key, WARN, f"spread {direction} (ρ {rho:+.2f})",
                     f"The size of the error {direction} with the predicted value "
                     f"(Spearman ρ = {rho:.2f} between |residual| and prediction), so "
                     f"one error band does not fit every prediction.", rho, plot)
    return Check(key, PASS, f"even (ρ {rho:+.2f})",
                 f"The size of the error does not track the predicted value "
                 f"(Spearman ρ = {rho:.2f}); the check warns at |ρ| ≥ {SPREAD_MIN_RHO:.1f}.",
                 rho, plot)


def residual_qq(y: Any, yhat: Any) -> Check:
    """Are the errors close enough to normal for normal-theory coefficient CIs?"""
    key = "qq"
    y, yhat = _finite_pairs(y, yhat)
    n = len(y)
    if n < MIN_ROWS:
        return _not_computed(key, f"Only {n} rows with a prediction; the check needs {MIN_ROWS}.")
    from scipy.stats import kurtosis, norm, skew
    r = y - yhat
    if np.std(r) == 0:
        return _not_computed(key, "The residuals do not vary.")
    g1 = float(skew(r, bias=False))
    g2 = float(kurtosis(r, fisher=True, bias=False))
    rs = np.sort((r - r.mean()) / r.std(ddof=1))
    theo = norm.ppf((np.arange(1, n + 1) - 0.5) / n)
    plot = {"theoretical": theo, "sample": rs, "skew": g1, "excess_kurtosis": g2}
    if abs(g1) > QQ_MAX_ABS_SKEW:
        return Check(key, WARN, f"skewed ({g1:+.1f})",
                     f"The residuals are skewed (skewness {g1:.2f}, beyond ±{QQ_MAX_ABS_SKEW:g}); "
                     f"normal-theory confidence intervals for the coefficients may be off.",
                     g1, plot)
    if g2 > QQ_MAX_EXCESS_KURTOSIS:
        return Check(key, WARN, f"heavy tails (κ {g2:.1f})",
                     f"The residuals have heavy tails (excess kurtosis {g2:.2f}, above "
                     f"{QQ_MAX_EXCESS_KURTOSIS:g}); normal-theory confidence intervals for the "
                     f"coefficients may be too narrow.", g2, plot)
    return Check(key, PASS, f"near normal",
                 f"Skewness {g1:.2f} and excess kurtosis {g2:.2f} are inside ±{QQ_MAX_ABS_SKEW:g} "
                 f"and {QQ_MAX_EXCESS_KURTOSIS:g}.", g1, plot)


def cooks_distance(X: Any, y: Any, labels: Optional[Sequence[Any]] = None) -> Check:
    """Rows that move an unpenalized least-squares fit on their own.

    `X` is the design the coefficients were fitted on (the preprocessed
    training matrix, without an intercept column — one is added here). Cook's
    distance is a property of a fit to rows, so it reads the training rows.
    """
    key = "influence"
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    if X.ndim != 2 or len(y) != X.shape[0]:
        return _not_computed(key, "The design matrix and the outcome do not line up.")
    ok = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    X, y = X[ok], y[ok]
    lab = (np.asarray(list(labels), dtype=object)[ok] if labels is not None
           else np.arange(len(y)))
    n = len(y)
    D = np.column_stack([np.ones(n), X])
    rank = int(np.linalg.matrix_rank(D))
    if n - rank < 2:
        return _not_computed(key, f"{rank} coefficients from {n} rows leaves too few rows to judge influence.")
    pinv = np.linalg.pinv(D)
    beta = pinv @ y
    resid = y - D @ beta
    hat = np.clip(np.einsum("ij,ji->i", D, pinv), 0.0, 1.0)
    s2 = float(resid @ resid) / (n - rank)
    if s2 <= 0:
        return _not_computed(key, "The fit is exact, so every row's influence is undefined.")
    with np.errstate(divide="ignore", invalid="ignore"):
        cook = (resid ** 2) / (rank * s2) * hat / (1.0 - hat) ** 2
    cook = np.where(np.isfinite(cook), cook, np.inf)
    from scipy.stats import f as f_dist
    cut = float(f_dist.ppf(COOK_F_QUANTILE, rank, n - rank))
    above = np.flatnonzero(cook > cut)
    worst = int(np.argmax(cook))
    dmax = float(cook[worst])
    plot = {"cook": cook, "labels": lab, "cut": cut}
    if len(above):
        rows = "row" if len(above) == 1 else "rows"
        return Check(key, WARN, f"{len(above)} {rows} above {cut:.2f}",
                     f"{len(above)} training {rows} {'has' if len(above) == 1 else 'have'} "
                     f"Cook's distance above {cut:.2f} (the median of F({rank}, {n - rank})); "
                     f"the largest, row {lab[worst]}, is {dmax:.2f}. Each such row alone moves "
                     f"the coefficients past their 50% confidence region.", dmax, plot)
    return Check(key, PASS, f"max {dmax:.2f} < {cut:.2f}",
                 f"The largest Cook's distance is {dmax:.2f} (row {lab[worst]}), below "
                 f"{cut:.2f}, the median of F({rank}, {n - rank}).", dmax, plot)


# ── both tasks ───────────────────────────────────────────────────────────────

def overfitting_gap(model_key: str, metric: str, train_value: Optional[float],
                    unseen_value: Optional[float], unseen_label: str) -> Check:
    """Training-row score minus unseen-row score, against a per-metric limit."""
    key = "overfit"
    if model_key in FOREST_MODELS:
        return _na(key, "forest: by design",
                   "A forest fits its own training rows almost exactly by design, so the "
                   "gap measures the design rather than overfitting; read its score on "
                   "unseen rows instead.")
    try:
        tv, uv = float(train_value), float(unseen_value)
    except (TypeError, ValueError):
        return _not_computed(key, f"No {metric} on both the training rows and the {unseen_label}.")
    if not (np.isfinite(tv) and np.isfinite(uv)):
        return _not_computed(key, f"No finite {metric} on both the training rows and the {unseen_label}.")
    limit = GAP_LIMITS.get(metric, 0.10)
    gap = tv - uv
    plot = {"metric": metric, "train": tv, "unseen": uv, "limit": limit, "unseen_label": unseen_label}
    if gap > limit:
        return Check(key, WARN, f"gap {gap:.2f} > {limit:.2f}",
                     f"{metric} is {tv:.3f} on the training rows and {uv:.3f} on the "
                     f"{unseen_label}: a gap of {gap:.3f}, above the {limit:.2f} the check allows.",
                     gap, plot)
    return Check(key, PASS, f"gap {gap:.2f}",
                 f"{metric} is {tv:.3f} on the training rows and {uv:.3f} on the "
                 f"{unseen_label}: a gap of {gap:.3f}, within {limit:.2f}.", gap, plot)


def fold_stability(y: Any, pred: Any, fold_id: Any,
                   metric: Callable[[np.ndarray, np.ndarray], float],
                   metric_name: str, seed: int = 0) -> Check:
    """Do the folds disagree more than their size alone explains?

    The observed SD of the per-fold score is set against the SD of the same
    score over random subsets of the pooled out-of-fold rows, each the size of
    a fold. The pooled rows carry the sampling noise a fold of that size has;
    what they do not carry is a model whose fit depends on which rows it was
    trained on. A ratio above `STABILITY_MAX_RATIO` warns.
    """
    key = "stability"
    if fold_id is None:
        return _na(key, "needs CV folds", "Fold stability needs cross-validation folds; "
                   "this run scored one validation set.")
    y = np.asarray(y)
    pred = np.asarray(pred)
    fid = np.asarray(fold_id)
    ok = fid >= 0
    if pred.ndim == 1:
        ok &= np.isfinite(pred.astype(float))
    y, pred, fid = y[ok], pred[ok], fid[ok]
    folds = np.unique(fid)
    if len(folds) < 3:
        return _not_computed(key, f"{len(folds)} folds scored; the check needs 3.")
    scores = []
    for f in folds:
        m = fid == f
        try:
            scores.append(float(metric(y[m], pred[m])))
        except Exception:
            scores.append(float("nan"))
    scores = np.asarray(scores, dtype=float)
    if not np.all(np.isfinite(scores)):
        return _not_computed(key, "A fold produced no score.")
    size = int(round(len(y) / len(folds)))
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(STABILITY_DRAWS):
        idx = rng.choice(len(y), size=size, replace=False)
        try:
            v = float(metric(y[idx], pred[idx]))
        except Exception:
            continue
        if np.isfinite(v):
            draws.append(v)
    if len(draws) < STABILITY_DRAWS // 2:
        return _not_computed(key, "Random subsets the size of a fold could not be scored.")
    obs_sd = float(np.std(scores, ddof=1))
    exp_sd = float(np.std(draws, ddof=1))
    if exp_sd == 0:
        return _not_computed(key, "Subsets the size of a fold all score the same.")
    ratio = obs_sd / exp_sd
    plot = {"fold_scores": scores, "folds": [int(f) + 1 for f in folds],
            "pooled_mean": float(np.mean(draws)), "expected_sd": exp_sd,
            "metric": metric_name}
    # Said in plain words: "chance" is how much the score moves between random
    # sets of rows the size of a fold, with the same model's predictions.
    chance = (f"(chance: the spread between random sets of rows the size of a fold; "
              f"SD {obs_sd:.3g} across folds against {exp_sd:.3g} by chance)")
    if ratio > STABILITY_MAX_RATIO:
        return Check(key, WARN, f"{ratio:.1f}× chance variation",
                     f"The {metric_name} varies from fold to fold {ratio:.1f} times as much "
                     f"as it would by chance {chance}: the score depends on which rows the "
                     f"model trained on.", ratio, plot)
    return Check(key, PASS, f"{ratio:.1f}× chance variation",
                 f"The {metric_name} varies from fold to fold {ratio:.1f} times as much as it "
                 f"would by chance {chance}; the check warns above "
                 f"{STABILITY_MAX_RATIO:g} times.", ratio, plot)


# ── classification: calibration on unseen rows ─────────────────────────────

def _logistic_irls(X: np.ndarray, y: np.ndarray, offset: Optional[np.ndarray] = None,
                   max_iter: int = 100) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Maximum-likelihood logistic coefficients and their covariance, or (None, None).

    IRLS, the algorithm R's `glm` uses; tests/r/calibration_reference.R pins the
    results against it. Non-convergence returns (None, None): under separation
    the coefficients diverge and the last iterate is not an estimate.
    """
    off = np.zeros(len(y)) if offset is None else offset
    beta = np.zeros(X.shape[1])
    for _ in range(max_iter):
        eta = X @ beta + off
        mu = 1.0 / (1.0 + np.exp(-eta))
        w = np.clip(mu * (1.0 - mu), 1e-12, None)
        z = (eta - off) + (y - mu) / w
        XtW = X.T * w
        try:
            new = np.linalg.solve(XtW @ X, XtW @ z)
        except np.linalg.LinAlgError:
            return None, None
        if not np.all(np.isfinite(new)):
            return None, None
        done = np.max(np.abs(new - beta)) < 1e-10
        beta = new
        if done:
            eta = X @ beta + off
            mu = 1.0 / (1.0 + np.exp(-eta))
            w = mu * (1.0 - mu)
            try:
                cov = np.linalg.inv((X.T * w) @ X)
            except np.linalg.LinAlgError:
                return None, None
            return beta, cov
    return None, None


def calibration_fit(y: Any, p: Any) -> Dict[str, Optional[float]]:
    """Calibration slope and calibration-in-the-large, with standard errors.

    slope: `glm(y ~ logit(p), binomial)`, the coefficient on logit(p).
    citl:  `glm(y ~ 1 + offset(logit(p)), binomial)`, the intercept: the
           log-odds by which the observed risk exceeds the predicted risk on
           average. Not the intercept of the slope model, which is a different
           quantity (Van Calster et al., 2016).
    Values are None where the fit is undefined.
    """
    y = np.asarray(y, dtype=float).ravel()
    p = np.asarray(p, dtype=float).ravel()
    ok = np.isfinite(y) & np.isfinite(p)
    y, p = y[ok], np.clip(p[ok], 1e-8, 1 - 1e-8)
    out: Dict[str, Optional[float]] = {"slope": None, "slope_se": None, "joint_intercept": None,
                                       "citl": None, "citl_se": None, "n": int(len(y)),
                                       "observed_rate": float(y.mean()) if len(y) else None,
                                       "mean_predicted": float(p.mean()) if len(p) else None}
    if len(y) < 3 or len(np.unique(y)) < 2:
        return out
    lp = np.log(p / (1.0 - p))
    if np.ptp(lp) > 0:
        b, cov = _logistic_irls(np.column_stack([np.ones_like(lp), lp]), y)
        if b is not None:
            out.update(slope=float(b[1]), slope_se=float(np.sqrt(cov[1, 1])),
                       joint_intercept=float(b[0]))
    b, cov = _logistic_irls(np.ones((len(y), 1)), y, offset=lp)
    if b is not None:
        out.update(citl=float(b[0]), citl_se=float(np.sqrt(cov[0, 0])))
    return out


def _reliability_bins(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> Dict[str, Any]:
    order = np.argsort(p, kind="mergesort")
    chunks = [c for c in np.array_split(order, min(n_bins, max(1, len(p) // 10))) if len(c)]
    return {"mean_predicted": [float(p[c].mean()) for c in chunks],
            "observed": [float(y[c].mean()) for c in chunks],
            "n": [int(len(c)) for c in chunks]}


def _binary_or_reason(y: Any, p: Any) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], str]:
    if p is None:
        return None, None, "This model gives no probabilities."
    y = np.asarray(y)
    p = np.asarray(p, dtype=float)
    if p.ndim == 2:
        if p.shape[1] != 2:
            return None, None, f"Defined for two outcome classes; this outcome has {p.shape[1]}."
        p = p[:, 1]
    classes = np.unique(y)
    if len(classes) != 2:
        return None, None, f"Defined for two outcome classes; these rows hold {len(classes)}."
    yb = (y == classes[-1]).astype(float)
    return yb, p, ""


def calibration_slope_check(y: Any, p: Any, unseen_label: str) -> Check:
    key = "cal_slope"
    yb, pb, why = _binary_or_reason(y, p)
    if why:
        return _na(key, "no probabilities" if "no probabilities" in why else "two classes only", why)
    fit = calibration_fit(yb, pb)
    if fit["slope"] is None:
        return _not_computed(key, "The recalibration fit did not converge on these rows.")
    s, se = fit["slope"], fit["slope_se"]
    lo, hi = s - 1.96 * se, s + 1.96 * se
    plot = {**_reliability_bins(yb, pb), "slope": s, "citl": fit["citl"],
            "joint_intercept": fit["joint_intercept"]}
    ci = f"95% CI {lo:.2f} to {hi:.2f}"
    if abs(s - 1.0) > CAL_SLOPE_TOLERANCE and not (lo <= 1.0 <= hi):
        how = ("too extreme, the usual sign of overfitting" if s < 1
               else "not spread out enough")
        return Check(key, WARN, f"{s:.2f} ({'too extreme' if s < 1 else 'too timid'})",
                     f"Calibration slope {s:.2f} ({ci}) on the {unseen_label}: predicted "
                     f"risks are {how}.", s, plot)
    return Check(key, PASS, f"{s:.2f}",
                 f"Calibration slope {s:.2f} ({ci}) on the {unseen_label}; the check warns "
                 f"when the slope is more than {CAL_SLOPE_TOLERANCE:.1f} from 1 and its "
                 f"interval excludes 1.", s, plot)


def citl_check(y: Any, p: Any, unseen_label: str) -> Check:
    key = "citl"
    yb, pb, why = _binary_or_reason(y, p)
    if why:
        return _na(key, "no probabilities" if "no probabilities" in why else "two classes only", why)
    fit = calibration_fit(yb, pb)
    if fit["citl"] is None:
        return _not_computed(key, "The calibration-in-the-large fit did not converge on these rows.")
    a, se = fit["citl"], fit["citl_se"]
    lo, hi = a - 1.96 * se, a + 1.96 * se
    rates = (f"observed event rate {fit['observed_rate']:.3f} against a mean predicted "
             f"risk of {fit['mean_predicted']:.3f}")
    plot = {**_reliability_bins(yb, pb), "slope": fit["slope"], "citl": a,
            "joint_intercept": fit["joint_intercept"]}
    if abs(a) > CITL_TOLERANCE and not (lo <= 0.0 <= hi):
        side = "too low" if a > 0 else "too high"
        return Check(key, WARN, f"{a:+.2f} (risks {side})",
                     f"Calibration-in-the-large {a:+.2f} log-odds (95% CI {lo:+.2f} to "
                     f"{hi:+.2f}): predicted risks are {side} on average — {rates}.", a, plot)
    return Check(key, PASS, f"{a:+.2f}",
                 f"Calibration-in-the-large {a:+.2f} log-odds (95% CI {lo:+.2f} to {hi:+.2f}); "
                 f"{rates}.", a, plot)


def events_per_parameter(y_train: Any, n_columns: int) -> Check:
    key = "epp"
    y = np.asarray(y_train)
    if n_columns is None or int(n_columns) < 1:
        return _not_computed(key, "The number of predictor columns is unknown.")
    _, counts = np.unique(y[~_isnan_obj(y)], return_counts=True)
    if len(counts) < 2:
        return _not_computed(key, "The training rows hold one outcome class.")
    events = int(counts.min())
    epp = events / float(n_columns)
    plot = {"events": events, "columns": int(n_columns), "epp": epp, "minimum": EPP_MIN}
    noun = "column" if int(n_columns) == 1 else "columns"
    if epp < EPP_MIN:
        return Check(key, WARN, f"{epp:.1f} per column",
                     f"{events:,} events in the rarer class over {int(n_columns):,} predictor "
                     f"{noun}: {epp:.1f} per column, below the {EPP_MIN:g} the check asks for "
                     f"(Peduzzi et al., 1996).", epp, plot)
    return Check(key, PASS, f"{epp:.1f} per column",
                 f"{events:,} events in the rarer class over {int(n_columns):,} predictor "
                 f"{noun}: {epp:.1f} per column, at or above {EPP_MIN:g}.", epp, plot)


def _isnan_obj(a: np.ndarray) -> np.ndarray:
    try:
        return np.isnan(a.astype(float))
    except (TypeError, ValueError):
        return np.array([v is None for v in a], dtype=bool)


def separation(X: Any, y: Any) -> Check:
    """Is there a combination of predictors that splits the two outcomes?

    Solved as a linear program (the approach of Konis, 2007): maximize
    Σ s_i·x_i'b subject to s_i·x_i'b ≥ 0 for every row and -1 ≤ b ≤ 1, where
    s_i is +1 for an event and -1 otherwise (x_i includes the intercept). A
    positive optimum means some direction puts every event on one side and
    every non-event on the other, and the maximum-likelihood coefficients are
    infinite.

    Which kind, in Albert & Anderson's (1984) terms, is a second question:
    the separation is COMPLETE when some b puts every row strictly on its own
    side (s_i·x_i'b > 0 for all i, which after rescaling b is s_i·x_i'b ≥ 1, a
    feasibility problem), and QUASI-COMPLETE when separating directions exist
    but each leaves some rows on the boundary. The maximizing b above cannot
    tell the two apart: it maximizes a sum, and often puts rows of completely
    separated data on the boundary, which used to be reported as quasi-complete.
    """
    key = "separation"
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    classes = np.unique(y)
    if len(classes) != 2:
        return _na(key, "two classes only", f"Defined for two outcome classes; these rows hold {len(classes)}.")
    ok = np.all(np.isfinite(X), axis=1)
    X, y = X[ok], y[ok]
    if X.size > SEPARATION_MAX_CELLS:
        return _not_computed(key, f"{X.shape[0]:,} rows by {X.shape[1]:,} columns is too large "
                                  f"to check here.")
    sd = X.std(axis=0)
    X = (X[:, sd > 0] - X[:, sd > 0].mean(axis=0)) / sd[sd > 0]
    s = np.where(y == classes[-1], 1.0, -1.0)
    A = s[:, None] * np.column_stack([np.ones(len(s)), X])
    from scipy.optimize import linprog
    res = linprog(c=-A.sum(axis=0), A_ub=-A, b_ub=np.zeros(len(s)),
                  bounds=[(-1.0, 1.0)] * A.shape[1], method="highs")
    if res.status != 0:
        return _not_computed(key, "The separation check could not be solved on these rows.")
    margin = A @ res.x
    total = float(-res.fun)
    if total > 1e-7 * len(s):
        strict = int(np.sum(margin > 1e-9))
        # Complete separation: a direction with every row strictly on its side.
        strictly = linprog(c=np.zeros(A.shape[1]), A_ub=-A, b_ub=-np.ones(len(s)),
                           bounds=[(None, None)] * A.shape[1], method="highs")
        complete = strictly.status == 0
        if complete:
            strict = int(len(s))
        kind = "complete" if complete else "quasi-complete"
        where = ("every training row lies strictly on its own side"
                 if complete else
                 "but some training rows lie on the dividing boundary")
        return Check(key, WARN, f"{kind}",
                     f"A combination of predictors splits the two outcomes in the training "
                     f"rows, {where} ({kind} separation): the maximum-likelihood "
                     f"coefficients are infinite, so any finite estimate comes from the "
                     f"solver or a penalty.",
                     float(strict), {"strict_rows": strict, "n": int(len(s))})
    return Check(key, PASS, "none",
                 "No combination of predictors splits the two outcomes in the training rows.",
                 0.0, {"n": int(len(s))})


# ── one model's row of the matrix ────────────────────────────────────────────

def _rmse(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(p, float)) ** 2)))


def _auc(y: np.ndarray, p: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return float("nan")
    p = np.asarray(p, dtype=float)
    if p.ndim == 2:
        if p.shape[1] == 2:
            return float(roc_auc_score(y, p[:, 1]))
        return float(roc_auc_score(y, p, multi_class="ovr"))
    return float(roc_auc_score(y, p))


def assess_regression(model_key: str, y_unseen: Any, pred_unseen: Any,
                      fold_id: Any, unseen_label: str,
                      train_r2: Optional[float], unseen_r2: Optional[float],
                      X_train: Any = None, y_train: Any = None,
                      train_labels: Optional[Sequence[Any]] = None) -> Dict[str, Check]:
    """Every regression check for one model, keyed by check."""
    out: Dict[str, Check] = {}
    if y_unseen is None or pred_unseen is None:
        why = f"No predictions on the {unseen_label} for this model."
        for key, _ in REGRESSION_CHECKS:
            out[key] = _not_computed(key, why)
        return out
    out["pattern"] = residual_pattern(y_unseen, pred_unseen)
    out["spread"] = spread_vs_fitted(y_unseen, pred_unseen)
    out["overfit"] = overfitting_gap(model_key, "R2", train_r2, unseen_r2, unseen_label)
    out["stability"] = fold_stability(y_unseen, pred_unseen, fold_id, _rmse, "RMSE")
    if model_key in INFERENCE_REGRESSORS:
        if X_train is None or y_train is None:
            out["influence"] = _not_computed("influence", "The training design was not kept for this model.")
        else:
            out["influence"] = cooks_distance(X_train, y_train, train_labels)
        out["qq"] = residual_qq(y_unseen, pred_unseen)
    else:
        if model_key in PENALIZED_LINEAR:
            why = ("A penalized fit: its coefficients are shrunk on purpose and are not "
                   "reported with standard errors.")
            cell = "penalized fit"
        elif model_key in ROBUST_LINEAR:
            why = ("Huber loss already caps each row's pull on the fit and does not assume "
                   "normal errors.")
            cell = "robust fit"
        else:
            why = "Only least-squares linear models have coefficients to make inferences about."
            cell = "no coefficients"
        out["influence"] = _na("influence", cell, why)
        out["qq"] = _na("qq", cell, why)
    return out


def assess_classification(model_key: str, y_unseen: Any, proba_unseen: Any,
                          fold_id: Any, unseen_label: str,
                          train_auc: Optional[float], unseen_auc: Optional[float],
                          y_train: Any = None, n_columns: Optional[int] = None,
                          X_train: Any = None,
                          train_accuracy: Optional[float] = None,
                          unseen_accuracy: Optional[float] = None) -> Dict[str, Check]:
    """Every classification check for one model, keyed by check."""
    out: Dict[str, Check] = {}
    if y_unseen is None:
        why = f"No predictions on the {unseen_label} for this model."
        for key, _ in CLASSIFICATION_CHECKS:
            out[key] = _not_computed(key, why)
        return out
    out["cal_slope"] = calibration_slope_check(y_unseen, proba_unseen, unseen_label)
    out["citl"] = citl_check(y_unseen, proba_unseen, unseen_label)
    if proba_unseen is not None:
        out["overfit"] = overfitting_gap(model_key, "AUC", train_auc, unseen_auc, unseen_label)
        out["stability"] = fold_stability(y_unseen, proba_unseen, fold_id, _auc, "AUC")
    else:
        out["overfit"] = overfitting_gap(model_key, "Accuracy", train_accuracy,
                                         unseen_accuracy, unseen_label)
        out["stability"] = _na("stability", "no probabilities",
                               "Fold stability is read on AUC, and this model gives no probabilities.")
    out["epp"] = (events_per_parameter(y_train, n_columns) if y_train is not None
                  else _not_computed("epp", "The training outcome was not kept for this model."))
    if model_key in LOGISTIC_MODELS:
        out["separation"] = (separation(X_train, y_train)
                             if X_train is not None and y_train is not None
                             else _not_computed("separation", "The training design was not kept for this model."))
    else:
        out["separation"] = _na("separation", "not logistic",
                                "Separation makes logistic coefficients infinite; this model "
                                "has no logistic coefficients.")
    return out


def models_without_warnings(matrix: Dict[str, Dict[str, Any]]) -> List[str]:
    """Models with no WARN cell, in the matrix's own order."""
    out = []
    for model, cells in matrix.items():
        statuses = [(c.status if isinstance(c, Check) else (c or {}).get("status"))
                    for c in (cells or {}).values()]
        if WARN not in statuses:
            out.append(model)
    return out


def warned_checks(cells: Dict[str, Any]) -> List[str]:
    """The keys of one model's WARN cells."""
    return [k for k, c in (cells or {}).items()
            if (c.status if isinstance(c, Check) else (c or {}).get("status")) == WARN]
