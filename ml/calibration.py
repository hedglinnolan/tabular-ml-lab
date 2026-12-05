"""
Calibration analysis for classification and regression models.

For classification: reliability diagrams, Brier score, ECE, Platt/isotonic recalibration.
For classification and regression alike, the calibration slope comes from the
fit of the outcome on the prediction (on the logit scale for probabilities),
and calibration-in-the-large from the same fit with the slope fixed at 1: for
regression that is the mean of observed minus predicted.
"""
import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple, Any
from dataclasses import dataclass


@dataclass
class CalibrationResult:
    """Results from calibration analysis."""
    # Common
    model_name: str
    task_type: str

    # Classification
    brier_score: Optional[float] = None
    ece: Optional[float] = None  # Expected Calibration Error
    mce: Optional[float] = None  # Maximum Calibration Error
    bin_edges: Optional[np.ndarray] = None
    bin_true_freq: Optional[np.ndarray] = None
    bin_pred_mean: Optional[np.ndarray] = None
    bin_counts: Optional[np.ndarray] = None

    # Regression. `calibration_intercept` is calibration-in-the-large,
    # mean(observed - predicted), not the intercept of the OLS line.
    calibration_slope: Optional[float] = None
    calibration_intercept: Optional[float] = None
    calibration_r2: Optional[float] = None

    # WEAK CALIBRATION, for classification (`GUIDED-051`).
    #
    # Van Calster et al.'s hierarchy (J Clin Epidemiol 2016) has four rungs and
    # this module computed the first and third: mean calibration through the
    # bins, and moderate calibration through the reliability curve. The second —
    # the calibration INTERCEPT and SLOPE from a logistic model of the outcome
    # on the logit of predicted risk — was missing, and it is the pair the
    # clinical pack calls mandatory. A slope below 1 means predictions that are
    # too extreme, which is the signature of overfitting and the single most
    # useful number on a calibration plot.
    #
    # Named separately from the regression fields above rather than reusing
    # them: they are different quantities on different scales, and one pair of
    # names for two meanings is how a reader comes to trust the wrong number.
    #
    # `weak_intercept` holds calibration-in-the-large (slope fixed at 1), not
    # the intercept of the joint fit; see `weak_calibration`.
    weak_intercept: Optional[float] = None
    weak_slope: Optional[float] = None
    c_statistic: Optional[float] = None


#: How far below a bin edge a risk may sit and still count as on it. Risks
#: come out of floating-point arithmetic (a kNN vote of 3 of 10 neighbors, a
#: tree leaf's share, an average of trees), so a risk a reader calls 0.7 can be
#: 0.7 or 0.69999999999999996. One part in a billion is far below any
#: difference a calibration plot can show.
BIN_EDGE_TOLERANCE = 1e-9


def reliability_bin_edges(n_bins: int = 10) -> np.ndarray:
    """The edges k/n_bins, as the decimals a reader expects (0.3, not 0.30000000000000004)."""
    return np.round(np.arange(n_bins + 1) / n_bins, 12)


def reliability_bin_index(p: Any, n_bins: int = 10) -> np.ndarray:
    """The 0-based reliability bin of each risk; -1 for one missing or outside [0, 1].

    Equal-width bins [k/n, (k+1)/n), the last one closed, [(n-1)/n, 1]. A risk
    within `BIN_EDGE_TOLERANCE` below an edge counts as on it, so it falls in
    the bin that edge opens. The edges used to come from `numpy.linspace`,
    whose 0.30000000000000004, 0.6000000000000001 and 0.7000000000000001 put
    risks of exactly 0.3, 0.6 and 0.7 in the bin below; R's
    `cut(seq(0, 1, length.out = 11), right = FALSE)` does the same.
    """
    p = np.asarray(p, dtype=float)
    out = np.full(p.shape, -1, dtype=int)
    with np.errstate(invalid="ignore"):
        ok = (np.isfinite(p) & (p >= -BIN_EDGE_TOLERANCE)
              & (p <= 1.0 + BIN_EDGE_TOLERANCE))
    idx = np.floor((p[ok] + BIN_EDGE_TOLERANCE) * n_bins).astype(int)
    out[ok] = np.clip(idx, 0, n_bins - 1)
    return out


def calibration_classification(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    n_bins: int = 10,
    model_name: str = "model",
) -> CalibrationResult:
    """Compute classification calibration metrics.

    Args:
        y_true: Binary true labels (0/1)
        y_proba: Predicted probabilities for the positive class
        n_bins: Number of bins for the reliability diagram
        model_name: Name of the model

    Returns:
        CalibrationResult with all classification calibration metrics
    """
    y_true = np.asarray(y_true, dtype=float)
    y_proba = np.asarray(y_proba, dtype=float)

    # Handle multi-class probabilities (take positive class)
    if y_proba.ndim == 2:
        y_proba = y_proba[:, 1] if y_proba.shape[1] == 2 else y_proba[:, -1]

    # Brier score
    brier = np.mean((y_proba - y_true) ** 2)

    # Binned calibration (`reliability_bin_index`: [k/n, (k+1)/n), the last
    # bin closed, a risk on an edge in the bin the edge opens).
    bin_edges = reliability_bin_edges(n_bins)
    bin_true_freq = np.zeros(n_bins)
    bin_pred_mean = np.zeros(n_bins)
    bin_counts = np.zeros(n_bins, dtype=int)
    bin_of = reliability_bin_index(y_proba, n_bins)

    for i in range(n_bins):
        mask = bin_of == i
        bin_counts[i] = mask.sum()
        if bin_counts[i] > 0:
            bin_true_freq[i] = y_true[mask].mean()
            bin_pred_mean[i] = y_proba[mask].mean()

    # ECE and MCE
    non_empty = bin_counts > 0
    weights = bin_counts[non_empty] / bin_counts.sum()
    abs_diffs = np.abs(bin_true_freq[non_empty] - bin_pred_mean[non_empty])
    ece = np.sum(weights * abs_diffs)
    mce = np.max(abs_diffs) if len(abs_diffs) > 0 else 0.0

    intercept, slope = weak_calibration(y_true, y_proba)
    return CalibrationResult(
        model_name=model_name,
        task_type="classification",
        brier_score=brier,
        ece=ece,
        mce=mce,
        bin_edges=bin_edges,
        bin_true_freq=bin_true_freq,
        bin_pred_mean=bin_pred_mean,
        bin_counts=bin_counts,
        weak_intercept=intercept,
        weak_slope=slope,
        c_statistic=c_statistic(y_true, y_proba),
    )


def _irls_logistic(y: np.ndarray, X: np.ndarray, offset: np.ndarray,
                   max_iter: int) -> Optional[np.ndarray]:
    """Unpenalized logistic regression by IRLS; None if it does not converge."""
    beta = np.zeros(X.shape[1])
    for _ in range(max_iter):
        eta = offset + X @ beta
        mu = 1.0 / (1.0 + np.exp(-eta))
        w = np.clip(mu * (1.0 - mu), 1e-10, None)
        # (X'WX) b = X'W z, with z the working response net of the offset.
        z = (eta - offset) + (y - mu) / w
        XtW = X.T * w
        try:
            step = np.linalg.solve(XtW @ X, XtW @ z)
        except np.linalg.LinAlgError:
            return None
        if not np.isfinite(step).all():
            return None
        moved = np.max(np.abs(step - beta))
        beta = step
        if moved < 1e-9:
            return beta
    return None


def weak_calibration(y_true: np.ndarray, y_proba: np.ndarray,
                     max_iter: int = 50) -> tuple:
    """Calibration-in-the-large and calibration slope — the hierarchy's second rung.

    Two logistic models of the outcome on the **logit of predicted risk**
    (Van Calster et al., J Clin Epidemiol 2016; Steyerberg, Clinical
    Prediction Models, ch. 15):

    * calibration slope: the coefficient in ``glm(y ~ logit(p), binomial)``;
    * calibration-in-the-large: the intercept in
      ``glm(y ~ offset(logit(p)), binomial)``, i.e. with the slope fixed at 1.

    The intercept of the first model is not reported: it depends on the
    slope, so it does not measure whether predictions are too high or too low
    on average. Perfect calibration is calibration-in-the-large 0, slope 1; a
    slope below 1 means the predictions are too extreme, which is what
    overfitting looks like on this figure.

    Fitted by IRLS in numpy rather than by importing a solver, for two reasons
    that are both about this being a two-parameter problem: it converges in a
    handful of steps and is deterministic, and adding a dependency to a module
    that has none would make the calibration figure unavailable anywhere the
    solver is not installed.

    Returns `(calibration_in_the_large, slope)`, each `None` where its fit is
    not defined — one outcome class, or no variation in the predictions.
    **Not `(0.0, 1.0)`**: those are the values of PERFECT calibration, and
    returning them for "could not compute" would be the app reporting an ideal
    result where it has none.
    """
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(y_proba, dtype=float), 1e-8, 1 - 1e-8)
    if len(y) < 3 or len(np.unique(y)) < 2:
        return None, None
    x = np.log(p / (1.0 - p))
    if not np.isfinite(x).all() or np.ptp(x) == 0:
        return None, None

    ones = np.ones_like(x)
    joint = _irls_logistic(y, np.column_stack([ones, x]), np.zeros_like(x), max_iter)
    in_the_large = _irls_logistic(y, ones.reshape(-1, 1), x, max_iter)
    # NON-CONVERGENCE IS AN UNDEFINED FIT, NOT A SLOW ONE.
    #
    # This used to fall out of the loop and return whatever `beta` happened to
    # hold, with no signal. Under complete or quasi-complete separation — which
    # is exactly what a very good model on a small sample produces — IRLS does
    # not converge, it DIVERGES: the coefficients run off toward infinity and
    # the last iterate is an arbitrary point on that path. It has the type of a
    # measurement and the meaning of a coordinate in an optimizer's history,
    # and it would have been printed in the annotation box beside numbers that
    # are real.
    #
    # Returning `None` puts it with every other undefined case here, for the
    # reason the `(0.0, 1.0)` comment already gives one line up: the honest
    # report of "no fit" is silence, and the figure renders the absence. The
    # two fits fail separately: separation can send the slope to infinity
    # while the one-parameter offset model still has a finite solution.
    slope = float(joint[1]) if joint is not None else None
    citl = float(in_the_large[0]) if in_the_large is not None else None
    return citl, slope


def c_statistic(y_true: np.ndarray, y_proba: np.ndarray) -> Optional[float]:
    """The concordance statistic (AUC), by ranks and with ties handled.

    Computed here rather than imported for the same reason as the fit above: a
    calibration figure that cannot state its C-statistic because a solver is
    absent is a figure missing an annotation the checklist requires.
    """
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_proba, dtype=float)
    pos, neg = (y == 1).sum(), (y == 0).sum()
    if not pos or not neg:
        return None
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p), dtype=float)
    ranks[order] = np.arange(1, len(p) + 1, dtype=float)
    # Average ranks within ties, or a model predicting one constant scores 1.0.
    sorted_p = p[order]
    start = 0
    for i in range(1, len(p) + 1):
        if i == len(p) or sorted_p[i] != sorted_p[start]:
            if i - start > 1:
                ranks[order[start:i]] = ranks[order[start:i]].mean()
            start = i
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2.0) / (pos * neg))


def calibration_regression(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "model",
) -> CalibrationResult:
    """Compute regression calibration metrics.

    Calibration slope = slope of the OLS line of observed on predicted,
    ``lm(y ~ pred)``. Calibration-in-the-large = the intercept with the slope
    fixed at 1, ``lm(y ~ offset(pred))``, which is mean(observed - predicted).
    The OLS line's own intercept is not reported: it is the fitted outcome at a
    prediction of 0, which says nothing about average bias unless the slope
    is exactly 1. Perfect calibration: slope 1, calibration-in-the-large 0.

    Args:
        y_true: True values
        y_pred: Predicted values
        model_name: Name of the model

    Returns:
        CalibrationResult with regression calibration metrics
    """
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import r2_score

    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()

    # A diverged model (e.g. a neural net) can emit NaN/inf predictions;
    # LinearRegression rejects them with a page-crashing ValueError. Fit the
    # calibration line on the finite pairs only, and raise a clear error when
    # there is nothing usable — callers surface it as a per-model note.
    finite = np.isfinite(y_true) & np.isfinite(y_pred)
    if int(finite.sum()) < 2:
        raise ValueError(
            f"{model_name}: fewer than 2 finite prediction pairs "
            f"({int((~finite).sum())} non-finite of {len(y_pred)}) — "
            "the model's predictions are unusable for calibration."
        )
    y_true = y_true[finite]
    y_pred = y_pred[finite]

    reg = LinearRegression()
    reg.fit(y_pred.reshape(-1, 1), y_true)

    slope = reg.coef_[0]
    in_the_large = float(np.mean(y_true - y_pred))
    r2 = r2_score(y_true, reg.predict(y_pred.reshape(-1, 1)))

    return CalibrationResult(
        model_name=model_name,
        task_type="regression",
        calibration_slope=slope,
        calibration_intercept=in_the_large,
        calibration_r2=r2,
    )


def recalibrate_platt(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    y_proba_test: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Any]:
    """Apply Platt scaling (logistic recalibration).

    Args:
        y_true: Calibration set true labels
        y_proba: Calibration set predicted probabilities
        y_proba_test: Test set probabilities to recalibrate (optional)

    Returns:
        (recalibrated_proba, calibrator) for the test set if provided,
        otherwise for the calibration set
    """
    from sklearn.linear_model import LogisticRegression

    y_proba = np.asarray(y_proba).ravel()
    calibrator = LogisticRegression(C=1e10, solver='lbfgs', max_iter=10000)
    calibrator.fit(y_proba.reshape(-1, 1), y_true)

    target = y_proba_test if y_proba_test is not None else y_proba
    target = np.asarray(target).ravel()
    recalibrated = calibrator.predict_proba(target.reshape(-1, 1))[:, 1]

    return recalibrated, calibrator


def recalibrate_isotonic(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    y_proba_test: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Any]:
    """Apply isotonic regression recalibration.

    Args:
        y_true: Calibration set true labels
        y_proba: Calibration set predicted probabilities
        y_proba_test: Test set probabilities to recalibrate (optional)

    Returns:
        (recalibrated_proba, calibrator)
    """
    from sklearn.isotonic import IsotonicRegression

    y_proba = np.asarray(y_proba).ravel()
    calibrator = IsotonicRegression(out_of_bounds='clip')
    calibrator.fit(y_proba, y_true)

    target = y_proba_test if y_proba_test is not None else y_proba
    target = np.asarray(target).ravel()
    recalibrated = calibrator.predict(target)

    return recalibrated, calibrator


def plot_calibration_curve(cal_result: CalibrationResult):
    """Generate a Plotly calibration/reliability diagram.

    Returns a Plotly figure.
    """
    import plotly.graph_objects as go

    fig = go.Figure()

    # Perfect calibration line
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode='lines', line=dict(dash='dash', color='gray'),
        name='Perfect calibration',
        showlegend=True,
    ))

    # Model calibration
    non_empty = cal_result.bin_counts > 0
    fig.add_trace(go.Scatter(
        x=cal_result.bin_pred_mean[non_empty],
        y=cal_result.bin_true_freq[non_empty],
        mode='lines+markers',
        name=cal_result.model_name,
        marker=dict(size=8),
    ))

    # Add bin count annotations
    fig.add_trace(go.Bar(
        x=cal_result.bin_pred_mean[non_empty],
        y=cal_result.bin_counts[non_empty] / cal_result.bin_counts.sum(),
        name='Fraction per bin',
        opacity=0.3,
        yaxis='y2',
    ))

    fig.update_layout(
        title=f"Calibration Plot — {cal_result.model_name}",
        xaxis_title="Mean predicted probability",
        yaxis_title="Fraction of positives",
        yaxis2=dict(title="Fraction of samples", overlaying='y', side='right', range=[0, 1]),
        legend=dict(x=0.02, y=0.98),
        annotations=[
            dict(
                text=f"Brier: {cal_result.brier_score:.4f} | ECE: {cal_result.ece:.4f}",
                xref="paper", yref="paper", x=0.98, y=0.02,
                showarrow=False, font=dict(size=11),
            )
        ],
    )

    return fig


def decision_curve_analysis(
    y_true: np.ndarray,
    y_proba_dict: Dict[str, np.ndarray],
    thresholds: Optional[np.ndarray] = None,
):
    """Decision Curve Analysis: net benefit at various probability thresholds.

    Args:
        y_true: Binary true labels (0/1)
        y_proba_dict: {model_name: predicted_probabilities}
        thresholds: Probability thresholds to evaluate (default: 0.01 to 0.99)

    Returns:
        Plotly figure with net benefit curves
    """
    import plotly.graph_objects as go

    if thresholds is None:
        thresholds = np.arange(0.01, 1.0, 0.01)

    y_true = np.asarray(y_true, dtype=float)
    n = len(y_true)
    prevalence = y_true.mean()

    fig = go.Figure()

    # Treat All strategy
    treat_all_nb = []
    for pt in thresholds:
        nb = prevalence - (1 - prevalence) * pt / (1 - pt) if pt < 1 else 0
        treat_all_nb.append(nb)

    fig.add_trace(go.Scatter(
        x=thresholds, y=treat_all_nb,
        mode='lines', line=dict(dash='dash', color='gray'),
        name='Treat All',
    ))

    # Treat None (always 0)
    fig.add_trace(go.Scatter(
        x=thresholds, y=[0] * len(thresholds),
        mode='lines', line=dict(dash='dot', color='lightgray'),
        name='Treat None',
    ))

    # Model net benefits
    for model_name, y_proba in y_proba_dict.items():
        y_proba = np.asarray(y_proba).ravel()
        net_benefits = []
        for pt in thresholds:
            pred_pos = y_proba >= pt
            tp = np.sum((pred_pos) & (y_true == 1))
            fp = np.sum((pred_pos) & (y_true == 0))
            nb = tp / n - fp / n * pt / (1 - pt) if pt < 1 else 0
            net_benefits.append(nb)

        fig.add_trace(go.Scatter(
            x=thresholds, y=net_benefits,
            mode='lines', name=model_name,
        ))

    fig.update_layout(
        title="Decision Curve Analysis",
        xaxis_title="Threshold Probability",
        yaxis_title="Net Benefit",
        yaxis=dict(range=[-0.05, max(0.5, prevalence + 0.1)]),
        legend=dict(x=0.7, y=0.98),
    )
    fig.add_annotation(
        text="Higher net benefit = more clinical utility at that threshold",
        xref="paper", yref="paper", x=0.5, y=-0.12,
        showarrow=False, font=dict(size=10, color="gray"),
    )

    return fig
