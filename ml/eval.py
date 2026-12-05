"""
Evaluation utilities: metrics, cross-validation, residual analysis.
"""
import numpy as np
from typing import Dict, List, Tuple, Optional, Any, Sequence
from sklearn.model_selection import cross_val_score, KFold, StratifiedKFold
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, f1_score, roc_auc_score, log_loss,
    average_precision_score, confusion_matrix
)


def regression_scoring_disclosure(y_true: np.ndarray,
                                  y_pred: np.ndarray) -> Optional[Dict[str, int]]:
    """What `calculate_regression_metrics` could NOT score, or None.

    `MINE-027`: the drop is deliberate, but the NUMBER is not optional. A
    degenerate target-transform back-mapping (e.g. a power transform fit on a
    near-constant target) can make 30% of test predictions non-finite; those
    pairs are dropped, and the R² that comes back is computed on the 70% the
    model handled — biased optimistic, because the dropped rows are exactly the
    ones it blew up on.

    The first repair put `n_dropped_nonfinite` and `n_scored` INTO the metrics
    dict, and a metrics dict is iterated: they became a tile in Train &
    Compare's Test Set Metrics row, two columns of the model comparison table,
    and `n_dropped_nonfinite=30` printed as a metric in the narrative's Methods
    sentence. A disclosure is not a metric. It is returned separately here, and
    the surfaces that PUBLISH the metrics state it in prose or in a table
    footnote — see pages/10's Test R² line, `_metrics_to_latex_table`, and
    `NarrativeEngine._gen_model_evaluation`.

    Returns None when every pair was scorable, so a caller storing it beside
    the metrics stores nothing on the ordinary path.
    """
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    finite = np.isfinite(y_true) & np.isfinite(y_pred)
    n_dropped = int((~finite).sum())
    if not n_dropped:
        return None
    return {'n_dropped_nonfinite': n_dropped,
            'n_scored': int(finite.sum()),
            'n_pairs': int(finite.size)}


def calculate_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Calculate regression metrics.

    Non-finite prediction pairs are dropped before scoring: a degenerate
    target-transform back-mapping (e.g. a power transform fit on a
    near-constant target) can produce NaN/inf predictions, and sklearn's
    metric functions raise on them. If no finite pairs remain, all metrics
    are NaN — an honest 'no valid predictions' rather than a crash.

    The count of what was dropped is NOT in this dict — everything downstream
    iterates it as metrics. Ask `regression_scoring_disclosure` for it
    (`MINE-027`); any surface that publishes these numbers must.

    Returns:
        Dictionary with MAE, RMSE, R2, MedianAE.
    """
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    finite = np.isfinite(y_true) & np.isfinite(y_pred)
    n_dropped = int((~finite).sum())
    if n_dropped:
        import logging
        logging.getLogger(__name__).warning(
            "calculate_regression_metrics: dropping %d non-finite prediction "
            "pair(s) — check for a degenerate target transform",
            n_dropped,
        )
        y_true, y_pred = y_true[finite], y_pred[finite]

    if y_true.size < 2:
        return {'MAE': float('nan'), 'RMSE': float('nan'),
                'R2': float('nan'), 'MedianAE': float('nan')}

    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    median_ae = np.median(np.abs(y_true - y_pred))

    return {
        'MAE': float(mae),
        'RMSE': float(rmse),
        'R2': float(r2),
        'MedianAE': float(median_ae)
    }


#: What a metric key is called wherever a reader sees it. 'PR-AUC' holds
#: `average_precision_score` (step-wise), not the trapezoidal area under the
#: precision-recall curve, which is optimistic and a different number; the
#: name says which. The key itself is unchanged so stored results still load.
METRIC_DISPLAY_NAMES = {"PR-AUC": "Average precision (PR-AUC)"}


def metric_display_names() -> dict:
    """`METRIC_DISPLAY_NAMES`, each naming the event of a two-class outcome.

    Average precision is read for one class, so its label says which:
    "Average precision (PR-AUC) (event: obese)". `ml.event_class.with_event`
    leaves a label alone when no two-class event is on record.
    """
    from ml.event_class import with_event
    return {k: with_event(v) for k, v in METRIC_DISPLAY_NAMES.items()}


def _proba_classes(y_true, y_proba, classes=None):
    """The class labels the probability columns stand for, or None if unknown.

    `classes` wins when given and there is one per column (the fitted model's
    `classes_`). Otherwise: the labels in `y_true` when there is one per
    column; else, since Classic encodes a class target 0..k-1, the integers
    0..k-1 when `y_true` uses only those.
    """
    proba = np.asarray(y_proba)
    k = proba.shape[1] if proba.ndim == 2 else 2
    if classes is not None and len(np.asarray(classes)) == k:
        return np.asarray(classes)
    present = np.unique(np.asarray(y_true))
    if len(present) == k:
        return present
    try:
        ints = present.astype(int)
        if np.array_equal(ints, present) and ints.min() >= 0 and ints.max() < k:
            return np.arange(k)
    except (TypeError, ValueError):
        pass
    return None


# ── What "F1" means in this app ──────────────────────────────────────────────
#
# For a binary outcome, the F1 of the POSITIVE class; for more than two
# classes, macro F1 (the unweighted mean of the per-class F1s). It used to be
# `average='weighted'` everywhere, which for a binary outcome mixes in the
# negative class's F1 by its share of the rows, so with a 90/10 split it is
# mostly the majority class's score and not the number a reader means by F1.
#
# The positive class is the EVENT the researcher named on Upload & Audit
# (`ml.event_class`). `ml/splits.py` encodes a two-class outcome with the event
# as 1 and the other class as 0, so class 1 (`classes[-1]` of the codes) and
# every `predict_proba(...)[:, 1]` are the event, whatever the labels are
# called or how they sort.
#
# The metrics dicts keep the key 'F1'; what the user reads is `f1_label`,
# "F1 (event: obese)", recorded per session by Train & Compare under
# F1_LABEL_KEY.
MACRO_F1_LABEL = "Macro F1"
F1_LABEL_KEY = "f1_label"


def positive_class_of(labels) -> Any:
    """The positive class of an encoded binary outcome: code 1, the event."""
    return np.unique(np.asarray(labels))[-1]


def f1_metric(y_true, y_pred, classes=None) -> float:
    """F1 as this app reports it: positive-class F1 (binary) or macro F1.

    `classes` are the outcome's classes. Pass them whenever the rows at hand
    might not show every class — a bootstrap resample, a small test set — or a
    sample with no positive row would read its only class as the positive one.
    Without them, the classes are those in `y_true` and `y_pred` together.
    """
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    cls = np.unique(np.concatenate([yt, yp]) if classes is None else np.asarray(classes))
    if len(cls) > 2:
        return float(f1_score(yt, yp, labels=cls, average="macro", zero_division=0))
    return float(f1_score(yt, yp, labels=cls, average="binary", pos_label=cls[-1],
                          zero_division=0))


def f1_label(classes, positive_name: Optional[str] = None,
             target: Optional[str] = None,
             assigned_by: Optional[str] = None) -> str:
    """`F1 (event: obese)` for two classes, `Macro F1` for more.

    `positive_name` is the event's own label when the encoded value is not its
    name (the split encodes the event as 1); default: the label itself.
    `target` and `assigned_by` are accepted for older callers: the event is
    named at upload now (`ml.event_class`), so how it was chosen is in the
    decision log, not in every metric's name.
    """
    del target, assigned_by
    cls = np.unique(np.asarray(classes))
    if len(cls) > 2:
        return MACRO_F1_LABEL
    name = positive_name if positive_name is not None else cls[-1]
    return f"F1 (event: {name})"


def f1_display_name(default: str = "F1") -> str:
    """The F1 label Train & Compare recorded for this session, else `default`.

    A lazy read of the host's session so the report and manuscript modules can
    name the class without each being handed it; outside a Streamlit session
    (tests, the headless engine) it returns `default`.
    """
    try:
        import streamlit as st
        value = st.session_state.get(F1_LABEL_KEY)
    except Exception:
        value = None
    return str(value) if value else default


def calculate_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
    classes: Optional[Any] = None,
    proba_classes: Optional[Any] = None,
) -> Dict[str, float]:
    """
    Calculate classification metrics.

    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_proba: Predicted probabilities (optional)
        classes: the outcome's classes, for F1 (see `f1_metric`); also read as
            the labels of `y_proba`'s columns when `proba_classes` is not given
            and there is one per column
        proba_classes: the labels of `y_proba`'s columns (the fitted model's
            `classes_`), for log loss; inferred when not given (`_proba_classes`)

    Returns:
        Dictionary with Accuracy, F1 (positive-class F1 for a binary outcome,
        macro F1 for more classes), ROC-AUC (if probas), LogLoss, PR-AUC.
        Each probability metric is computed on its own: one that cannot be
        computed is absent, and the others are still reported.
    """
    import logging
    _log = logging.getLogger(__name__)
    metrics = {}

    metrics['Accuracy'] = float(accuracy_score(y_true, y_pred))
    metrics['F1'] = f1_metric(y_true, y_pred, classes=classes)

    if y_proba is not None:
        binary = len(np.unique(y_true)) == 2
        # ROC-AUC (binary or multiclass)
        try:
            if binary:
                metrics['ROC-AUC'] = float(roc_auc_score(y_true, y_proba[:, 1]))
            else:
                # Macro one-vs-rest, the one multiclass AUC the app reports.
                metrics['ROC-AUC'] = float(roc_auc_score(y_true, y_proba, multi_class='ovr',
                                                         average='macro'))
        except Exception as e:
            _log.warning("ROC-AUC not computed: %s", e)

        # Log loss over the model's classes, so a test set that lacks one of
        # them is still scored.
        try:
            metrics['LogLoss'] = float(log_loss(
                y_true, y_proba, labels=_proba_classes(
                    y_true, y_proba,
                    proba_classes if proba_classes is not None else classes)))
        except Exception as e:
            _log.warning("Log loss not computed: %s", e)

        # PR-AUC
        if binary:
            try:
                metrics['PR-AUC'] = float(average_precision_score(y_true, y_proba[:, 1]))
            except Exception as e:
                _log.warning("PR-AUC not computed: %s", e)

    return metrics


# ── one compute thread per fold worker ───────────────────────────────────────
#
# `perform_cross_validation` below dispatches its folds with `n_jobs=-1`, so
# every fold is fitted in its own loky process. If each of those processes then
# starts a compute thread pool of its own, the product is what oversubscribes
# the box: on the 8-core / 32 GB laptop this app targets, five folds times eight
# LightGBM threads is forty compute threads over eight cores, with a browser
# already competing for the machine.
#
# **joblib solves most of that already, and this must not duplicate it.**
# `LokyBackend._prepare_worker_env` sets OMP/MKL/OPENBLAS/BLIS/NUMEXPR/VECLIB in
# every worker to `cpu_count() // n_jobs`, which for `n_jobs=-1` is exactly 1.
# Measured inside real fold workers under a five-way `Parallel(n_jobs=-1)`
# dispatch (14-core box, 20,000 x 60), extra OS threads created by `fit`:
#
#     HistGradientBoosting (no n_jobs)   +1     XGBoost      (n_jobs=None)  +1
#     ExtraTrees           (n_jobs=None)  +1    kNN          (n_jobs=None)  +1
#     LightGBM             (n_jobs=None) +12    RandomForest (n_jobs=-1)   +18
#
# So the audit line that XGBoost and HistGradientBoosting "spawn a full OpenMP
# pool inside every fold process" is measurably false — joblib pinned them
# before we got there. Two things are left, and they need different mechanisms.
#
# **1. LightGBM ignores the environment pin.** It reads neither
# `OMP_NUM_THREADS` nor `threadpoolctl` and sizes its pool from its own core
# detection, so it runs a full pool per fold regardless. Its `n_jobs`
# constructor parameter is the only lever that reaches it, and it is worth
# reaching: in-worker fit 10.6 s -> 3.9 s at 20,000 x 60, and 5-fold CV wall
# 23.4 s -> 11.7 s at 8 cores / 20,000 x 120 (medians of five runs each). Run
# end to end through this function on the app's own composite at 20,000 x 120:
# wall 8.7/8.9 s -> 5.5/6.8 s, process-tree threads 282 -> 126, peak tree RSS
# 1872 -> 1590 MB, and mean CV MSE 2.409050627730724 in every one of the four
# runs — the same number to fifteen decimals. That is `_inner_thread_overrides`.
#
# One residual risk worth naming rather than burying: LightGBM's `deterministic`
# parameter defaults to `false`, and its documentation makes bit-stability across
# `num_threads` conditional on setting it. Every shape tested here came back
# bitwise equal — 20,000 x 120 and 4,000 x 60 (clinical), and 200 x 4,000,
# 120 x 1,200 and 60 x 3,000 (p/n > 1, the omics case), `predict` and
# `predict_proba` both, `maxdiff` 0.000e+00 throughout, XGBoost alongside it —
# but five shapes is evidence, not a proof, and the vendor's own guarantee is
# weaker than the measurement. Setting `deterministic=true` would buy the
# guarantee at a documented speed cost and is a change to how the model fits,
# so it is not made here.
#
# **2. joblib's guard only fires when the variable is absent.** It is
# `os.environ.get(var, cpu_count // n_jobs)`, so a parent process that already
# has `OMP_NUM_THREADS` set hands its value to every worker instead. No app
# code sets it today — the only occurrence in the repository is
# .github/workflows/ci.yml:60, which sets it to 1 — but one line in a launcher
# or in a user's shell silently turns five folds times one thread into five
# times eight, which is a hazard the app cannot see coming. Measured on
# HistGradientBoosting as CV wall 10.9 s -> 29.5 s and 103 -> 219 process-tree
# threads. Passing `inner_max_num_threads=1` makes joblib SET the value rather
# than default it, which closes that hole; verified by presetting the parent's
# `OMP_NUM_THREADS=8` and reading the variable back inside the workers.
#
# Note the asymmetry that keeps this safe: the pin is applied to a clone, for
# the duration of one call, at the site that spawns the workers. It never
# touches the registry factories, because the single full-data fit that follows
# CV in pages/06 should still get the whole machine.

try:                                    # joblib >= 1.3
    from joblib import parallel_config as _joblib_thread_config
except ImportError:                     # pragma: no cover - joblib 1.2 and older
    from joblib import parallel_backend as _joblib_thread_config


def _worker_thread_pin():
    """Context manager setting every fold worker's thread-limit env var to 1.

    `inner_max_num_threads` is a backend constructor argument, so joblib
    requires the backend to be named explicitly; 'loky' is what
    `cross_val_score(n_jobs=-1)` would have chosen anyway, and joblib itself
    falls back to a sequential backend where loky cannot run (nested calls,
    non-main threads). Degrades to a no-op context rather than failing a CV run
    if a future joblib changes the signature — a missing thread pin is a
    performance regression, not a wrong number.
    """
    try:
        return _joblib_thread_config(backend='loky', inner_max_num_threads=1)
    except Exception:                   # pragma: no cover - signature drift
        from contextlib import nullcontext
        return nullcontext()


def _inner_thread_overrides(estimator: Any) -> Dict[str, int]:
    """`set_params` keys that pin an estimator's own thread pool to one thread.

    Every `n_jobs` leaf is collected from `get_params(deep=True)` rather than
    named literally, because the CV estimator has two shapes. The plain
    composite from `make_cv_pipeline` exposes `est__n_jobs`; the regression
    target-transform branch (pages/06 wraps the estimator in a
    `TransformedTargetRegressor` whenever a log1p / Yeo-Johnson target
    transform is active) exposes ONLY `est__regressor__n_jobs`, and a hardcoded
    `est__n_jobs` would silently no-op for every such run. Bare estimators — the
    shape tests/test_cv_strategies.py passes — expose plain `n_jobs`.

    **scikit-learn's own estimators are deliberately skipped**, whatever value
    they carry. Almost all of them ship `n_jobs=None`, which already means one
    worker — measured in a fold worker as +1 thread for both ExtraTrees and
    kNN, identical to `n_jobs=1`. So the pin would buy nothing there, and it is
    not free: scikit-learn 1.9 deprecated `LogisticRegression.n_jobs`, and its
    `fit` warns `FutureWarning: 'n_jobs' has no effect since 1.8 and will be
    removed in 1.10` for any value that is not None. The estimators that need
    pinning are the third-party OpenMP ones that read `None` as "every core" —
    LightGBM above all, XGBoost for free.

    RandomForest is the one registry estimator that breaks the `None` half of
    that argument, and it IS reachable from here — an earlier version of this
    comment claimed it was not, and was wrong about which object gets
    cross-validated. `RFWrapper` never reaches `cross_val_score`: pages/06
    cross-validates `_sklearn_clone(model.get_model())`, i.e. the bare
    `RandomForestRegressor`/`Classifier` held inside the wrapper, built with
    the wrapper's `n_jobs` (a constructor argument since the F-08 follow-up;
    it was a literal `-1` in the body before, which no clone or `set_params`
    could reach). So the composite does expose `est__n_jobs = -1`,
    `set_params` does reach it, and the value would survive the per-fold
    `clone()` — `_pin_inner_threads` sets it before `cross_val_score` is ever
    handed the object, so there is nothing left for the clone to undo.

    It is skipped anyway, and on measurement rather than on reachability. Five
    folds cannot saturate eight cores, so RandomForest's own thread pool is
    what fills the three that would otherwise idle, and pinning it to 1 leaves
    them idle. Real composite, 8,000 x 60, 5-fold KFold under an 8-CPU affinity
    mask, two runs each: wall 175.0 / 143.6 s at `n_jobs=-1` against
    196.5 / 180.1 s pinned. Pinning costs about 18% of the wall clock and
    returns 164 -> 109 process-tree threads and 1220 -> 1176 MB peak tree RSS,
    a 3.6% memory saving. LightGBM's pin bought 2.0x in the other direction;
    this one is a net loss on the hardware this app targets, so it is not
    taken.

    That is a resource trade and not a correctness one, which is worth
    recording so a future change here can be argued on its merits: the fitted
    forest is byte-identical either way — every tree's `feature`, `threshold`
    and `value` array compares equal at `n_jobs=-1` against `n_jobs=1` — and
    mean CV MSE was 0.4911286040039654 in all four runs above. What differs is
    the order the ensemble average is accumulated in, 1.776e-15 on `predict`,
    which is the same magnitude two runs of the UNCHANGED code differ by:
    `RandomForestRegressor(n_jobs=-1)` is not bit-reproducible run to run.
    """
    try:
        params = estimator.get_params(deep=True)
    except Exception:
        return {}                       # not an sklearn-API estimator: nothing to pin

    overrides: Dict[str, int] = {}
    for key, value in params.items():
        if key != 'n_jobs' and not key.endswith('__n_jobs'):
            continue
        owner = estimator if key == 'n_jobs' else params.get(key[:-len('__n_jobs')])
        if owner is None or value == 1:
            continue
        # A wrapper from models/ is judged by the estimator it holds, not by
        # its own module: `RFWrapper` now exposes `n_jobs` (it round-trips
        # through `clone` and `set_params` since it became a constructor
        # argument), and a wrapper around a scikit-learn forest is a
        # scikit-learn forest for the purpose of the measurement above.
        # Nothing cross-validates a wrapper today — pages/06 hands
        # `get_model()` to CV — so this decides the answer for a caller that
        # someday does, and decides it the same way.
        held = owner.get_model() if hasattr(owner, 'get_model') else None
        judged = held if held is not None else owner
        if type(judged).__module__.split('.')[0] == 'sklearn':
            continue
        overrides[key] = 1
    return overrides


def _pin_inner_threads(estimator: Any) -> Any:
    """The estimator to cross-validate, with its own thread pools pinned to 1.

    Returns a CLONE when there is anything to pin — the caller's object is the
    one pages/06 keeps for the full-data fit, and that fit is entitled to the
    whole machine. Returns the caller's object untouched when there is nothing
    to pin, so the common bare-estimator case costs nothing.
    """
    overrides = _inner_thread_overrides(estimator)
    if not overrides:
        return estimator
    try:
        from sklearn.base import clone
        pinned = clone(estimator)
        pinned.set_params(**overrides)
        return pinned
    except Exception:                   # pragma: no cover - non-cloneable estimator
        return estimator


def _fold_failure_reasons(caught: Sequence[Any]) -> List[str]:
    """Exception lines pulled out of a `FitFailedWarning`, most useful first.

    `cross_val_score` reports fold failures in exactly one place: a
    `FitFailedWarning` raised in the PARENT process after the fold results are
    collected, whose message is a preamble plus one full traceback per distinct
    failure. The traceback frames are indented and the exception line is not,
    so the reason is the run of unindented lines that ends each block — taken
    as a run rather than as a single line because scikit-learn's own messages
    are routinely several lines long.

    Best-effort by design. The warning never names a fold index (see
    `cv_fold_disclosure` for why that half comes from the score array instead),
    and a fold that fails while SCORING rather than while fitting emits a plain
    `UserWarning` from inside the loky worker that never reaches this process
    at all — measured: zero warnings caught in the parent for that route. So an
    empty list here means "no reason available", never "no failure".
    """
    import re

    reasons: List[str] = []
    for record in caught:
        message = str(getattr(record, 'message', record) or '')
        if 'Traceback (most recent call last)' not in message:
            continue
        for block in re.split(r'^-{5,}\s*$', message, flags=re.M):
            if 'Traceback (most recent call last)' not in block:
                continue                # the preamble, not a traceback
            lines = block.rstrip().splitlines()
            tail: List[str] = []
            for line in reversed(lines):
                if not line.strip():
                    continue
                if line[:1].isspace():  # a traceback frame: the message ended
                    break
                tail.append(line.strip())
            reason = ' '.join(reversed(tail))[:300]
            if reason and reason not in reasons:
                reasons.append(reason)
    return reasons


def cv_fold_disclosure(scores: np.ndarray,
                       reasons: Optional[Sequence[str]] = None) -> Optional[Dict[str, Any]]:
    """Which cross-validation folds produced no score, and why — or None.

    `MINE-027` again, one level up from `regression_scoring_disclosure`, and
    for the same reason: `cross_val_score` defaults to `error_score=np.nan`, so
    a fold that dies comes back as a NaN in the score array and poisons the
    mean and the SD into NaN. `Mean Score: nan` in the comparison table is a
    cell that reads as a measurement when it is an absence — the same defect as
    a 999.0 VIF sentinel — and the boxplot beside it is worse still, because
    Plotly drops the NaN silently and draws the broken model's box over its
    surviving folds only, making it look TIGHTER than the models that finished.

    The detector is `np.isnan(scores)` and nothing else. Two different routes
    reach a NaN fold and only one of them is announced: a failed FIT raises a
    `FitFailedWarning` in the parent, while a failed SCORE warns from inside
    the loky worker where the parent cannot hear it (measured: 1 warning caught
    for the first route, 0 for the second, with identical score arrays). So the
    fold NUMBER always comes from the array, the reason is enrichment when
    scikit-learn happened to say it, and `reasons` is empty when it did not.

    `mean_over_scored` is deliberately inside this dict rather than beside the
    real mean, so it cannot be read without `n_scored` next to it. It is not a
    substitute for the mean: a fold usually fails because its training slice
    was the hard one — a singular design matrix, a class that vanished, a
    solver that diverged — so the survivors are a biased-optimistic sample and
    the number is not comparable with a model that completed every fold. Any
    surface that prints it owes the denominator and that caveat.

    Args:
        scores: the per-fold score array, on the scale finally reported.
        reasons: exception lines from `_fold_failure_reasons`, if any.

    Returns:
        None when every fold scored — so a caller storing this beside the CV
        numbers stores nothing on the ordinary path. Otherwise a dict with
        `n_folds` (folds attempted), `n_scored`, `n_failed`, `failed_folds`
        (1-based fold numbers, in split order), `mean_over_scored` (None when
        nothing scored) and `reasons`.
    """
    arr = np.asarray(scores, dtype=float).ravel()
    failed = ~np.isfinite(arr)
    n_failed = int(failed.sum())
    if not n_failed:
        return None
    scored = arr[~failed]
    return {
        'n_folds': int(arr.size),
        'n_scored': int(scored.size),
        'n_failed': n_failed,
        'failed_folds': [int(i) + 1 for i in np.flatnonzero(failed)],
        'mean_over_scored': float(np.mean(scored)) if scored.size else None,
        'reasons': list(reasons or []),
    }


def describe_fold_failures(model_label: str,
                           disclosure: Optional[Dict[str, Any]]) -> str:
    """One prose statement of an incomplete fold loop, or ''.

    Shared by the two surfaces that publish CV scores — Train & Compare's
    Cross-Validation Results table and the exported report's — so a fold
    failure cannot be described one way on screen and another way in the
    manuscript. Plain text, no markup, so both can use it verbatim.
    """
    if not disclosure:
        return ''
    n_failed = disclosure['n_failed']
    n_folds = disclosure['n_folds']
    n_scored = disclosure['n_scored']
    failed_folds = disclosure['failed_folds']
    folds = ('fold ' if len(failed_folds) == 1 else 'folds ') + \
            ', '.join(str(f) for f in failed_folds)
    parts = [
        f"{model_label}: {n_failed} of {n_folds} cross-validation folds produced "
        f"no score ({folds}), so no mean or SD is reported for this model."
    ]
    if disclosure.get('mean_over_scored') is not None:
        parts.append(
            f" The mean over the {n_scored} "
            f"{'fold' if n_scored == 1 else 'folds'} that did complete is "
            f"{disclosure['mean_over_scored']:.4f}, which is NOT a "
            f"{n_folds}-fold cross-validated score: it is not comparable with a "
            f"model that completed every fold, and a fold usually fails on the "
            f"harder training slice, so the survivors read optimistic."
        )
    else:
        parts.append(" No fold completed, so there is nothing to average.")
    if disclosure.get('reasons'):
        parts.append(" Reported by scikit-learn: "
                     + '; '.join(disclosure['reasons']))
    else:
        parts.append(
            " scikit-learn reported no reason — a fold that fails while SCORING "
            "rather than while fitting warns inside its worker process, where "
            "this app cannot hear it. Re-run with fewer folds, or inspect the "
            "log, to find out why."
        )
    return ''.join(parts)


#: scikit-learn scoring string -> (name for a header, definition for a caption)
_CV_METRIC_NAMES = {
    'neg_root_mean_squared_error': (
        'RMSE',
        "the mean of the per-fold RMSE values (each fold's RMSE on its "
        "held-out rows), not the square root of the mean MSE"),
    'accuracy': (
        'Accuracy',
        "the mean of the per-fold accuracies (each fold's accuracy on its "
        "held-out rows)"),
}


def cv_metric_definition(metric: str) -> str:
    """What a cross-validated mean of `metric` is, for a caption.

    The definitions in `_CV_METRIC_NAMES` for RMSE and accuracy; for any other
    metric (the AUC the Train page ranks on), the same per-fold reading.
    """
    for name, definition in _CV_METRIC_NAMES.values():
        if name == metric:
            return definition
    return (f"the mean of the per-fold {metric} values (each fold's {metric} on its "
            f"held-out rows)")


def _cv_splitter(cv_folds: int, task_type: str, cv_strategy: str,
                 groups: Optional[np.ndarray]) -> Tuple[Any, Optional[np.ndarray], str]:
    """The fold scheme for this split: (splitter, groups to pass, strategy).

    One function so the score-only path and the out-of-fold path below cannot
    disagree about which rows form a fold.
    """
    strat = (cv_strategy or 'standard').lower()
    cv_groups = None
    if strat == 'group' and groups is not None and len(np.unique(groups)) >= 2:
        # Never ask for more folds than there are groups.
        n_splits = max(2, min(cv_folds, int(len(np.unique(groups)))))
        cv = None
        if task_type == 'classification':
            try:
                from sklearn.model_selection import StratifiedGroupKFold
                cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
            except ImportError:
                cv = None
        if cv is None:
            from sklearn.model_selection import GroupKFold
            cv = GroupKFold(n_splits=n_splits)
        cv_groups = groups
    elif strat == 'time':
        from sklearn.model_selection import TimeSeriesSplit
        cv = TimeSeriesSplit(n_splits=cv_folds)
    elif task_type == 'classification':
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    else:
        cv = KFold(n_splits=cv_folds, shuffle=True, random_state=42)
    return cv, cv_groups, strat


def _fit_predict_fold(estimator: Any, X: Any, y: np.ndarray, train: np.ndarray,
                      test: np.ndarray, want_proba: bool) -> Dict[str, Any]:
    """Fit one fold and predict its held-out rows. Runs in a fold worker.

    A failure is returned, not raised, so one dead fold reads as an absence in
    the score array (`cv_fold_disclosure`) rather than ending the loop — the
    same `error_score=np.nan` behavior `cross_val_score` gives the score-only
    path, with the exception text kept as the reason.
    """
    from sklearn.base import clone
    est = clone(estimator)
    try:
        take = (lambda rows: X.iloc[rows]) if hasattr(X, 'iloc') else (lambda rows: X[rows])
        est.fit(take(train), y[train])
        X_test = take(test)
        pred = np.asarray(est.predict(X_test))
        proba = None
        if want_proba and hasattr(est, 'predict_proba'):
            try:
                proba = np.asarray(est.predict_proba(X_test), dtype=float)
            except Exception:
                proba = None
        return {'test': test, 'pred': pred, 'proba': proba,
                'classes': getattr(est, 'classes_', None), 'error': None}
    except Exception as exc:
        return {'test': test, 'pred': None, 'proba': None, 'classes': None,
                'error': f"{type(exc).__name__}: {str(exc)[:240]}"}


def _cross_validate_with_predictions(model: Any, X: Any, y: Any, cv: Any,
                                     cv_groups: Optional[np.ndarray], strat: str,
                                     task_type: str) -> Dict[str, Any]:
    """Cross-validation that keeps every fold's predictions on its held-out rows.

    The scores are computed FROM the out-of-fold predictions, so the numbers
    in the performance table and the residuals the validity checks read are
    the same predictions. `scores`, `mean`, `std` and `metric` mean what the
    score-only path's do (RMSE per fold for regression, accuracy per fold for
    classification; `std` the sample SD across folds) for the surfaces that
    already print them; `fold_metrics` carries the metrics the page now ranks
    on. Classification F1 and accuracy in `fold_metrics` are read at a 0.5
    probability threshold whenever the model gives probabilities, so the
    threshold can be stated; `scores` uses the model's own `predict`.
    """
    from joblib import Parallel, delayed
    y_arr = np.asarray(y)
    n = len(y_arr)
    splits = list(cv.split(X, y_arr, cv_groups))
    classification = task_type == 'classification'
    with _worker_thread_pin():
        outs = Parallel(n_jobs=-1)(
            delayed(_fit_predict_fold)(_pin_inner_threads(model), X, y_arr, tr, te,
                                       classification)
            for tr, te in splits)

    fold_id = np.full(n, -1, dtype=int)
    all_classes = np.unique(y_arr) if classification else None
    oof_pred = np.full(n, np.nan) if not classification else np.empty(n, dtype=object)
    oof_proba = None
    if classification and any(o['proba'] is not None for o in outs):
        oof_proba = np.full((n, len(all_classes)), np.nan)
    reasons: List[str] = []
    for k, o in enumerate(outs):
        te = o['test']
        if o['error'] is not None:
            if o['error'] not in reasons:
                reasons.append(o['error'])
            continue
        fold_id[te] = k
        oof_pred[te] = o['pred']
        if oof_proba is not None and o['proba'] is not None:
            cls = list(o['classes']) if o['classes'] is not None else list(all_classes)
            for j, c in enumerate(cls):
                col = int(np.flatnonzero(all_classes == c)[0])
                oof_proba[te, col] = o['proba'][:, j]

    nan = float('nan')
    scores = np.full(len(splits), nan)
    fold_metrics: Dict[str, List[float]] = (
        {'RMSE': [], 'MAE': [], 'R2': []} if not classification
        else {'AUC': [], 'F1': [], 'Accuracy': []})
    for k, (tr, te) in enumerate(splits):
        if outs[k]['error'] is not None:
            for key in fold_metrics:
                fold_metrics[key].append(nan)
            continue
        yt = y_arr[te]
        if not classification:
            m = calculate_regression_metrics(yt, oof_pred[te])
            scores[k] = m['RMSE']
            fold_metrics['RMSE'].append(m['RMSE'])
            fold_metrics['MAE'].append(m['MAE'])
            fold_metrics['R2'].append(m['R2'])
            continue
        pred = np.asarray(list(oof_pred[te]))
        scores[k] = float(accuracy_score(yt, pred))
        proba = oof_proba[te] if oof_proba is not None else None
        fold_metrics['AUC'].append(_auc_from_proba(yt, proba, all_classes))
        label = _threshold_labels(proba, all_classes) if proba is not None else pred
        fold_metrics['F1'].append(f1_metric(yt, label, classes=all_classes))
        fold_metrics['Accuracy'].append(float(accuracy_score(yt, label)))

    fold_failures = cv_fold_disclosure(scores, reasons)
    metric_name, metric_definition = _CV_METRIC_NAMES[
        'accuracy' if classification else 'neg_root_mean_squared_error']
    return {
        'scores': scores,
        'mean': float(np.mean(scores)),
        'std': float(np.std(scores, ddof=1)),
        'folds': int(len(splits)),
        'strategy': strat,
        'metric': metric_name,
        'metric_definition': metric_definition,
        'fold_failures': fold_failures,
        'fold_metrics': {k: [float(v) for v in vals] for k, vals in fold_metrics.items()},
        'primary': 'AUC' if classification and oof_proba is not None
                   else ('Accuracy' if classification else 'RMSE'),
        'oof': {'pred': oof_pred, 'proba': oof_proba, 'fold_id': fold_id,
                'classes': all_classes, 'y': y_arr},
    }


def _auc_from_proba(y_true: np.ndarray, proba: Optional[np.ndarray],
                    classes: np.ndarray) -> float:
    """AUC for one set of rows: binary on the positive class, otherwise one-vs-rest."""
    if proba is None or len(np.unique(y_true)) < 2 or not np.all(np.isfinite(proba)):
        return float('nan')
    try:
        if len(classes) == 2:
            return float(roc_auc_score((y_true == classes[-1]).astype(int), proba[:, 1]))
        return float(roc_auc_score(y_true, proba, multi_class='ovr', labels=classes))
    except ValueError:
        return float('nan')


def _threshold_labels(proba: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """Class labels from probabilities: positive at p >= 0.5, otherwise the argmax."""
    if len(classes) == 2:
        return np.where(proba[:, 1] >= 0.5, classes[-1], classes[0])
    return classes[np.argmax(proba, axis=1)]


#: The probability at which F1 and accuracy are read from out-of-fold
#: probabilities (`_threshold_labels`), stated wherever those numbers appear.
CLASSIFICATION_THRESHOLD = 0.5


def perform_cross_validation(
    model: Any,
    X: np.ndarray,
    y: np.ndarray,
    cv_folds: int = 5,
    task_type: str = 'regression',
    scoring: Optional[str] = None,
    cv_strategy: str = 'standard',
    groups: Optional[np.ndarray] = None,
    return_predictions: bool = False,
) -> Dict[str, np.ndarray]:
    """
    Perform k-fold cross-validation, matching the fold scheme to the split.

    The CV strategy must respect the same leakage semantics as the train/test
    split, or the CV score is optimistically biased:
    - 'group': the split kept each entity's rows together (longitudinal /
      repeated measures). Random KFold would put the same entity on both sides
      of a fold, so use GroupKFold (StratifiedGroupKFold for classification).
    - 'time': the split was chronological. Random KFold would train on the
      future to predict the past, so use TimeSeriesSplit (no shuffle). X is
      assumed to be in chronological order (page 06 supplies it so).
    - 'standard' (default): StratifiedKFold (classification) / KFold.

    Args:
        model: Model with fit/predict interface
        X: Features (training rows only — the lockbox test never enters CV)
        y: Targets
        cv_folds: Number of folds
        task_type: 'regression' or 'classification'
        scoring: Scoring metric (if None, uses default for task type)
        cv_strategy: 'standard' | 'group' | 'time'
        groups: entity labels aligned to X rows (required for 'group')
        return_predictions: also keep every fold's predictions on its
            held-out rows (`_cross_validate_with_predictions`). Train &
            Compare's performance table and validity checks read these.

    Returns:
        Dictionary with metric arrays across folds, the strategy used, and
        `fold_failures` — None when every fold scored, otherwise the record of
        which folds did not and why (`cv_fold_disclosure`). `mean` and `std`
        are NaN whenever any fold failed; that NaN is an absence, and every
        surface that prints these numbers must say so rather than print it.
    """
    if scoring is None:
        # RMSE per fold, so the CV table speaks the same unit as the test-set
        # table; reported as the mean of the per-fold RMSE values.
        scoring = 'neg_root_mean_squared_error' if task_type == 'regression' else 'accuracy'
    metric_name, metric_definition = _CV_METRIC_NAMES.get(
        scoring, (scoring, f"the mean of the per-fold {scoring} values"))

    cv, cv_groups, strat = _cv_splitter(cv_folds, task_type, cv_strategy, groups)
    if return_predictions:
        return _cross_validate_with_predictions(model, X, y, cv, cv_groups, strat, task_type)

    # Folds run as processes; each fold's estimator gets ONE compute thread.
    # See "one compute thread per fold worker" above for what each half covers
    # and what it measurably does not — RandomForest's `n_jobs=-1` is reachable
    # but deliberately left alone, because pinning it measured ~18% slower for
    # 3.6% of the memory. `n_jobs=-1` here is unchanged too: making the fold
    # count conditional is a separate question, and SVR is 2.9x slower without
    # process-parallel folds.
    #
    # `FitFailedWarning` is raised HERE, in the parent, after the fold results
    # come back — not in the loky worker — so recording it around the call is
    # what makes a reason available at all. Everything caught is re-emitted in
    # the `finally`: this block is a tap on the warning stream, not a filter on
    # it, and the `finally` is what keeps that true when `cross_val_score`
    # raises rather than returns. `error_score` defaults to `np.nan`, so a fold
    # that fails to FIT comes back as NaN and is handled below — but the call
    # can still raise outright (a scorer that raises, a splitter that refuses
    # the data, a worker killed for memory), and on that path a plain
    # `with`-block would have swallowed every warning it had captured on the
    # way to the exception. Those warnings are often the best account of what
    # went wrong, and the exception itself still propagates untouched.
    #
    # Re-emission is itself guarded while unwinding. A caller running under
    # `filterwarnings("error")` turns each re-emitted warning back into an
    # exception, which is correct on the success path — that is what would have
    # happened without this block — but on the failure path it would replace
    # the CV exception with a warning about it. The real failure wins.
    import warnings as _warnings
    import sys as _sys
    _caught: List[Any] = []
    try:
        with _warnings.catch_warnings(record=True) as _caught:
            _warnings.simplefilter("always")
            with _worker_thread_pin():
                scores = cross_val_score(_pin_inner_threads(model), X, y, cv=cv,
                                         scoring=scoring, n_jobs=-1, groups=cv_groups)
    finally:
        _unwinding = _sys.exc_info()[0] is not None
        for _w in list(_caught):
            try:
                _warnings.warn_explicit(_w.message, _w.category, _w.filename, _w.lineno)
            except Exception:
                if not _unwinding:
                    raise

    # Convert to positive if using a negated error (scikit-learn maximizes)
    if 'neg_' in scoring:
        scores = -scores

    # A dead fold is an absence, and `mean`/`std` stay NaN to say so. Swapping
    # `np.mean` for `np.nanmean` here would delete the only visible symptom the
    # defect currently has and publish a mean over the survivors under a header
    # that promises a mean over the folds — see `cv_fold_disclosure` for why
    # that survivor mean is biased optimistic and why it lives inside the
    # disclosure, wired to its own denominator, instead of in this dict.
    fold_failures = cv_fold_disclosure(scores, _fold_failure_reasons(_caught))
    if fold_failures:
        import logging
        logging.getLogger(__name__).warning(
            "perform_cross_validation: %d of %d fold(s) produced no score "
            "(fold %s); mean and std are NaN. %s",
            fold_failures['n_failed'], fold_failures['n_folds'],
            ', '.join(str(f) for f in fold_failures['failed_folds']),
            '; '.join(fold_failures['reasons']) or 'no reason reported by scikit-learn',
        )

    return {
        'scores': scores,
        'mean': float(np.mean(scores)),
        'std': float(np.std(scores, ddof=1)),
        # The fold count CONFIGURED, which is not the count that scored. Ask
        # `fold_failures` for the outcome — the same checkbox-versus-what-ran
        # distinction `AUDIT-026` drew for `use_cv`, one level down.
        'folds': int(getattr(cv, 'n_splits', cv_folds)),
        'strategy': strat,
        # What `scores`, `mean` and `std` are, for every surface that prints
        # them: a name for a column header and a definition for a caption.
        'metric': metric_name,
        'metric_definition': metric_definition,
        # NOT a score, and deliberately not a NaN-shaped hole in one: which
        # folds died and why (`MINE-027`). None on the ordinary path.
        'fold_failures': fold_failures,
    }


def _to_dense(A):
    """Named (picklable, for n_jobs=-1) densifier for CV pipelines."""
    return A.toarray() if hasattr(A, "toarray") else A


def make_cv_pipeline(preprocessing, estimator):
    """Compose an UNFITTED clone of a preprocessing pipeline with an estimator.

    Cross-validating this composite on raw training data re-fits the
    preprocessing inside every fold, so no fold's held-out rows contribute to
    imputer/scaler/encoder/PCA statistics — scoring a pre-transformed matrix
    would leak each fold's test portion into the transformer fits.
    """
    from sklearn.base import clone
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import FunctionTransformer
    return Pipeline([
        ("prep", clone(preprocessing)),
        ("densify", FunctionTransformer(_to_dense)),
        ("est", estimator),
    ])


def analyze_residuals(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    """
    Analyze residuals for regression models.
    
    Returns:
        Dictionary with residual statistics and arrays
    """
    residuals = y_true - y_pred
    
    return {
        'residuals': residuals,
        'mean_residual': float(np.mean(residuals)),
        'std_residual': float(np.std(residuals, ddof=1)) if len(residuals) > 1 else float('nan'),
        'min_residual': float(np.min(residuals)),
        'max_residual': float(np.max(residuals)),
        'median_residual': float(np.median(residuals))
    }


def analyze_residuals_extended(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    """
    Extended residual stats for narrative: skew, IQR, residuals-vs-predicted
    correlation, quantiles.
    """
    from scipy.stats import skew as scipy_skew

    residuals = np.asarray(y_true - y_pred, dtype=float).ravel()
    y_pred_arr = np.asarray(y_pred, dtype=float).ravel()
    valid = np.isfinite(residuals) & np.isfinite(y_pred_arr)
    if valid.sum() < 3:
        return {}

    r = residuals[valid]
    p = y_pred_arr[valid]
    q5, q25, q75, q95 = float(np.percentile(r, 5)), float(np.percentile(r, 25)), float(np.percentile(r, 75)), float(np.percentile(r, 95))
    iqr = float(q75 - q25)
    sk = float(scipy_skew(r)) if len(r) >= 3 else 0.0
    rr = np.corrcoef(r, p)[0, 1] if np.std(r) > 0 and np.std(p) > 0 else 0.0
    resid_vs_pred_corr = float(rr) if not np.isnan(rr) else 0.0

    return {
        'residuals': residuals,
        'mean_residual': float(np.mean(r)),
        'std_residual': float(np.std(r, ddof=1)),
        'min_residual': float(np.min(r)),
        'max_residual': float(np.max(r)),
        'median_residual': float(np.median(r)),
        'skew': sk,
        'iqr': iqr,
        'q5': q5,
        'q25': q25,
        'q75': q75,
        'q95': q95,
        'residual_vs_predicted_corr': resid_vs_pred_corr,
    }


def analyze_pred_vs_actual(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    """
    Stats for predictions-vs-actual narrative: correlation, bias by quintile,
    max over/under-prediction.
    """
    y_true_arr = np.asarray(y_true, dtype=float).ravel()
    y_pred_arr = np.asarray(y_pred, dtype=float).ravel()
    valid = np.isfinite(y_true_arr) & np.isfinite(y_pred_arr)
    if valid.sum() < 3:
        return {}

    yt, yp = y_true_arr[valid], y_pred_arr[valid]
    corr = np.corrcoef(yt, yp)[0, 1] if np.std(yt) > 0 and np.std(yp) > 0 else 0.0
    corr = float(corr) if not np.isnan(corr) else 0.0

    # Quintiles of the PREDICTION, for the reason `analyze_residuals_stratified`
    # gives: quintiles of the actual outcome show regression to the mean as
    # bias — the highest actual values are "under-predicted" by any model with
    # noise in the outcome, however unbiased.
    q_edges = np.percentile(yp, [0, 20, 40, 60, 80, 100])
    q_edges[-1] += 1e-9
    bias_by_quintile = []
    for i in range(5):
        mask = (yp >= q_edges[i]) & (yp < q_edges[i + 1])
        if mask.sum() > 0:
            b = float(np.mean(yp[mask] - yt[mask]))
        else:
            b = 0.0
        bias_by_quintile.append(b)

    err = yp - yt
    max_over = float(np.max(err)) if len(err) else 0.0
    max_under = float(np.min(err)) if len(err) else 0.0

    return {
        'correlation': corr,
        'bias_by_quintile': bias_by_quintile,
        'max_overprediction': max_over,
        'max_underprediction': max_under,
        'mean_error': float(np.mean(err)),
    }


def analyze_residuals_stratified(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_bins: int = 5,
    custom_edges: Optional[List[float]] = None,
    by: str = "predicted",
) -> Dict[str, Any]:
    """Residual analysis stratified by the range of the PREDICTED value.

    Returns per-bin MAE, mean bias (pred − true), RMSE, sample count,
    and a bias_direction label ('over' / 'under' / 'balanced').

    Grouping rows by their ACTUAL outcome, which this did until the K7
    redesign, shows regression to the mean as if it were model bias: the rows
    with the highest outcomes are, on average, the ones whose noise pushed them
    up, so even a model that predicts the conditional mean exactly
    "under-predicts" them and "over-predicts" the lowest. Rows grouped by what
    the model PREDICTED have a mean error near zero in every bin when the model
    is unbiased, so a bias that shows up there is the model's.
    (tests/test_residual_stratification.py builds that case.)

    Parameters
    ----------
    y_true, y_pred : array-like
        Ground-truth and predicted values.
    n_bins : int
        Number of equal-frequency bins (ignored when *custom_edges* given).
    custom_edges : list of float, optional
        Explicit bin boundaries.  Must be monotonically increasing and span
        the binned variable's range.
    by : 'predicted' (default) or 'actual'
        Which value the bins are drawn on. 'actual' is kept for the
        demonstration above and should not be shown as a bias diagnostic.
    """
    yt = np.asarray(y_true, dtype=float).ravel()
    yp = np.asarray(y_pred, dtype=float).ravel()
    valid = np.isfinite(yt) & np.isfinite(yp)
    if valid.sum() < 3:
        return {"bins": [], "overall_bias_direction": "balanced", "by": by}

    yt, yp = yt[valid], yp[valid]
    xb = yt if by == "actual" else yp

    if custom_edges is not None:
        edges = np.array(sorted(custom_edges), dtype=float)
    else:
        percentiles = np.linspace(0, 100, n_bins + 1)
        edges = np.percentile(xb, percentiles)
        # deduplicate edges that collapse on repeated values
        edges = np.unique(edges)

    # ensure edges span the full data range
    edges[0] = min(edges[0], float(np.min(xb)) - 1e-9)
    edges[-1] = max(edges[-1], float(np.max(xb)) + 1e-9)

    bins: List[Dict[str, Any]] = []
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        mask = (xb >= lo) & (xb < hi)
        n = int(mask.sum())
        if n == 0:
            bins.append({
                "range": f"{lo:.2f}–{hi:.2f}",
                "lo": float(lo), "hi": float(hi),
                "n": 0, "mae": 0.0, "rmse": 0.0,
                "mean_bias": 0.0, "bias_direction": "balanced",
            })
            continue
        err = yp[mask] - yt[mask]
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err ** 2)))
        mean_bias = float(np.mean(err))
        if mean_bias > mae * 0.1:
            direction = "over"
        elif mean_bias < -mae * 0.1:
            direction = "under"
        else:
            direction = "balanced"
        bins.append({
            "range": f"{lo:.2f}–{hi:.2f}",
            "lo": float(lo), "hi": float(hi),
            "n": n, "mae": mae, "rmse": rmse,
            "mean_bias": mean_bias, "bias_direction": direction,
        })

    # overall bias direction from the worst-bias bin
    if bins:
        worst = max(bins, key=lambda b: abs(b["mean_bias"]))
        overall = worst["bias_direction"]
    else:
        overall = "balanced"

    return {"bins": bins, "overall_bias_direction": overall, "by": by}


def labeled_confusion_matrix(y_true: Any, y_pred: Any,
                             label_encoder: Any = None) -> Tuple[np.ndarray, List[str]]:
    """(counts, class names): rows are actual classes, columns predicted, in code order.

    The names are the outcome's own, via `label_encoder.inverse_transform`
    when it is given, else the codes as text.
    """
    yt, yp = np.asarray(y_true), np.asarray(y_pred)
    classes = np.unique(np.concatenate([yt, yp]))
    cm = confusion_matrix(yt, yp, labels=classes)
    names = [str(c) for c in classes]
    if label_encoder is not None and hasattr(label_encoder, "inverse_transform"):
        try:
            names = [str(c) for c in label_encoder.inverse_transform(classes)]
        except Exception:
            pass
    return cm, names


def confusion_matrix_markdown(y_true: Any, y_pred: Any, label_encoder: Any = None,
                              event: Optional[str] = None) -> List[str]:
    """The confusion matrix as a labeled Markdown table, with the event named."""
    cm, names = labeled_confusion_matrix(y_true, y_pred, label_encoder)
    lines = ["| Actual \\ Predicted | " + " | ".join(names) + " |",
             "|---|" + "---|" * len(names)]
    for name, row in zip(names, cm):
        lines.append(f"| {name} | " + " | ".join(str(int(v)) for v in row) + " |")
    if event and len(names) == 2:
        lines += ["", f"Event: {event}."]
    return lines


def confusion_matrix_figure(y_true: Any, y_pred: Any, title: str,
                            label_encoder: Any = None, event: Optional[str] = None):
    """A confusion-matrix figure whose axes carry the outcome's class names.

    The labels are the encoded classes (0/1 for two classes); `label_encoder`
    (the session's `target_label_encoder`, an `ml.event_class.EventEncoder` for
    two classes) turns them back into the outcome's own names, so a reader does
    not have to know that 1 is the event. For two classes the event is named
    under the title, as Train & Compare names it.
    """
    import plotly.express as px
    cm, names = labeled_confusion_matrix(y_true, y_pred, label_encoder)
    sub = f"<br><sup>Event: {event}</sup>" if event and len(names) == 2 else ""
    fig = px.imshow(cm, text_auto=True, aspect="auto", color_continuous_scale="Blues",
                    labels=dict(x="Predicted", y="Actual"), x=names, y=names,
                    title=title + sub)
    fig.update_xaxes(type="category")
    fig.update_yaxes(type="category")
    return fig


def analyze_confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, labels: Optional[List[str]] = None
) -> Dict[str, Any]:
    """
    Per-class precision/recall and top confusion pairs for narrative.
    """
    from sklearn.metrics import precision_score, recall_score

    yt = np.asarray(y_true).ravel()
    yp = np.asarray(y_pred).ravel()
    uniq = np.unique(np.concatenate([yt, yp]))
    if len(uniq) < 2:
        return {}

    cm = confusion_matrix(yt, yp, labels=uniq)
    n = cm.shape[0]
    prec = precision_score(yt, yp, average=None, zero_division=0, labels=uniq)
    rec = recall_score(yt, yp, average=None, zero_division=0, labels=uniq)
    per_class = []
    for i in range(n):
        per_class.append({
            'label': labels[i] if labels and i < len(labels) else str(uniq[i]),
            'precision': float(prec[i]),
            'recall': float(rec[i]),
        })

    flat = []
    for i in range(n):
        for j in range(n):
            if i != j and cm[i, j] > 0:
                flat.append((int(cm[i, j]), int(i), int(j)))
    flat.sort(reverse=True)
    top_confusions = [(c, str(uniq[i]), str(uniq[j])) for c, i, j in flat[:5]]

    return {
        'confusion_matrix': cm,
        'per_class': per_class,
        'top_confusions': top_confusions,
        'labels': [str(x) for x in uniq],
    }


def analyze_bland_altman(a: np.ndarray, b: np.ndarray) -> Dict[str, Any]:
    """
    Stats for Bland–Altman narrative: mean difference, LoA, proportion outside LoA.

    LoA = mean(d) ± 1.96 · SD(d) with the sample SD (n − 1), as Bland & Altman
    (1986) and R's ``sd()`` compute it.
    """
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    valid = np.isfinite(a) & np.isfinite(b)
    if valid.sum() < 2:
        return {}
    a, b = a[valid], b[valid]
    diff = a - b
    mean_diff = float(np.mean(diff))
    std_diff = float(np.std(diff, ddof=1))
    if std_diff == 0:
        return {}
    loa_low = mean_diff - 1.96 * std_diff
    loa_high = mean_diff + 1.96 * std_diff
    n_out = np.sum((diff < loa_low) | (diff > loa_high))
    return {
        'mean_diff': mean_diff,
        'std_diff': std_diff,
        'loa_low': loa_low,
        'loa_high': loa_high,
        'width_loa': loa_high - loa_low,
        'n': int(len(diff)),
        'n_outside_loa': int(n_out),
        'pct_outside_loa': float(n_out / len(diff)),
    }


# Shown under the fold comparison on Train & Compare and in the exported report,
# so both say the same thing about why there is no p-value.
FOLD_DIFFERENCE_NOTE = (
    "Fold-by-fold differences in cross-validation score, Δ = A − B on the "
    "same fold, with their mean, standard deviation and range. No p-value is "
    "given: the folds of one cross-validation share most of their training rows, "
    "so their scores are not independent, and a paired t-test or Wilcoxon test "
    "on them gives p-values that are too small (Nadeau & Bengio, 2003). Read the "
    "spread of Δ across folds beside its mean. A pair reads — when either "
    "model lost a fold: the folds both models survived are not a random subset "
    "of the loop, so no summary is computed over them."
)


def cv_fold_differences(
    model_names: List[str],
    model_results: Dict[str, Dict[str, Any]],
) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """Fold-by-fold differences in CV score for each pair of models. No test.

    This replaced `compare_models_paired_cv`, which ran a paired t-test (or a
    Wilcoxon signed-rank test) on these differences and reported `p`. Fold
    scores from one cross-validation are not independent — every pair of
    training sets shares most of its rows — so the variance of the mean
    difference is underestimated and the p-value is too small (Nadeau &
    Bengio, 2003, Machine Learning 52:239-281). The differences themselves are
    a fair description; a significance verdict on them is not.
    `ml.stats_tests.paired_location_test` stays, for page 09, where the pairs
    are real before/after measurements.

    Returns (model_a, model_b) -> {
        fold_deltas: A - B per fold (NaN where either model lost the fold),
        mean_delta, sd_delta (sample SD, ddof=1), min_delta, max_delta,
        n_a_higher: folds where A's score is higher,
        n_folds, n_paired: folds configured, folds both models scored }.

    The scores are `perform_cross_validation`'s: RMSE for regression, where
    lower is better (a positive Δ favors B), and accuracy for classification
    (a positive Δ favors A).

    The summary values are NaN (and `n_a_higher` None) unless every fold is
    paired: a summary over the folds both models survived is a survivor
    statistic, the thing `cv_fold_disclosure` exists to keep out of print.
    """
    results: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for i, ma in enumerate(model_names):
        for mb in model_names[i + 1:]:
            ra = model_results.get(ma, {}).get("cv_results") if isinstance(model_results.get(ma), dict) else None
            rb = model_results.get(mb, {}).get("cv_results") if isinstance(model_results.get(mb), dict) else None
            if not ra or not rb or "scores" not in ra or "scores" not in rb:
                continue
            sa = np.asarray(ra["scores"], dtype=float)
            sb = np.asarray(rb["scores"], dtype=float)
            if len(sa) != len(sb) or len(sa) < 2:
                continue
            diff = sa - sb
            n_paired = int(np.count_nonzero(np.isfinite(diff)))
            complete = n_paired == len(diff)
            nan = float("nan")
            results[(ma, mb)] = {
                "fold_deltas": [float(d) for d in diff],
                "mean_delta": float(np.mean(diff)) if complete else nan,
                "sd_delta": float(np.std(diff, ddof=1)) if complete else nan,
                "min_delta": float(np.min(diff)) if complete else nan,
                "max_delta": float(np.max(diff)) if complete else nan,
                "n_a_higher": int(np.count_nonzero(diff > 0)) if complete else None,
                "n_folds": int(len(diff)),
                "n_paired": n_paired,
                # What the scores are, so the table can say whether higher is
                # better (`fold_difference_rows`). None when the two disagree.
                "metric": ra.get("metric") if ra.get("metric") == rb.get("metric") else None,
            }
    return results


def cv_results_on_metric(model_results: Dict[str, Dict[str, Any]],
                         metric: str) -> Dict[str, Dict[str, Any]]:
    """The results with each model's CV fold scores read on `metric`.

    `perform_cross_validation`'s `scores` are RMSE or ACCURACY, while the models
    are ranked on `fold_metrics` (AUC for classification, `ml.unseen_performance.
    PRIMARY`). A report table of mean CV accuracy beside a primary model chosen
    on CV AUC shows a number the choice was not made on. This returns copies
    whose `cv_results` carry `fold_metrics[metric]` as the scores (mean, SD with
    ddof=1, metric name); a model without that fold metric is left as it was.
    """
    out: Dict[str, Dict[str, Any]] = {}
    for name, res in (model_results or {}).items():
        cv = res.get("cv_results") if isinstance(res, dict) else None
        values = ((cv or {}).get("fold_metrics") or {}).get(metric)
        if not cv or values is None or not len(values):
            out[name] = res
            continue
        vals = np.asarray(values, dtype=float)
        finite = vals[np.isfinite(vals)]
        view = dict(cv)
        view.update(
            scores=[float(v) for v in vals], metric=metric, metric_definition=None,
            mean=float(np.mean(vals)) if len(finite) == len(vals) else float("nan"),
            std=(float(np.std(vals, ddof=1)) if len(finite) == len(vals) and len(vals) > 1
                 else float("nan")))
        out[name] = dict(res, cv_results=view)
    return out


#: Scores where a lower value is the better one. A fold-difference table that
#: says "A scored higher" of these is saying A did worse.
LOWER_IS_BETTER = frozenset({"RMSE", "MAE", "MSE", "MedianAE", "Brier score", "Log loss"})


def fold_difference_direction(metric: Optional[str]) -> str:
    """One sentence saying which sign of Δ favors A, or "" for an unknown metric."""
    if not metric:
        return ""
    name = metric if metric.isupper() else metric.lower()
    if metric in LOWER_IS_BETTER:
        return (f"For {name}, lower is better, so a positive Δ means A did worse "
                f"than B on that fold.")
    return (f"For {name}, higher is better, so a positive Δ means A did better "
            f"than B on that fold.")


def _higher_column(metric: Optional[str]) -> str:
    if not metric:
        return "A scored higher"
    name = metric if metric.isupper() else metric.lower()
    return f"A's {name} is higher, i.e. {'worse' if metric in LOWER_IS_BETTER else 'better'}"


def fold_difference_rows(
    differences: Dict[Tuple[str, str], Dict[str, Any]],
    label=lambda name: str(name).upper(),
    decimals: int = 4,
    metric: Optional[str] = None,
) -> List[Dict[str, str]]:
    """The table both surfaces print for `cv_fold_differences`, as strings.

    One builder so Train & Compare and the exported report cannot disagree,
    and so neither can grow a p-value column back.

    The fold-count column is worded by the score's direction: "A's RMSE is
    higher, i.e. worse", "A's accuracy is higher, i.e. better". `metric`
    names the score when the results do not; with neither it reads
    "A scored higher".
    """
    def fmt(v):
        return f"{v:+.{decimals}f}"

    recorded = {d.get("metric") for d in differences.values()}
    if metric is None and len(recorded) == 1:
        metric = recorded.pop()
    higher_col = _higher_column(metric)

    rows: List[Dict[str, str]] = []
    for (ma, mb), d in differences.items():
        if d.get("n_paired") == d.get("n_folds"):
            mean_s = fmt(d["mean_delta"])
            sd_s = f"{d['sd_delta']:.{decimals}f}"
            range_s = f"{fmt(d['min_delta'])} to {fmt(d['max_delta'])}"
            per_fold = ", ".join(fmt(v) for v in d["fold_deltas"])
            higher = f"{d['n_a_higher']} of {d['n_folds']} folds"
        else:
            mean_s = sd_s = range_s = higher = "—"
            per_fold = "not summarized — unpaired folds"
        rows.append({
            "Model A": label(ma),
            "Model B": label(mb),
            "Mean Δ (A − B)": mean_s,
            "SD of Δ": sd_s,
            "Range of Δ": range_s,
            higher_col: higher,
            "Per-fold Δ": per_fold,
            "Folds paired": f"{d.get('n_paired', '?')} / {d.get('n_folds', '?')}",
        })
    return rows


def compare_importance_ranks(
    model_names: List[str],
    perm_importance_dict: Dict[str, Dict[str, Any]],
    feature_names_by_model: Dict[str, List[str]],
    top_k: int = 5
) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """
    Compare permutation importance rankings across models.
    Only compares pairs that share the same feature set (e.g. same pipeline).
    
    Returns:
        Dict mapping (model_a, model_b) -> {spearman, top_k_overlap, n_features}
    """
    from scipy.stats import spearmanr
    
    results = {}
    for i, ma in enumerate(model_names):
        for mb in model_names[i + 1:]:
            if ma not in perm_importance_dict or mb not in perm_importance_dict:
                continue
            fa = feature_names_by_model.get(ma)
            fb = feature_names_by_model.get(mb)
            if fa is None or fb is None or len(fa) != len(fb) or fa != fb:
                continue
            imp_a = perm_importance_dict[ma]['importances_mean']
            imp_b = perm_importance_dict[mb]['importances_mean']
            if len(imp_a) != len(imp_b) or len(imp_a) == 0:
                continue
            r, p = spearmanr(imp_a, imp_b)
            top_a = set(np.argsort(imp_a)[-top_k:].tolist())
            top_b = set(np.argsort(imp_b)[-top_k:].tolist())
            overlap = len(top_a & top_b)
            results[(ma, mb)] = {
                'spearman': float(r) if not np.isnan(r) else None,
                'spearman_p': float(p) if not np.isnan(p) else None,
                'top_k_overlap': overlap,
                'top_k': top_k,
                'n_features': len(imp_a)
            }
    return results
