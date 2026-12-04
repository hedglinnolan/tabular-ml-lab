"""Performance on rows a model has not seen: what decides it, and how it is said.

Owner decision D5: cross-validation decides performance. When cross-validation
is off, the validation set decides, and every sentence says so. The test set
never chooses a model — it is opened later, only for the models the researcher
marks for the paper (`utils.paper_marks`).

Train & Compare used to name a "Best" model on the test set, before showing
cross-validation, and break ties silently. In the classification practice data
three rankings (test F1, cross-validation accuracy, test AUC) gave three
different winners. This module ranks on one stated metric — RMSE for a
continuous outcome, AUC for a binary one (decision D15) — on one stated set of
rows, and reports a tie whenever the table cannot separate the leaders at the
precision it prints.

Everything here is a pure function of `model_results`, so it can be tested
without Streamlit and cannot read a test-set number: it never looks at the
`metrics` dict, which is where test metrics live once the test set is opened.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

#: The metric that ranks models, and whether higher is better.
PRIMARY = {"regression": ("RMSE", False), "classification": ("AUC", True)}
#: Shown beside the primary metric, in this order.
SECONDARY = {"regression": ("MAE", "R2"),
             "classification": ("Calibration slope", "CITL", "F1", "Accuracy")}
#: Bootstrap resamples for the validation-set gap interval (decision D16).
GAP_BOOTSTRAP_RESAMPLES = 1000

CV = "cv"
VALIDATION = "validation"


@dataclass
class Basis:
    """Which unseen rows decide performance, in the words the page uses."""
    kind: str
    label: str          # "5-fold cross-validation" | "validation set (n=120)"
    rows: str           # "out-of-fold rows" | "validation rows"
    n_folds: Optional[int] = None
    n_rows: Optional[int] = None
    tuned_on_rows: bool = False

    @property
    def short(self) -> str:
        return f"{self.n_folds}-fold CV" if self.kind == CV else "validation set"


def basis_for(model_results: Dict[str, Dict[str, Any]], use_cv: bool,
              n_val: Optional[int] = None, tuned_on_validation: bool = False) -> Basis:
    """Cross-validation when it ran for at least one model, else the validation set."""
    folds = [r["cv_results"].get("folds") for r in model_results.values()
             if isinstance(r, dict) and isinstance(r.get("cv_results"), dict)
             and r["cv_results"].get("oof") is not None]
    if use_cv and folds:
        k = int(max(f for f in folds if f) if any(folds) else 0)
        return Basis(CV, f"{k}-fold cross-validation", "out-of-fold rows", n_folds=k)
    n = n_val
    if n is None:
        for r in model_results.values():
            if isinstance(r, dict) and r.get("y_val") is not None:
                n = len(r["y_val"])
                break
    label = f"validation set (n={n:,})" if n else "validation set"
    return Basis(VALIDATION, label, "validation rows", n_rows=n,
                 tuned_on_rows=tuned_on_validation)


def unseen_arrays(results: Dict[str, Any], basis: Basis
                  ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray],
                             Optional[np.ndarray], Optional[np.ndarray]]:
    """(y, prediction, probabilities, fold id) on the rows that decide performance.

    Rows a cross-validation never predicted (a fold that failed, the first
    block of a time-series split) are dropped, so every array lines up.
    """
    if basis.kind == CV:
        cv = results.get("cv_results") or {}
        oof = cv.get("oof")
        if not oof:
            return None, None, None, None
        fid = np.asarray(oof["fold_id"])
        keep = fid >= 0
        y = np.asarray(oof["y"])[keep]
        pred = np.asarray(oof["pred"])[keep]
        proba = oof.get("proba")
        proba = np.asarray(proba)[keep] if proba is not None else None
        return y, pred, proba, fid[keep]
    y = results.get("y_val")
    if y is None or results.get("y_val_pred") is None:
        return None, None, None, None
    proba = results.get("y_val_proba")
    return (np.asarray(y), np.asarray(results["y_val_pred"]),
            np.asarray(proba) if proba is not None else None, None)


# ── numbers as the reader sees them ──────────────────────────────────────────

def fmt_metric(metric: str, value: Optional[float]) -> str:
    """The one formatter for every performance number, so ties are what is shown."""
    if value is None:
        return "—"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "—"
    if not np.isfinite(v):
        return "—"
    if metric in ("RMSE", "MAE"):
        a = abs(v)
        if a >= 100:
            return f"{v:,.1f}"
        if a >= 10:
            return f"{v:.2f}"
        return f"{v:.3f}"
    if metric == "CITL":
        return f"{0.0 if abs(v) < 0.005 else v:+.2f}"     # never "-0.00"
    return f"{v:.3f}"


def metric_label(metric: str, f1_name: str = "F1") -> str:
    # Calibration-in-the-large changes sign with the event, so it names it.
    from ml.event_class import with_event
    return {"R2": "R²", "F1": f1_name,
            "CITL": with_event("Calibration-in-the-large")}.get(metric, metric)


# ── the table ────────────────────────────────────────────────────────────────

def _auc(y: np.ndarray, proba: Optional[np.ndarray]) -> Optional[float]:
    if proba is None:
        return None
    from ml.eval import _auc_from_proba
    v = _auc_from_proba(np.asarray(y), np.asarray(proba, dtype=float), np.unique(y))
    return v if np.isfinite(v) else None


def _threshold_scores(y: np.ndarray, pred: np.ndarray, proba: Optional[np.ndarray]
                      ) -> Tuple[float, float]:
    from sklearn.metrics import accuracy_score
    from ml.eval import _threshold_labels, f1_metric
    classes = np.unique(y)
    labels = _threshold_labels(proba, classes) if proba is not None else pred
    return f1_metric(y, labels, classes=classes), float(accuracy_score(y, labels))


def performance_rows(model_results: Dict[str, Dict[str, Any]], task_type: str,
                     basis: Basis) -> List[Dict[str, Any]]:
    """One row per model, in `model_results` order: the primary metric and the rest.

    Each row: `model`, `primary` (the mean, or the single validation value),
    `sd`, `fold_min`, `fold_max`, `fold_values` (None on the validation set),
    `secondary` {metric: value}, and `missing` (why the row has no score, or '').
    """
    primary, _ = PRIMARY[task_type]
    rows: List[Dict[str, Any]] = []
    for name, res in model_results.items():
        if not isinstance(res, dict):
            continue
        row: Dict[str, Any] = {"model": name, "primary": None, "sd": None, "fold_min": None,
                               "fold_max": None, "fold_values": None, "secondary": {},
                               "missing": ""}
        y, pred, proba, _ = unseen_arrays(res, basis)
        if basis.kind == CV:
            cv = res.get("cv_results") or {}
            fm = cv.get("fold_metrics") or {}
            fail = cv.get("fold_failures")
            if not fm:
                row["missing"] = ("not cross-validated" if name == "nn" or not cv
                                  else "cross-validation kept no predictions")
                rows.append(row)
                continue
            vals = np.asarray(fm.get(primary) or [], dtype=float)
            if fail:
                row["missing"] = f"{fail['n_failed']} of {fail['n_folds']} folds failed"
            elif len(vals) and np.all(np.isfinite(vals)):
                row.update(primary=float(np.mean(vals)),
                           sd=float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                           fold_min=float(np.min(vals)), fold_max=float(np.max(vals)),
                           fold_values=[float(v) for v in vals])
            elif task_type == "classification" and proba is None:
                row["missing"] = "no probabilities, so no AUC"
            else:
                row["missing"] = "a fold produced no score"
            for m in SECONDARY[task_type]:
                if m in fm and not fail:
                    v = np.asarray(fm[m], dtype=float)
                    row["secondary"][m] = float(np.mean(v)) if np.all(np.isfinite(v)) else None
        else:
            if y is None:
                row["missing"] = "no validation predictions"
                rows.append(row)
                continue
            if task_type == "regression":
                from ml.eval import calculate_regression_metrics
                m = calculate_regression_metrics(y, pred)
                row["primary"] = m["RMSE"] if np.isfinite(m["RMSE"]) else None
                row["secondary"].update(MAE=m["MAE"], R2=m["R2"])
            else:
                row["primary"] = _auc(y, proba)
                if row["primary"] is None:
                    row["missing"] = "no probabilities, so no AUC"
                f1, acc = _threshold_scores(y, pred, proba)
                row["secondary"].update(F1=f1, Accuracy=acc)
        if task_type == "classification" and y is not None and proba is not None:
            from ml.model_validity import _binary_or_reason, calibration_fit
            yb, pb, why = _binary_or_reason(y, proba)
            if not why:
                fit = calibration_fit(yb, pb)
                row["secondary"]["Calibration slope"] = fit["slope"]
                row["secondary"]["CITL"] = fit["citl"]
        rows.append(row)
    return rows


def ranked(rows: Sequence[Dict[str, Any]], task_type: str) -> List[Dict[str, Any]]:
    """Scored rows best first, then the unscored ones in their original order.

    Equal displayed values keep their original order, and `best_models` reports
    them as a tie — the order is never offered as a verdict.
    """
    _, higher = PRIMARY[task_type]
    scored = [r for r in rows if r.get("primary") is not None]
    rest = [r for r in rows if r.get("primary") is None]
    scored = sorted(scored, key=lambda r: (-r["primary"] if higher else r["primary"]))
    return scored + rest


def best_models(rows: Sequence[Dict[str, Any]], task_type: str) -> List[str]:
    """Every model whose displayed primary value equals the best one's. [] if none."""
    order = ranked(rows, task_type)
    if not order or order[0].get("primary") is None:
        return []
    primary, _ = PRIMARY[task_type]
    shown = fmt_metric(primary, order[0]["primary"])
    return [r["model"] for r in order
            if r.get("primary") is not None and fmt_metric(primary, r["primary"]) == shown]


def primary_among(model_results: Dict[str, Dict[str, Any]], marked: Sequence[str],
                  task_type: str, basis: Basis) -> Tuple[Optional[str], List[str]]:
    """The marked model that comes first on the rows that decide performance.

    Decision D14: the primary model is one the researcher marked for the paper.
    One marked model is the primary model. Among several, the one ranked first
    by `ranked` and `best_models` on `basis` (cross-validation, else the
    validation set) is; a tie at the precision shown names none and returns
    the tied models, so the caller says so instead of breaking it. The test
    set never ranks: like the rest of this module, this does not read
    `metrics`. Returns (model or None, tied models).
    """
    keep = [m for m in marked if m in (model_results or {})]
    if not keep:
        return None, []
    if len(keep) == 1:
        return keep[0], []
    rows = performance_rows({m: model_results[m] for m in keep}, task_type, basis)
    best = best_models(rows, task_type)
    if len(best) == 1:
        return best[0], []
    return None, best


def differences_from_best(rows: Sequence[Dict[str, Any]], task_type: str,
                          best: str) -> Dict[str, Dict[str, Any]]:
    """Fold-by-fold differences of every other model from `best`. No test.

    Δ = other − best on the same fold, in the primary metric's own direction,
    so a positive Δ in RMSE and a negative Δ in AUC both mean the other model
    did worse. `best_better` counts the folds where `best` did better. Pairs
    without a full set of folds are left out (`ml.eval.cv_fold_differences`
    gives the reason: the survivors are not a random subset).
    """
    _, higher = PRIMARY[task_type]
    by = {r["model"]: r for r in rows}
    ref = by.get(best, {}).get("fold_values")
    out: Dict[str, Dict[str, Any]] = {}
    if not ref:
        return out
    ref = np.asarray(ref, dtype=float)
    for r in rows:
        vals = r.get("fold_values")
        if r["model"] == best or not vals or len(vals) != len(ref):
            continue
        d = np.asarray(vals, dtype=float) - ref
        worse = d < 0 if higher else d > 0
        out[r["model"]] = {"deltas": [float(v) for v in d], "mean": float(np.mean(d)),
                           "min": float(np.min(d)), "max": float(np.max(d)),
                           "best_better": int(np.sum(worse)), "n_folds": int(len(d))}
    return out


def validation_gap_interval(y: Any, a: Any, b: Any, task_type: str,
                            n_resamples: int = GAP_BOOTSTRAP_RESAMPLES,
                            seed: int = 0) -> Optional[Dict[str, float]]:
    """A paired bootstrap interval for metric(b) − metric(a) on the validation rows.

    Decision D16: shown only when cross-validation is off, because then there
    are no folds to read the gap across. `a` is the best model's predictions
    (probabilities for classification), `b` the next-best's. The interval is a
    percentile interval over resampled rows; it describes how much the gap
    moves with the validation rows drawn, not a test of a hypothesis.
    """
    y = np.asarray(y)
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    n = len(y)
    if n < 10:
        return None
    if task_type == "regression":
        def metric(idx, p):
            return float(np.sqrt(np.mean((y[idx] - p[idx]) ** 2)))
    else:
        from ml.eval import _auc_from_proba
        classes = np.unique(y)

        def metric(idx, p):
            return _auc_from_proba(y[idx], p[idx], classes)
    full = np.arange(n)
    gap = metric(full, b) - metric(full, a)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_resamples):
        idx = rng.integers(0, n, n)
        d = metric(idx, b) - metric(idx, a)
        if np.isfinite(d):
            draws.append(d)
    if len(draws) < n_resamples // 2:
        return None
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"gap": float(gap), "lower": float(lo), "upper": float(hi),
            "n_resamples": int(len(draws))}


def unseen_view(model_results: Dict[str, Dict[str, Any]], task_type: str,
                basis: Basis) -> Dict[str, Dict[str, Any]]:
    """The coach's input: each model's unseen-row metrics in the `metrics` slot.

    `ml.model_coach.run_post_training_diagnostics` reads `metrics`, `y_test`
    and `y_test_pred`. Before the test set is opened those names are filled
    here from the rows that decide performance, never from test rows, and the
    coach is told which rows they are (its `basis` argument).
    """
    rows = {r["model"]: r for r in performance_rows(model_results, task_type, basis)}
    primary, _ = PRIMARY[task_type]
    view: Dict[str, Dict[str, Any]] = {}
    for name, res in model_results.items():
        if not isinstance(res, dict):
            continue
        row = rows.get(name) or {}
        metrics: Dict[str, Any] = {}
        if row.get("primary") is not None:
            metrics[primary] = row["primary"]
        for k, v in (row.get("secondary") or {}).items():
            if v is not None:
                metrics[k] = v
        y, pred, proba, _ = unseen_arrays(res, basis)
        view[name] = {"metrics": metrics, "train_metrics": res.get("train_metrics") or {},
                      "cv_results": res.get("cv_results"),
                      "y_test": y, "y_test_pred": pred, "y_test_proba": proba}
    return view
