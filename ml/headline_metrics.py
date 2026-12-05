"""The test-set headline every export surface states for a model.

Train & Compare reports a classification model's test-set performance as
discrimination and calibration first — AUC with its bootstrap interval, the
calibration slope and calibration-in-the-large — and then F1 and accuracy,
labelled as read at the 0.5 probability threshold (`utils.train_results_ui.
_test_table`). The export led with accuracy and F1 instead, unlabelled, so the
paper's headline was not the one the app shows. This module composes the same
headline once, from the same quantities, for every surface that states one.

With three or more classes there is no calibration pair and no 0.5 cut-off:
the AUC is the average one-vs-rest AUC, F1 is macro F1, and both F1 and
accuracy give each row its most probable class (`classification_caption`).
Regression is unchanged: RMSE and R² with their intervals.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ml.eval import CLASSIFICATION_THRESHOLD

#: Bootstrap keys (`ml.bootstrap`) for the metric names `ml.eval` writes.
_BOOT_KEY = {"ROC-AUC": "AUC"}


def _finite(value: Any) -> Optional[float]:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def fmt(value: Any, digits: int = 3) -> str:
    v = _finite(value)
    if v is None:
        return "—"
    if abs(v) < 0.5 * 10 ** (-digits):
        v = 0.0                                         # never "-0.000"
    return f"{v:.{digits}f}"


def interval(boot: Optional[Dict[str, Any]], metric: str) -> Optional[Tuple[float, float]]:
    """The bootstrap 95% interval for `metric`, or None."""
    b = (boot or {}).get(metric)
    if b is None:
        b = (boot or {}).get(_BOOT_KEY.get(metric, metric))
    lo, hi = _finite(getattr(b, "ci_lower", None)), _finite(getattr(b, "ci_upper", None))
    if lo is None or hi is None:
        return None
    return lo, hi


def is_multiclass(result: Optional[Dict[str, Any]]) -> bool:
    """Three or more outcome classes in a model's test-set result."""
    result = result or {}
    proba = result.get("y_test_proba")
    if proba is not None and np.asarray(proba).ndim == 2:
        return np.asarray(proba).shape[1] > 2
    y = result.get("y_test")
    return y is not None and len(np.unique(np.asarray(y))) > 2


def calibration_on_test_rows(result: Optional[Dict[str, Any]]) -> Dict[str, Optional[float]]:
    """Calibration slope and calibration-in-the-large on the test rows.

    The same fit Train & Compare's test table shows (`ml.model_validity.
    calibration_fit`). Empty for three or more classes, for a model without
    probabilities, or before the test set was opened.
    """
    result = result or {}
    proba, y = result.get("y_test_proba"), result.get("y_test")
    if proba is None or y is None:
        return {}
    from ml.model_validity import _binary_or_reason, calibration_fit
    yb, pb, why = _binary_or_reason(y, proba)
    if why:
        return {}
    fit = calibration_fit(yb, pb)
    return {"slope": _finite(fit.get("slope")), "citl": _finite(fit.get("citl"))}


def classification_parts(metrics: Dict[str, Any], boot: Optional[Dict[str, Any]],
                         calibration: Optional[Dict[str, Any]], multiclass: bool,
                         ) -> List[Tuple[str, str, Optional[Tuple[float, float]]]]:
    """The classification headline in order: (label, value, interval or None).

    Labels are Train & Compare's: "AUC", "Calibration slope",
    "Calibration-in-the-large (event: …)", then F1 named for its class and
    accuracy, each "at the 0.5 threshold" for a two-class outcome.
    """
    from ml.eval import f1_display_name
    from ml.event_class import with_event
    metrics = metrics or {}
    parts: List[Tuple[str, str, Optional[Tuple[float, float]]]] = []
    auc = metrics.get("ROC-AUC", metrics.get("AUC"))
    if _finite(auc) is not None:
        parts.append(("AUC", fmt(auc), interval(boot, "AUC")))
    cal = calibration or {}
    if not multiclass:
        if _finite(cal.get("slope")) is not None:
            parts.append(("Calibration slope", fmt(cal["slope"]), None))
        if _finite(cal.get("citl")) is not None:
            parts.append((with_event("Calibration-in-the-large"), fmt(cal["citl"]), None))
    at = "" if multiclass else f" at the {CLASSIFICATION_THRESHOLD:g} threshold"
    if _finite(metrics.get("F1")) is not None:
        parts.append((f"{f1_display_name()}{at}", fmt(metrics["F1"]), interval(boot, "F1")))
    if _finite(metrics.get("Accuracy")) is not None:
        parts.append((f"Accuracy{at}", fmt(metrics["Accuracy"]), interval(boot, "Accuracy")))
    return parts


def regression_parts(metrics: Dict[str, Any], boot: Optional[Dict[str, Any]],
                     ) -> List[Tuple[str, str, Optional[Tuple[float, float]]]]:
    """The regression headline: RMSE and R², each with its interval."""
    metrics = metrics or {}
    parts = []
    for key, label in (("RMSE", "RMSE"), ("R2", "R²")):
        if _finite(metrics.get(key)) is not None:
            parts.append((label, fmt(metrics[key], 4), interval(boot, key)))
    return parts


def headline_parts(task_type: str, metrics: Dict[str, Any],
                   boot: Optional[Dict[str, Any]] = None,
                   calibration: Optional[Dict[str, Any]] = None,
                   multiclass: bool = False,
                   ) -> List[Tuple[str, str, Optional[Tuple[float, float]]]]:
    if task_type == "classification":
        return classification_parts(metrics, boot, calibration, multiclass)
    return regression_parts(metrics, boot)


def _lower_first(label: str) -> str:
    """'Calibration slope' → 'calibration slope'; 'AUC' and 'F1 …' unchanged."""
    if len(label) > 1 and label[0].isupper() and label[1].islower():
        return label[0].lower() + label[1:]
    return label


def prose(parts: List[Tuple[str, str, Optional[Tuple[float, float]]]],
          digits_ci: int = 3) -> str:
    """'AUC = 0.658 (95% CI: 0.535–0.770), calibration slope = 0.912, …'."""
    out = []
    for label, value, ci in parts:
        text = f"{_lower_first(label)} = {value}"
        if ci is not None:
            text += f" (95% CI: {fmt(ci[0], digits_ci)}–{fmt(ci[1], digits_ci)})"
        out.append(text)
    if len(out) <= 1:
        return "".join(out)
    return ", ".join(out[:-1]) + f" and {out[-1]}"


def cell(value: str, ci: Optional[Tuple[float, float]], digits_ci: int = 3) -> str:
    """'0.658 [0.535, 0.770]' for a table cell."""
    if ci is None:
        return value
    return f"{value} [{fmt(ci[0], digits_ci)}, {fmt(ci[1], digits_ci)}]"


def headline_by_model(task_type: str, results: Dict[str, Dict[str, Any]],
                      bootstrap: Optional[Dict[str, Any]] = None,
                      ) -> Dict[str, List[Tuple[str, str, Optional[Tuple[float, float]]]]]:
    """Every reported model's headline, from its own test-set result."""
    out = {}
    for key, result in (results or {}).items():
        if not isinstance(result, dict):
            continue
        multiclass = task_type == "classification" and is_multiclass(result)
        out[key] = headline_parts(
            task_type, result.get("metrics") or {}, (bootstrap or {}).get(key),
            calibration_on_test_rows(result) if task_type == "classification" else None,
            multiclass)
    return out
