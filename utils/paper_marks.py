"""Marking models for the paper, and opening the test set for those models only.

Owner decision D14. Training no longer reads the test set at all. After the
performance, validity and coach sections, the researcher marks the models
the paper will report, and only then are the test rows read — for the marked
models and no others. The decision log records the marks BEFORE the first test
row is touched, and records the opening after it, so the order is a fact in the
record rather than a promise on the screen.

THE MARKS ARE A DECISION, NOT A RESULT. A cohort run is "same question,
different people" (`utils/cohorts.py`): the next group inherits the choices and
refits every number. So the marks live under `MARKS_KEY`, a key no cascade
stage produces — it survives `reset_downstream_results` and is never archived
with a branch — and each group's model results carry their own record of what
was opened for them (`model_results[m]['test_opened']`, a branch key), so a
restored group shows its own openings, not the latest group's marks. The marks
are offered to the next group only while the question is the same (target,
task, data), the same rule `cohorts.completed_runs` applies to banked runs.

The marks record also lists every opening made for them (`opened`), and it is
saved with a session (`utils.session_manager._PLAIN_KEYS`). Trained models and
their results are not saved, so a restored session retrains without a single
test metric: it keeps which models were marked and when the test set was
opened for them (`restored_openings`), and reading the test set again is a
further opening for the marked models only.

Every function that touches the session reads it through `_state()`, so the
decision logic runs headless in tests.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

#: The decision as last recorded. Not a branch key (see the module note).
MARKS_KEY = "paper_marks"
#: Methodology-log steps. Additive (not in `log_methodology`'s REPLACE_STEPS),
#: so a second opening is a second entry rather than an overwrite.
STEP_MARKED = "Models Marked for the Paper"
STEP_OPENED = "Test Set Opened"
#: Where the open is attributed on the lockbox chip.
OPEN_SOURCE = "Train & Compare"


def _state():
    try:
        import streamlit as st
    except ImportError:                                     # pragma: no cover
        return {}
    return st.session_state


def _question() -> List[str]:
    """(target, task, data fingerprint) as things stand now."""
    s = _state()
    dc = s.get("data_config")
    return [str(getattr(dc, "target_col", "") or ""),
            str(getattr(dc, "task_type", "") or ""),
            str(s.get("_raw_data_fingerprint", ""))]


def _group_label() -> str:
    try:
        from utils.cohorts import active_cohort
        run = active_cohort()
    except Exception:
        run = None
    return f"{run['column']} = {run['label']}" if run else ""


def _has_test_metrics(v: Any) -> bool:
    """Whether a model's results carry test metrics.

    Training leaves `metrics` empty, so after K7 a non-empty `metrics` means the
    test set was opened for the model. `test_opened` is the record of when; a
    result written before it existed (a restored session, an older fixture) has
    the metrics without the record and still counts.
    """
    return isinstance(v, dict) and bool(v.get("test_opened") or v.get("metrics"))


def opened_models(model_results: Dict[str, Dict[str, Any]]) -> List[str]:
    """Models whose test metrics exist in THIS group, in result order."""
    return [k for k, v in (model_results or {}).items() if _has_test_metrics(v)]


# ── reading the test rows after training ─────────────────────────────────────

class SealedTestSetError(RuntimeError):
    """A read of the test rows for a model whose test set has not been opened."""


#: What a page says when it offers test-set results. The subgroup analysis on
#: Explainability says the same thing in its own words (K7's guard).
TEST_ROWS_RULE = ("Test-set results exist only for models marked for the paper whose "
                  "test set has been opened on Train & Compare; the others are never "
                  "scored on it.")


def is_open_for(model: str,
                        model_results: Optional[Dict[str, Dict[str, Any]]] = None) -> bool:
    """Whether the test set has been opened for `model` in THIS group."""
    mr = model_results if model_results is not None else (_state().get("model_results") or {})
    return _has_test_metrics((mr or {}).get(model))


def _refuse(model: str) -> None:
    raise SealedTestSetError(
        f"The test set has not been opened for {model}. Only models marked for the paper "
        f"are read on it, after the marks are logged on Train & Compare.")


def opened_test_rows(model: str,
                     model_results: Optional[Dict[str, Dict[str, Any]]] = None
                     ) -> Tuple[Any, Any, Any]:
    """(X_test, y_test, y_test_original) for a model whose test set has been opened.

    Owner decision D14. After training, this is the one way a page reads the
    test partition: Explainability and Sensitivity Analysis compute on the
    development rows for every model (`utils.analysis_rows`), and on the test
    rows only for a model marked for the paper whose test set is open. Any
    other model raises `SealedTestSetError`, so a page cannot compute on the
    sealed rows by forgetting to check. `y_test_original` is None unless a
    target transform is active.
    """
    if not is_open_for(model, model_results):
        _refuse(model)
    s = _state()
    return s.get("X_test"), s.get("y_test"), s.get("y_test_original")


def opened_test_frame(model: str, df: Any = None,
                      model_results: Optional[Dict[str, Dict[str, Any]]] = None) -> Any:
    """The active frame's test rows by label, for a model whose test set is open.

    `utils.session_state.get_split_rows("test")` behind the same guard as
    `opened_test_rows`; it raises `ml.splits.SplitIdentityError` when the rows
    are no longer in the frame.
    """
    if not is_open_for(model, model_results):
        _refuse(model)
    from utils.session_state import get_split_rows
    return get_split_rows("test", df=df)


def opened_results(model_results: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """The results that carry test metrics — the only ones a report may print."""
    return {k: v for k, v in (model_results or {}).items() if _has_test_metrics(v)}


def carried_marks(trained: Sequence[str]) -> Tuple[List[str], str]:
    """The marks last recorded, restricted to `trained`, and the group they came from.

    Empty when nothing was recorded or the question has changed since.
    """
    rec = _state().get(MARKS_KEY)
    if not isinstance(rec, dict) or list(rec.get("question") or []) != _question():
        return [], ""
    keep = [m for m in (rec.get("models") or []) if m in set(trained)]
    return keep, str(rec.get("group") or "")


def _recorded_openings() -> List[Dict[str, Any]]:
    """Every opening the marks record holds for the question as it stands."""
    rec = _state().get(MARKS_KEY)
    if not isinstance(rec, dict) or list(rec.get("question") or []) != _question():
        return []
    return [e for e in (rec.get("opened") or []) if isinstance(e, dict) and e.get("model")]


def restored_openings(model_results: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Openings on record for THIS group whose test numbers are not in the results.

    `MARKS_KEY` is saved with a session (`utils.session_manager._PLAIN_KEYS`),
    and so is the record of each opening it holds; trained models and their
    results are not, so a restored session retrains them without any test
    metric. These are the openings a saved session made that the retrained
    results no longer show — the page says so instead of calling the test set
    sealed, and the next opening is logged as a further one. Each entry is
    {'model', 'group', 'at', 'basis'}, latest first.
    """
    group = _group_label()
    shown = set(opened_models(model_results))
    out = [e for e in _recorded_openings()
           if str(e.get("group") or "") == group and e["model"] not in shown]
    return sorted(out, key=lambda e: str(e.get("at") or ""), reverse=True)


def sealed_note(model_results: Dict[str, Dict[str, Any]], n_test: int,
                label: Callable[[str], str] = lambda m: str(m).upper()) -> str:
    """What the test set section says before an opening in this run.

    "Still sealed" is only true when no opening is on record for this group; a
    restored session that had opened it says when, and for which models.
    """
    earlier = restored_openings(model_results)
    if not earlier:
        return (f"The test set ({n_test:,} rows) is still sealed. Mark the models you will "
                f"report in the paper. The app writes the marks to the decision log first, "
                f"then scores those models — and no others — on the test set. Each opening "
                f"is counted on the lockbox chip at the top of the page.")
    models = list(dict.fromkeys(e["model"] for e in earlier))
    when = str(earlier[0].get("at") or "").replace("T", " ")
    return (f"The test set was opened for {_names(models, label)} in the saved session"
            f"{f' ({when})' if when else ''}. The models were retrained when the session "
            f"was restored, so no test number is shown until the test set is opened again "
            f"for the marked models; the decision log records that as a further opening. "
            f"Models not marked are never scored on it.")


def export_test_set_sentence(model_results: Dict[str, Dict[str, Any]],
                             label: Callable[[str], str] = lambda m: str(m).upper()) -> str:
    """What the export may say about who was scored on the test set.

    The report's notes said "All models were evaluated on the same held-out test
    set" whatever happened. Only the models marked for the paper are scored on
    it, and with nothing marked it was never opened; the sentence says which.
    """
    opened = opened_models(model_results)
    if opened:
        n = len(opened)
        what = "model" if n == 1 else f"{n} models"
        return (f"The test set was opened only for the {what} marked for the paper: "
                f"{_names(opened, label)}. No other model was scored on it.")
    if restored_openings(model_results):
        return ("The test set was opened in the saved session this one was restored "
                "from; the retrained models carry no test-set results.")
    return ("The test set was never opened: no model was marked for the paper, so no "
            "model was scored on it.")


def export_banner_context(model_results: Dict[str, Dict[str, Any]]) -> str:
    """The export page's line under the test-set chip.

    It said the report "packages held-out (lockbox) results" when nothing had
    been opened, so there were none to package.
    """
    if opened_models(model_results):
        return ("The exported report packages the test-set results of the models "
                "marked for the paper.")
    return ("No model has been scored on the test set, so the exported report holds "
            "no test-set results.")


def _names(models: Sequence[str], label: Callable[[str], str]) -> str:
    names = [label(m) for m in models]
    if len(names) <= 1:
        return "".join(names)
    return ", ".join(names[:-1]) + f" and {names[-1]}"


def _default_log(step: str, action: str, details: Dict[str, Any]) -> None:
    from utils.session_state import log_methodology
    log_methodology(step=step, action=action, details=details)


def _default_record_open(source: str) -> None:
    from utils.test_lockbox import record_lockbox_open
    record_lockbox_open(source)


def _dense(a: Any) -> Any:
    return a.toarray() if hasattr(a, "toarray") else a


def open_test_set(
    models: Sequence[str],
    model_results: Dict[str, Dict[str, Any]],
    trained_models: Dict[str, Any],
    pipelines: Dict[str, Any],
    X_test: Any,
    y_test: Any,
    task_type: str,
    *,
    basis_label: str,
    y_test_original: Any = None,
    target_transformer: Any = None,
    classes: Any = None,
    label: Callable[[str], str] = lambda m: str(m).upper(),
    carried_from: str = "",
    log: Optional[Callable[[str, str, Dict[str, Any]], None]] = None,
    record_open: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Record the marks, then score the marked models on the test set.

    The order is the contract and the tests pin it:
      1. `log(STEP_MARKED, ...)` — the decision, before any test row is read;
      2. each marked model is scored on the test rows;
      3. the opening is counted (`record_open`) once, after the first held-out
         metric exists — one opening per press of the button, however many
         models it scores, and none if nothing could be scored (`SWEEP-008`);
      4. `log(STEP_OPENED, ...)` naming what was opened.
    Unmarked models are never scored. Returns {'marked', 'opened', 'errors'}.
    """
    log = log or _default_log
    record_open = record_open or _default_record_open
    marked = [m for m in models if m in trained_models and m in model_results]
    if not marked:
        return {"marked": [], "opened": [], "errors": {}}
    group = _group_label()
    stamp = datetime.now().isoformat(timespec="seconds")
    # Opened in this run, plus opened in a saved session this one was restored
    # from (`restored_openings`): reading the test set again for those is a
    # further opening, and the record says so.
    earlier = [e["model"] for e in restored_openings(model_results)]
    already = list(dict.fromkeys(opened_models(model_results) + earlier))
    prior_openings = _recorded_openings()
    log(STEP_MARKED,
        f"Before the test set was opened, {_names(marked, label)} "
        f"{'was' if len(marked) == 1 else 'were'} marked for the paper after reviewing "
        f"performance on the {basis_label} and the validity checks"
        + (f", carried from the {carried_from} run" if carried_from else "")
        + (f" ({group})" if group else "") + ".",
        {"action_type": "model_marking", "marked_models": list(marked),
         "selection_basis": basis_label, "carried_from": carried_from or None,
         "group": group or None, "previously_opened": list(already), "at": stamp})
    # The record of every opening travels with the marks, so a saved session
    # keeps it when the results (and their `test_opened`) are not saved.
    _state()[MARKS_KEY] = {"models": list(marked), "group": group, "question": _question(),
                           "at": stamp, "opened": list(prior_openings)}

    from ml.eval import (calculate_classification_metrics, calculate_regression_metrics,
                         regression_scoring_disclosure)
    opened: List[str] = []
    errors: Dict[str, str] = {}
    _opened_this_run = False
    y_eval = y_test_original if (task_type == "regression" and target_transformer is not None
                                 and y_test_original is not None) else y_test
    for m in marked:
        try:
            pipe = pipelines.get(m)
            if pipe is None:
                raise RuntimeError("no fitted preprocessing pipeline for this model")
            model = trained_models[m]
            Xt = _dense(pipe.transform(X_test))
            pred = np.asarray(model.predict(Xt))
            proba = None
            scoring = None
            if task_type == "regression":
                if target_transformer is not None:
                    pred = (np.expm1(pred) if target_transformer == "log1p"
                            else target_transformer.inverse_transform(pred.reshape(-1, 1)).ravel())
                metrics = calculate_regression_metrics(y_eval, pred)
                scoring = regression_scoring_disclosure(y_eval, pred)
            else:
                if hasattr(model, "supports_proba") and model.supports_proba():
                    proba = np.asarray(model.predict_proba(Xt), dtype=float)
                # F1 and accuracy are read at the stated probability threshold
                # (decision D15), the same rule the unseen-row table uses
                # (`ml.eval._threshold_labels`), whenever the probability
                # columns can be matched to the outcome's classes.
                cls = np.unique(np.asarray(classes)) if classes is not None else np.unique(y_test)
                if proba is not None and proba.ndim == 2 and proba.shape[1] == len(cls):
                    from ml.eval import _threshold_labels
                    pred = _threshold_labels(proba, cls)
                # F1 over the outcome's classes; log loss over the fitted
                # model's classes, the labels of the probability columns, so a
                # test set lacking one of them is still scored.
                metrics = calculate_classification_metrics(
                    y_test, pred, proba, classes=classes,
                    proba_classes=getattr(getattr(model, "model", model), "classes_", None))
        except Exception as exc:
            errors[m] = f"{type(exc).__name__}: {exc}"
            continue
        # The held-out number exists now: this is where the opening is counted.
        if not _opened_this_run:
            record_open(OPEN_SOURCE)
            _opened_this_run = True
        model_results[m].update({
            "metrics": metrics, "test_scoring": scoring,
            "y_test": np.asarray(y_eval), "y_test_pred": pred, "y_test_proba": proba,
            "test_opened": {"at": stamp, "basis": basis_label, "group": group,
                            "carried_from": carried_from or None},
        })
        opened.append(m)
    if opened:
        rec = _state().get(MARKS_KEY)
        if isinstance(rec, dict):
            rec["opened"] = list(rec.get("opened") or []) + [
                {"model": m, "group": group, "at": stamp, "basis": basis_label}
                for m in opened]
            _state()[MARKS_KEY] = rec
        log(STEP_OPENED,
            f"The test set was opened for {_names(opened, label)}"
            + (f" ({group})" if group else "") + "; no other model was scored on it.",
            {"action_type": "test_set_opening", "opened_models": list(opened),
             "not_scored": [k for k in model_results if k not in opened and k not in already],
             "group": group or None, "at": stamp, "errors": dict(errors)})
    return {"marked": marked, "opened": opened, "errors": errors}


def export_primary(model_results: Dict[str, Dict[str, Any]], task_type: str,
                   basis: Any, among: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """The primary model for the export, chosen without the test set.

    Owner decision D14: the primary model is one the researcher marked for the
    paper, and the marked models are exactly the ones the test set was opened
    for (`opened_models`). One marked model is the primary model; among several,
    the one `ml.unseen_performance.primary_among` ranks first on `basis` (the
    rows that decided performance on Train & Compare) is, and a tie names none.
    `among` narrows the marked models to the ones an export includes.

    Returns {'model', 'tied', 'marked', 'metric', 'criterion_name',
    'criterion'}: `criterion_name` is what the marked models were ranked on
    ("the RMSE in 5-fold cross-validation"), `criterion` the Methods phrase for
    why `model` is primary. Never reads a test metric to rank.
    """
    from ml.holdout_selection import (carried_from_of, marked_primary_phrase,
                                      unseen_criterion_phrase)
    from ml.unseen_performance import PRIMARY, primary_among
    marked = opened_models(model_results)
    if among is not None:
        marked = [m for m in marked if m in set(among)]
    metric = PRIMARY.get(task_type, PRIMARY["regression"])[0]
    label = getattr(basis, "label", str(basis or ""))
    model, tied = primary_among(model_results, marked, task_type, basis) if marked else (None, [])
    return {"model": model, "tied": list(tied), "marked": list(marked), "metric": metric,
            "criterion_name": unseen_criterion_phrase(metric, label),
            "criterion": (marked_primary_phrase(
                metric, label, len(marked),
                carried_from=carried_from_of({m: model_results[m] for m in marked}))
                if model else "")}


def record_opening_in_provenance(model_results: Dict[str, Dict[str, Any]],
                                 basis_label: str, task_type: str = "",
                                 basis: Any = None) -> None:
    """Write the opened models' test metrics and the primary model to the record.

    Training records no test metrics and no primary model (none exist yet).
    After an opening, the Methods can report what was opened: the test metrics
    of every opened model, and the primary model `export_primary` names — the
    only marked model, or the marked model ranked first on `basis` — chosen on
    `ml.holdout_selection.marked_primary_phrase`. Nothing was chosen on the test
    set, so `selected_on_holdout` stays False.
    """
    try:
        from utils.workflow_provenance import get_provenance
        from ml.holdout_selection import carried_from_of, marked_phrase
        prov = get_provenance()
        training = getattr(prov, "training", None)
        if training is None:
            return
        opened = opened_models(model_results)
        training.metrics_by_model = {m: dict(model_results[m].get("metrics") or {})
                                     for m in opened}
        if len(opened) > 1 and task_type and basis is not None:
            pick = export_primary(model_results, task_type, basis)
            training.primary_model = pick["model"] or ""
            training.selection_criteria = pick["criterion"] or marked_phrase(
                basis_label, carried_from_of(model_results))
        else:
            training.primary_model = opened[0] if len(opened) == 1 else ""
            if opened:
                training.selection_criteria = marked_phrase(
                    basis_label, carried_from_of(model_results))
        training.selected_on_holdout = False
    except Exception:
        pass  # provenance must never break the page


def cohort_metrics(model_results: Dict[str, Dict[str, Any]], marks: Sequence[str],
                   rows: Sequence[Dict[str, Any]], task_type: str, basis_short: str,
                   label: Callable[[str], str] = lambda m: str(m).upper()) -> Dict[str, Any]:
    """What a cohort run banks for the cross-group table: each marked model,
    cross-validation first and the test set second.

    `rows` are `ml.unseen_performance.performance_rows`. A test value is None
    (printed "—") until the test set has been opened for that model in this group.
    """
    from ml.unseen_performance import PRIMARY
    primary, _ = PRIMARY[task_type]
    test_key = "RMSE" if task_type == "regression" else "ROC-AUC"
    by = {r["model"]: r for r in rows}
    out: Dict[str, Any] = {"Marked for the paper": ", ".join(label(m) for m in marks) or "none yet"}
    for m in marks:
        out[f"{label(m)} {primary}, {basis_short}"] = (by.get(m) or {}).get("primary")
        res = model_results.get(m) or {}
        test_val = (res.get("metrics") or {}).get(test_key) if _has_test_metrics(res) else None
        out[f"{label(m)} {primary}, test"] = float(test_val) if test_val is not None else None
    return out
