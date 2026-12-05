"""The results half of Train & Compare, top to bottom.

    1. the training run, folded to one line
    2. Performance on unseen data   — cross-validation decides (D5)
    3. Validity                     — a matrix, apart from performance (D6, D12)
    4. Coach summary                — recommends nothing (D13)
    5. Final estimate on the test set — only for marked models, after the
                                        marks are logged (D14, D15)
    6. Per-model details            — collapsed, on the same unseen rows

The page used to name a "Best" model on the TEST set before it showed
cross-validation, put its only validity material per model in tabs computed on
test rows, and advise changing a model after seeing test results. Every number
above section 5 here comes from rows the models did not train on and that are
not the test set; section 5 is the only place a test row is read, and it reads
them only for the models the researcher marked.

`compute_validity` is called by the training loop, which is the only place the
training design matrix exists (Cook's distance and separation need it).
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import streamlit as st

from ml import model_validity as mv
from ml import unseen_performance as up
from utils import paper_marks as pm
from utils.faq_links import render_faq_link

_ICON = {mv.PASS: "✓", mv.WARN: "⚠", mv.NOT_APPLICABLE: "–", mv.NOT_COMPUTED: "?"}
_CELL_STYLE = {
    mv.PASS: "background-color: #e7f6ec; color: #14532d;",
    mv.WARN: "background-color: #fdecc8; color: #7c2d12; font-weight: 600;",
    mv.NOT_APPLICABLE: "background-color: #f1f5f9; color: #64748b;",
    mv.NOT_COMPUTED: "background-color: #fde8e8; color: #7f1d1d; font-style: italic;",
}
_ACCENT = "#667eea"
_MUTED = "#94a3b8"


# ── names ────────────────────────────────────────────────────────────────────

def model_label(key: str, task_type: str = "regression") -> str:
    """The registry's name, without the '(Regression)' tail a table repeats."""
    if key == "glm":
        return "GLM (OLS)" if task_type == "regression" else "GLM (logistic)"
    try:
        from ml.model_registry import get_registry
        spec = get_registry().get(key)
        name = getattr(spec, "name", None) or str(key).upper()
    except Exception:
        name = str(key).upper()
    return re.sub(r"\s*\((Regression|Classification)\)$", "", name)


def _f1_name() -> str:
    from ml.eval import f1_display_name
    return f1_display_name()


#: Shown in place of the binary-only columns for an outcome with three or more
#: classes, where calibration slope and calibration-in-the-large are not
#: defined and labels come from the most probable class, not a 0.5 cut-off.
BINARY_ONLY = ("Calibration slope", "CITL")


def _class_names(classes: Sequence[Any]) -> List[str]:
    """The outcome's own class names for encoded labels (0, 1, 2 -> low, medium, high)."""
    enc = st.session_state.get("target_label_encoder")
    try:
        if enc is not None and hasattr(enc, "inverse_transform"):
            return [str(c) for c in enc.inverse_transform(np.asarray(classes))]
    except Exception:
        pass
    return [str(c) for c in classes]


def n_outcome_classes() -> int:
    """How many classes the outcome has (0 when it is not known)."""
    classes = st.session_state.get("f1_classes")
    return len(classes) if classes else 0


def is_multiclass(task_type: str) -> bool:
    return task_type == "classification" and n_outcome_classes() > 2


def classification_caption(rows_label: str, n_classes: int) -> str:
    """How the classification numbers are read, for two classes or more."""
    if n_classes > 2:
        return (f"With {n_classes} classes, AUC is the average over the classes of each "
                f"class's AUC against all the others, and {_f1_name()} and accuracy give "
                f"each row the class with the highest predicted probability. Calibration "
                f"slope and calibration-in-the-large are defined for a two-class outcome "
                f"only, so they are not shown.")
    from ml.event_class import recorded_event
    event = recorded_event()
    if event:
        return (f"The event is {event}. Calibration slope and calibration-in-the-large "
                f"are read for it on the pooled {rows_label}; {_f1_name()} and accuracy "
                f"count a row as {event} when its predicted probability of {event} is "
                f"at least 0.5.")
    return (f"Calibration slope and calibration-in-the-large are read on the pooled "
            f"{rows_label}; {_f1_name()} and accuracy count a row as positive when its "
            f"predicted probability is at least 0.5.")


# ── validity: computed at training time ─────────────────────────────────────

def compute_validity(model_name: str, results: Dict[str, Any], task_type: str, use_cv: bool,
                     X_train_model: Any, y_train: Any,
                     train_labels: Optional[Sequence[Any]] = None) -> Dict[str, Any]:
    """Every validity check for one freshly trained model, as plain dicts.

    On the out-of-fold rows when cross-validation ran for this model, on the
    validation rows when cross-validation is off (D12). A model that should
    have been cross-validated and was not gets every cell NOT_COMPUTED with the
    reason, rather than a row read on different rows from the others.
    """
    cv = results.get("cv_results") or {}
    if use_cv and not cv.get("oof"):
        why = ("The neural network is not cross-validated: it runs its own "
               "validation loop." if model_name == "nn"
               else "Cross-validation failed for this model, so it has no out-of-fold rows.")
        return {"_rows": "out-of-fold rows",
                **{k: mv._not_computed(k, why, "not cross-validated").to_dict()
                   for k, _ in mv.checks_for(task_type)}}
    basis = (up.Basis(up.CV, "cross-validation", "out-of-fold rows") if use_cv
             else up.Basis(up.VALIDATION, "validation set", "validation rows"))
    y, pred, proba, fid = up.unseen_arrays(results, basis)
    train_m = results.get("train_metrics") or {}
    fm = cv.get("fold_metrics") or {}

    def unseen(metric: str, val_key: str) -> Optional[float]:
        if use_cv:
            vals = np.asarray(fm.get(metric) or [], dtype=float)
            return float(np.mean(vals)) if len(vals) and np.all(np.isfinite(vals)) else None
        v = (results.get("val_metrics") or {}).get(val_key)
        return float(v) if v is not None else None

    X = np.asarray(X_train_model, dtype=float) if X_train_model is not None else None
    if task_type == "regression":
        cells = mv.assess_regression(model_name, y, pred, fid, basis.rows,
                                     train_m.get("R2"), unseen("R2", "R2"),
                                     X, y_train, train_labels)
    else:
        cells = mv.assess_classification(
            model_name, y, proba, fid, basis.rows,
            train_m.get("ROC-AUC"), unseen("AUC", "ROC-AUC"),
            y_train=y_train, n_columns=X.shape[1] if X is not None and X.ndim == 2 else None,
            X_train=X, train_accuracy=train_m.get("Accuracy"),
            unseen_accuracy=unseen("Accuracy", "Accuracy"))
    return {"_rows": basis.rows, **{k: c.to_dict() for k, c in cells.items()}}


def _cells(results: Dict[str, Any], task_type: str) -> Dict[str, Dict[str, Any]]:
    """One model's matrix row, every check present (a missing record says so)."""
    v = results.get("validity") or {}
    out: Dict[str, Dict[str, Any]] = {}
    for key, _ in mv.checks_for(task_type):
        c = v.get(key)
        if not isinstance(c, dict):
            why = (f"The validity checks failed for this model: {v['_error']}" if v.get("_error")
                   else "This model was trained before the validity checks existed; retrain it.")
            c = mv._not_computed(key, why).to_dict()
        out[key] = c
    return out


# ── 1. the run, in one line ──────────────────────────────────────────────────

def _render_run_line(task_type: str, data_config: Any) -> None:
    summary = st.session_state.get("_train_run_summary") or {}
    trained = list((st.session_state.get("trained_models") or {}).keys())
    line = summary.get("line") if set(summary.get("models") or []) == set(trained) else None
    line = line or f"Trained {len(trained)} model{'' if len(trained) == 1 else 's'}."
    # On the run that trained, the folded status box above already says it.
    lead = ("" if st.session_state.pop("_k7_trained_this_run", False)
            else f"✅ <strong>{line}</strong> &nbsp;·&nbsp; ")
    n = {k: (len(st.session_state.get(k)) if st.session_state.get(k) is not None else 0)
         for k in ("X_train", "X_val", "X_test")}
    feats = st.session_state.get("feature_names") or st.session_state.get("selected_features") or []
    n_eng = len(st.session_state.get("engineered_feature_names") or [])
    eng = f" ({n_eng} engineered)" if n_eng else ""
    target = getattr(data_config, "target_col", "") or ""
    st.markdown(
        f"<div class='guidance-card' style='padding:0.6rem 1rem;margin:0.25rem 0 1rem 0;'>"
        f"{lead}{n['X_train']:,} training rows, "
        f"{n['X_val']:,} validation, {n['X_test']:,} test (sealed until you mark models) "
        f"&nbsp;·&nbsp; {len(feats)} predictor{'' if len(feats) == 1 else 's'}{eng} "
        f"&nbsp;·&nbsp; outcome <code>{target}</code> ({task_type})</div>",
        unsafe_allow_html=True)


# ── 2. performance on unseen data ───────────────────────────────────────────

def _rank_labels(order: List[Dict[str, Any]], task_type: str) -> Dict[str, str]:
    primary, _ = up.PRIMARY[task_type]
    out: Dict[str, str] = {}
    rank, prev = 0, None
    for i, r in enumerate(order):
        if r.get("primary") is None:
            out[r["model"]] = "—"
            continue
        shown = up.fmt_metric(primary, r["primary"])
        if shown != prev:
            rank, prev = i + 1, shown
        out[r["model"]] = str(rank)
    return out


def _performance_table(order: List[Dict[str, Any]], task_type: str, basis: up.Basis,
                       best: Sequence[str]) -> pd.DataFrame:
    primary, _ = up.PRIMARY[task_type]
    ranks = _rank_labels(order, task_type)
    head = (f"{primary}, {basis.label}, mean ± SD" if basis.kind == up.CV
            else f"{primary}, {basis.label}")
    rows = []
    any_missing = any(r.get("missing") for r in order)
    for r in order:
        row: Dict[str, Any] = {"Rank": ranks[r["model"]],
                               "Model": model_label(r["model"], task_type)
                               + ("  ★" if r["model"] in best else "")}
        if r.get("primary") is None:
            row[head] = "—"
        elif basis.kind == up.CV:
            row[head] = f"{up.fmt_metric(primary, r['primary'])} ± {up.fmt_metric(primary, r['sd'])}"
        else:
            row[head] = up.fmt_metric(primary, r["primary"])
        if basis.kind == up.CV:
            row["Fold range"] = (f"{up.fmt_metric(primary, r['fold_min'])} – "
                                 f"{up.fmt_metric(primary, r['fold_max'])}"
                                 if r.get("fold_min") is not None else "—")
        for m in up.SECONDARY[task_type]:
            if m in BINARY_ONLY and is_multiclass(task_type):
                continue
            # The 0.5 threshold of F1 and accuracy is stated in the caption
            # under the table, which keeps the headers short enough to read.
            row[up.metric_label(m, _f1_name())] = up.fmt_metric(m, (r.get("secondary") or {}).get(m))
        if any_missing:
            row["Note"] = r.get("missing") or ""
        rows.append(row)
    return pd.DataFrame(rows)


def _fold_figure(order: List[Dict[str, Any]], task_type: str, basis: up.Basis,
                 best: Sequence[str]):
    import plotly.graph_objects as go
    primary, higher = up.PRIMARY[task_type]
    fig = go.Figure()
    for r in order:
        vals = r.get("fold_values")
        if not vals:
            continue
        color = _ACCENT if r["model"] in best else _MUTED
        fig.add_trace(go.Box(y=vals, name=model_label(r["model"], task_type), boxpoints="all",
                             jitter=0.35, pointpos=0, marker=dict(color=color, size=6),
                             line=dict(color=color), fillcolor="rgba(102,126,234,0.10)"
                             if r["model"] in best else "rgba(148,163,184,0.10)",
                             showlegend=False))
    fig.update_layout(template="plotly_white", height=330, margin=dict(l=10, r=10, t=40, b=10),
                      title=dict(text=f"{primary} in each of the {basis.n_folds} folds"
                                      f" ({'higher' if higher else 'lower'} is better)",
                                 font=dict(size=14)),
                      yaxis_title=primary)
    return fig


def _differences_table(order: List[Dict[str, Any]], task_type: str, best: str) -> pd.DataFrame:
    primary, higher = up.PRIMARY[task_type]
    diffs = up.differences_from_best(order, task_type, best)
    rows = []
    for r in order:
        d = diffs.get(r["model"])
        if not d:
            continue
        sign = lambda v: f"{v:+.3f}" if abs(v) < 10 else f"{v:+.2f}"
        rows.append({"Model": model_label(r["model"], task_type),
                     f"Mean Δ {primary}": sign(d["mean"]),
                     "Range of Δ": f"{sign(d['min'])} to {sign(d['max'])}",
                     "Best is better in": f"{d['best_better']} of {d['n_folds']} folds"})
    return pd.DataFrame(rows)


def _render_performance(mr: Dict[str, Any], task_type: str, basis: up.Basis,
                        order: List[Dict[str, Any]], best: Sequence[str]) -> None:
    from utils.table_export import table
    from utils.theme import render_guidance
    primary, higher = up.PRIMARY[task_type]
    n_train = len(st.session_state.get("X_train")) if st.session_state.get("X_train") is not None else 0
    if basis.kind == up.CV:
        from ml.eval import cv_metric_definition
        st.caption(
            f"Each model is scored on rows it did not train on: {basis.label} of the "
            f"{n_train:,} training rows, with preprocessing refit inside every fold. "
            f"{primary} ranks the models ({'higher' if higher else 'lower'} is better). "
            f"The {primary} shown is {cv_metric_definition(primary)}; ± is the sample SD "
            f"across folds. The test set is not used here.")
    else:
        tuned = (" The same rows chose the tuned hyperparameters, so these scores lean "
                 "optimistic for the tuned models." if basis.tuned_on_rows else "")
        st.caption(
            f"Cross-validation is off, so the {basis.label} decides: each model is scored "
            f"once on those rows. {primary} ranks the models "
            f"({'higher' if higher else 'lower'} is better). The test set is not used here.{tuned}")

    # A static table, so the headers wrap: with the calibration pair and the
    # positive-class F1 beside AUC, an interactive grid pushed the last
    # columns behind a horizontal scroll. The rank is the index.
    perf = _performance_table(order, task_type, basis, best)
    st.table(perf.set_index("Rank"))
    st.download_button("📋 Download as TSV (opens in Excel)",
                       perf.to_csv(sep="\t", index=False).encode("utf-8"),
                       file_name="performance_on_unseen_rows.tsv", mime="text/tab-separated-values",
                       key="perf_unseen_tsv")
    if task_type == "classification":
        st.caption(classification_caption(basis.rows, n_outcome_classes()))

    from ml.model_coach import compose_coach_summary
    best_line = dict(compose_coach_summary(task_type, basis.label, order, best, {}, {},
                                           label=lambda m: model_label(m, task_type))).get("best")
    if best_line:
        render_guidance(best_line, icon="🏁")

    for name, res in mr.items():
        fail = (res.get("cv_results") or {}).get("fold_failures")
        if fail:
            from ml.eval import describe_fold_failures
            st.warning("⚠️ " + describe_fold_failures(model_label(name, task_type), fail))

    # A model whose fit is not a usable maximum-likelihood fit (the
    # unpenalized logistic GLM under separation or non-convergence) says so
    # here, beside its performance, on every rerun (`models.glm`).
    for name, res in mr.items():
        for msg in (res.get("fit_warnings") or []):
            st.warning(f"⚠️ {model_label(name, task_type)}: {msg}")

    if basis.kind == up.CV and any(r.get("fold_values") for r in order):
        left, right = st.columns([1, 1])
        with left:
            st.plotly_chart(_fold_figure(order, task_type, basis, best), width="stretch",
                            key="perf_fold_box")
        with right:
            if len(best) == 1:
                st.markdown(f"**Fold by fold against {model_label(best[0], task_type)}**")
                dt = _differences_table(order, task_type, best[0])
                if len(dt):
                    st.dataframe(dt, hide_index=True, width="stretch")
                st.caption(
                    "Δ = model − best on the same fold. No p-value is given: the folds share "
                    "most of their training rows, so a paired test on them gives p-values "
                    "that are too small (Nadeau & Bengio, 2003). Read the spread of Δ beside "
                    "its mean.")
            elif len(best) > 1:
                st.caption("The leaders tie at the precision shown, so there is no single "
                           "model to measure the others against.")
    elif basis.kind == up.VALIDATION:
        scored = [r for r in order if r.get("primary") is not None]
        if len(scored) >= 2 and len(best) == 1:
            a, b = scored[0], scored[1]
            ra, rb = mr[a["model"]], mr[b["model"]]
            if task_type == "regression":
                pa, pb = ra.get("y_val_pred"), rb.get("y_val_pred")
            else:
                pa, pb = ra.get("y_val_proba"), rb.get("y_val_proba")
            gi = (up.validation_gap_interval(ra.get("y_val"), pa, pb, task_type)
                  if pa is not None and pb is not None else None)
            if gi:
                word = "lower" if not higher else "higher"
                gap = gi["gap"] if not higher else -gi["gap"]
                lo, hi = sorted([gi["lower"], gi["upper"]] if not higher
                                else [-gi["upper"], -gi["lower"]])
                st.markdown(
                    f"**{model_label(a['model'], task_type)}**'s {primary} is "
                    f"{up.fmt_metric(primary, abs(gap))} {word} than "
                    f"{model_label(b['model'], task_type)}'s on the {basis.label} "
                    f"(95% bootstrap interval of the gap {lo:+.3f} to {hi:+.3f}, "
                    f"{gi['n_resamples']:,} resamples of those rows).")
                st.caption("The interval shows how much the gap moves with the validation rows "
                           "drawn. It is shown only when cross-validation is off, because folds "
                           "would show the same thing more directly.")


# ── 3. validity ──────────────────────────────────────────────────────────────

def _matrix_frames(order: List[Dict[str, Any]], mr: Dict[str, Any], task_type: str
                   ) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    checks = mv.checks_for(task_type)
    keys = [r["model"] for r in order]
    text, status = {}, {}
    for key, title in checks:
        col_t, col_s = [], []
        for m in keys:
            c = _cells(mr[m], task_type)[key]
            col_t.append(f"{_ICON.get(c['status'], '?')} {c['cell']}")
            col_s.append(c["status"])
        text[title], status[title] = col_t, col_s
    idx = [model_label(m, task_type) for m in keys]
    return pd.DataFrame(text, index=idx), pd.DataFrame(status, index=idx), keys


#: The model names in the validity matrix: a column of their own in body text,
#: not the grid's index, which renders in the header's muted gray.
MODEL_COLUMN = "Model"
_MODEL_CELL_STYLE = "color: #0f172a; font-weight: 600; background-color: #ffffff;"


def _matrix_styler(text: pd.DataFrame, status: pd.DataFrame):
    """The matrix as shown: the model name first, then one colored cell per check."""
    shown = text.copy()
    shown.insert(0, MODEL_COLUMN, list(text.index))
    shown.index = range(len(shown))
    styles = status.map(lambda s: _CELL_STYLE.get(s, ""))
    styles.insert(0, MODEL_COLUMN, _MODEL_CELL_STYLE)
    styles.index = shown.index
    return shown.style.apply(lambda _: styles, axis=None)


def _selected_cell(event: Any) -> Optional[Tuple[int, str]]:
    try:
        sel = event.selection if hasattr(event, "selection") else event.get("selection", {})
        cells = sel.get("cells") if isinstance(sel, dict) else getattr(sel, "cells", None)
    except Exception:
        return None
    if not cells:
        return None
    c = cells[0]
    if isinstance(c, dict):
        return int(c.get("row")), str(c.get("column"))
    return int(c[0]), str(c[1])


def _sample(n: int, k: int = 2500) -> np.ndarray:
    if n <= k:
        return np.arange(n)
    return np.sort(np.random.default_rng(0).choice(n, size=k, replace=False))


def _check_figure(key: str, c: Dict[str, Any], label: str):
    import plotly.graph_objects as go
    p = c.get("plot") or {}
    fig = None
    if key == "pattern" and "fitted" in p:
        f, r = np.asarray(p["fitted"]), np.asarray(p["residual"])
        i = _sample(len(f))
        fig = go.Figure([go.Scattergl(x=f[i], y=r[i], mode="markers", name="rows",
                                      marker=dict(color=_MUTED, size=4, opacity=0.6)),
                         go.Scatter(x=p["curve_x"], y=p["curve_y"], mode="lines",
                                    name="cubic in the prediction",
                                    line=dict(color="#dc2626", width=3))])
        fig.add_hline(y=0, line_dash="dash", line_color="#475569")
        fig.update_layout(xaxis_title="Predicted value", yaxis_title="Residual (actual − predicted)")
    elif key == "spread" and "fitted" in p:
        f, a = np.asarray(p["fitted"]), np.asarray(p["abs_residual"])
        i = _sample(len(f))
        order = np.argsort(f)
        bins = np.array_split(order, min(12, max(2, len(f) // 30)))
        fig = go.Figure([go.Scattergl(x=f[i], y=a[i], mode="markers", name="rows",
                                      marker=dict(color=_MUTED, size=4, opacity=0.6)),
                         go.Scatter(x=[float(f[b].mean()) for b in bins],
                                    y=[float(a[b].mean()) for b in bins], mode="lines+markers",
                                    name="mean |residual| by predicted range",
                                    line=dict(color="#dc2626", width=3))])
        fig.update_layout(xaxis_title="Predicted value", yaxis_title="|Residual|")
    elif key == "qq" and "theoretical" in p:
        t, s = np.asarray(p["theoretical"]), np.asarray(p["sample"])
        i = _sample(len(t))
        lim = [float(min(t.min(), s.min())), float(max(t.max(), s.max()))]
        fig = go.Figure([go.Scattergl(x=t[i], y=s[i], mode="markers", name="residuals",
                                      marker=dict(color=_ACCENT, size=4)),
                         go.Scatter(x=lim, y=lim, mode="lines", name="normal",
                                    line=dict(color="#475569", dash="dash"))])
        fig.update_layout(xaxis_title="Normal quantile", yaxis_title="Standardized residual")
    elif key == "influence" and "cook" in p:
        d = np.asarray(p["cook"], dtype=float)
        d = np.where(np.isfinite(d), d, np.nan)
        lab = [str(x) for x in p.get("labels", range(len(d)))]
        i = _sample(len(d), 4000)
        top = np.argsort(np.nan_to_num(d, nan=-1))[-3:]
        i = np.union1d(i, top)
        fig = go.Figure([go.Scattergl(x=i, y=d[i], mode="markers", name="training rows",
                                      text=[lab[j] for j in i],
                                      hovertemplate="row %{text}<br>Cook's D %{y:.3f}<extra></extra>",
                                      marker=dict(color=_MUTED, size=5))])
        fig.add_hline(y=p["cut"], line_dash="dash", line_color="#dc2626",
                      annotation_text=f"median of F = {p['cut']:.2f}")
        fig.update_layout(xaxis_title="Training row (position)", yaxis_title="Cook's distance")
    elif key == "overfit" and "train" in p:
        fig = go.Figure([go.Bar(x=[p["train"], p["unseen"]],
                                y=["training rows", p.get("unseen_label", "unseen rows")],
                                orientation="h", marker_color=[_MUTED, _ACCENT],
                                text=[f"{p['train']:.3f}", f"{p['unseen']:.3f}"],
                                textposition="auto")])
        fig.update_layout(xaxis_title=p.get("metric", ""), height=220)
    elif key == "stability" and "fold_scores" in p:
        s = np.asarray(p["fold_scores"])
        m, e = p["pooled_mean"], p["expected_sd"]
        fig = go.Figure([go.Scatter(x=[f"fold {k}" for k in p["folds"]], y=s,
                                    mode="markers+lines", marker=dict(color=_ACCENT, size=10),
                                    line=dict(color=_ACCENT, width=1), name="fold score")])
        fig.add_hrect(y0=m - 2 * e, y1=m + 2 * e, fillcolor="rgba(148,163,184,0.25)",
                      line_width=0, annotation_text="range expected by chance (±2 SD)",
                      annotation_position="top left")
        fig.update_layout(yaxis_title=p.get("metric", ""), showlegend=False)
    elif key in ("cal_slope", "citl") and "mean_predicted" in p:
        mp, ob = p["mean_predicted"], p["observed"]
        grid = np.linspace(0.005, 0.995, 100)
        traces = [go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="perfect",
                             line=dict(color="#475569", dash="dash")),
                  go.Scatter(x=mp, y=ob, mode="markers+lines", name="observed by tenth of risk",
                             marker=dict(color=_ACCENT, size=9), line=dict(color=_ACCENT))]
        if p.get("slope") is not None and p.get("joint_intercept") is not None:
            lg = np.log(grid / (1 - grid))
            traces.append(go.Scatter(x=grid, y=1 / (1 + np.exp(-(p["joint_intercept"] + p["slope"] * lg))),
                                     mode="lines", name="logistic recalibration",
                                     line=dict(color="#dc2626", width=2)))
        fig = go.Figure(traces)
        fig.update_layout(xaxis_title="Predicted risk", yaxis_title="Observed event rate",
                          xaxis_range=[0, 1], yaxis_range=[0, 1])
    if fig is not None:
        # No figure title: the panel beside the plot already names the model
        # and the check, and a title competed with the legend for the top edge.
        fig.update_layout(template="plotly_white", margin=dict(l=10, r=10, t=30, b=10),
                          height=fig.layout.height or 320,
                          legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0,
                                      font=dict(size=11)))
    return fig


def _render_validity(mr: Dict[str, Any], task_type: str, basis: up.Basis,
                     order: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    checks = mv.checks_for(task_type)
    titles = dict(checks)
    st.caption(
        f"Whether each model behaves the way its numbers assume, kept apart from how well it "
        f"predicts. Read on the same {basis.rows} as the table above; Cook's distance, events "
        f"per parameter and separation read the training rows the model was fitted on. The "
        f"test set is not used. Select a cell to see its plot.")
    text, status, keys = _matrix_frames(order, mr, task_type)
    styler = _matrix_styler(text, status)
    event = st.dataframe(styler, width="stretch", on_select="rerun", hide_index=True,
                         selection_mode="single-cell", key="validity_matrix",
                         height=min(35 * (len(keys) + 1) + 3, 460))
    st.caption("✓ pass  ·  ⚠ warn  ·  – does not apply to this kind of model  ·  "
               "? could not be computed (the cell says why)")

    picked = _selected_cell(event)
    if picked is not None and picked[1] == MODEL_COLUMN and 0 <= picked[0] < len(keys):
        # A model's name: show its first warning, else its first check.
        cells = _cells(mr[keys[picked[0]]], task_type)
        first = next((t for k, t in checks if cells[k]["status"] == mv.WARN), checks[0][1])
        picked = (picked[0], first)
    if picked is None:
        warn = [(i, t) for i, m in enumerate(keys) for k, t in checks
                if _cells(mr[m], task_type)[k]["status"] == mv.WARN]
        picked = warn[0] if warn else ((0, checks[0][1]) if keys else None)
        hint = "Showing the first warning. " if warn else ""
    else:
        hint = ""
    if picked is not None and 0 <= picked[0] < len(keys) and picked[1] in status.columns:
        m = keys[picked[0]]
        key = next(k for k, t in checks if t == picked[1])
        c = _cells(mr[m], task_type)[key]
        badge_color = {mv.PASS: "#15803d", mv.WARN: "#b45309", mv.NOT_APPLICABLE: "#64748b",
                        mv.NOT_COMPUTED: "#b91c1c"}.get(c["status"], "#64748b")
        left, right = st.columns([2, 3])
        with left:
            st.markdown(
                f"<div style='margin-top:0.4rem'><span style='font-size:1.05rem;font-weight:600'>"
                f"{model_label(m, task_type)} · {titles[key]}</span>&nbsp;&nbsp;"
                f"<span style='background:{badge_color};color:white;border-radius:10px;"
                f"padding:2px 10px;font-size:0.78rem;font-weight:600'>{c['status']}</span></div>",
                unsafe_allow_html=True)
            st.markdown(c["reason"])
            if key in mv.INFERENCE_ONLY_CHECKS:
                st.caption("This check bears on inference about the coefficients (their "
                           "confidence intervals and p-values) only, not on how well the "
                           "model predicts.")
            if key in mv.TRAINING_ROW_CHECKS:
                st.caption("Read on the training rows the model was fitted on.")
            if hint:
                st.caption(hint + "Select another cell in the matrix to change it.")
        with right:
            fig = _check_figure(key, c, f"{model_label(m, task_type)} — {titles[key]}")
            if fig is not None:
                st.plotly_chart(fig, width="stretch", key="validity_cell_plot")
            elif c["status"] in (mv.PASS, mv.WARN):
                st.caption("This check is a count, so there is no plot; the sentence on the "
                           "left is the whole result.")
    return {m: _cells(mr[m], task_type) for m in keys}


# ── 4. coach summary ─────────────────────────────────────────────────────────

def coach_items(items: Sequence[Tuple[str, str]]) -> List[Tuple[str, str]]:
    """The coach summary as the page shows it: without the performance line,
    which the performance section already shows once."""
    return [(k, t) for k, t in items if k != "best"]


def _render_coach(task_type: str, basis: up.Basis, order: List[Dict[str, Any]],
                  best: Sequence[str], matrix: Dict[str, Dict[str, Any]], test_open: bool) -> None:
    from ml.model_coach import compose_coach_summary
    from utils.theme import render_guidance
    icons = {"best": "🏁", "clean": "🧪", "tradeoff": "⚖️", "overfit": "📈", "info": "ℹ️"}
    items = compose_coach_summary(task_type, basis.label, order, best, matrix,
                                  dict(mv.checks_for(task_type)),
                                  label=lambda m: model_label(m, task_type), test_open=test_open)
    # The performance verdict ("first on unseen rows") is shown once, under
    # the performance table; the coach does not repeat it (decision D13).
    for kind, text in coach_items(items):
        render_guidance(text, icon=icons.get(kind, "💡"))

    try:
        from utils.insight_ledger import get_ledger
        ledger = get_ledger()
        notes = [ledger.get(i) for i in ("train_low_performance", "train_cv_variance",
                                         "train_accuracy_below_nir")]
        notes = [n for n in notes if n is not None and not n.resolved]
    except Exception:
        notes = []
    if notes:
        with st.expander(f"Other notes from the coach ({len(notes)})", expanded=False):
            for n in notes:
                st.markdown(f"**{n.finding}**  \n{n.recommended_action}")
    st.caption("The coach states what the two sections above show and makes no choice for "
               "you. Which models go in the paper is yours to mark below.")


# ── 5. the test set ──────────────────────────────────────────────────────────

_MARK_WIDGET = "paper_marks_widget"
_MARK_SEED = "_paper_marks_seeded_for"


def _seed_marks(options: List[str]) -> str:
    """Seed the marking widget once per group and training run. Returns where from."""
    from utils.cohorts import active_cohort, branch_key
    mr = st.session_state.get("model_results") or {}
    seed_for = (branch_key(active_cohort()), tuple(sorted(mr)),
                (st.session_state.get("_train_run_summary") or {}).get("line", ""))
    opened = pm.opened_models(mr)
    carried, group = pm.carried_marks(options)
    # Streamlit drops the box's value after a run on another page, so a return
    # to this page seeds it again rather than showing no marks.
    if st.session_state.get(_MARK_SEED) != seed_for or _MARK_WIDGET not in st.session_state:
        st.session_state[_MARK_SEED] = seed_for
        st.session_state[_MARK_WIDGET] = opened or carried
    current = st.session_state.get(_MARK_WIDGET) or []
    st.session_state[_MARK_WIDGET] = [m for m in current if m in options]
    here = " = ".join(map(str, branch_key(active_cohort()))) if active_cohort() else ""
    return group if (carried and not opened and group and group != here) else ""


def _after_opening(mr: Dict[str, Any], task_type: str, basis: up.Basis) -> None:
    """Intervals, baselines, calibration and the test-stage coach, for opened models only."""
    from ml.bootstrap import bootstrap_all_classification_metrics, bootstrap_all_regression_metrics
    opened = pm.opened_models(mr)
    boots = {}
    for m in opened:
        r = mr[m]
        yt, yp = np.asarray(r["y_test"]), np.asarray(r["y_test_pred"])
        try:
            if task_type == "regression":
                ok = np.isfinite(yt.astype(float)) & np.isfinite(yp.astype(float))
                if ok.sum() >= 10:
                    boots[m] = bootstrap_all_regression_metrics(yt[ok], yp[ok], n_resamples=1000)
            else:
                pr = r.get("y_test_proba")
                pos = (np.asarray(pr)[:, 1] if pr is not None and np.asarray(pr).ndim == 2
                       and np.asarray(pr).shape[1] == 2 else None)
                boots[m] = bootstrap_all_classification_metrics(yt, yp, y_proba=pos, n_resamples=1000)
        except Exception:
            continue
    st.session_state["bootstrap_results"] = boots

    # BASELINE MODEL COMPARISON. The baselines get their OWN preprocessing
    # (MODELS-009), never a trained model's pipeline, and only now: they are
    # scored on the test rows, which are read after the marks are logged.
    if st.session_state.get("baseline_results") is None:
        try:
            from ml.baseline_models import prepare_baseline_matrices, train_baseline_models
            X_tr, X_te = st.session_state.get("X_train"), st.session_state.get("X_test")
            y_tr = st.session_state.get("y_train_original")
            y_tr = st.session_state.get("y_train") if y_tr is None else y_tr
            y_te = st.session_state.get("y_test_original")
            y_te = st.session_state.get("y_test") if y_te is None else y_te
            Xt, Xs, prep = prepare_baseline_matrices(X_tr, X_te)
            st.session_state["baseline_results"] = train_baseline_models(
                Xt, np.array(y_tr), Xs, np.array(y_te), task_type=task_type,
                preprocessing_description=prep)
        except Exception as exc:
            st.session_state["_baseline_error"] = str(exc)

    # CALIBRATION ANALYSIS, on the test rows, for the opened models only.
    cal = {}
    for m in opened:
        r = mr[m]
        try:
            if task_type == "regression":
                from ml.calibration import calibration_regression
                cal[m] = calibration_regression(np.asarray(r["y_test"], float),
                                                np.asarray(r["y_test_pred"], float),
                                                model_name=model_label(m, task_type))
            else:
                pr = r.get("y_test_proba")
                if pr is not None and np.asarray(pr).ndim == 2 and np.asarray(pr).shape[1] == 2:
                    from ml.calibration import calibration_classification
                    yt = np.asarray(r["y_test"])
                    yb = (yt == np.unique(yt)[-1]).astype(float)
                    cal[m] = calibration_classification(yb, np.asarray(pr)[:, 1],
                                                        model_name=model_label(m, task_type))
        except Exception:
            continue
    if cal:
        st.session_state["calibration_results"] = cal

    try:
        from ml.model_coach import run_post_training_diagnostics
        from utils.insight_ledger import Insight, get_ledger
        ledger = get_ledger()
        for d in run_post_training_diagnostics(pm.opened_results(mr), task_type,
                                               bootstrap_results=boots, basis="test set",
                                               stage="test"):
            ledger.upsert(Insight(
                id=d["id"], source_page="06_Train_and_Compare", category="model_selection",
                severity=d["severity"], finding=d["finding"], implication=d["implication"],
                recommended_action=d["recommended_action"],
                manuscript_text=d.get("manuscript_text", ""),
                relevant_pages=["06_Train_and_Compare", "10_Report_Export"],
                tripod_keys=["model_building"], model_scope=d.get("model_scope", []),
                metadata=d.get("metadata", {})))
    except Exception:
        # Shown and logged with its traceback, not swallowed: a silent failure
        # here reads as a coach with nothing to say about the test set.
        import logging
        from utils.coaching_ui import report_coach_failure
        report_coach_failure("The coach's notes on the test set could not be computed.",
                             logging.getLogger(__name__))


def _ci(boot: Dict[str, Any], key: str, value: Optional[float], metric: str) -> str:
    shown = up.fmt_metric(metric, value)
    b = (boot or {}).get(key)
    if b is None or shown == "—":
        return shown
    try:
        return f"{shown} [{up.fmt_metric(metric, b.ci_lower)}, {up.fmt_metric(metric, b.ci_upper)}]"
    except Exception:
        return shown


def _test_table(mr: Dict[str, Any], opened: List[str], task_type: str) -> pd.DataFrame:
    boots = st.session_state.get("bootstrap_results") or {}
    rows = []
    for m in opened:
        met, b = mr[m].get("metrics") or {}, boots.get(m) or {}
        row: Dict[str, Any] = {"Model": model_label(m, task_type)}
        if task_type == "regression":
            row["RMSE [95% CI]"] = _ci(b, "RMSE", met.get("RMSE"), "RMSE")
            row["MAE [95% CI]"] = _ci(b, "MAE", met.get("MAE"), "MAE")
            row["R² [95% CI]"] = _ci(b, "R2", met.get("R2"), "R2")
        elif is_multiclass(task_type):
            # No calibration pair and no 0.5 cut-off with three or more
            # classes (`classification_caption`); the AUC has no interval.
            row["AUC"] = up.fmt_metric("AUC", met.get("ROC-AUC"))
            row[f"{_f1_name()} [95% CI]"] = _ci(b, "F1", met.get("F1"), "F1")
            row["Accuracy [95% CI]"] = _ci(b, "Accuracy", met.get("Accuracy"), "Accuracy")
        else:
            row["AUC [95% CI]"] = _ci(b, "AUC", met.get("ROC-AUC"), "AUC")
            fit = {"slope": None, "citl": None}
            pr = mr[m].get("y_test_proba")
            if pr is not None:
                yb, pb, why = mv._binary_or_reason(mr[m]["y_test"], pr)
                if not why:
                    fit = mv.calibration_fit(yb, pb)
            row["Calibration slope"] = up.fmt_metric("Calibration slope", fit.get("slope"))
            # It changes sign when the other class is the event, so it names it.
            from ml.event_class import with_event as _with_event
            row[_with_event("Calibration-in-the-large")] = up.fmt_metric("CITL", fit.get("citl"))
            row[f"{_f1_name()} at 0.5 [95% CI]"] = _ci(b, "F1", met.get("F1"), "F1")
            row["Accuracy at 0.5 [95% CI]"] = _ci(b, "Accuracy", met.get("Accuracy"), "Accuracy")
        scoring = mr[m].get("test_scoring")
        if scoring:
            row["Rows scored"] = f"{scoring['n_scored']} of {scoring['n_pairs']}"
        rows.append(row)
    return pd.DataFrame(rows)


def _render_test_set(mr: Dict[str, Any], task_type: str, basis: up.Basis,
                     order: List[Dict[str, Any]]) -> None:
    from utils.table_export import table
    trained = st.session_state.get("trained_models") or {}
    X_test = st.session_state.get("X_test")
    n_test = len(X_test) if X_test is not None else 0
    options = [r["model"] for r in order if r["model"] in trained]
    opened = pm.opened_models(mr)
    carried_from = _seed_marks(options)

    if not opened:
        st.markdown(pm.sealed_note(mr, n_test, label=lambda m: model_label(m, task_type)))
    if carried_from:
        st.info(f"🔁 The marks are carried from the **{carried_from}** run. Change them here "
                f"before opening if this group's results call for it; the log records either way.")
    left, right = st.columns([3, 2])
    with left:
        picked = st.multiselect("Models to report in the paper", options, key=_MARK_WIDGET,
                                format_func=lambda m: model_label(m, task_type),
                                placeholder="Choose one or more models")
    new = [m for m in picked if m not in opened]
    with right:
        st.markdown("<div style='height:1.7rem'></div>", unsafe_allow_html=True)
        if not opened:
            label = "Record the marks and open the test set"
        elif new:
            label = f"Record and open the test set for {len(new)} more model{'' if len(new) == 1 else 's'}"
        else:
            label = "Opened for the marked models"
        go_open = st.button(label, type="primary" if new else "secondary", disabled=not new,
                            key="open_test_set_btn", width="stretch")
    if opened and new:
        st.warning(f"Opening the test set again scores the same sealed rows a second time. "
                   f"It is counted on the lockbox chip and recorded in the decision log.")
    if go_open and new:
        out = pm.open_test_set(
            picked, mr, trained, st.session_state.get("fitted_preprocessing_pipelines") or {},
            X_test, st.session_state.get("y_test"), task_type,
            basis_label=basis.label, y_test_original=st.session_state.get("y_test_original"),
            target_transformer=st.session_state.get("target_transformer"),
            classes=st.session_state.get("f1_classes"),
            label=lambda m: model_label(m, task_type), carried_from=carried_from)
        for m, err in out["errors"].items():
            st.error(f"{model_label(m, task_type)} could not be scored on the test set: {err}")
        if out["opened"]:
            with st.spinner("Computing intervals, baselines and calibration for the marked models…"):
                _after_opening(mr, task_type, basis)
            pm.record_opening_in_provenance(mr, basis.label, task_type, basis)
            st.rerun()

    if not opened:
        return
    stamp = (mr[opened[0]].get("test_opened") or {}).get("at", "")
    names = ", ".join(f"**{model_label(m, task_type)}**" for m in opened)
    st.success(f"Test set opened for {names}{f' ({stamp.replace(chr(84), chr(32))})' if stamp else ''}. "
               f"The decision log records the marks first, then the opening. Models not marked "
               f"were not scored on these rows.")
    st.caption(f"Data scope: computed on the held-out test set (n={n_test:,}) for the marked "
               f"models only; nothing above this section used it. Intervals are 95% BCa "
               f"bootstrap intervals over 1,000 resamples of those rows.")
    render_faq_link("bootstrap-bca-intervals")
    table(_test_table(mr, opened, task_type), key="test_metrics_marked")
    if is_multiclass(task_type):
        st.caption(classification_caption("test rows", n_outcome_classes())
                   + " The AUC has no bootstrap interval here.")

    bl = st.session_state.get("baseline_results")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Against trivial baselines** (same test rows)")
        if bl:
            primary = "RMSE" if task_type == "regression" else "AUC"
            # Plain names: "Logistic Regression" here is the baseline's own
            # model, not the researcher's, and must not read as the same thing.
            plain = {"Mean": "Predict the mean", "Majority Class": "Predict the majority class",
                     "Linear Regression": "Plain linear regression",
                     "Logistic Regression": "Plain logistic regression"}
            rows = []
            for bname, bres in bl.items():
                met = bres.get("metrics") or {}
                short = bname.replace("Baseline: ", "")
                rows.append({"Baseline": plain.get(short, short),
                             **{up.metric_label(k, _f1_name()): up.fmt_metric(k, v)
                                for k, v in met.items()
                                if k in ("RMSE", "MAE", "R2", "AUC", "ROC-AUC", "Accuracy", "F1")}})
            st.dataframe(pd.DataFrame(rows).fillna("—"), hide_index=True, width="stretch")
            prep = next((b.get("preprocessing") for b in bl.values() if b.get("preprocessing")), "")
            if prep:
                st.caption(f"Baseline features: {prep} — the baselines' own preprocessing.")
        else:
            st.caption("Baselines could not be computed: "
                       + (st.session_state.get("_baseline_error") or "no baseline result."))
    with c2:
        from ml.event_class import with_event as _with_event
        st.markdown(f"**{_with_event('Calibration on the test set') if task_type != 'regression' else 'Calibration on the test set'}**")
        render_faq_link("regression-calibration" if task_type == "regression"
                        else "calibration-curve-brier-ece")
        cal = st.session_state.get("calibration_results") or {}
        if task_type == "regression":
            rows = [{"Model": model_label(m, task_type),
                     "Slope": f"{c.calibration_slope:.3f}",
                     "Calibration-in-the-large": f"{c.calibration_intercept:.3f}"}
                    for m, c in cal.items() if m in opened]
            if rows:
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            st.caption("Calibration-in-the-large is the mean of observed minus predicted: it "
                       "measures systematic over/under-prediction (above 0 = the model "
                       "under-predicts on average). The calibration slope is the slope of "
                       "observed on predicted: slope 1 and calibration-in-the-large 0 are "
                       "perfect; a slope below 1 means the predictions are too spread out.")
        else:
            shown = [m for m in opened if m in cal]
            if shown:
                from ml.calibration import plot_calibration_curve
                pick = shown[0] if len(shown) == 1 else st.selectbox(
                    "Model", shown, format_func=lambda m: model_label(m, task_type),
                    key="test_cal_model")
                fig = plot_calibration_curve(cal[pick])
                fig.update_layout(height=300, margin=dict(l=10, r=10, t=40, b=10))
                st.plotly_chart(fig, width="stretch", key="test_cal_plot")
                st.caption(f"Brier score {cal[pick].brier_score:.4f}; slope and "
                           f"calibration-in-the-large are in the table above.")
            elif is_multiclass(task_type):
                st.caption(f"The outcome has {n_outcome_classes()} classes. The calibration "
                           f"curve is drawn for a two-class outcome only.")
            else:
                st.caption("No marked model gives probabilities, so there is no calibration "
                           "curve.")


# ── 6. per-model details ─────────────────────────────────────────────────────

def _render_details(mr: Dict[str, Any], task_type: str, basis: up.Basis, data_config: Any) -> None:
    import plotly.express as px
    import plotly.graph_objects as go
    try:
        from visualizations import plot_predictions_vs_actual, plot_residuals, plot_training_history
    except ImportError:                                       # pragma: no cover
        plot_predictions_vs_actual = plot_residuals = plot_training_history = None
    from utils.llm_ui import build_llm_context, gather_session_context, render_interpretation_with_llm_button
    from utils.insight_ledger import MODEL_TO_FAMILY

    names = list((st.session_state.get("trained_models") or {}).keys())
    st.caption(f"Plots use the {basis.rows} ({basis.label}), the rows the validity matrix "
               f"reads. The test set appears only in the section above.")
    if task_type == "regression":
        render_faq_link("residual-summaries")
    tabs = st.tabs([model_label(n, task_type) for n in names])
    fn_by_model = st.session_state.get("feature_names_by_model", {})
    bg = gather_session_context()
    bg_rest = {k: v for k, v in bg.items() if k not in ("feature_names", "sample_size", "task_type")}
    for tab, name in zip(tabs, names):
        with tab:
            res = mr[name]
            y, pred, proba, _ = up.unseen_arrays(res, basis)
            feats = fn_by_model.get(name) or (st.session_state.get("selected_features") or [])
            fam = MODEL_TO_FAMILY.get(name, "")
            n_rows = len(y) if y is not None else 0
            prep = (st.session_state.get("fitted_preprocessing_pipelines") or {}).get(name)
            if prep is not None:
                from ml.pipeline import get_pipeline_recipe
                # The row filter is part of the recipe, and it is not on the
                # fitted object: without the mode the recipe drops the "rows
                # filtered" line the export keeps.
                _recipe_cfg = ((st.session_state.get("preprocessing_config_by_model") or {}).get(name)
                               or st.session_state.get("preprocessing_config") or {})
                st.markdown("**Preprocessing used**")
                st.code(get_pipeline_recipe(prep, plausibility_mode=_recipe_cfg.get("plausibility_mode")),
                        language=None)
            if name == "nn" and (res.get("history") or {}).get("train_loss") and plot_training_history:
                st.markdown("**Learning curves**")
                st.plotly_chart(plot_training_history(res["history"]), width="stretch",
                                key=f"diag_lc_{name}")
            if y is None:
                st.info(f"No predictions on the {basis.rows} for this model.")
                continue
            if task_type == "regression":
                c1, c2 = st.columns(2)
                compact = dict(height=340, margin=dict(l=10, r=10, t=30, b=10),
                               legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
                with c1:
                    st.markdown("**Predicted vs actual**")
                    if plot_predictions_vs_actual:
                        st.plotly_chart(plot_predictions_vs_actual(y, pred, title="")
                                        .update_layout(**compact),
                                        width="stretch", key=f"diag_pva_{name}")
                with c2:
                    st.markdown("**Residuals vs predicted**")
                    if plot_residuals:
                        st.plotly_chart(plot_residuals(y, pred, title="").update_layout(**compact),
                                        width="stretch", key=f"diag_resid_{name}")
                from ml.eval import analyze_pred_vs_actual, analyze_residuals_extended
                from ml.plot_narrative import narrative_pred_vs_actual, narrative_residuals
                pva = analyze_pred_vs_actual(y, pred)
                rs = analyze_residuals_extended(y, pred)
                for nar in (narrative_pred_vs_actual(pva, model_name=name),
                            narrative_residuals(rs, model_name=name)):
                    if nar:
                        st.markdown(f"**Summary:** {nar}")
                ctx = build_llm_context(
                    "residuals", f"skew={rs.get('skew', 0):.3f}; iqr={rs.get('iqr', 0):.4f}",
                    model_name=name, model_family=fam, existing="", metrics=res.get("val_metrics"),
                    feature_names=feats, sample_size=n_rows, task_type=task_type, **bg_rest)
                render_interpretation_with_llm_button(ctx, key=f"llm_resid_{name}",
                                                      result_session_key=f"llm_result_resid_{name}",
                                                      plot_type="residuals")

                # ── residuals by PREDICTED range ─────────────────────────
                st.markdown("**Residuals by predicted range**")
                from ml.eval import analyze_residuals_stratified
                from ml.plot_narrative import narrative_residuals_stratified
                s1, s2 = st.columns([1, 3])
                with s1:
                    n_bins = st.slider("Number of bins", 3, 10, 5, key=f"strat_bins_{name}")
                    raw = st.text_input("Custom edges on the predicted value (optional)",
                                        key=f"strat_edges_{name}", help="e.g. 0,50,100,200")
                    edges = None
                    if raw.strip():
                        try:
                            edges = [float(x) for x in raw.split(",") if x.strip()]
                        except ValueError:
                            st.error("Edges must be comma-separated numbers.")
                strat = analyze_residuals_stratified(y, pred, n_bins=n_bins, custom_edges=edges)
                bins = strat.get("bins", [])
                with s2:
                    if bins:
                        arrow = {"over": "↑ Over", "under": "↓ Under", "balanced": "↔ Balanced"}
                        st.dataframe(pd.DataFrame([{
                            "Predicted range": b["range"], "n": b["n"],
                            "MAE": round(b["mae"], 4), "RMSE": round(b["rmse"], 4),
                            "Mean bias": round(b["mean_bias"], 4),
                            "Direction": arrow.get(b["bias_direction"], b["bias_direction"])}
                            for b in bins]), hide_index=True, width="stretch")
                if bins:
                    fig = go.Figure(go.Bar(
                        x=[b["range"] for b in bins], y=[b["mean_bias"] for b in bins],
                        marker_color=["#dc2626" if b["bias_direction"] == "over" else
                                      "#2563eb" if b["bias_direction"] == "under" else _MUTED
                                      for b in bins],
                        text=[f"n={b['n']}" for b in bins], textposition="outside"))
                    fig.add_hline(y=0, line_dash="dash", line_color="gray")
                    fig.update_layout(template="plotly_white", height=300,
                                      xaxis_title="Predicted range",
                                      yaxis_title="Mean bias (predicted − actual)",
                                      margin=dict(l=10, r=10, t=20, b=10), showlegend=False)
                    st.plotly_chart(fig, width="stretch", key=f"strat_bias_{name}")
                    nar = narrative_residuals_stratified(strat, model_name=name)
                    if nar:
                        st.markdown(f"**Summary:** {nar}")
                    st.caption("Rows are grouped by what the model predicted, not by the actual "
                               "outcome: grouping by the outcome would show regression to the mean "
                               "as bias even for a model with none.")
            else:
                from sklearn.metrics import auc, confusion_matrix, precision_recall_curve, roc_curve
                classes = np.unique(y)
                c1, c2 = st.columns(2)
                if proba is not None and len(classes) == 2:
                    pos = np.asarray(proba)[:, 1]
                    yb = (y == classes[-1]).astype(int)
                    fpr, tpr, _ = roc_curve(yb, pos)
                    prec, rec, _ = precision_recall_curve(yb, pos)
                    with c1:
                        fig = px.area(x=fpr, y=tpr, labels=dict(x="False positive rate",
                                                                y="True positive rate"),
                                      title=f"ROC curve, pooled over the rows (AUC = {auc(fpr, tpr):.3f})")
                        fig.add_shape(type="line", x0=0, x1=1, y0=0, y1=1,
                                      line=dict(dash="dash", color="gray"))
                        fig.update_layout(template="plotly_white", height=320)
                        st.plotly_chart(fig, width="stretch", key=f"diag_roc_{name}")
                    with c2:
                        # Average precision, the number the metrics tables call
                        # PR-AUC (`ml.eval.METRIC_DISPLAY_NAMES`), not the
                        # trapezoidal area under this curve.
                        from sklearn.metrics import average_precision_score
                        from ml.event_class import recorded_event as _recorded_event
                        _ev = _recorded_event()
                        # The event on its own line: the half-width column cuts
                        # a longer one-line title.
                        fig = px.area(x=rec, y=prec, labels=dict(x="Recall", y="Precision"),
                                      title=(f"Precision–recall curve, pooled (average precision = "
                                             f"{average_precision_score(yb, pos):.3f})"
                                             + (f"<br><sup>Event: {_ev}</sup>" if _ev else "")))
                        fig.add_shape(type="line", x0=0, x1=1, y0=yb.mean(), y1=yb.mean(),
                                      line=dict(dash="dash", color="gray"))
                        fig.update_layout(template="plotly_white", height=320)
                        st.plotly_chart(fig, width="stretch", key=f"diag_pr_{name}")
                elif proba is None:
                    st.caption("This model gives no probabilities, so there are no ROC or "
                               "precision–recall curves.")
                from ml.eval import CLASSIFICATION_THRESHOLD, _threshold_labels, analyze_confusion_matrix
                from ml.plot_narrative import narrative_confusion_matrix
                labels = (_threshold_labels(np.asarray(proba), classes)
                          if proba is not None and np.asarray(proba).shape[1] == len(classes)
                          else pred)
                cm = confusion_matrix(y, labels, labels=classes)
                shown = _class_names(classes)
                fig = px.imshow(cm, text_auto=True, aspect="auto", color_continuous_scale="Blues",
                                labels=dict(x="Predicted", y="Actual"), x=shown, y=shown,
                                title=(f"Confusion matrix at a {CLASSIFICATION_THRESHOLD} threshold"
                                       if len(classes) == 2 else
                                       "Confusion matrix, each row given its most probable class"))
                fig.update_xaxes(type="category")
                fig.update_yaxes(type="category")
                fig.update_layout(height=320)
                st.plotly_chart(fig, width="stretch", key=f"diag_cm_{name}")
                nar = narrative_confusion_matrix(
                    analyze_confusion_matrix(np.asarray(_class_names(y)),
                                             np.asarray(_class_names(labels))),
                    model_name=model_label(name, task_type))
                if nar:
                    st.markdown(f"**Summary:** {nar}")


# ── the whole results half ───────────────────────────────────────────────────

def render_results(task_type: str, data_config: Any, use_cv: bool) -> Tuple[up.Basis, List[Dict[str, Any]]]:
    """Render sections 1–5; the page renders the cohort block and calls `render_details`."""
    mr = st.session_state.get("model_results") or {}
    X_val = st.session_state.get("X_val")
    summary = st.session_state.get("_train_run_summary") or {}
    basis = up.basis_for(mr, use_cv, n_val=len(X_val) if X_val is not None else None,
                         tuned_on_validation=bool(summary.get("optimized")))
    rows = up.performance_rows(mr, task_type, basis)
    order = up.ranked(rows, task_type)
    best = up.best_models(rows, task_type)
    test_open = bool(pm.opened_models(mr))

    _render_run_line(task_type, data_config)
    st.header("Performance on unseen data")
    render_faq_link("cross-validation-summaries")
    _render_performance(mr, task_type, basis, order, best)
    st.markdown("---")
    st.header("Validity")
    render_faq_link("validity-residual-checks" if task_type == "regression" else "validity-fit-checks")
    matrix = _render_validity(mr, task_type, basis, order)
    st.markdown("---")
    st.header("Coach summary")
    _render_coach(task_type, basis, order, best, matrix, test_open)
    st.markdown("---")
    st.header("Final estimate on the test set")
    _render_test_set(mr, task_type, basis, order)
    return basis, rows


def render_details(task_type: str, data_config: Any, basis: up.Basis) -> None:
    mr = st.session_state.get("model_results") or {}
    st.markdown("---")
    with st.expander("Per-model details", expanded=False):
        _render_details(mr, task_type, basis, data_config)
