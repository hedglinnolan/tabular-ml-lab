"""Choosing, showing, and comparing cohort runs on screen.

The engine in utils/cohorts.py decides what is analyzable. This decides what a
researcher sees, and the whole design rests on one distinction that is easy to
state and easy to get wrong:

    "Does my model work as well in women as in men?"   -> one model, everyone,
                                                          checked within groups.
    "Is the relationship DIFFERENT in women and men?"  -> two models, two sets
                                                          of people, compared.

Only the second is a cohort run, and the page says so before it offers the
control. Everything else here follows from three rules the UI must never let a
user break by accident:

  * The lockbox is drawn on the whole study, once, before any cohort exists.
  * The target and the feature list are chosen on the whole study and do not
    change between runs. Same question, different people.
  * A run in progress is stated on every page, because a filter you cannot see
    is a filter you will forget.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import pandas as pd
import streamlit as st

from utils.cohorts import (
    CohortCell, CohortPlan, active_cohort, clear_cohort, cohort_candidates,
    cohort_filter_broken, cohort_mask, comparison_caveats, completed_runs,
    features_that_lose_variance, plan_cohorts, record_run,
)

_KEEP_EVERYONE = "— keep everyone together (one model for the whole study) —"


def _rarer_outcome(cell: CohortCell, target_col: str) -> str:
    """"88" alone is ambiguous — 88 cases and 88 non-cases mean opposite things."""
    if not cell.class_counts:
        return "—"
    value = min(cell.class_counts, key=lambda k: cell.class_counts[k])
    return f"{cell.class_counts[value]:,} with {target_col} = {value}"


def _cell_table(plan: CohortPlan, target_col: str) -> pd.DataFrame:
    rows = []
    for c in plan.cells:
        rows.append({
            "Group": c.label,
            "Rows": f"{c.n_rows:,}",
            "To train on": f"{c.n_train:,}",
            "Held out": f"{c.n_test:,}",
            "Rarer outcome": _rarer_outcome(c, target_col),
            "Can be analyzed on its own": "yes" if c.viable else f"no — {c.blocked_reason}",
        })
    return pd.DataFrame(rows)


def render_cohort_chooser(df: pd.DataFrame, target_col: str, task_type: str,
                          feature_cols: Sequence[str],
                          group_col: Optional[str] = None) -> None:
    """The optional last step of configuration: who is this run about?

    `df` must be the WHOLE study — the cohorts are carved out of it here, and
    the counts shown are only meaningful against the full population.
    """
    from utils.test_lockbox import train_row_mask

    st.markdown("---")
    st.subheader("Step 5: Analyze one group at a time (optional)")
    st.caption(
        "By default the app builds one model from everyone. That is usually "
        "right. Choose a group here only if your question is about a "
        "*difference between* groups."
    )

    with st.expander("Which of these two questions are you asking?", expanded=False):
        st.markdown(
            "**“Does my model work as well in women as in men?”**  \n"
            "Keep everyone together. One model, checked separately within each "
            "group — the Explainability page does this, and it is the stronger "
            "design because the model still learns from all your data.\n\n"
            "**“Is the relationship between my predictors and the outcome "
            "*different* in women and men?”**  \n"
            "That is a separate analysis in each group, which is what this step "
            "sets up. You run the women, then you run the men, and you report "
            "both.\n\n"
            "Either way, whether the difference between the groups is real is a "
            "question neither approach answers on its own — that needs one model "
            "on everyone with an interaction term, which tests the difference "
            "directly."
        )

    candidates = [c for c in cohort_candidates(df, target_col)]
    if not candidates:
        st.caption(
            "No column in this data looks like a grouping variable "
            "(a handful of categories describing people), so there is nothing "
            "to split by."
        )
        return

    active = active_cohort()
    options = [_KEEP_EVERYONE] + candidates
    default = 0
    if active and active["column"] in candidates:
        default = options.index(active["column"])
    column = st.selectbox(
        "Split the study by", options, index=default, key="cohort_split_column",
        help="Only columns with 2–20 values are offered. A subject ID or a lab "
             "value cannot define a group.",
    )

    if column == _KEEP_EVERYONE:
        if active:
            st.info(
                f"You are currently working in one group only "
                f"(**{active['column']} = {active['label']}**, "
                f"{active['n_rows']:,} of {active['n_total']:,} rows)."
            )
            if st.button("Go back to analyzing everyone", key="cohort_clear_btn"):
                _switch_to(None)
        return

    plan = plan_cohorts(
        df, column, target_col, task_type,
        train_mask=train_row_mask(df.index), group_col=group_col,
    )
    for b in plan.blocking:
        st.error(f"🛑 {b}")
    if not plan.cells:
        return

    st.caption(plan.summary())
    st.dataframe(_cell_table(plan, target_col), width="stretch", hide_index=True)
    for w in plan.warnings:
        st.warning(w)
    if not plan.can_proceed:
        return

    st.markdown(
        "**The held-out test set was drawn before this split**, on the whole "
        "study, so each group brings its own slice of the same one. That is what "
        "lets the runs be compared: a fresh split per group could put this run's "
        "test people in the next run's training data."
    )

    labels = [c.label for c in plan.viable]
    current = active["label"] if active and active["column"] == column else labels[0]
    choice = st.radio(
        "Which group is this run about?", labels,
        index=labels.index(current) if current in labels else 0,
        key=f"cohort_pick_{column}", horizontal=len(labels) <= 4,
        format_func=lambda lb: f"{lb}  (n={_n_for(plan, lb):,})",
    )
    cell = next(c for c in plan.viable if c.label == choice)

    lost = features_that_lose_variance(
        df, cohort_mask(df, column, cell.value), list(feature_cols))
    if lost:
        names = ", ".join(f"`{c}` ({why})" for c, why in lost[:6])
        head = (f"**One of your predictors carries no information inside this "
                f"group**" if len(lost) == 1 else
                f"**{len(lost)} of your predictors carry no information inside "
                f"this group**")
        # Two things this used to claim and did not do: that the columns were
        # left out (nothing removes them from selected_features), and that the
        # other group loses the same ones (this is computed per group, so by
        # construction it often does not). Say what is true instead.
        st.info(
            f"{head}: {names}. That is expected — filtering to {cell.label} "
            f"makes `{column}` constant, and anything that only varies with it "
            f"goes flat too. They stay in the predictor list, contributing "
            f"nothing; drop them on Feature Selection if you would rather they "
            f"were gone. The other group may lose a different set, so check "
            f"both before reading the two runs side by side."
        )

    already = active and active["column"] == column and active["label"] == choice
    if already:
        st.success(
            f"✅ This run is **{column} = {choice}** — {active['n_rows']:,} of "
            f"{active['n_total']:,} rows. Every page below works on these people.")
        if st.button("Go back to analyzing everyone", key="cohort_clear_btn2"):
            _switch_to(None)
    else:
        if st.button(f"Analyze {choice} only  ({cell.n_rows:,} rows)",
                     type="primary", key="cohort_start_btn"):
            _switch_to((df, plan, cell, target_col, [c for c, _ in lost]))


def _n_for(plan: CohortPlan, label: str) -> int:
    for c in plan.cells:
        if c.label == label:
            return c.n_rows
    return 0


def _switch_to(payload) -> None:
    """Change who the analysis is about.

    Everything this used to do inline — pop the previous frame, stage the
    decisions, reset, replay — now lives in `cohorts.switch_branch`, because
    there are two callers and they must not be able to drift apart. The switch
    also no longer THROWS AWAY what described the previous group: it archives
    it, so coming back restores that run rather than rebuilding it.
    """
    from utils.cohorts import switch_branch
    switch_branch(payload)
    st.rerun()


# ── the run is stated everywhere, because a hidden filter is a lie ───────

def render_cohort_chip() -> None:
    """The sidebar marker. Rendered on every page by the shared sidebar."""
    if cohort_filter_broken():
        st.sidebar.error(
            "⚠️ The rows for this run can no longer be identified, so the app is "
            "showing nothing rather than quietly showing everyone.")
        if st.sidebar.button("Clear the group filter", key="cohort_repair_btn"):
            clear_cohort()
            st.rerun()
        return
    run = active_cohort()
    if run is None:
        return
    st.sidebar.markdown(
        f"""
        <div style="background:#1e293b;border-left:3px solid #38bdf8;
                    padding:0.5rem 0.7rem;border-radius:4px;margin:0.3rem 0 0.6rem 0;">
          <div style="font-size:0.68rem;color:#7dd3fc;letter-spacing:0.06em;
                      text-transform:uppercase;font-weight:700;">
            Run {run['position']} of {run['of']}
          </div>
          <div style="font-size:0.92rem;color:#f1f5f9;font-weight:600;margin-top:0.1rem;">
            {run['column']} = {run['label']}
          </div>
          <div style="font-size:0.72rem;color:#94a3b8;margin-top:0.1rem;">
            {run['n_rows']:,} of {run['n_total']:,} rows
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    # The switch promises the decisions come along. Until the pages that own
    # those widgets have applied them, say what is waiting and where — a
    # promise the researcher cannot see being kept is indistinguishable from
    # one that was not.
    from utils import replay as _replay
    waiting = _replay.describe_pending_decisions()
    if waiting:
        st.sidebar.caption(f"🔁 {waiting}")


def render_cohort_note(context: str = "") -> None:
    """In-page one-liner, for pages whose numbers would otherwise look wrong."""
    run = active_cohort()
    if run is None:
        return
    extra = f" {context}" if context else ""
    st.caption(
        f"👥 This run covers **{run['column']} = {run['label']}** only — "
        f"{run['n_rows']:,} of {run['n_total']:,} rows.{extra}"
    )


# ── after the models are fitted: now do the other group ──────────────────

def render_next_cohort(task_type: str, metrics: Optional[Dict[str, Any]] = None) -> None:
    """"You ran the women. Now run the men." — and then compare them honestly."""
    run = active_cohort()
    if run is None:
        return

    record_run(metrics)
    # Scoped to THIS grouping variable and this question. The table used to
    # render every banked run: split by sex, run Female and Male, then split by
    # smoker and run 'never', and the header said "split by smoker" above a
    # table listing Female / Male / never — three overlapping row sets whose
    # "Trained on" counts double-count the same people, under a caveat
    # announcing "you fitted this model in 3 groups".
    done = completed_runs(run["column"])
    done_labels = [r.label for r in done]
    remaining = [lb for lb in run.get("order", []) if lb not in done_labels]

    st.markdown("---")
    st.subheader(f"👥 One group at a time — split by `{run['column']}`")

    if len(done) >= 2:
        st.dataframe(_runs_table(done), width="stretch", hide_index=True)
        for c in comparison_caveats(done, task_type):
            st.warning(c)
    else:
        st.caption(
            f"Finished the **{run['label']}** run. There is nothing to compare "
            f"it with until another group has been run.")

    if not remaining:
        st.success(
            f"Every group of `{run['column']}` has been analyzed. Report all "
            f"{len(done_labels)}, not the one that worked.")
        return

    nxt = remaining[0]
    st.markdown(
        f"**Same question, next group.** Your target, your held-out set and the "
        f"models you picked stay exactly as they are; only the people change."
    )
    st.info(
        f"**Your decisions come with you; nothing fitted does.** The features "
        f"you engineered are rebuilt from their formulas on {nxt}'s rows, and "
        f"your preprocessing settings, model picks, hyperparameter choices and "
        f"the models you marked for the paper are carried over — the marks "
        f"arrive pre-filled, and {nxt}'s test set still opens only when you "
        f"record them there — so the two runs really do answer the same "
        f"question. What is NOT carried is anything with a number learned from "
        f"these people: a scaler's mean, an imputer's median, a PCA's "
        f"components, a tuned hyperparameter. Those are refit on {nxt}'s own "
        f"training rows, because reusing them would leak this group into "
        f"{nxt}'s results and give you a number nobody could reproduce. "
        f"Anything that cannot be rebuilt automatically is named on the "
        f"Feature Engineering page rather than dropped in silence.",
        icon="🔁",
    )
    kept_out = _report_artifacts_present()
    if kept_out:
        st.success(
            f"**The {', '.join(kept_out)} for {run['label']} are kept.** They "
            f"are archived with this run rather than shown under {nxt}'s "
            f"heading, where they would be wrong. Switch back to "
            f"{run['label']} at any time and they are there — and the export "
            f"carries every group's, not just the one you finish on.",
            icon="📄",
        )
    if st.button(f"Now run the same analysis on {nxt}", type="primary",
                 key="cohort_next_btn"):
        _advance_to(run["column"], nxt)


_REPORT_ARTIFACTS = (
    ("methods_section", "Methods draft"),
    ("latex_report", "LaTeX report"),
    ("compiled_pdf", "compiled PDF"),
    ("manuscript_export_context", "manuscript export"),
)


def _report_artifacts_present() -> List[str]:
    """Names of the export artifacts the switch is about to discard."""
    return [name for key, name in _REPORT_ARTIFACTS
            if st.session_state.get(key) is not None]


def _runs_table(done: Sequence[Any]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    metric_keys: List[str] = []
    for r in done:
        for k in r.metrics:
            if k not in metric_keys:
                metric_keys.append(k)
    any_constant = any(getattr(r, "dropped_features", None) for r in done)
    for r in done:
        row = {"Group": r.label, "Training + validation rows": f"{r.n_train:,}",
               "Held out": f"{r.n_test:,}"}
        for k in metric_keys:
            v = r.metrics.get(k)
            row[k] = f"{v:.3f}" if isinstance(v, float) else ("—" if v is None else v)
        # The chooser tells run 1 which predictors go flat inside its group
        # and to "check both". This is the only place both runs are side by
        # side, so this is where that check can actually be made.
        if any_constant:
            flat = list(getattr(r, "dropped_features", None) or [])
            row["Constant in this group"] = ", ".join(flat[:6]) + (
                f" (+{len(flat) - 6})" if len(flat) > 6 else "") if flat else "—"
        rows.append(row)
    return pd.DataFrame(rows)


def _advance_to(column: str, label: str) -> None:
    """Switch to the next cohort without re-deriving the plan from a filtered frame."""
    from utils.cohorts import switch_branch
    from utils.session_state import get_data
    from utils.test_lockbox import train_row_mask

    full = get_data(full_study=True)
    dc = st.session_state.get("data_config")
    target_col = getattr(dc, "target_col", None)
    task_type = getattr(dc, "task_type", "classification")
    if full is None or not target_col:
        return
    plan = plan_cohorts(full, column, target_col, task_type,
                        train_mask=train_row_mask(full.index))
    cell = next((c for c in plan.viable if c.label == label), None)
    if cell is None:
        st.error(f"'{label}' can no longer be analyzed on its own.")
        return
    lost = features_that_lose_variance(
        full, cohort_mask(full, column, cell.value),
        list(getattr(dc, "feature_cols", []) or []))
    switch_branch((full, plan, cell, target_col, [c for c, _ in lost]))
    st.rerun()


# ── picking a branch is switching to it ──────────────────────────────────

def render_branch_picker(page_key: str) -> None:
    """Choose which cohort this page explains, and switch to it.

    Rendered ABOVE the page's "train a model first" gate on purpose. The whole
    point of branches is that the researcher can be standing in an untrained
    group and still reach the trained one; a picker below the gate would be
    invisible in exactly the state it exists for.

    THE PICKER *IS* THE SWITCH. It does not filter what this page displays out
    of some per-cohort store — it calls `cohorts.switch_branch`, so the sidebar
    chip, `get_data()`, the provenance record and the export all agree with
    what the page shows. There is no second source of truth to drift.
    """
    from utils.cohorts import (
        EVERYONE, branch_has_models, branch_key, branch_label, known_branches)

    branches = known_branches()
    if len(branches) < 2:
        return                      # nothing to pick between; say nothing

    current = branch_key(active_cohort())
    if current not in branches:     # defensive: the live branch is always one
        branches.append(current)

    shown = {k: f"{branch_label(k)}  ({'trained' if branch_has_models(k) else 'not yet trained'})"
             for k in branches}
    options = [shown[k] for k in branches]
    widget_key = f"branch_pick_{page_key}"
    seed_key = f"_{widget_key}_seeded_for"

    # Streamlit honors a positional/`value=` default only on a session's FIRST
    # render; from then on `session_state[widget_key]` wins, and passing both a
    # default and a key logs a conflict every render (`pages/07` documents the
    # same trap for its permutation checkbox). So the value is SEEDED here —
    # whenever the active branch changed underneath the widget, or the option
    # it holds is no longer offered — and no default is passed below.
    if (st.session_state.get(seed_key) != current
            or st.session_state.get(widget_key) not in options):
        st.session_state[seed_key] = current
        st.session_state[widget_key] = shown[current]

    choice = st.selectbox(
        "Which group is this page about?", options, key=widget_key,
        help="Every group you have analyzed is kept. Switching restores that "
             "run's models, explanations and records exactly as you left them "
             "— nothing is refitted.",
    )
    picked = next((k for k in branches if shown[k] == choice), current)
    if picked == current:
        return

    # A branch that was never trained is still a legitimate destination: the
    # switch happens and the page stops at its own gate, which says where to go.
    if picked == EVERYONE:
        _switch_to(None)
    else:
        _advance_to(picked[0], picked[1])
