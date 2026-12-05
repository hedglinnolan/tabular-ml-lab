"""
Page 10: Report Export
Generate and download comprehensive modeling report with trained artifacts.
"""
import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, Optional, Any, List, Tuple
import os
import subprocess
import io
import zipfile
import json
import plotly.graph_objects as go
import plotly.express as px
import logging

from utils.session_state import (
    init_session_state, get_data, get_preprocessing_pipeline,
    DataConfig, SplitConfig, ModelConfig, ensure_dataset_profile
)
from ml.pipeline import get_pipeline_recipe
from utils.storyline import render_breadcrumb, render_page_navigation
from ml.model_registry import get_registry

logger = logging.getLogger(__name__)

init_session_state()

from utils.theme import inject_custom_css, render_step_indicator, render_guidance, render_sidebar_workflow
from utils.table_export import table
from utils.insight_ledger import get_ledger as _get_report_ledger
from utils.insight_ledger import name_empty_slots, resolution_text
from ml.table_one import format_pvalue
from ml.eval import f1_display_name

# Module-level ledger — used by generate_report(), TRIPOD+AI section, and debug panel
_report_ledger = _get_report_ledger()
st.set_page_config(page_title="Report Export", page_icon="📄", layout="wide")
inject_custom_css()
render_sidebar_workflow(current_page="10_Report_Export")
render_step_indicator(10, "Report Export")
st.title("📄 Report Export")
st.caption("This is the culmination of the workflow: package the strongest parts of your analysis into one manuscript-ready starting point.")
render_breadcrumb("10_Report_Export")
from utils.test_lockbox import render_lockbox_status
from utils.paper_marks import export_banner_context as _export_banner_context
render_lockbox_status(_export_banner_context(st.session_state.get('model_results', {}) or {}))
render_page_navigation("10_Report_Export")

st.markdown("""
### Export a Manuscript-Ready Starting Point

This page should feel like the end of one coherent journey: upload data, build a baseline result, explain it, optionally strengthen it, then package the outputs for drafting.

It can generate:

1. **Methods Section Draft** — Auto-generated from your actual workflow choices
2. **TRIPOD+AI Checklist** — What the app recorded for each reporting item, and what is yours to write
3. **Results Tables** — Model performance with bootstrap CIs
4. **Figures** — Calibration, feature importance, SHAP plots

**Download everything as a ZIP** as a strong starting point for your manuscript.
""")

# Progress indicator

# Guardrail: Report Export is primarily for prediction mode
task_mode = st.session_state.get('task_mode')
if task_mode != 'prediction':
    st.warning("⚠️ **Report Export is primarily designed for Prediction mode.**")
    st.info("""
    Please go to the **Upload & Audit** page and select **Prediction** as your task mode.
    This export workflow packages trained models, metrics, explainability results, and draft manuscript materials.
    """)
    st.stop()

# Check prerequisites
df = get_data()
if df is None:
    st.warning("Please complete the modeling workflow first")
    st.stop()

data_config: DataConfig = st.session_state.get('data_config')
split_config: SplitConfig = st.session_state.get('split_config')
model_config: ModelConfig = st.session_state.get('model_config')
pipeline = get_preprocessing_pipeline()
trained_models = st.session_state.get('trained_models', {})
# K7 (decision D14): test metrics exist only for the models marked for the
# paper on Train & Compare, and only after the test set was opened for them.
# Every table, figure and sentence below reports test-set numbers, so it reads
# those models and no others; an unmarked model has nothing to report here.
from utils.paper_marks import opened_results as _opened_results
from utils.paper_marks import opened_models as _opened_models
from utils.paper_marks import restored_openings as _restored_openings
from ml.headline_metrics import headline_by_model as _headline_by_model
from utils.table1_settings import export_table1_settings as _export_table1_settings
_all_model_results = st.session_state.get('model_results', {}) or {}
model_results = _opened_results(_all_model_results)
if _all_model_results and not model_results:
    st.info("No model has been marked for the paper yet. On **Train & Compare**, mark the "
            "models you will report and open the test set for them; the report describes "
            "those models.")
data_audit = st.session_state.get('data_audit')
# `DRIVE-073`. The manifest states whether a profile exists and the missing-data
# summary is built from one; a selection applied on page 04 cleared it, so the
# export reported "Dataset profile: Not computed" on a session that had one.
profile = ensure_dataset_profile()
# coach_output removed — now derived from unified ledger

if not data_config:
    st.warning("Please configure your data in Upload & Audit first")
    st.stop()

if not trained_models:
    st.warning("Please train models first")
    st.stop()

# Export posture guidance removed — covered by coaching layer

# Custom CSS for better report aesthetics
st.markdown("""
<style>
.report-section {
    border: 1px solid #e0e0e0;
    border-radius: 8px;
    padding: 1.5rem;
    margin: 1rem 0;
    background: #fafafa;
}
.report-section h3 {
    margin-top: 0;
    color: #333;
    border-bottom: 2px solid #1e88e5;
    padding-bottom: 0.5rem;
}
.metric-card {
    background: white;
    border: 1px solid #e0e0e0;
    border-radius: 8px;
    padding: 1rem;
    text-align: center;
    box-shadow: 0 2px 4px rgba(0,0,0,0.05);
}
.metric-value {
    font-size: 2rem;
    font-weight: 700;
    color: #1e88e5;
}
.metric-label {
    font-size: 0.85rem;
    color: #666;
}
.coef-table {
    font-size: 0.9rem;
}
.model-detail-section {
    background: #f8f9fa;
    border-left: 4px solid #1e88e5;
    padding: 1rem;
    margin: 0.5rem 0;
}
</style>
""", unsafe_allow_html=True)


#: Marks a commit stamp taken from a tree with uncommitted changes. The L67
#: adjudication's convention (`docs/turbotab/VALUE_CHECK_ADJUDICATION.md`): the
#: suffix is deliberately not a valid revision, so a stamp that `git show`
#: cannot resolve announces its own limitation instead of quietly failing to
#: honor a reproducibility claim it cannot support.
_WORKING_TREE_SUFFIX = '+wt'


def _git_commit(why: Optional[list] = None) -> Optional[str]:
    """The commit this export was produced at, or None outside a repository.

    `why`, when given, receives the reason for a None: 'not a checkout' when
    git says this is not a repository, 'unreadable' when git did not answer (a
    timeout, a missing binary, an ownership refusal). The two read differently
    in the report: a timeout is not evidence that there is no checkout.

    `DRIVE8-31`. The reproducibility manifest reported `'commit': 'n/a'` — a
    record whose one job is to say which code produced these numbers, declining
    to say it while the answer was two subprocess calls away. Absence is still
    a legitimate answer (an installed copy, a downloaded zip), and it stays
    None rather than becoming a guess.
    """
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        head = subprocess.run(
            ['git', 'rev-parse', '--short', 'HEAD'],
            cwd=root, capture_output=True, text=True, timeout=5,
        )
        if head.returncode != 0:
            _err = str(getattr(head, 'stderr', '') or '').lower()
            if why is not None:
                why.append('not a checkout' if (not _err or 'not a git repository' in _err)
                           else 'unreadable')
            return None
        commit = head.stdout.strip()
        if not commit:
            if why is not None:
                why.append('unreadable')
            return None
        dirty = subprocess.run(
            ['git', 'status', '--porcelain'],
            cwd=root, capture_output=True, text=True, timeout=5,
        )
        # A stamp is a claim about reproducibility: if the tree the export was
        # taken from is not the tree a reader can check out, the stamp says so.
        if dirty.returncode == 0 and dirty.stdout.strip():
            commit += _WORKING_TREE_SUFFIX
        return commit
    except (OSError, subprocess.SubprocessError):
        if why is not None:
            why.append('unreadable')
        return None


def get_git_info() -> Dict[str, str]:
    """Get app version info for export metadata. Excludes branch name to avoid leaking deployment details."""
    why: list = []
    commit = _git_commit(why)
    if commit:
        stamp = commit
    elif why and why[0] == 'unreadable':
        stamp = 'the commit could not be read (git did not answer)'
    else:
        stamp = 'not a git checkout'
    return {'app_version': '1.0.0', 'commit': stamp}


def _profile_scope_fields() -> Dict[str, Any]:
    """Which rows `dataset_profile` describes, for anything that exports it.

    Page 02 quarantines the sealed test rows out of the profile, because the
    profile drives the model coach and a coach that has seen the held-out people
    is choosing models with them (`CONTRACT-017`). That makes the profile's
    p/n ratio, missing rate and sufficiency verdict statements about the
    *training* rows — and this page copies those numbers into the exported
    record and into the Methods section.

    An exported number whose population is unstated is read as being about
    everyone, which is the one thing the app must never let a document do. When
    page 02 has not run, or nothing is sealed, the scope is unknown or `all` and
    that is said too rather than assumed.
    """
    scope = st.session_state.get('dataset_profile_scope')
    if not isinstance(scope, dict):
        return {'row_scope': 'unknown', 'row_scope_n': None,
                'row_scope_note': 'the rows this profile describes were not recorded'}
    rows = scope.get('rows', 'unknown')
    n = scope.get('n_rows')
    total = scope.get('n_rows_total')
    if rows == 'training' and n is not None:
        # Every row that is not a test row: the training AND validation rows,
        # as Train & Compare later divides them. "Training rows only, n=510"
        # beside "420 training" read as a contradiction because it was one.
        note = f"non-test rows only (training and validation together), n={n:,}"
        if total:
            note += f" of {total:,}; {scope.get('reason', '')}".rstrip('; ')
    elif rows == 'all' and n is not None:
        note = f"all rows, n={n:,}"
    else:
        note = 'the rows this profile describes were not recorded'
    return {'row_scope': rows, 'row_scope_n': n, 'row_scope_note': note}


def _sufficiency_narrative_with_cohort(profile: Any,
                                       population_counts: Optional[Dict[str, Any]]) -> str:
    """The profile's sufficiency verdict, with the cohort its n is part of.

    The verdict's "n=" counts the rows the profile saw (with a lockbox set,
    the unsealed rows), which is not the study's sample size. Every stated
    sample size reports the analysis cohort and its partition (owner
    decision, Dec 2026), so the verdict is followed by both.
    """
    from ml.sample_size_claim import split_cohort_phrase
    text = str(getattr(profile, "sufficiency_narrative", "") or "")
    pc = population_counts or {}
    cohort = split_cohort_phrase(pc.get('train_n'), pc.get('val_n'),
                                 pc.get('test_n'), pc.get('analysis_total'))
    scope = _profile_scope_fields().get('row_scope_note', '')
    if cohort:
        text += (f" The n in this check counts the rows it was run on "
                 f"({scope}). The study's sample size is {cohort}.")
    return text


def _export_sample_size_claim(population_counts: Optional[Dict[str, Any]],
                              profile_obj: Any = None) -> Optional[Dict[str, Any]]:
    """The sample-size sentence both exports print, and whether it is a strength.

    `AUDIT-022`: the count is a Strength only when the data-sufficiency check
    rated it favorably, and it is stated either way. Computed once, here, and
    carried in the manuscript context, so the markdown report and the LaTeX
    manuscript cannot disagree about the same session.
    """
    from utils.workflow_provenance import get_provenance as _gp
    from ml.candidate_predictors import candidate_count as _cand_count
    from ml.sample_size_claim import sample_size_claim as _size_claim
    try:
        _prov = _gp()
    except Exception:
        _prov = None
    _up = getattr(_prov, "upload", None)
    pc = population_counts or {}
    analysis_total = pc.get('analysis_total') or (len(df) if df is not None else 0)
    profile_obj = profile_obj if profile_obj is not None else profile
    claim = _size_claim(
        analysis_total,
        sufficiency=getattr(getattr(profile_obj, "data_sufficiency", None), "value", None),
        n_candidate_predictors=_cand_count(
            (data_config.feature_cols if data_config else None) or [], _prov).screened,
        cohort_column=getattr(_up, "cohort_column", "") or "",
        cohort_value=getattr(_up, "cohort_value", "") or "",
        verdict_scope_note=_profile_scope_fields().get("row_scope_note", "") or "",
        train_n=pc.get('train_n'), val_n=pc.get('val_n'), test_n=pc.get('test_n'))
    if claim is None:
        return None
    return {'text': claim.text, 'is_strength': claim.is_strength, 'basis': claim.basis}


def generate_metadata() -> Dict[str, Any]:
    """Generate comprehensive metadata for export."""
    git_info = get_git_info()
    finalized_features = st.session_state.get('selected_features') or (data_config.feature_cols if data_config else [])
    # `df` is the ACTIVE COHORT's frame — `get_data()` filters it — so
    # `n_rows` below is that group's count, not the study's. A downstream
    # reader with no way to tell them apart will take it for the study's.
    from utils.cohorts import active_cohort as _active_cohort
    from utils.cohorts import training_features as _training_features
    _cohort_run = _active_cohort()
    # `finalized_features` is the SELECTION. Inside a cohort the models were
    # fitted on fewer, because the predictors that go constant in this group
    # are left out — so a downstream reader counting `features` would attribute
    # a column to a model that never saw it.
    _fitted_features = _training_features(finalized_features)
    
    metadata = {
        'export_timestamp': datetime.now().isoformat(),
        'app_version': '1.0.0',  # You could read this from a version file
        'git_commit': git_info['commit'],
        'git_branch': git_info.get('branch', 'n/a'),
        'random_seed': st.session_state.get('random_seed', 42),
        'dataset': {
            'n_rows': len(df),
            'cohort': (f"{_cohort_run['column']}={_cohort_run['label']}"
                       if _cohort_run else None),
            'n_study': (_cohort_run.get('n_total') if _cohort_run else len(df)),
            'n_features': len(_fitted_features),
            'n_features_selected': len(finalized_features),
            'target': data_config.target_col,
            'task_type': data_config.task_type,
            'features': _fitted_features,
            'features_selected': finalized_features,
            'features_constant_in_cohort': [c for c in finalized_features
                                            if c not in _fitted_features],
        },
        'splits': {
            'train_size': split_config.train_size,
            'val_size': split_config.val_size,
            'test_size': split_config.test_size,
            'stratify': split_config.stratify,
            'use_time_split': split_config.use_time_split,
            'target_trim_enabled': getattr(split_config, 'target_trim_enabled', False),
            'target_trim_lower': getattr(split_config, 'target_trim_lower', 0.0),
            'target_trim_upper': getattr(split_config, 'target_trim_upper', 1.0),
            'target_transform': getattr(split_config, 'target_transform', 'none'),
            # The three above are the trim that was ASKED FOR. This is the trim
            # that RAN — thresholds, the rows they were computed from, whether
            # sealed test rows were exempt, and how many rows went
            # (`CONTRACT-021`). pages/06 records it from the Split itself; None
            # when no trim ran.
            'target_trim_realized': st.session_state.get('split_trim_record'),
        },
        'preprocessing': st.session_state.get('preprocessing_config', {}),
        'models_trained': list(trained_models.keys())
    }
    
    # Add dataset profile summary if available
    if profile:
        metadata['dataset_profile'] = {
            'data_sufficiency': profile.data_sufficiency.value,
            'n_numeric': profile.n_numeric,
            'n_categorical': profile.n_categorical,
            'p_n_ratio': profile.p_n_ratio,
            'total_missing_rate': profile.total_missing_rate,
            'n_features_with_outliers': len(profile.features_with_outliers),
            'warnings': [w.short_message for w in profile.warnings],
            # Which rows these numbers describe. Page 02 computes the profile on
            # training rows only when a lockbox is sealed, so p/n, the missing
            # rate and the sufficiency verdict are about the training set — and
            # an exported number whose population is unstated will be read as
            # being about everyone.
            **_profile_scope_fields(),
        }

    return metadata


def extract_model_coefficients(model, model_key: str, feature_names: list,
                               pipeline=None,
                               class_names: Optional[List[Any]] = None) -> Optional[pd.DataFrame]:
    """Extract coefficients from linear models.

    With the model's fitted `pipeline`, a one-hot column of a feature whose
    reference level was dropped is labeled with it: "smoking_former (vs current)".

    With three or more outcome classes the model holds one row of coefficients
    per class. The table used to print the first row, unlabeled, as if it were
    the model's only one; it now prints every class's column, headed by the
    class (`class_names`, else the model's own `classes_`), ordered by the
    largest magnitude across classes.
    """
    try:
        # Try to get coefficients from the model
        coef = None
        intercept = None
        
        if hasattr(model, 'model') and hasattr(model.model, 'coef_'):
            coef = model.model.coef_
            intercept = model.model.intercept_ if hasattr(model.model, 'intercept_') else None
        elif hasattr(model, 'coef_'):
            coef = model.coef_
            intercept = model.intercept_ if hasattr(model, 'intercept_') else None
        
        if coef is not None:
            coef = np.asarray(coef)
            if coef.ndim > 1 and coef.shape[0] > 1:
                return _per_class_coefficients(model, coef, intercept, feature_names,
                                               pipeline, class_names)
            if coef.ndim > 1:
                coef = coef[0]      # binary: one row, the event's log-odds

            # A name/coefficient count mismatch means the names are from the
            # wrong space (raw vs post-transform); positional truncation would
            # attach real variable names to the wrong coefficients.
            if feature_names is None or len(feature_names) != len(coef):
                return None

            labels = list(feature_names)
            if pipeline is not None:
                from ml.pipeline import label_reference_levels
                labels = label_reference_levels(labels, pipeline)
            coef_df = pd.DataFrame({
                'Feature': labels,
                'Coefficient': coef
            }).sort_values('Coefficient', key=abs, ascending=False)
            
            if intercept is not None:
                intercept_row = pd.DataFrame({
                    'Feature': ['(Intercept)'],
                    'Coefficient': [intercept if np.isscalar(intercept) else intercept[0]]
                })
                coef_df = pd.concat([intercept_row, coef_df], ignore_index=True)
            
            return coef_df
    except Exception as e:
        logger.debug(f"Could not extract coefficients for {model_key}: {e}")
    
    return None


def _per_class_coefficients(model, coef, intercept, feature_names, pipeline,
                            class_names) -> Optional[pd.DataFrame]:
    """One coefficient column per outcome class, headed by the class."""
    if feature_names is None or len(feature_names) != coef.shape[1]:
        return None
    names = list(class_names) if class_names is not None else list(
        getattr(getattr(model, 'model', model), 'classes_', []) or [])
    if len(names) != coef.shape[0]:
        names = [f"class {i}" for i in range(coef.shape[0])]
    labels = list(feature_names)
    if pipeline is not None:
        from ml.pipeline import label_reference_levels
        labels = label_reference_levels(labels, pipeline)
    cols = [f"Coefficient ({c})" for c in names]
    df = pd.DataFrame(coef.T, columns=cols)
    df.insert(0, 'Feature', labels)
    df = df.loc[df[cols].abs().max(axis=1).sort_values(ascending=False).index]
    if intercept is not None and np.ndim(intercept) == 1 and len(intercept) == len(cols):
        top = pd.DataFrame([['(Intercept)'] + [float(v) for v in intercept]],
                           columns=['Feature'] + cols)
        df = pd.concat([top, df], ignore_index=True)
    return df.reset_index(drop=True)


def _outcome_class_names(model) -> Optional[List[Any]]:
    """The model's classes as the outcome names them, decoded when encoded."""
    classes = getattr(getattr(model, 'model', model), 'classes_', None)
    if classes is None:
        return None
    encoder = st.session_state.get('target_label_encoder')
    if encoder is not None:
        try:
            return list(encoder.inverse_transform(np.asarray(classes)))
        except Exception:
            pass
    return list(classes)


def _export_basis():
    """The rows that decided performance on Train & Compare when the marks were made.

    Read from the opening record (`test_opened['basis']`) so a cross-validation
    checkbox flipped after the opening does not change which rows rank the
    marked models; the current setting is the fallback for older records.
    """
    from ml.unseen_performance import basis_for
    opened_basis = next((str((r.get('test_opened') or {}).get('basis') or '')
                         for r in model_results.values()
                         if isinstance(r, dict) and r.get('test_opened')), '')
    use_cv = ('cross-validation' in opened_basis) if opened_basis else bool(st.session_state.get('use_cv', False))
    x_val = st.session_state.get('X_val')
    summary = st.session_state.get('_train_run_summary') or {}
    return basis_for(_all_model_results, use_cv, n_val=len(x_val) if x_val is not None else None,
                     tuned_on_validation=bool(summary.get('optimized')))


def _get_export_primary(scope: Optional[List[str]], task_type: Optional[str]) -> Dict[str, Any]:
    """The export's primary model: a model marked for the paper, never chosen on the test set.

    K7 (decision D14). This ranked the models on `results['metrics']` — the TEST
    metrics — and the Methods then said the primary model was selected on the
    held-out set. Now the primary model is the only marked model, or, among
    several, the one that ranks first on the rows that decided performance on
    Train & Compare (cross-validation, else the validation set), exactly as
    `ml.unseen_performance` ranks them (`utils.paper_marks.export_primary`).
    `scope` narrows the marked models to the ones an export includes.
    """
    from utils.paper_marks import export_primary
    return export_primary(_all_model_results, task_type or 'regression', _export_basis(),
                          among=scope)


def _primary_caption(pick: Dict[str, Any]) -> str:
    """One line on what the export's primary model is and why."""
    if pick.get('model'):
        name = _export_model_label(pick['model'])
        if len(pick.get('marked') or []) > 1:
            return (f"Primary model: {name}, which ranks first on {pick['criterion_name']} "
                    f"among the {len(pick['marked'])} models marked for the paper. "
                    f"The test set did not choose it.")
        return f"Primary model: {name}, the model marked for the paper."
    if pick.get('tied'):
        names = ", ".join(_export_model_label(m) for m in pick['tied'])
        return (f"No single primary model: {names} tie on {pick['criterion_name']}. "
                f"Name one below if the paper has a primary model.")
    return "No model is marked for the paper yet."


def _export_model_label(model_key: Optional[str]) -> str:
    """Return a manuscript-friendly model label for export surfaces."""
    if not model_key:
        return "Unknown model"

    try:
        from utils.insight_ledger import model_display_name

        return model_display_name(str(model_key))
    except Exception:
        return str(model_key).upper()


def build_export_context() -> Dict[str, Any]:
    """Freeze the export view into a single snapshot for consistent rendering/export."""
    pipelines_by_model = st.session_state.get('preprocessing_pipelines_by_model') or {}
    configs_by_model = st.session_state.get('preprocessing_config_by_model') or {}
    permutation_importance = st.session_state.get('permutation_importance') or {}
    shap_results = st.session_state.get('shap_results') or {}
    legacy_shap = st.session_state.get('shap_values') or {}
    pdp_results = st.session_state.get('pdp_results') or st.session_state.get('partial_dependence') or {}
    robustness = st.session_state.get('explainability_robustness') or {}
    manuscript_primary_model = st.session_state.get('report_best_model') or None
    # `best_model_by_metric` keeps its name for the readers downstream, and
    # since K7 it holds the marked primary model (`_get_export_primary`), and
    # `best_metric_name` the unseen-row criterion it ranked first on.
    export_primary = _get_export_primary(None, data_config.task_type if data_config else None)
    best_model_by_metric = export_primary['model']
    best_metric_name = export_primary['criterion_name'] if export_primary['marked'] else None
    table1_status, table1_detail = _table1_readiness()

    readiness = {
        'models': {'status': 'present' if trained_models else 'missing', 'detail': f"{len(trained_models)} trained model(s) available" if trained_models else 'Train at least one model before export.'},
        'metrics': {'status': 'present' if model_results else 'missing', 'detail': f"Metrics available for {len(model_results)} model(s)" if model_results else 'No model metrics found.'},
        'permutation_importance': {'status': 'present' if permutation_importance else 'missing', 'detail': f"Available for {len(permutation_importance)} model(s)" if permutation_importance else 'Permutation importance not computed.'},
        'shap': {'status': 'present' if shap_results else ('inferred' if legacy_shap else 'missing'), 'detail': f"SHAP results available for {len(shap_results)} model(s)" if shap_results else ('Legacy shap_values detected, but export uses shap_results payloads.' if legacy_shap else 'SHAP results not computed.')},
        'partial_dependence': {'status': 'present' if pdp_results else 'missing', 'detail': f"PDP results available for {len(pdp_results)} model(s)" if pdp_results else 'Partial dependence not computed.'},
        'bootstrap': {'status': 'present' if st.session_state.get('bootstrap_results') else 'missing', 'detail': 'Bootstrap confidence intervals available.' if st.session_state.get('bootstrap_results') else 'Bootstrap confidence intervals not found.'},
        'table1': {'status': table1_status, 'detail': table1_detail},
        'bland_altman': {'status': 'inferred' if len([1 for r in model_results.values() if r.get('y_test_pred') is not None]) >= 2 and (data_config.task_type if data_config else None) == 'regression' else 'missing', 'detail': 'Can be recomputed from stored test predictions for regression models; not stored as a persistent artifact.' if len([1 for r in model_results.values() if r.get('y_test_pred') is not None]) >= 2 and (data_config.task_type if data_config else None) == 'regression' else 'Requires at least two regression models with test predictions.'},
    }

    return {
        'dataset': df,
        'data_config': data_config,
        'split_config': split_config,
        'model_config': model_config,
        'trained_models': trained_models,
        'model_results': model_results,
        'data_audit': data_audit,
        'profile': profile,
        'coach_output': None,  # deprecated — use unified ledger
        'pipeline': pipeline,
        'pipelines_by_model': pipelines_by_model,
        'configs_by_model': configs_by_model,
        'selected_model_params': st.session_state.get('selected_model_params', {}),
        'feature_names': st.session_state.get('feature_names', []),
        'permutation_importance': permutation_importance,
        'shap_results': shap_results,
        'legacy_shap_values': legacy_shap,
        'pdp_results': pdp_results,
        'robustness': robustness,
        'bootstrap_results': st.session_state.get('bootstrap_results') or {},
        'table1_df': st.session_state.get('table1_df'),
        'shap_figs': st.session_state.get('shap_matplotlib_figs', {}),
        'include_llm': st.session_state.get('report_include_llm', False),
        'manuscript_primary_model': manuscript_primary_model,
        'best_model_by_metric': best_model_by_metric,
        'best_metric_name': best_metric_name,
        'export_primary': export_primary,
        'readiness': readiness,
    }


def render_export_readiness_audit(export_ctx: Dict[str, Any]) -> None:
    """Show what export can truthfully include before download."""
    status_icon = {'present': '✅', 'inferred': '🟡', 'missing': '❌'}
    status_label = {'present': 'Present', 'inferred': 'Inferred / recomputable', 'missing': 'Missing'}
    rows: List[Dict[str, str]] = []
    for artifact, info in export_ctx['readiness'].items():
        rows.append({
            'Artifact': artifact.replace('_', ' ').title(),
            'Status': f"{status_icon.get(info['status'], '•')} {status_label.get(info['status'], info['status'])}",
            'Detail': info['detail'],
        })

    st.subheader('Export Readiness Audit')
    st.caption('This audit freezes the current session state so the export reflects what is actually available, what can be recomputed, and what is still missing.')
    table(pd.DataFrame(rows), hide_index=True)

    present = sum(1 for info in export_ctx['readiness'].values() if info['status'] == 'present')
    inferred = sum(1 for info in export_ctx['readiness'].values() if info['status'] == 'inferred')
    missing = sum(1 for info in export_ctx['readiness'].values() if info['status'] == 'missing')
    st.info(f"Readiness summary: {present} present · {inferred} inferred/recomputable · {missing} missing")

    pick = export_ctx.get('export_primary') or {}
    manuscript_primary = export_ctx.get('manuscript_primary_model')
    if pick.get('marked'):
        msg = _primary_caption(pick)
        if manuscript_primary and manuscript_primary != pick.get('model'):
            msg += f" Manuscript-primary model currently selected: {_export_model_label(manuscript_primary)}."
        st.caption(msg)


def _build_manuscript_context(
    selected_for_report: List[str],
    selected_explain: List[str],
    include_results: bool,
    best_model: Optional[str],
) -> Dict[str, Any]:
    """Freeze manuscript-scoped facts once so markdown and LaTeX share the same boundary."""
    selected_results = {k: v for k, v in model_results.items() if k in selected_for_report} if include_results else None
    selected_bootstrap = {k: v for k, v in export_ctx['bootstrap_results'].items() if k in selected_for_report} if include_results else None
    selected_feature_names = st.session_state.get('selected_features')
    if selected_feature_names:
        workflow_feature_names = list(selected_feature_names)
    elif data_config and data_config.feature_cols:
        workflow_feature_names = list(data_config.feature_cols)
    else:
        x_train = st.session_state.get('X_train')
        x_train_columns = getattr(x_train, 'columns', None)
        if x_train_columns is not None:
            workflow_feature_names = list(x_train_columns)
        else:
            feature_names_state = st.session_state.get('feature_names')
            if feature_names_state is not None:
                workflow_feature_names = list(feature_names_state)
            else:
                workflow_feature_names = []
    train_n = len(st.session_state.get('X_train', []))
    val_n = len(st.session_state.get('X_val', []))
    test_n = len(st.session_state.get('X_test', []))
    data_filename = st.session_state.get('data_filename')
    data_source = st.session_state.get('data_source')
    dataset_descriptor = data_filename or data_source
    cohort_det = st.session_state.get('cohort_structure_detection')
    cohort_type = None
    if cohort_det is not None:
        cohort_type = getattr(cohort_det, 'final', None) or getattr(cohort_det, 'detected', None)
    target_stats = {}
    if df is not None and data_config and data_config.target_col in df.columns:
        target_series = pd.to_numeric(df[data_config.target_col], errors='coerce').dropna()
        if not target_series.empty:
            target_stats = {
                'mean': float(target_series.mean()),
                'std': float(target_series.std()) if len(target_series) > 1 else 0.0,
                'min': float(target_series.min()),
                'max': float(target_series.max()),
            }
    # The marked models this export includes, ranked on unseen rows; never on
    # the test set (`_get_export_primary`).
    scoped_pick = _get_export_primary(list(selected_for_report),
                                      data_config.task_type if data_config else None)
    scoped_best_model_by_metric = scoped_pick['model']
    scoped_best_metric_name = scoped_pick['criterion_name'] if scoped_pick['marked'] else None
    # Why the model the export calls primary is primary: the author's pick
    # among the marked models, or the marked model that ranks first.
    from ml.holdout_selection import carried_from_of, marked_primary_phrase
    _primary_used = best_model or scoped_best_model_by_metric
    _basis_label = _export_basis().label
    primary_selection_criteria = (
        marked_primary_phrase(scoped_pick['metric'], _basis_label, len(scoped_pick['marked']),
                              ranked_first=_primary_used == scoped_best_model_by_metric,
                              carried_from=carried_from_of(model_results))
        if _primary_used else '')

    top_features: List[str] = []
    perm_importance = st.session_state.get('permutation_importance') or {}
    abstract_model_key = best_model or scoped_best_model_by_metric
    if abstract_model_key and abstract_model_key in perm_importance:
        pi_data = perm_importance[abstract_model_key]
        feat_names = pi_data.get('feature_names', [])
        importances = pi_data.get('importances_mean', [])
        if len(feat_names) > 0 and len(importances) > 0 and len(feat_names) == len(importances):
            sorted_idx = sorted(range(len(importances)), key=lambda i: importances[i], reverse=True)
            top_features = [feat_names[i] for i in sorted_idx[:3]]

    from ml.publication import _resolve_workflow_feature_counts, generate_methods_from_log

    # `original` is the predictor list as offered, before any engineering or
    # selection. The selected list used to be passed here, so the "original"
    # count was the post-selection one and an engineering stage was read off
    # the gap between it and what selection screened.
    try:
        from utils.workflow_provenance import get_provenance as _gp_fc
        _upload_features = list(getattr(getattr(_gp_fc(), 'upload', None), 'feature_cols', None) or [])
    except Exception:
        _upload_features = []
    _logged_steps = generate_methods_from_log()
    _git_info_now = get_git_info()
    feature_counts = _resolve_workflow_feature_counts(
        workflow_feature_names,
        logged_steps=_logged_steps,
        data_config={'feature_cols': list(st.session_state.get('pre_fe_feature_cols')
                                          or _upload_features)},
    )

    return {
        'included_models': list(selected_for_report),
        'selected_model_results': selected_results,
        'selected_bootstrap_results': selected_bootstrap,
        'feature_names_for_manuscript': workflow_feature_names,
        'feature_counts': feature_counts,
        'manuscript_primary_model': best_model,
        'best_model_by_metric': scoped_best_model_by_metric,
        'best_metric_name': scoped_best_metric_name,
        'primary_selection_criteria': primary_selection_criteria,
        # Nothing in this export was chosen on the test set (D14).
        'selected_on_holdout': False,
        # What the Methods state that the draft never did: the methodology log
        # (stability selection's q, cutoff and bound; the rows explainability
        # and sensitivity used), whether the LASSO kept a predictor any class
        # used, and each model's imputation as its pipeline was built.
        # Whether a test set was sealed at upload; without one nothing scored on
        # the test rows is held-out, and the draft says so.
        'test_set_sealed': _test_set_sealed(),
        # The outcome events in each partition, for a two-class outcome, counted
        # as the TRIPOD+AI checklist counts them (item 21).
        'events_by_partition': _events_by_partition(),
        'logged_steps': _logged_steps,
        # The versions the reproducibility manifest records, for the Methods.
        'software_versions': _software_versions(),
        'app_version': _git_info_now.get('app_version'),
        'code_commit': _git_info_now.get('commit'),
        'lasso_any_class': any(
            str(getattr(r, 'method', '')).upper() == 'LASSO'
            and (getattr(r, 'details', None) or {}).get('selected_if')
            for r in (st.session_state.get('feature_selection_results') or [])),
        'missing_data_by_model': {
            mk: {'numeric_imputation': cfg.get('numeric_imputation'),
                 'categorical_imputation': cfg.get('categorical_imputation'),
                 'numeric_missing_indicators': bool(cfg.get('numeric_missing_indicators'))}
            for mk, cfg in (st.session_state.get('preprocessing_config_by_model') or {}).items()
            if isinstance(cfg, dict) and mk in (trained_models or {})},
        # Each reported model's test-set headline, composed once from its full
        # result: for classification the AUC with its interval, the calibration
        # slope and calibration-in-the-large, then F1 and accuracy at the 0.5
        # threshold (`ml.headline_metrics`), as Train & Compare shows them.
        'test_headline_by_model': _headline_by_model(
            data_config.task_type if data_config else 'regression',
            selected_results or {}, selected_bootstrap or {}),
        # Every model trained. The prose lists these and then names the marked
        # ones; the scores above stay restricted to the marked ones.
        'models_trained': list(trained_models.keys()),
        # The models marked for the paper (the only ones the test set was
        # opened for). Left out when a restored session holds marks whose test results were
        # not restored: "none was marked" would then be false.
        **({'models_marked': _opened_models(_all_model_results)}
           if (_opened_models(_all_model_results)
               or not _restored_openings(_all_model_results)) else {}),
        # Why no primary model was named, when none was: a tie among the marked
        # models on the metric that ranks them.
        'primary_tied': list(scoped_pick.get('tied') or []),
        'primary_tie_criterion': scoped_pick.get('criterion_name') or '',
        'explainability_methods': list(selected_explain),
        # MISC-028. THE THIRD PRODUCER, AND IT SAYS SO NOW. `analysis_total` is
        # the literal sum on the line below the three terms the validator's
        # split check adds up, so *Split counts reconcile to analysis
        # population* is an identity on this door and always was — the same
        # defect the Guided producer carried, reached by a different route.
        #
        # It is ANNOTATED rather than repaired: there is no second count of
        # this cohort anywhere in the Classic session to reconcile against, and
        # inventing one here would be a number the validator then confirms
        # against the arithmetic it came from. Naming the derivation lets the
        # check declare itself instead of reporting scrutiny it did not apply.
        # Nothing user-facing moves — `validation_report.passed` and therefore
        # `exports_blocked` read `status`, which is untouched.
        'population_counts': {
            'upload_total': len(df) if df is not None else 0,
            'analysis_total': train_n + val_n + test_n,
            'train_n': train_n,
            'val_n': val_n,
            'test_n': test_n,
            'analysis_total_source': 'split',
            'split_source': 'split',
        },
        'dataset_descriptor': dataset_descriptor,
        'cohort_type': cohort_type,
        'target_stats': target_stats,
        'top_features': top_features,
        'baseline_results': _summarize_baselines(),
        # Sticky: a manuscript is only quarantine-clean if EVERY surviving
        # result was computed with the lockbox on. 'exploratory_used' is set
        # when the mode is enabled and cleared only by the downstream reset,
        # so toggling the mode off cannot launder exploratory results.
        'exploratory_mode': bool(st.session_state.get('exploratory_mode', False)
                                 or st.session_state.get('exploratory_used', False)),
        # One sample-size sentence for both exports, with its AUDIT-022 gate:
        # the markdown report and the LaTeX Strengths read this, not their own.
        # The column Table 1 is stratified by (EDA's parked choice), so the
        # Table 1 check does not look for it among the rows.
        'table1_group': _export_table1_settings()['group'],
        'sample_size_claim': _export_sample_size_claim({
            'analysis_total': train_n + val_n + test_n,
            'train_n': train_n, 'val_n': val_n, 'test_n': test_n,
        }),
    }


def _software_versions() -> Dict[str, str]:
    """Python and the packages the analysis ran on, as the manifest records them."""
    import platform
    versions: Dict[str, str] = {'python': platform.python_version()}
    for _pkg in ('numpy', 'pandas', 'sklearn', 'scipy', 'statsmodels',
                 'streamlit', 'torch', 'xgboost', 'lightgbm', 'shap', 'optuna'):
        try:
            _mod = __import__(_pkg)
            versions[_pkg] = str(getattr(_mod, '__version__', 'unknown'))
        except Exception:
            pass
    return versions


def _build_reproducibility_manifest() -> Dict[str, Any]:
    """Software versions, seeds, and a content hash of the analysis data.

    The LaTeX supplementary promises reviewers that the exported package
    contains exactly these; this function is what makes that claim true.
    """
    import hashlib as _hashlib

    versions = _software_versions()

    data_hash = None
    n_rows = n_cols = None
    try:
        _active_df = get_data()
        if _active_df is not None:
            row_hashes = pd.util.hash_pandas_object(_active_df, index=False)
            data_hash = _hashlib.sha256(row_hashes.values.tobytes()).hexdigest()
            n_rows, n_cols = int(_active_df.shape[0]), int(_active_df.shape[1])
    except Exception:
        pass

    _split_cfg = st.session_state.get('split_config')
    # `SWEEP-023`: `or 42` rewrote seed 0 — a legitimate, common choice — as 42
    # in the manifest a reviewer re-runs the study from. Absence is the only
    # thing that falls back; 0 is a value.
    _seed = getattr(_split_cfg, 'random_state', None)
    if _seed is None:
        _seed = st.session_state.get('random_seed')
    out = {
        'software_versions': versions,
        'random_seed': 42 if _seed is None else int(_seed),
        'data_sha256': data_hash,
        'data_shape': {'rows': n_rows, 'columns': n_cols},
    }
    # data_shape.rows and data_sha256 describe the COHORT when a one-group run
    # is active. A reviewer re-running the manifest against the study file gets
    # a different row count and a different hash and has nothing to tell them
    # why. Name the restriction that produced these numbers.
    try:
        from utils.cohorts import active_cohort as _man_run
        _run = _man_run()
        if _run is not None:
            out['cohort_restriction'] = {
                'column': str(_run.get('column', '')),
                'value': str(_run.get('label', '')),
                'n_analyzed': int(_run.get('n_rows', 0)),
                'n_study': int(_run.get('n_total', 0)),
                'note': ('data_sha256 and data_shape describe this group only, '
                         'not the whole study.'),
            }
    except Exception:
        pass
    return out


def _summarize_baselines() -> Optional[Dict[str, Dict[str, Any]]]:
    """Plain-metric summary of the null/simple baselines for export."""
    baselines = st.session_state.get('baseline_results') or {}
    out: Dict[str, Dict[str, Any]] = {}
    for bname, bres in baselines.items():
        if not isinstance(bres, dict):
            continue
        metrics = bres.get('metrics') or {}
        summary = {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))}
        if summary:
            out[bname] = {
                'metrics': summary,
                'description': bres.get('description', ''),
                # `MODELS-009`: the comparator's preprocessing travels with the
                # comparator's numbers. This summary dropped it, so the LaTeX
                # sentence claiming the baselines were evaluated "on the same
                # held-out test set" could never name the recipe they went
                # through — a different recipe from the models they anchor.
                'preprocessing': bres.get('preprocessing', ''),
            }
    return out or None


def _build_analysis_cohort_df() -> Tuple[pd.DataFrame, Optional[str]]:
    """The REALIZED analysis cohort — the rows the split actually used.

    `CONTRACT-021` / `STATE-031`: this used to re-derive the cohort from the
    frame `get_data()` currently returns — drop a missing target, then recompute
    the target-trim quantiles over the WHOLE frame and drop both tails. That is
    a second implementation of a decision `ml/splits.make_split` already made,
    and the two do not agree: the split computes the trim thresholds from
    TRAINING rows only when a lockbox applies and never drops a sealed test row,
    so the re-derived cohort is a different population from the one the models
    were fitted and evaluated on. Table 1 and the manuscript N described it
    anyway, with no warning.

    The cohort is now read from the labels the split recorded. When no split has
    been recorded, or the frame no longer holds those rows, this returns the
    refusal instead of a plausible number — `(empty frame, reason)`.
    """
    from ml.splits import SplitIdentityError, resolve_analysis_cohort

    if df is None:
        return pd.DataFrame(), 'There is no active dataset to build the analysis cohort from.'

    labels: List[Any] = []
    for _part in ('train', 'val', 'test'):
        labels.extend(st.session_state.get(f'{_part}_row_labels') or [])
    if not labels:
        return pd.DataFrame(), (
            'No analysis cohort has been recorded: the manuscript population is the '
            'population the split used, and no split is on record. Run Prepare Splits '
            'on the Train & Compare page.'
        )

    try:
        return resolve_analysis_cohort(df, labels), None
    except SplitIdentityError as exc:
        return pd.DataFrame(), str(exc)


def _table1_readiness() -> Tuple[str, str]:
    """Return readiness state for manuscript Table 1 generation."""
    feature_names = st.session_state.get('selected_features') or (data_config.feature_cols if data_config else [])
    analysis_df, cohort_refusal = _build_analysis_cohort_df()
    if cohort_refusal:
        return 'missing', cohort_refusal
    available_features = [feature for feature in feature_names if feature in analysis_df.columns]
    if analysis_df.empty:
        return 'missing', 'Analysis cohort is unavailable for Table 1 generation.'
    if not available_features:
        return 'missing', 'No finalized predictor set is available for Table 1 generation.'
    return 'present', (
        f"Table 1 can be regenerated from the analysis cohort "
        f"(N={len(analysis_df):,}) using {len(available_features)} finalized predictors."
    )


def _build_manuscript_table1(
    manuscript_context: Dict[str, Any],
) -> Tuple[Optional[pd.DataFrame], Dict[str, Any], Optional[Any]]:
    """Generate the manuscript Table 1 from the analysis cohort and finalized predictors."""
    analysis_df, cohort_refusal = _build_analysis_cohort_df()
    feature_names = list(manuscript_context.get('feature_names_for_manuscript') or [])
    if cohort_refusal:
        # No Table 1 rather than a Table 1 about a population nobody modeled.
        return None, {'cohort_unavailable': cohort_refusal}, None
    if analysis_df.empty or not feature_names:
        return None, {}, None

    # EDA's Table 1 settings, parked where they outlive the EDA widgets: the
    # widget keys this read are removed as soon as EDA is left, so the export's
    # Table 1 was never stratified and never showed SMD or tests by choice.
    from utils.table1_settings import export_table1_features, export_table1_settings
    _t1 = export_table1_settings()
    grouping_var = _t1['group']
    if grouping_var in (None, "None") or grouping_var not in analysis_df.columns:
        grouping_var = None
    # Identifiers and join keys describe no one: "patient_id, median [IQR]".
    feature_names = [f for f in export_table1_features(feature_names) if f != grouping_var]
    if not feature_names:
        return None, {}, None

    from ml.table_one import generate_feature_table1

    table1_df, table1_metadata, table1_config = generate_feature_table1(
        analysis_df,
        feature_names,
        grouping_var=grouping_var,
        show_pvalues=_t1['show_pvalues'],
        show_smd=_t1['show_smd'],
        show_missing=_t1['show_missing'],
    )
    if table1_df is None or table1_df.empty:
        return None, table1_metadata, table1_config
    return table1_df, table1_metadata, table1_config


def _calibration_records_for_manuscript(
    included_models: List[str],
) -> Dict[str, Any]:
    """Per-model calibration artifacts for the models the manuscript includes.

    `MISC-102`. Session state is the only source: nothing writes calibration
    into workflow provenance, so there is no provenance record to prefer here
    the way `external_validation_record` prefers one. Models the author excluded
    from the report are dropped HERE rather than in the composer — a manuscript
    may not carry a calibration number for a model it does not report.
    """
    stored = st.session_state.get('calibration_results') or {}
    if not isinstance(stored, dict):
        return {}
    if not included_models:
        return {}
    included = set(included_models)
    return {k: v for k, v in stored.items() if k in included}


def _calibration_metrics_as_dict(cal: Any) -> Dict[str, float]:
    """The finite scalar calibration metrics on a record, whatever its type.

    Page 06 stores `CalibrationResult` dataclasses; a restored session may hand
    back plain dicts. Both must reach the manuscript, and neither may contribute
    an array or a name to a numeric table.
    """
    if cal is None:
        return {}
    if not isinstance(cal, dict):
        import dataclasses
        if dataclasses.is_dataclass(cal):
            cal = dataclasses.asdict(cal)
        else:
            cal = vars(cal) if hasattr(cal, '__dict__') else {}
    out: Dict[str, float] = {}
    for key, value in cal.items():
        if key in ('model_name', 'model', 'task_type', 'timestamp'):
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float, np.floating, np.integer)):
            continue
        if not np.isfinite(float(value)):
            continue
        out[key] = float(value)
    return out


def _build_methods_section_for_export(
    manuscript_context: Dict[str, Any],
) -> str:
    """Build the current methods/results draft directly from workflow state.

    Uses NarrativeEngine (provenance-driven) as the primary path.
    Falls back to generate_methods_section() when provenance is empty.
    """
    # --- Primary path: NarrativeEngine ---
    try:
        from utils.workflow_provenance import get_provenance
        from ml.narrative_engine import NarrativeEngine

        prov = get_provenance()
        completeness = prov.get_completeness()
        if any(completeness.values()):
            engine = NarrativeEngine(prov, _report_ledger, manuscript_context=manuscript_context)
            draft = engine.generate()
            return draft.to_markdown()
    except Exception as _ne_err:
        logger.warning(
            "NarrativeEngine failed — falling back to generate_methods_section: %s",
            _ne_err,
        )

    # --- Fallback: old session-state-based path ---
    from ml.publication import generate_methods_section

    train_n = len(st.session_state.get('X_train', []))
    val_n = len(st.session_state.get('X_val', []))
    test_n = len(st.session_state.get('X_test', []))

    prep_summary = st.session_state.get('preprocessing_summary') or {}
    prep_config_raw = st.session_state.get('preprocessing_config') or {}
    prep_config = dict(prep_summary) if prep_summary else dict(prep_config_raw)
    if prep_summary and prep_config_raw:
        merged_outliers = dict(prep_summary.get('outliers') or {})
        raw_outliers = prep_config_raw.get('outliers') or {}
        raw_params = raw_outliers.get('params') or {
            key: raw_outliers.get(key)
            for key in (
                'lower_percentile', 'upper_percentile', 'threshold',
                'mad_threshold', 'n_mad', 'multiplier', 'iqr_multiplier'
            )
            if raw_outliers.get(key) is not None
        }
        if raw_params:
            merged_outliers['params'] = raw_params
        if merged_outliers:
            prep_config['outliers'] = merged_outliers

    selected_for_report = manuscript_context.get('included_models', [])
    selected_results = manuscript_context.get('selected_model_results')
    selected_bootstrap = manuscript_context.get('selected_bootstrap_results')

    fs_results = st.session_state.get("feature_selection_results")
    fs_method = fs_results[0].method if fs_results else None

    first_result = next(iter((selected_results or model_results).values()), {})
    metrics_used = list(first_result.get('metrics', {}).keys()) or ["RMSE"]
    
    # Build split_strategy from split_config
    split_strategy = None
    if split_config:
        if split_config.use_time_split:
            split_strategy = "chronological"
        elif split_config.stratify:
            split_strategy = "stratified"
        else:
            split_strategy = "random"
    
    # Build model_hyperparameters — prefer explicit params, fallback to trained model objects
    model_hyperparameters = dict(st.session_state.get('selected_model_params', {}))
    # If explicit params are sparse, extract from trained model objects
    if not model_hyperparameters or all(not v for v in model_hyperparameters.values()):
        trained_models = st.session_state.get('trained_models', {})
        for model_key, model_obj in trained_models.items():
            if model_key in model_hyperparameters and model_hyperparameters[model_key]:
                continue  # already have explicit params
            try:
                params = model_obj.get_params() if hasattr(model_obj, 'get_params') else {}
                # Filter to publication-relevant params only
                key_lower = model_key.lower()
                relevant = {}
                if key_lower in ('ridge', 'lasso', 'elasticnet'):
                    for k in ('alpha', 'l1_ratio'):
                        if k in params:
                            relevant[k] = params[k]
                elif key_lower in ('histgb_reg', 'histgb_clf'):
                    for k in ('max_iter', 'max_depth', 'learning_rate', 'min_samples_leaf', 'max_leaf_nodes'):
                        if k in params and params[k] is not None:
                            relevant[k] = params[k]
                elif key_lower in ('rf', 'xgb', 'lgbm'):
                    for k in ('n_estimators', 'max_depth', 'learning_rate'):
                        if k in params and params[k] is not None:
                            relevant[k] = params[k]
                elif key_lower == 'nn':
                    for k in ('hidden_layer_sizes', 'learning_rate_init', 'max_iter', 'activation'):
                        if k in params and params[k] is not None:
                            relevant[k] = params[k]
                elif key_lower == 'svm':
                    for k in ('C', 'kernel', 'gamma'):
                        if k in params and params[k] is not None:
                            relevant[k] = params[k]
                elif key_lower == 'knn':
                    for k in ('n_neighbors', 'weights'):
                        if k in params and params[k] is not None:
                            relevant[k] = params[k]
                if relevant:
                    model_hyperparameters[model_key] = relevant
            except Exception as e:
                logger.debug("Could not extract hyperparameters for %s: %s", model_key, e)

    # Check methodology log for hyperparameter_optimization, and for the trial
    # count that went with it. The Methods sentence used to name "30 trials per
    # model" as a literal; the count is a user control now, so it travels with
    # the flag or the sentence does not name a number at all. `None` here means
    # the log predates the field, not that zero trials ran.
    hyperparameter_optimization = False
    hyperparameter_optimization_trials = None
    _hp_log = _report_ledger.get_methodology_log() or st.session_state.get('methodology_log', [])
    for entry in _hp_log:
        if entry.get('step') == 'Model Training':
            details = entry.get('details', {})
            if details.get('hyperparameter_optimization'):
                hyperparameter_optimization = True
                hyperparameter_optimization_trials = details.get('hyperopt_trials')
                break
    
    # Build missing_data_summary from dataset_profile or data_audit
    missing_data_summary = None
    profile = st.session_state.get('dataset_profile')
    if profile and hasattr(profile, 'n_features_with_missing'):
        # Build summary from profile
        total_features = profile.n_numeric + profile.n_categorical
        if profile.n_features_with_missing > 0:
            # Try to get per-feature missing rates
            data_audit = st.session_state.get('data_audit')
            if data_audit and 'missing_counts' in data_audit:
                missing_counts = data_audit['missing_counts']
                n_rows = len(df)
                missing_rates = {k: v / n_rows for k, v in missing_counts.items() if v > 0}
                if missing_rates:
                    min_rate = min(missing_rates.values())
                    max_rate = max(missing_rates.values())
                    missing_data_summary = {
                        'n_features_with_missing': profile.n_features_with_missing,
                        'total_features': total_features,
                        'min_missing_rate': min_rate,
                        'max_missing_rate': max_rate,
                        # The feature COUNT comes from the profile, which page 02
                        # computes on training rows only when a lockbox exists;
                        # the RATES come from data_audit over the whole frame.
                        # Two populations in one sentence, so the sentence has to
                        # say which is which.
                        **_profile_scope_fields(),
                        'rates_row_scope': 'all',
                        'rates_n_rows': int(n_rows),
                    }
                else:
                    missing_data_summary = {
                        'n_features_with_missing': profile.n_features_with_missing,
                        'total_features': total_features,
                        **_profile_scope_fields(),
                    }
    
    # Fallback: check data_audit directly
    if not missing_data_summary:
        data_audit = st.session_state.get('data_audit')
        if data_audit and 'missing_counts' in data_audit:
            missing_counts = data_audit['missing_counts']
            features_with_missing = sum(1 for v in missing_counts.values() if v > 0)
            if features_with_missing > 0:
                n_rows = len(df)
                missing_rates = {k: v / n_rows for k, v in missing_counts.items() if v > 0}
                total_features = len(st.session_state.get('selected_features') or data_config.feature_cols) if data_config else len(missing_counts)
                if missing_rates:
                    min_rate = min(missing_rates.values())
                    max_rate = max(missing_rates.values())
                    missing_data_summary = {
                        'n_features_with_missing': features_with_missing,
                        'total_features': total_features,
                        'min_missing_rate': min_rate,
                        'max_missing_rate': max_rate,
                    }

    # Final fallback: compute directly from the dataframe
    if not missing_data_summary and df is not None:
        try:
            feature_cols = list(st.session_state.get('selected_features') or data_config.feature_cols) if data_config else list(df.columns)
            feature_df = df[feature_cols] if all(c in df.columns for c in feature_cols) else df
            missing_per_col = feature_df.isnull().sum()
            cols_with_missing = missing_per_col[missing_per_col > 0]
            if len(cols_with_missing) > 0:
                n_rows = len(feature_df)
                rates = (cols_with_missing / n_rows)
                missing_data_summary = {
                    'n_features_with_missing': len(cols_with_missing),
                    'total_features': len(feature_cols),
                    'min_missing_rate': rates.min(),
                    'max_missing_rate': rates.max(),
                }
        except Exception as e:
            logger.debug("Could not build missing_data_summary: %s", e)

    _ledger_narratives = _report_ledger.to_manuscript_narrative() or None
    return generate_methods_section(
        data_config={
            'feature_cols': list(st.session_state.get('selected_features') or data_config.feature_cols) if data_config else [],
            'target_col': data_config.target_col if data_config else '',
        },
        preprocessing_config=prep_config,
        model_configs={name: {} for name in selected_for_report},
        split_config=split_config if split_config else {},
        cv_folds=st.session_state.get('cv_folds', 5) if st.session_state.get('use_cv', False) else None,
        # AUDIT-026. Passed explicitly rather than left to be derived from
        # `selected_results`, which is None whenever the user excluded results
        # from the report — the CV question would then be unanswerable for a
        # reason that has nothing to do with CV. `model_results` is the full
        # trained set and is present either way.
        cv_models_run=[
            name for name, res in (model_results or {}).items()
            if isinstance(res, dict) and res.get('cv_results')
        ] if model_results else None,
        n_total=len(df),
        n_train=train_n,
        n_val=val_n,
        n_test=test_n,
        feature_names=manuscript_context.get('feature_names_for_manuscript', []),
        target_name=data_config.target_col,
        task_type=data_config.task_type or "regression",
        metrics_used=metrics_used,
        feature_selection_method=fs_method,
        selected_model_results=selected_results,
        bootstrap_results=selected_bootstrap,
        best_model_name=manuscript_context.get('manuscript_primary_model'),
        explainability_methods=manuscript_context.get('explainability_methods'),
        # `MISC-102`: the composer has carried a Calibration block since it was
        # written; nothing ever passed it the results, so the block was dead and
        # calibration numbers computed on page 06 never reached the draft.
        calibration_results=_calibration_records_for_manuscript(selected_for_report),
        random_seed=st.session_state.get("random_seed", 42),
        manuscript_context=manuscript_context,
        model_hyperparameters=model_hyperparameters,
        hyperparameter_optimization=hyperparameter_optimization,
        hyperparameter_optimization_trials=hyperparameter_optimization_trials,
        split_strategy=split_strategy,
        missing_data_summary=missing_data_summary,
        ledger_narratives=_ledger_narratives,
    )


def _build_explainability_summary_for_export(manuscript_context: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Collect explainability outputs for both validation and LaTeX export."""
    explainability_summary: Dict[str, Any] = {}
    perm_imp = st.session_state.get('permutation_importance', {}) or {}
    shap_results = st.session_state.get('shap_results', {}) or {}
    calibration_results = st.session_state.get('calibration_results', {}) or {}

    if perm_imp:
        explainability_summary['permutation_importance_available'] = True
        best_model_key = manuscript_context.get('manuscript_primary_model') or manuscript_context.get('best_model_by_metric')
        if best_model_key and best_model_key in perm_imp:
            pi_data = perm_imp[best_model_key]
            feat_names_raw = pi_data.get('feature_names')
            importances_raw = pi_data.get('importances_mean')
            feat_names = list(feat_names_raw) if feat_names_raw is not None else []
            importances = list(importances_raw) if importances_raw is not None else []
            if feat_names and importances and len(feat_names) == len(importances):
                sorted_idx = sorted(range(len(importances)), key=lambda i: importances[i], reverse=True)
                explainability_summary['top_features'] = [feat_names[i] for i in sorted_idx[:10]]

    if shap_results:
        explainability_summary['shap_available'] = True

    if calibration_results:
        best_model_key = manuscript_context.get('manuscript_primary_model') or manuscript_context.get('best_model_by_metric')
        if best_model_key and best_model_key in calibration_results:
            explainability_summary['calibration_metrics'] = _calibration_metrics_as_dict(
                calibration_results[best_model_key])
        # `MISC-102`: page 06 calibrates every eligible model, and the LaTeX
        # export reported the primary one only — a Calibration subsection that
        # names one model while the Results table names five reads as a claim
        # about all of them. Restricted to the included models for the same
        # reason the methods composer's records are.
        included = set(manuscript_context.get('included_models') or [])
        by_model = {
            name: _calibration_metrics_as_dict(cal)
            for name, cal in calibration_results.items()
            if not included or name in included
        }
        by_model = {name: m for name, m in by_model.items() if m}
        if by_model:
            explainability_summary['calibration_by_model'] = by_model

    return explainability_summary or None


def _seed_stability_records() -> List[Dict[str, Any]]:
    """What page 08 logged about the seed sweep: one record per model.

    `MISC-104`. The frame under `sensitivity_seed_results` holds every re-seeded
    model in one table — the primary model keeps the bare metric column and the
    others carry a `" [key]"` suffix (pages/08:37) — and the column names are
    the only record of which model a column belongs to once it is stored. The
    log says which model was primary and which metric was swept; without it the
    export cannot name either, and an unnamed number is what this finding is
    about.
    """
    log = _report_ledger.get_methodology_log() or st.session_state.get('methodology_log', [])
    records = []
    for entry in log:
        if entry.get('step') != 'Sensitivity Analysis':
            continue
        if 'seed' not in str(entry.get('action', '')).lower():
            continue
        details = entry.get('details', {}) or {}
        if details.get('model'):
            records.append(details)
    return records


def _seed_stability_by_model(
    df_seeds: pd.DataFrame,
    metric: str,
    primary_model: str,
) -> List[Dict[str, Any]]:
    """Per-model spread for `metric`, read back out of the combined frame.

    The same decomposition page 08 renders on screen (`_seed_summary_table`),
    rebuilt here because a page module cannot be imported. A model whose column
    holds fewer than two finite values is omitted: a coefficient of variation
    over one seed is not a spread.
    """
    import re as _re

    pattern = _re.compile(rf"^{_re.escape(metric)} \[(.+)\]$")
    columns: List[Tuple[str, str]] = []
    if metric in df_seeds.columns:
        columns.append((primary_model, metric))
    for col in df_seeds.columns:
        matched = pattern.match(str(col))
        if matched:
            columns.append((matched.group(1), str(col)))

    rows = []
    for model_key, col in columns:
        values = pd.to_numeric(df_seeds[col], errors='coerce').dropna()
        if len(values) < 2:
            continue
        mean = float(values.mean())
        rows.append({
            'model': model_key,
            'metric': metric,
            'n_seeds': int(len(values)),
            'mean': mean,
            'sd': float(values.std()),
            'min': float(values.min()),
            'max': float(values.max()),
            'cv_percent': (float(values.std()) / abs(mean) * 100) if mean != 0 else 0.0,
        })
    return rows


def _build_sensitivity_summary_for_export() -> Optional[Dict[str, Any]]:
    """Collect sensitivity-analysis outputs for both validation and LaTeX export."""
    sensitivity_summary: Dict[str, Any] = {}
    seed_sensitivity = st.session_state.get('sensitivity_seed_results')
    if seed_sensitivity is not None and not seed_sensitivity.empty:
        # `MISC-104`. The headline number used to be whichever metric column
        # sorted first, attributed to no model at all — page 08 sweeps every
        # eligible model, so "a coefficient of variation of 3.1% across seeds"
        # named neither the model it describes nor the metric it varies. The
        # log's LAST seed record is the primary model (pages/08 writes the
        # primary last, deliberately).
        records = _seed_stability_records()
        primary_model = str(records[-1].get('model')) if records else ''
        metric = str(records[-1].get('metric') or '') if records else ''
        metric_cols = [c for c in seed_sensitivity.columns if c not in ('seed', '_error')]
        if metric not in seed_sensitivity.columns:
            # No usable record: fall back to the first metric column and stay
            # silent about whose it is rather than guessing a model.
            metric = metric_cols[0] if metric_cols else ''
            primary_model = ''
        if metric:
            metric_vals = pd.to_numeric(seed_sensitivity[metric], errors='coerce').dropna()
            if len(metric_vals) > 1:
                cv_pct = (metric_vals.std() / metric_vals.mean() * 100) if metric_vals.mean() != 0 else 0
                seed_stability: Dict[str, Any] = {
                    'cv_percent': cv_pct,
                    'range': f"{metric_vals.min():.4f} to {metric_vals.max():.4f}",
                    'metric': metric,
                    'n_seeds': int(len(metric_vals)),
                }
                if primary_model:
                    seed_stability['model'] = primary_model
                    by_model = _seed_stability_by_model(
                        seed_sensitivity, metric, primary_model)
                    if len(by_model) > 1:
                        seed_stability['by_model'] = by_model
                sensitivity_summary['seed_stability'] = seed_stability

    feature_dropout = st.session_state.get('sensitivity_feature_dropout')
    if feature_dropout is not None:
        sensitivity_summary['feature_dropout_conducted'] = True

    return sensitivity_summary or None


def _build_stat_validation_summary_for_export() -> Optional[List[Dict[str, Any]]]:
    """Collect statistical validation outputs for both validation and LaTeX export."""
    stat_validation_summary = []
    methodology_log = _report_ledger.get_methodology_log() or st.session_state.get('methodology_log', [])
    for entry in methodology_log:
        if entry.get('step') == 'Statistical Validation':
            details = entry.get('details', {})
            action = entry.get('action', '')
            stat_validation_summary.append({
                'test_name': details.get('test_name') or action,
                'variable': details.get('variable', 'unknown variable'),
                'statistic': details.get('statistic'),
                'p_value': details.get('p_value'),
            })

    return stat_validation_summary or None


def _prepare_table1_for_latex_export(table1_df: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    """Return a copy of Table 1 with any custom statistical-test footnotes applied."""
    if table1_df is None:
        return None

    table1_df_local = table1_df.copy()
    custom_tests = st.session_state.get('custom_table1_tests', [])
    if not custom_tests:
        st.session_state.pop('table1_custom_test_footnotes', None)
        return table1_df_local

    footnotes = []
    for idx, test in enumerate(custom_tests, start=1):
        var_name = test['variable']
        mask = table1_df_local.index.str.contains(var_name, case=False, na=False)
        if mask.any():
            first_match_idx = table1_df_local.index[mask][0]
            current_label = str(first_match_idx)
            table1_df_local = table1_df_local.rename(index={first_match_idx: f"{current_label}^{idx}"})
            p_str = format_pvalue(test['p_value'])
            footnotes.append(f"^{idx} {test['test']}: {test['statistic']}, p={p_str} ({test['note']})")

    if footnotes:
        st.session_state['table1_custom_test_footnotes'] = footnotes
    else:
        st.session_state.pop('table1_custom_test_footnotes', None)

    return table1_df_local


from ml.latex_report import compile_latex_to_pdf as _compile_latex_to_pdf


def _build_latex_export_bundle(
    selected_for_report: List[str],
    selected_explain: List[str],
    include_results: bool,
    best_model: Optional[str],
) -> Dict[str, Any]:
    """Build the exact manuscript bundle used by both validation and LaTeX export."""
    manuscript_context = _build_manuscript_context(
        selected_for_report=selected_for_report,
        selected_explain=selected_explain,
        include_results=include_results,
        best_model=best_model,
    )
    methods_text = _build_methods_section_for_export(manuscript_context)
    manuscript_table1_df, manuscript_table1_metadata, manuscript_table1_config = _build_manuscript_table1(
        manuscript_context
    )

    bundle = {
        'manuscript_context': manuscript_context,
        'methods_text': methods_text,
        'table1_df_local': _prepare_table1_for_latex_export(manuscript_table1_df),
        'table1_metadata': manuscript_table1_metadata,
        'table1_config': manuscript_table1_config,
        'bootstrap_results': manuscript_context.get('selected_bootstrap_results') or {},
        'explainability_summary': _build_explainability_summary_for_export(manuscript_context),
        'sensitivity_summary': _build_sensitivity_summary_for_export(),
        'stat_validation_summary': _build_stat_validation_summary_for_export(),
        'train_n': len(st.session_state.get('X_train', [])),
        'val_n': len(st.session_state.get('X_val', [])),
        'test_n': len(st.session_state.get('X_test', [])),
    }

    st.session_state["methods_section"] = methods_text
    st.session_state["manuscript_export_context"] = manuscript_context
    st.session_state["manuscript_table1_df"] = bundle['table1_df_local']
    st.session_state["manuscript_table1_metadata"] = manuscript_table1_metadata

    return bundle


def _build_validation_report_text(bundle: Dict[str, Any]) -> str:
    """Build markdown validation text from the same frozen manuscript bundle as LaTeX export."""
    from ml.latex_report import _build_structured_abstract_sections

    manuscript_context = bundle['manuscript_context']
    abstract_sections = _build_structured_abstract_sections(
        task_type=data_config.task_type or "regression",
        target_name=data_config.target_col,
        n_total=len(df),
        n_train=bundle['train_n'],
        n_val=bundle['val_n'],
        n_test=bundle['test_n'],
        model_results=manuscript_context.get('selected_model_results'),
        bootstrap_results=bundle['bootstrap_results'],
        manuscript_context=manuscript_context,
        feature_names=manuscript_context.get('feature_names_for_manuscript'),
    )

    report_lines = [
        "## Abstract (Draft)",
        "",
        f"**Background/Objective:** {abstract_sections['background_objective']}",
        "",
        f"**Methods:** {abstract_sections['methods']}",
        "",
        f"**Results:** {abstract_sections['results']}",
        "",
        f"**Conclusions:** {abstract_sections['conclusions']}",
        "",
        bundle['methods_text'].strip(),
    ]

    return "\n".join(line for line in report_lines if line is not None)


def _events_by_partition() -> Dict[str, Any]:
    """{'event', 'counts': {partition: n}} for a two-class outcome, else {}."""
    try:
        from ml.tripod_ai import _event, _split_arrays
        if (data_config.task_type if data_config else '') != 'classification':
            return {}
        arrays = _split_arrays(st.session_state)
        code, name = _event(st.session_state)
        if arrays is None or code is None:
            return {}
        return {'event': name,
                'counts': {k: int((a == code).sum()) for k, a in arrays.items() if a.size}}
    except Exception:
        return {}


def _test_set_sealed() -> bool:
    """Whether a test set was sealed at upload (the lockbox exists).

    Exploratory mode is disclosed on its own; this is the case where nothing was
    sealed at all, and any target-aware step run before training saw the test rows.
    """
    from utils.test_lockbox import get_lockbox, is_exploratory
    return get_lockbox() is not None or is_exploratory()


def _held_word() -> str:
    """'held-out ' when a test set was sealed at upload, else ''."""
    return "held-out " if _test_set_sealed() else ""


def _report_headline(model_key: str) -> List[Tuple[str, str, Optional[Tuple[float, float]]]]:
    """One opened model's test-set headline for report.md (`ml.headline_metrics`)."""
    from ml.headline_metrics import headline_by_model
    result = (model_results or {}).get(model_key)
    if not isinstance(result, dict):
        return []
    return headline_by_model(data_config.task_type if data_config else 'regression',
                             {model_key: result},
                             st.session_state.get('bootstrap_results') or {}).get(model_key, [])


def generate_report(export_ctx: Dict[str, Any], title: str = "Tabular ML Lab Report") -> str:
    """Generate markdown report with improved structure and aesthetics."""
    report_lines = []
    from ml.latex_report import _build_structured_abstract_sections

    data_config = export_ctx['data_config']
    split_config = export_ctx['split_config']
    trained_models = export_ctx['trained_models']
    model_results = export_ctx['model_results']
    profile = export_ctx['profile']
    # coach_output deprecated — using unified ledger
    pipeline = export_ctx['pipeline']
    pipelines_by_model = export_ctx['pipelines_by_model']
    configs_by_model = export_ctx['configs_by_model']
    feature_names = export_ctx['feature_names']

    git_info = get_git_info()
    
    # Header with metadata
    report_lines.append(f"# {title}")
    report_lines.append("")
    report_lines.append(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report_lines.append(f"**App Version:** {git_info.get('app_version', 'unknown')}")
    # The commit is the half of the version that identifies the CODE; the
    # app_version string moves once a release (`DRIVE8-31`).
    report_lines.append(f"**Code Version:** {git_info.get('commit', 'unknown')}")
    report_lines.append(f"**Random Seed:** {st.session_state.get('random_seed', 42)}")
    report_lines.append("")
    report_lines.append("---")
    report_lines.append("")
    
    # Executive Summary
    report_lines.append("## Executive Summary")
    report_lines.append("")
    
    # Primary model summary: a model marked for the paper, ranked on unseen
    # rows when several were marked (`_get_export_primary`), never on the test set.
    best_model_key = export_ctx.get('best_model_by_metric')
    best_metric_name = export_ctx.get('best_metric_name')
    manuscript_primary_model = export_ctx.get('manuscript_primary_model')
    if best_model_key and best_model_key in model_results:
        best_model_result = model_results[best_model_key]
        report_lines.append(f"**Primary model:** {_primary_caption(export_ctx.get('export_primary') or {}).split(': ', 1)[-1]}")
        if data_config.task_type == 'regression':
            if best_model_result['metrics'].get('RMSE') is not None:
                report_lines.append(f"**Test RMSE:** {best_model_result['metrics']['RMSE']:.4f}")
            if best_model_result['metrics'].get('R2') is not None:
                report_lines.append(f"**Test R²:** {best_model_result['metrics']['R2']:.4f}")
            # `MINE-027`: the manuscript half. A truncated denominator that
            # reached only a Streamlit warning on the training page is not
            # disclosed to the reader of the export — and these two numbers are
            # what gets quoted.
            _best_scoring = best_model_result.get('test_scoring')
            if _best_scoring:
                report_lines.append(
                    f"**Test-set scoring:** computed on "
                    f"{_best_scoring['n_scored']:,} of {_best_scoring['n_pairs']:,} "
                    f"held-out rows; {_best_scoring['n_dropped_nonfinite']:,} "
                    f"non-finite prediction pair(s) were excluded (usually a "
                    f"degenerate target back-transform). The metrics above are "
                    f"not computed on the full held-out set."
                )
        else:
            # Discrimination and calibration first, then F1 and accuracy at the
            # 0.5 threshold, named as Train & Compare names them. This printed
            # accuracy and an unlabeled F1 as the headline.
            from ml.headline_metrics import cell as _cell
            for _label, _value, _ci in _report_headline(best_model_key):
                report_lines.append(f"**Test {_label}"
                                    f"{' [95% CI]' if _ci else ''}:** {_cell(_value, _ci)}")
    if manuscript_primary_model:
        report_lines.append(f"**Manuscript Primary Model:** {_export_model_label(manuscript_primary_model)}")
        if best_model_key and manuscript_primary_model != best_model_key:
            report_lines.append("**Note:** The manuscript primary model is not the marked model "
                                "that ranks first on unseen rows; you named it primary.")
    
    report_lines.append("")
    
    # Key findings
    if profile and profile.warnings:
        report_lines.append("**Key Data Warnings:**")
        for w in profile.warnings[:3]:
            report_lines.append(f"- {w.short_message}")
        report_lines.append("")
    
    report_lines.append("---")
    report_lines.append("")

    # Abstract (Draft) - auto-scaffold from known facts
    report_lines.append("## Abstract (Draft)")
    report_lines.append("")

    train_n = len(st.session_state.get('X_train', []))
    val_n = len(st.session_state.get('X_val', []))
    test_n = len(st.session_state.get('X_test', []))
    manuscript_context = st.session_state.get("manuscript_export_context")
    if manuscript_context is None:
        manuscript_context = _build_manuscript_context(
            selected_for_report=list(model_results.keys()),
            selected_explain=[],
            include_results=True,
            best_model=manuscript_primary_model,
        )
    abstract_sections = _build_structured_abstract_sections(
        task_type=data_config.task_type or "regression",
        target_name=data_config.target_col,
        n_total=len(df),
        n_train=train_n,
        n_val=val_n,
        n_test=test_n,
        model_results=manuscript_context.get('selected_model_results'),
        bootstrap_results=manuscript_context.get('selected_bootstrap_results'),
        manuscript_context=manuscript_context,
        feature_names=manuscript_context.get('feature_names_for_manuscript'),
    )

    report_lines.append(f"**Background/Objective:** {abstract_sections['background_objective']}")
    report_lines.append("")
    report_lines.append(f"**Methods:** {abstract_sections['methods']}")
    report_lines.append("")
    report_lines.append(f"**Results:** {abstract_sections['results']}")
    report_lines.append("")
    report_lines.append(f"**Conclusions:** {abstract_sections['conclusions']}")
    report_lines.append("")
    
    report_lines.append("---")
    report_lines.append("")
    
    # Dataset Summary
    report_lines.append("## Dataset Summary")
    report_lines.append("")
    report_lines.append("| Property | Value |")
    report_lines.append("|----------|-------|")
    # WHOSE rows. `df` is the active cohort's frame — `get_data()` filters it —
    # so an unlabeled "Rows: 319" beside a 600-person study is a number a
    # reader takes for the study's N and a researcher copies into an abstract.
    from utils.cohorts import active_cohort as _active_cohort
    _run = _active_cohort()
    if _run is not None:
        report_lines.append(
            f"| Rows | {len(df):,} "
            f"({_run['column']} = {_run['label']}; "
            f"{_run.get('n_total', len(df)):,} in the whole study) |")
    else:
        report_lines.append(f"| Rows | {len(df):,} |")
    # The rows are the data; the sample size is the analysis cohort and its
    # partition (owner decision, Dec 2026).
    from ml.sample_size_claim import split_cohort_phrase as _split_cohort_phrase
    _pop_summary = (manuscript_context or {}).get('population_counts', {}) or {}
    _cohort_summary = _split_cohort_phrase(
        _pop_summary.get('train_n'), _pop_summary.get('val_n'),
        _pop_summary.get('test_n'), _pop_summary.get('analysis_total'))
    if _cohort_summary:
        report_lines.append(f"| Analysis cohort | {_cohort_summary} |")
    # Labeled the same way the Rows line above it is, and for the same
    # reason: inside a cohort the number of predictors the models were fitted
    # on is not the number selected, because the ones that go constant in this
    # group are left out. An unlabeled count is the one a reader writes down.
    from utils.cohorts import training_features as _training_features
    _sel_features = list(st.session_state.get('selected_features')
                         or data_config.feature_cols)
    _fit_features = _training_features(_sel_features)
    _flat_features = [c for c in _sel_features if c not in _fit_features]
    if _flat_features and _run is not None:
        report_lines.append(
            f"| Features | {len(_fit_features)} "
            f"({len(_sel_features)} selected; "
            f"{', '.join(map(str, _flat_features))} constant in "
            f"{_run['column']} = {_run['label']} and left out of this group's "
            f"models) |")
    else:
        report_lines.append(f"| Features | {len(_sel_features)} |")
    report_lines.append(f"| Target | `{data_config.target_col}` |")
    report_lines.append(f"| Task Type | {data_config.task_type.title()} |")
    
    if profile:
        report_lines.append(f"| Numeric Features | {profile.n_numeric} |")
        report_lines.append(f"| Categorical Features | {profile.n_categorical} |")
        report_lines.append(f"| Data Sufficiency | {profile.data_sufficiency.value.title()} |")
        report_lines.append(f"| Feature/Sample Ratio | {profile.p_n_ratio:.4f} |")
    
    report_lines.append("")
    
    # Data Sufficiency Narrative
    if profile and profile.sufficiency_narrative:
        report_lines.append("### Data Sufficiency Analysis")
        report_lines.append("")
        report_lines.append("> " + _sufficiency_narrative_with_cohort(
            profile, (manuscript_context or {}).get("population_counts")))
        report_lines.append("")
    
    # Task and cohort detection
    task_det = st.session_state.get('task_type_detection')
    cohort_det = st.session_state.get('cohort_structure_detection')
    if task_det or cohort_det:
        report_lines.append("### Automatic Detection")
        report_lines.append("")
        if task_det and task_det.detected:
            report_lines.append(f"- **Task Type:** {task_det.detected} ({task_det.confidence} confidence)")
        if cohort_det and cohort_det.detected:
            report_lines.append(f"- **Cohort Structure:** {cohort_det.detected} ({cohort_det.confidence} confidence)")
            if cohort_det.entity_id_final:
                report_lines.append(f"- **Entity ID Column:** `{cohort_det.entity_id_final}`")
        report_lines.append("")
    
    report_lines.append("---")
    report_lines.append("")
    
    # Key observations and resolutions from the unified ledger
    if len(_report_ledger) > 0:
        report_lines.append("## Key Observations and Resolutions")
        report_lines.append("")
        report_lines.append(_report_ledger.narrative_for_report())
        report_lines.append("")

        # Manuscript-ready narrative grouped by workflow phase
        phase_narratives = _report_ledger.to_manuscript_narrative()
        if phase_narratives:
            report_lines.append("### Methods Narrative (by workflow phase)")
            report_lines.append("")
            for phase_name, narrative in phase_narratives.items():
                report_lines.append(f"**{phase_name}:** {narrative}")
                report_lines.append("")

        report_lines.append("---")
        report_lines.append("")
    
    # Split Strategy
    report_lines.append("## 🔀 Data Split Strategy")
    report_lines.append("")
    report_lines.append("| Split | Percentage | Samples |")
    report_lines.append("|-------|------------|---------|")
    train_n = len(st.session_state.get('X_train', []))
    val_n = len(st.session_state.get('X_val', []))
    test_n = len(st.session_state.get('X_test', []))
    report_lines.append(f"| Train | {split_config.train_size*100:.1f}% | {train_n:,} |")
    report_lines.append(f"| Validation | {split_config.val_size*100:.1f}% | {val_n:,} |")
    report_lines.append(f"| Test | {split_config.test_size*100:.1f}% | {test_n:,} |")
    report_lines.append("")
    
    split_type = "Time-based" if split_config.use_time_split else ("Stratified" if split_config.stratify else "Random")
    report_lines.append(f"**Split Type:** {split_type}")
    report_lines.append("")
    report_lines.append("---")
    report_lines.append("")
    
    # Preprocessing (per-model when available)
    if pipelines_by_model:
        report_lines.append("## Preprocessing (per model)")
        report_lines.append("")

        # Ledger-sourced provenance narrative (why these preprocessing choices)
        from utils.insight_ledger import format_resolution_detail
        _preprocess_provenance = _report_ledger.get_resolved(page="05_Preprocess")
        if _preprocess_provenance:
            report_lines.append("**Rationale:**")
            report_lines.append("")
            for _prov_insight in _preprocess_provenance:
                if _prov_insight.resolution_details.get("action_type"):
                    prose = format_resolution_detail(
                        _prov_insight.resolution_details, model_scope=_prov_insight.model_scope
                    )
                    if _prov_insight.finding and not _prov_insight.finding.startswith("Pipelines built"):
                        report_lines.append(f"- {_prov_insight.finding} → {prose}")
                    elif prose:
                        report_lines.append(f"- {prose}")
                elif _prov_insight.finding:
                    # An echo resolution is not a resolution (`DRIVE8-29`).
                    _res = resolution_text(_prov_insight)
                    _find = name_empty_slots(_prov_insight.finding)
                    report_lines.append(f"- {_find} → {_res}" if _res else f"- {_find}")
            report_lines.append("")

        for mk, pl in pipelines_by_model.items():
            report_lines.append(f"### {_export_model_label(mk)}")
            report_lines.append("")
            cfg = configs_by_model.get(mk, {})
            # Rows dropped by plausibility filtering are part of the recipe: the
            # step leaves no transformer behind, so without the mode the Methods
            # section never mentions that rows were removed (STATE-008).
            recipe = get_pipeline_recipe(pl, plausibility_mode=cfg.get("plausibility_mode"))
            report_lines.append("```")
            report_lines.append(recipe)
            report_lines.append("```")
            ov = cfg.get("overrides", [])
            if ov:
                report_lines.append("**Overrides:**")
                for n in ov:
                    report_lines.append(f"- {n}")
                report_lines.append("")
            report_lines.append("")
        report_lines.append("---")
        report_lines.append("")
    elif pipeline:
        report_lines.append("## Preprocessing Pipeline")
        report_lines.append("")
        recipe = get_pipeline_recipe(
            pipeline,
            plausibility_mode=(st.session_state.get('preprocessing_config') or {}).get('plausibility_mode'),
        )
        report_lines.append("```")
        report_lines.append(recipe)
        report_lines.append("```")
        report_lines.append("")
        report_lines.append("---")
        report_lines.append("")
    
    # Model Performance Comparison
    report_lines.append("## Model Performance")
    report_lines.append("")
    
    # Brief narrative before table
    if best_model_key and best_model_key in model_results:
        best_model = model_results[best_model_key]
        if data_config.task_type == 'regression':
            primary_val = best_model['metrics'].get('RMSE')
            if primary_val is not None:
                report_lines.append(
                    f"Primary model: **{_export_model_label(best_model_key)}**, RMSE = {primary_val:.4f} on the {_held_word()}test set."
                )
                report_lines.append("")
        else:
            from ml.headline_metrics import prose as _prose
            _said = _prose(_report_headline(best_model_key))
            if _said:
                report_lines.append(
                    f"Primary model: **{_export_model_label(best_model_key)}**. On the "
                    f"{_held_word()}test set it had {_said}.")
                report_lines.append("")
    
    # Metrics table
    comparison_data = []
    for name, results in model_results.items():
        row = {'Model': _export_model_label(name)}
        row.update(results['metrics'])
        comparison_data.append(row)
    
    # Metric keys named for what they hold: 'PR-AUC' is average precision,
    # and the F1 column names its class (`ml.eval.f1_label`).
    from ml.eval import metric_display_names
    comparison_df = pd.DataFrame(comparison_data)
    comparison_df = comparison_df.rename(columns=metric_display_names())
    comparison_df = comparison_df.rename(columns={'F1': f1_display_name()})

    # Format the table nicely
    report_lines.append("### Performance Metrics (Test Set)")
    report_lines.append("")
    try:
        report_lines.append(comparison_df.to_markdown(index=False, floatfmt='.4f'))
    except:
        headers = '| ' + ' | '.join(comparison_df.columns) + ' |'
        separators = '| ' + ' | '.join(['---'] * len(comparison_df.columns)) + ' |'
        report_lines.append(headers)
        report_lines.append(separators)
        for _, row in comparison_df.iterrows():
            values = '| ' + ' | '.join([f"{v:.4f}" if isinstance(v, float) else str(v) for v in row.values]) + ' |'
            report_lines.append(values)
    report_lines.append("")
    
    # Cross-Validation Results — on the metric the models are RANKED on
    # (`ml.unseen_performance.PRIMARY`: AUC for classification, RMSE for
    # regression). The table and the fold differences showed accuracy, while
    # the primary model was chosen on cross-validated AUC.
    from ml.eval import cv_results_on_metric as _cv_on_metric
    from ml.unseen_performance import PRIMARY as _PRIMARY
    _ranked_metric = _PRIMARY.get(data_config.task_type or 'regression', _PRIMARY['regression'])[0]
    model_results = _cv_on_metric(model_results, _ranked_metric)
    cv_results_exist = any(r.get('cv_results') for r in model_results.values())
    if cv_results_exist:
        report_lines.append("### Cross-Validation Results")
        report_lines.append("")
        # `{float('nan'):.4f}` renders the literal string 'nan', so a fold that
        # died inside `cross_val_score` used to reach the manuscript as a score.
        # The Folds column carries the denominator every row earned, and the
        # footnote below states what is missing and why
        # (`ml.eval.cv_fold_disclosure`).
        from ml.eval import describe_fold_failures as _describe_fold_failures
        # The metric the folds were scored on; a session saved before CV
        # recorded it says so rather than guess.
        _cv_metric, _cv_definition = "score (metric not recorded)", None
        for _r in model_results.values():
            if (_r.get('cv_results') or {}).get('metric'):
                _cv_metric = _r['cv_results']['metric']
                _cv_definition = _r['cv_results'].get('metric_definition')
                break
        if _cv_definition:
            report_lines.append(f"Mean CV {_cv_metric} is {_cv_definition}.")
            report_lines.append("")
        elif _cv_metric == _ranked_metric:
            report_lines.append(
                f"Mean CV {_cv_metric} is the mean over folds of each fold's {_cv_metric} "
                f"on its out-of-fold rows, the metric the models marked for the paper are "
                f"ranked on.")
            report_lines.append("")
        report_lines.append(f"| Model | Mean CV {_cv_metric} | SD across folds | Folds Scored |")
        report_lines.append("|-------|------------|---------|--------------|")
        _cv_incomplete = []
        for name, results in model_results.items():
            if results.get('cv_results'):
                cv = results['cv_results']
                failed = cv.get('fold_failures')
                n_folds = (failed['n_folds'] if failed
                           else len(cv.get('scores', [])) or cv.get('folds'))
                n_scored = failed['n_scored'] if failed else n_folds
                mean_str = "—" if failed else f"{cv['mean']:.4f}"
                std_str = "—" if failed else f"±{cv['std']:.4f}"
                # A session restored from before this record existed knows
                # neither count; '—' rather than an invented denominator.
                folds_str = f"{n_scored} / {n_folds}" if n_folds else "—"
                report_lines.append(
                    f"| {_export_model_label(name)} | {mean_str} | {std_str} | "
                    f"{folds_str} |"
                )
                if failed:
                    _cv_incomplete.append((name, failed))
        report_lines.append("")
        for name, failed in _cv_incomplete:
            report_lines.append(
                _describe_fold_failures(_export_model_label(name), failed))
            report_lines.append("")

        # Fold-by-fold differences, no test (`ml.eval.cv_fold_differences`):
        # fold scores share training rows, so a paired test on them gives
        # p-values that are too small (Nadeau & Bengio, 2003). The rows are the
        # ones Train & Compare prints, from the same builder.
        from ml.eval import (cv_fold_differences, fold_difference_direction,
                             fold_difference_rows, FOLD_DIFFERENCE_NOTE)
        cv_names = [n for n, r in model_results.items() if r.get("cv_results")]
        _fold_diffs = cv_fold_differences(cv_names, model_results)
        if _fold_diffs:
            # Which score the folds hold, so the table can say whether a higher
            # one is better: the results' own record, else the task's default
            # (`perform_cross_validation`: RMSE for regression, accuracy otherwise).
            _fd_metrics = {d.get("metric") for d in _fold_diffs.values()} - {None}
            _fd_metric = (_fd_metrics.pop() if len(_fd_metrics) == 1 else
                          "RMSE" if data_config.task_type == "regression" else "Accuracy")
            report_lines.append("### Fold-by-fold differences between models (CV)")
            report_lines.append("")
            report_lines.append(FOLD_DIFFERENCE_NOTE + " " + fold_difference_direction(_fd_metric))
            report_lines.append("")
            _fd_rows = fold_difference_rows(_fold_diffs, label=_export_model_label,
                                            metric=_fd_metric)
            _fd_cols = list(_fd_rows[0])
            report_lines.append("| " + " | ".join(_fd_cols) + " |")
            report_lines.append("|" + "|".join("---" for _ in _fd_cols) + "|")
            for _row in _fd_rows:
                report_lines.append("| " + " | ".join(_row[c] for c in _fd_cols) + " |")
            report_lines.append("")
            if any(v.get("n_paired") != v.get("n_folds") for v in _fold_diffs.values()):
                report_lines.append(
                    "A pair whose fold counts differ is not summarized: a fold "
                    "that produced no score for either model leaves that fold "
                    "unpaired, and the folds that remain are not a random "
                    "subset of the loop — they are the ones both models survived."
                )
                report_lines.append("")

    # Baseline comparison — the "is your model better than trivial?" anchor
    _baselines_for_report = (export_ctx.get('manuscript_context') or {}).get('baseline_results')
    if _baselines_for_report:
        report_lines.append("### Baseline Comparison")
        report_lines.append("")
        report_lines.append(f"Null and simple baselines, evaluated on the same {_held_word()}test set "
                            "(original target scale):")
        report_lines.append("")
        _b_metric_names = sorted({m for b in _baselines_for_report.values() for m in b.get('metrics', {})})
        report_lines.append("| Baseline | " + " | ".join(_b_metric_names) + " |")
        report_lines.append("|---" * (len(_b_metric_names) + 1) + "|")
        for _bname, _bdata in _baselines_for_report.items():
            _vals = [f"{_bdata['metrics'].get(m):.4f}" if _bdata['metrics'].get(m) is not None else "—"
                     for m in _b_metric_names]
            report_lines.append(f"| {_bname} | " + " | ".join(_vals) + " |")
        report_lines.append("")

    report_lines.append("---")
    report_lines.append("")

    # Model-Specific Details
    report_lines.append("## Model-Specific Details")
    report_lines.append("")
    
    registry = get_registry()
    selected_model_params = export_ctx['selected_model_params']
    
    for model_key, model_wrapper in trained_models.items():
        spec = registry.get(model_key)
        model_name = spec.name if spec else _export_model_label(model_key)
        results = model_results.get(model_key, {})
        
        report_lines.append(f"### {model_name}")
        report_lines.append("")
        
        # Hyperparameters
        params = selected_model_params.get(model_key, spec.default_params if spec else {})
        if params:
            report_lines.append("**Hyperparameters:**")
            report_lines.append("")
            for param_name, param_value in params.items():
                report_lines.append(f"- `{param_name}`: {param_value}")
            report_lines.append("")
        
        # Linear model coefficients. Coefficients live in POST-transform space
        # (after one-hot/scaling/PCA), so they must be labeled with the model's
        # post-transform feature names — raw column names would silently
        # mislabel them (e.g. PCA components labeled as clinical variables).
        if model_key in ['ridge', 'lasso', 'elasticnet', 'glm', 'huber', 'logreg']:
            _post_transform_names = (st.session_state.get('feature_names_by_model') or {}).get(model_key)
            _coef_pipe = ((st.session_state.get('fitted_preprocessing_pipelines') or {}).get(model_key)
                          or (st.session_state.get('preprocessing_pipelines_by_model') or {}).get(model_key))
            coef_df = extract_model_coefficients(
                model_wrapper, model_key, _post_transform_names or feature_names,
                pipeline=_coef_pipe, class_names=_outcome_class_names(model_wrapper),
            )
            if coef_df is None:
                report_lines.append("_Coefficient table omitted: post-transform feature names "
                                    "were unavailable for this model, and mislabeled coefficients "
                                    "are worse than none._")
                report_lines.append("")
            if coef_df is not None:
                _by_class = any(str(c).startswith("Coefficient (") for c in coef_df.columns)
                report_lines.append(
                    "**Model Coefficients (Top 10 by magnitude), a description of the fitted model"
                    + (", one column per outcome class (each against the model's reference "
                       "for that class):**" if _by_class else ":**"))
                report_lines.append("")
                try:
                    report_lines.append(coef_df.head(10).to_markdown(index=False, floatfmt='.4f'))
                except:
                    for _, row in coef_df.head(10).iterrows():
                        report_lines.append(f"- {row['Feature']}: " + ", ".join(
                            f"{c}={row[c]:.4f}" for c in coef_df.columns if c != 'Feature'))
                report_lines.append("")

                # Interpretation note. The scale is read from THIS model's
                # fitted pipeline: "standardized" only where a StandardScaler ran.
                from ml.pipeline import coefficient_scale_note as _coef_scale_note
                _coef_pipe = ((st.session_state.get('fitted_preprocessing_pipelines') or {}).get(model_key)
                              or (st.session_state.get('preprocessing_pipelines_by_model') or {}).get(model_key))
                report_lines.append("> **Interpretation:** A positive coefficient means the feature increases the target value")
                report_lines.append(f"> (or log-odds for classification). {_coef_scale_note(_coef_pipe)}")
                report_lines.append("> These coefficients describe the fitted model and are given with no standard errors, "
                                    "confidence intervals or p-values: the predictors and the model were chosen using "
                                    "the same data, so classical intervals would be too narrow.")
                report_lines.append("")
        
        # Neural network architecture
        if model_key == 'nn' and hasattr(model_wrapper, 'get_architecture_summary'):
            try:
                arch_summary = model_wrapper.get_architecture_summary()
                if arch_summary:
                    report_lines.append(f"**Architecture:** {arch_summary}")
                    report_lines.append("")
            except:
                pass
        
        # Training history for NN
        if model_key == 'nn' and hasattr(model_wrapper, 'get_training_history'):
            try:
                history = model_wrapper.get_training_history()
                if history and 'train_loss' in history:
                    final_train_loss = history['train_loss'][-1]
                    final_val_loss = history['val_loss'][-1] if 'val_loss' in history else 'N/A'
                    report_lines.append(f"**Training Summary:** {len(history['train_loss'])} epochs")
                    report_lines.append(f"- Final train loss: {final_train_loss:.4f}")
                    if final_val_loss != 'N/A':
                        report_lines.append(f"- Final validation loss: {final_val_loss:.4f}")
                    report_lines.append("")
            except:
                pass
        
        # Classification-specific: confusion matrix summary
        if data_config.task_type == 'classification' and 'y_test' in results and 'y_test_pred' in results:
            try:
                # Labeled with the outcome's class names, and the event named.
                from ml.eval import confusion_matrix_markdown
                from ml.event_class import recorded_event as _recorded_event
                report_lines.append("**Confusion Matrix (test set):**")
                report_lines.append("")
                report_lines.extend(confusion_matrix_markdown(
                    results['y_test'], results['y_test_pred'],
                    label_encoder=st.session_state.get('target_label_encoder'),
                    event=_recorded_event()))
                report_lines.append("")
            except:
                pass
        
        report_lines.append("")
    
    report_lines.append("---")
    report_lines.append("")
    
    # Feature Importance
    perm_importance = export_ctx['permutation_importance']
    if perm_importance:
        report_lines.append("## Feature Importance (Permutation)")
        report_lines.append("")
        for name, perm_data in perm_importance.items():
            report_lines.append(f"### {_export_model_label(name)}")
            importance_df = pd.DataFrame({
                'Feature': perm_data['feature_names'],
                'Importance': perm_data['importances_mean']
            }).sort_values('Importance', ascending=False)
            try:
                report_lines.append(importance_df.head(10).to_markdown(index=False, floatfmt='.4f'))
            except:
                for _, row in importance_df.head(10).iterrows():
                    report_lines.append(f"- {row['Feature']}: {row['Importance']:.4f}")
            report_lines.append("")
        report_lines.append("---")
        report_lines.append("")

    # Explainability: Partial Dependence, SHAP, Bland-Altman, Robustness
    pd_data = export_ctx['pdp_results']
    shap_data = export_ctx['shap_results']
    rob = export_ctx['robustness']

    if pd_data and any(pd_data.values()):
        report_lines.append("## Partial Dependence")
        report_lines.append("")
        for name, data in pd_data.items():
            if not data:
                continue
            pd_feature_names = data.get('feature_names', [])
            pd_feature_indices = data.get('feature_indices', [])
            feats = [
                pd_feature_names[idx] if isinstance(idx, int) and idx < len(pd_feature_names) else str(idx)
                for idx in pd_feature_indices[:5]
            ]
            if not feats and data.get('pd_per_feature'):
                feats = [str(idx) for idx in list(data['pd_per_feature'].keys())[:5]]
            report_lines.append(
                f"**{_export_model_label(name)}:** {', '.join(feats)}{'…' if len(pd_feature_indices) > 5 else ''}"
            )
        report_lines.append("")
        report_lines.append("---")
        report_lines.append("")

    if shap_data:
        report_lines.append("## SHAP")
        report_lines.append("")
        report_lines.append(f"Models: {', '.join(_export_model_label(m) for m in shap_data.keys())}.")
        for name, s in shap_data.items():
            ss = s.get("stats_summary", "")
            if ss:
                report_lines.append(f"- **{_export_model_label(name)}:** {ss[:120]}{'…' if len(ss) > 120 else ''}")
        report_lines.append("")
        report_lines.append("---")
        report_lines.append("")

    if rob:
        report_lines.append("## Cross-Model Robustness")
        report_lines.append("")
        report_lines.append("| Model A | Model B | Spearman ρ | Top-5 overlap |")
        report_lines.append("|---------|---------|------------|---------------|")
        for (ma, mb), v in list(rob.items())[:10]:
            r = v.get("spearman")
            r_str = f"{r:.3f}" if r is not None else "N/A"
            ov = v.get("top_k_overlap", "N/A")
            report_lines.append(f"| {_export_model_label(ma)} | {_export_model_label(mb)} | {r_str} | {ov} |")
        report_lines.append("")
        report_lines.append("---")
        report_lines.append("")

    # Bland-Altman: include only if the analysis was explicitly run and stored in workflow state.
    bland_altman_results = st.session_state.get('bland_altman_results')
    if bland_altman_results:
        report_lines.append("## 📉 Bland-Altman")
        report_lines.append("")
        report_lines.append("This section reports Bland-Altman outputs that were explicitly generated in the workflow.")
        report_lines.append("")
        report_lines.append("| Comparison | Mean diff | LoA width | % outside LoA |")
        report_lines.append("|------------|-----------|-----------|---------------|")
        for comparison, ba in list(bland_altman_results.items())[:10]:
            if not isinstance(ba, dict):
                continue
            md = ba.get("mean_diff", 0)
            w = ba.get("width_loa", 0)
            pct = ba.get("pct_outside_loa", 0)
            report_lines.append(f"| {comparison} | {md:.4f} | {w:.4f} | {pct:.1%} |")
        report_lines.append("")
        report_lines.append("---")
        report_lines.append("")

    # LLM-backed interpretations (optional)
    include_llm = export_ctx['include_llm']
    if include_llm:
        llm_items = [
            (k, v) for k, v in st.session_state.items()
            if isinstance(k, str) and k.startswith("llm_result_") and v not in ("__unavailable__", "__error__")
        ]
        if llm_items:
            report_lines.append("## LLM-backed interpretations")
            report_lines.append("")
            for k, v in llm_items[:20]:
                label = k.replace("llm_result_", "").replace("_", " ").title()
                report_lines.append(f"**{label}**")
                report_lines.append(f"{v}")
                report_lines.append("")
            report_lines.append("---")
            report_lines.append("")

    # Data sufficiency narrative from profile (if available)
    if profile and hasattr(profile, 'sufficiency_narrative') and profile.sufficiency_narrative:
        report_lines.append("## Data Assessment")
        report_lines.append("")
        report_lines.append("> " + _sufficiency_narrative_with_cohort(
            profile, (manuscript_context or {}).get("population_counts")))
        report_lines.append("")
        # Warnings from ledger
        _report_warnings = _report_ledger.get_unresolved(severity="warning")
        if _report_warnings:
            report_lines.append("**Open warnings:**")
            for _w in _report_warnings[:5]:
                report_lines.append(f"- {_w.finding}")
            report_lines.append("")
        report_lines.append("---")
        report_lines.append("")
    
    # Discussion (Draft)
    report_lines.append("## Discussion (Draft)")
    report_lines.append("")
    
    # Principal Findings - result-specific prompt
    report_lines.append("### Principal Findings")
    report_lines.append("")
    if best_model_key and best_model_key in model_results:
        best_model = model_results[best_model_key]
        if data_config.task_type == 'regression':
            primary_val = best_model['metrics'].get('RMSE')
            _said = f"RMSE of {primary_val:.4f}" if primary_val is not None else ""
        else:
            # Discrimination and calibration, as the headline everywhere else.
            from ml.headline_metrics import prose as _prose
            _said = _prose([p for p in _report_headline(best_model_key)
                            if p[0] == "AUC" or p[0].startswith("Calibration")])
        if _said:
            report_lines.append(
                f"The {_export_model_label(best_model_key)} achieved {_said} on "
                f"{'held-out' if _held_word() else 'test-set'} data. "
                "[PLACEHOLDER: Interpret this performance in clinical context]"
            )
        else:
            report_lines.append("[PLACEHOLDER: Summarize the main results in context of the study objectives.]")
    else:
        report_lines.append("[PLACEHOLDER: Summarize the main results in context of the study objectives.]")
    report_lines.append("")
    
    # Feature importance interpretation
    perm_imp = export_ctx.get('permutation_importance', {})
    if perm_imp and best_model_key and best_model_key in perm_imp:
        pi_data = perm_imp[best_model_key]
        feat_names = pi_data.get('feature_names', [])
        importances = pi_data.get('importances_mean', [])
        if len(feat_names) > 0 and len(importances) > 0:
            sorted_idx = sorted(range(len(importances)), key=lambda i: importances[i], reverse=True)
            top_feats = [feat_names[i] for i in sorted_idx[:3]]
            report_lines.append(f"Key predictors identified were {', '.join(top_feats)}. [PLACEHOLDER: Discuss biological plausibility and consistency with prior knowledge]")
            report_lines.append("")
    
    # Comparison with Prior Work
    report_lines.append("### Comparison with Prior Work")
    report_lines.append("")
    task_label = "regression" if data_config.task_type == "regression" else "classification"
    report_lines.append(
        f"[PLACEHOLDER: Compare the performance to prior work. "
        f"Add an appropriate benchmark for typical {task_label} performance in this domain.]"
    )
    report_lines.append("")
    
    # Clinical Implications
    report_lines.append("### Clinical Implications")
    report_lines.append("")
    report_lines.append("[PLACEHOLDER: Discuss practical implications for clinical decision-making or research.]")
    report_lines.append("")
    
    # Strengths and Limitations
    report_lines.append("### Strengths and Limitations")
    report_lines.append("")
    
    # Auto-fill methodological strengths
    strength_items = []
    analysis_total = manuscript_context.get('population_counts', {}).get('analysis_total') or len(df)
    # `AUDIT-022`. THE GATE WAS `analysis_total > 0`, so forty rows and forty
    # thousand earned the same bullet under a heading that asserts the item is a
    # methodological STRENGTH — and the limitations half, drawn from the EDA
    # ledger, could print "Sample size may be insufficient (40 rows...)" in the
    # same document. A list that says the same thing regardless of the number is
    # not a claim about this study.
    #
    # `ml.sample_size_claim` decides where the sentence may be printed. It does
    # not produce a better verdict — it states WHICH CHECK RAN, and the count is
    # reported either way, so the shelf is not shortened: a study that fails the
    # sufficiency check still has its N in the document, just not under
    # "Strengths".
    #
    # The claim is computed once by `_export_sample_size_claim` and carried in
    # the manuscript context, so the LaTeX Strengths applies the same gate to
    # the same sentence. The cohort is stated with its partition (owner
    # decision, Dec 2026).
    from types import SimpleNamespace as _NS
    _claim_d = manuscript_context.get('sample_size_claim')
    if 'sample_size_claim' not in manuscript_context:
        _claim_d = _export_sample_size_claim(
            dict(manuscript_context.get('population_counts', {}) or {},
                 analysis_total=analysis_total), profile)
    _claim = _NS(**_claim_d) if _claim_d else None
    if _claim is not None and _claim.is_strength:
        strength_items.append(_claim.text)
    if export_ctx.get('bootstrap_results'):
        strength_items.append("Bootstrap confidence intervals for uncertainty quantification")
    if export_ctx.get('shap_results'):
        strength_items.append("Model-agnostic explainability via SHAP analysis")
    if perm_imp:
        strength_items.append("Permutation importance for feature contribution assessment")
    # Ledger-sourced strengths: resolved issues = methodological rigor.
    # `AUDIT-042` second producer: this read summary()["resolved"], the
    # UNFILTERED ledger count, and printed it as observations "identified and
    # addressed" three lines from a narrative built with _is_narrative_worthy —
    # six button presses, "6 observation(s) identified and addressed", narrative
    # says 0. One filter feeds both.
    #
    # And only findings ABOUT THE DATA: the narrative-worthy resolved entries
    # include the test-set seal and the preprocessing build, which are steps,
    # not observations, so a session that acted on no data finding claimed two.
    _resolved_count = _report_ledger.data_findings_acted_on()
    if _resolved_count > 0:
        strength_items.append(
            f"Systematic data quality audit: {_resolved_count} data "
            f"finding{'' if _resolved_count == 1 else 's'} identified and "
            f"addressed with documented provenance"
        )
    if pipelines_by_model and len(pipelines_by_model) > 1:
        strength_items.append("Per-model preprocessing pipelines tailored to each model family's assumptions")
    
    if strength_items:
        report_lines.append("**Strengths:**")
        for item in strength_items:
            report_lines.append(f"- {item}")
        report_lines.append("- [PLACEHOLDER: Add study-specific strengths]")
    else:
        report_lines.append("**Strengths:** [PLACEHOLDER: Discuss methodological strengths]")
    report_lines.append("")
    
    # Auto-fill limitations from unresolved ledger insights
    limitation_items = []
    # `AUDIT-022`, THE OTHER HALF, AND IT IS WHY THIS IS A CORRECTION RATHER
    # THAN A DELETION. When the sufficiency check did not rate the data
    # favorably — or never ran — the count does not disappear from the
    # document; it moves to where it belongs and says which check it rests on.
    # §08 check 6: the shelf is never shortened. `sample_size_claim` composed
    # this sentence and it is QUOTED, not re-composed, so there is one copy of
    # the claim in the codebase and this page is not a second author of it.
    if _claim is not None and not _claim.is_strength:
        limitation_items.append(_claim.text)
    # `DRIVE-074` / D9-06. COACH REGISTER STAYS OUT OF THE LIMITATIONS LIST.
    # This spliced a card's `finding` onto its `implication` with ": ", so the
    # document carried "…the more complex model was selected.: When models
    # perform comparably, parsimony favors…" — a full stop followed by a colon,
    # and a sentence addressed to the analyst printed as a study limitation.
    # `discussion_points_for_manuscript()` is the COACH-007 discipline in one
    # place: `manuscript_text` where the producer wrote one, the cleaned finding
    # otherwise, and `audit_only` reassurances dropped rather than promoted.
    _discussion_points = _report_ledger.discussion_points_for_manuscript()
    for _limitation in _discussion_points.get("limitations", []):
        if _limitation not in limitation_items:
            limitation_items.append(_limitation)
    
    if limitation_items:
        report_lines.append("**Limitations:**")
        for item in limitation_items:
            report_lines.append(f"- {item}")
        report_lines.append("- [PLACEHOLDER: Add study-specific limitations]")
    else:
        report_lines.append("**Limitations:** [PLACEHOLDER: Discuss study limitations, data constraints, generalizability, etc.]")
    report_lines.append("")
    
    # Conclusion
    report_lines.append("### Conclusion")
    report_lines.append("")
    report_lines.append("[PLACEHOLDER: State the main conclusion and its implications.]")
    report_lines.append("")
    
    report_lines.append("---")
    report_lines.append("")
    
    # Notes and Reproducibility
    # FIX 7: Decision Audit Trail Appendix
    from ml.publication import generate_decision_audit_trail
    audit_trail = generate_decision_audit_trail()
    if audit_trail:
        report_lines.append("---")
        report_lines.append("")
        report_lines.append("## Appendix: Decision Audit Trail")
        report_lines.append("")
        report_lines.append(audit_trail)
        report_lines.append("")

    report_lines.append("## 📝 Notes")
    report_lines.append("")
    report_lines.append("- This report was generated automatically by Tabular ML Lab")
    from utils.paper_marks import export_test_set_sentence as _test_set_sentence
    report_lines.append(f"- {_test_set_sentence(_all_model_results, _export_model_label)}")
    if not _test_set_sealed():
        from ml.narrative_engine import _NO_SEAL_SENTENCE
        report_lines.append(f"- {_NO_SEAL_SENTENCE}")
    if pipelines_by_model:
        report_lines.append("- Preprocessing was applied per model (see Preprocessing section)")
    else:
        report_lines.append("- Preprocessing was applied consistently across all models")
    report_lines.append(f"- Random seed: {st.session_state.get('random_seed', 42)} (for reproducibility)")
    report_lines.append("")

    # ── Cohort analyses ──────────────────────────────────────────────
    # Everything above describes ONE group. This section is where the report
    # stops presenting that group as the study.
    #
    # The caveats are the load-bearing part. `cohorts.comparison_caveats` says
    # what two AUCs side by side cannot be read as — different training sizes,
    # different outcome rates, the multiplicity of fitting in k groups, and the
    # fact that separate fits cannot test whether the difference is real — and
    # until now all four existed only as an `st.warning` on page 06, which the
    # reader of this file never saw.
    try:
        from utils.cohort_export import (branch_dir, branch_has_models,
                                         cohort_report_section, same_partition)
        from utils.cohorts import (BRANCH_ARCHIVE_KEY as _ARCHIVE_KEY,
                                   active_cohort, branch_key,
                                   comparison_caveats, completed_runs)
        _run = active_cohort()
        # The grouping column, which is NOT always the active run's: going back
        # to analyzing everyone clears the run, and `completed_runs("")` then
        # matches no banked run at all — so the comparison table and every
        # caveat silently vanished from the report of a two-cohort study, on
        # the one screen where the researcher has finished and is downloading.
        # The archive still knows which column the branches came from.
        _col = _run["column"] if _run else next(
            (k[0] for k in (st.session_state.get(_ARCHIVE_KEY) or {}) if k[0]), "")
        _banked = completed_runs(_col)
        if len(_banked) >= 2:
            _active = branch_key(_run)
            _bundled = [
                ("Everyone" if k == ("", "") else f"{k[0]} = {k[1]}", branch_dir(k),
                 branch_has_models(_snap))
                for k, _snap in (st.session_state.get(_ARCHIVE_KEY) or {}).items()
                if k != _active and same_partition(k, _active)
            ]
            report_lines.extend(cohort_report_section(
                _banked,
                comparison_caveats(_banked, data_config.task_type),
                _bundled,
            ))
            report_lines.append("---")
            report_lines.append("")
    except Exception as _e:
        logger.warning(f"Could not write the cohort section: {_e}")

    return "\n".join(report_lines)


# Freeze export state once per page render so downstream UI and downloads stay consistent
export_ctx = build_export_context()

# ============================================================================
# SECTION 3: MANUSCRIPT SETUP (metadata + scope)
# ============================================================================
st.header("📋 Manuscript Setup")
st.caption("Set manuscript metadata and choose which models/analyses to include in all exports.")

col_meta1, col_meta2 = st.columns(2)
with col_meta1:
    paper_title = st.text_input("Paper title", value="Prediction Model Development and Validation", key="manuscript_title")
    authors = st.text_input("Authors", value="[Author Names]", key="manuscript_authors")
with col_meta2:
    affiliation = st.text_input("Affiliation", value="[Institution]", key="manuscript_affiliation")

st.markdown("---")

# K7 (D14): the models marked for the paper, the only ones the test set was
# opened for. Offering every trained model let an unmarked one be named the
# manuscript-primary model below, with no test result behind it.
all_model_names = list(model_results.keys()) if model_results else []
if isinstance(st.session_state.get("report_model_selection"), list):
    _kept = [m for m in st.session_state["report_model_selection"] if m in all_model_names]
    if _kept:
        st.session_state["report_model_selection"] = _kept
    else:
        st.session_state.pop("report_model_selection", None)
if all_model_names:
    selected_for_report = st.multiselect(
        "Models to include in report",
        options=all_model_names,
        default=all_model_names,
        format_func=_export_model_label,
        key="report_model_selection",
        help=("The models marked for the paper on Train & Compare. Select which of "
              "their results to include in the methods/results section."),
    )
else:
    selected_for_report = []

# Explainability methods to mention
available_explain = []
if st.session_state.get("permutation_importance"):
    available_explain.append("permutation_importance")
if st.session_state.get("shap_results") or st.session_state.get("shap_values"):
    available_explain.append("shap")
if st.session_state.get("pdp_results") or st.session_state.get("partial_dependence"):
    available_explain.append("partial_dependence")
if st.session_state.get("calibration_results"):
    available_explain.append("calibration")
if st.session_state.get("bland_altman_results"):
    available_explain.append("bland_altman")

if available_explain:
    selected_explain = st.multiselect(
        "Explainability methods to describe",
        options=available_explain,
        default=available_explain,
        key="report_explain_selection",
        help="Select which analyses to describe in the methods section.",
    )
else:
    selected_explain = []

# Manuscript-primary model selection
best_model = None
if selected_for_report:
    default_best_model = export_ctx.get('best_model_by_metric')
    st.caption(_primary_caption(export_ctx.get('export_primary') or {}))
    primary_options = [(f"None: keep {_export_model_label(default_best_model)}, the marked primary model"
                        if default_best_model else "None (no single primary model)")] + selected_for_report
    stored_primary_model = st.session_state.get("report_best_model")
    default_primary_index = primary_options.index(stored_primary_model) if stored_primary_model in selected_for_report else 0
    selected_primary_option = st.selectbox(
        "Manuscript-primary model (optional)",
        options=primary_options,
        index=default_primary_index,
        format_func=lambda opt: _export_model_label(opt) if opt in selected_for_report else opt,
        key="report_best_model_selection",
        help="Select a manuscript-primary model only if you want to explicitly frame one model as primary in the draft.",
    )
    best_model = selected_primary_option if selected_primary_option in selected_for_report else None
    st.session_state["report_best_model"] = best_model

include_results = st.checkbox("Include draft Results section with actual metrics", value=True,
                               key="report_include_results",
                               help="Adds a Results section populated with your model's actual performance numbers and CIs.")

# Compute the export bundle ONCE — used by TRIPOD+AI, Validation, and LaTeX
_cached_bundle = _build_latex_export_bundle(
    selected_for_report=selected_for_report,
    selected_explain=selected_explain,
    include_results=include_results,
    best_model=best_model,
)

# ============================================================================
# AUTO-GENERATE BOTH REPORTS (LaTeX + Markdown)
# ============================================================================
from ml.latex_report import generate_latex_report as _generate_latex
from ml.manuscript_validator import validate_manuscript_bundle

# Table 1's own notes: the test behind each p-value and the rules that chose
# them. The page captions say this; the manuscript table travels without them.
from ml.table_one import table1_test_notes as _table1_test_notes
_table1_footnotes = (list(st.session_state.get('table1_custom_test_footnotes') or [])
                     + _table1_test_notes(_cached_bundle.get('table1_metadata')))

# Auto-generate LaTeX — cache with invalidation when inputs change
_latex_cache_key = (paper_title, authors, affiliation,
                    tuple(selected_for_report), tuple(selected_explain),
                    include_results, best_model,
                    # The footnotes are part of the rendered table now, so a
                    # changed custom test must rebuild the LaTeX.
                    tuple(_table1_footnotes))
if st.session_state.get("_latex_cache_key") != _latex_cache_key or not st.session_state.get("latex_report"):
    st.session_state["latex_report"] = _generate_latex(
        title=paper_title,
        authors=authors,
        affiliation=affiliation,
        methods_section=_cached_bundle['methods_text'],
        table1_df=_cached_bundle['table1_df_local'],
        # `MISC-104`: `_prepare_table1_for_latex_export` appends `^N` markers to
        # the row labels and stores the notes they point at. The notes never
        # reached the export, so the manuscript carried superscripts referring
        # to nothing. Carrying the notes is the honest direction — stripping the
        # markers would delete the disclosure that a custom test was applied.
        table1_footnotes=_table1_footnotes,
        model_results=_cached_bundle['manuscript_context'].get('selected_model_results'),
        bootstrap_results=_cached_bundle['bootstrap_results'],
        task_type=data_config.task_type or "regression",
        feature_names=_cached_bundle['manuscript_context'].get('feature_names_for_manuscript'),
        target_name=data_config.target_col,
        n_total=len(df),
        n_train=_cached_bundle['train_n'],
        n_val=_cached_bundle['val_n'],
        n_test=_cached_bundle['test_n'],
        explainability_summary=_cached_bundle['explainability_summary'],
        sensitivity_summary=_cached_bundle['sensitivity_summary'],
        stat_validation_summary=_cached_bundle['stat_validation_summary'],
        manuscript_context=_cached_bundle['manuscript_context'],
    )
    st.session_state["_latex_cache_key"] = _latex_cache_key
    # Invalidate PDF cache when LaTeX changes
    st.session_state.pop("compiled_pdf", None)
    st.session_state.pop("_pdf_cache_key", None)

# Auto-generate Markdown report (uses title)
report_text = generate_report(export_ctx, title=paper_title)

# ============================================================================
# SECTION 4: CONTENT CHECK
# ============================================================================
st.header("✅ Content Check")
st.caption("Review what's available for export and check the TRIPOD+AI checklist before downloading.")

# 4a: Export Readiness Audit
render_export_readiness_audit(export_ctx)

# 4b: TRIPOD+AI Checklist
table1_bundle = _cached_bundle

with st.expander("✅ TRIPOD+AI Checklist", expanded=False):
    from ml.tripod_ai import (
        ABSTRACT as _TRIPOD_ABSTRACT, CHECKLIST_URL as _TRIPOD_URL,
        CHECKLIST_VERSION as _TRIPOD_VERSION, COVERED as _T_COVERED, MAIN as _TRIPOD_MAIN,
        NOT_YET as _T_NOT_YET, PARTLY as _T_PARTLY, SOURCE_CITATION as _TRIPOD_CITATION,
        SOURCE_DOI_URL as _TRIPOD_DOI, TRIPODTracker, YOURS as _T_YOURS,
    )
    st.markdown(
        "TRIPOD+AI is the reporting guideline for studies that develop or evaluate a "
        "prediction model, with regression or machine learning. It replaced the 2015 "
        "TRIPOD checklist. Items and numbers follow "
        f"[{_TRIPOD_CITATION}]({_TRIPOD_DOI}) and the official checklist "
        f"(version {_TRIPOD_VERSION}, [tripod-statement.org]({_TRIPOD_URL})). The wording "
        "below is a short paraphrase; use the official checklist for the exact text."
    )

    # Every item is read from the record that holds its content
    # (`ml.tripod_ai.EVIDENCE`), and the decision log can certify only what an
    # entry's own record states (`DRIVE-074`). The 2015 version of this block
    # ticked items from a column name, a model count and a page bucket.
    tracker = TRIPODTracker.from_session(st.session_state, _report_ledger)
    st.session_state["tripod_tracker"] = tracker

    # Counted over the 52 main sub-items. The abstract items reuse the main
    # items' records and are tallied on their own line; the bar fills only with
    # sub-items the app holds in full, so a column of "partly" never reads as
    # done (TRIPOD+AI audit, T1).
    _covered, _helped = tracker.get_progress()
    _tally = tracker.summary(_TRIPOD_MAIN)
    _abs = tracker.summary(_TRIPOD_ABSTRACT)
    if _helped:
        st.progress(_covered / _helped,
                    text=f"Main checklist: {_covered} of {_helped} sub-items covered in full")
    st.markdown(
        f"**Main checklist, 52 sub-items.** The app can help with {_helped} of them: it "
        f"holds **all** of {_tally[_T_COVERED]}, **part** of {_tally[_T_PARTLY]}"
        + (f", and nothing yet for {_tally[_T_NOT_YET]}" if _tally[_T_NOT_YET] else "")
        + f". The other **{_tally[_T_YOURS]} are yours alone**: the app cannot know them "
        "(for example funding, ethics approval, data sharing and patient involvement)."
    )
    st.markdown(
        f"**Abstract, 13 items.** The app holds facts for {_abs[_T_PARTLY]} of them, from "
        f"the same records as the main items"
        + (f" ({_abs[_T_NOT_YET]} more once their step has run)" if _abs[_T_NOT_YET] else "")
        + "; every abstract sentence is yours to write."
    )
    st.caption(
        "The bar counts only sub-items covered in full. A tick means the app holds the "
        "facts for that item, not that your text reports them. **Partly** means the app "
        "has some of the content and the *You add* column names the rest. Check every "
        "item against your own text."
    )

    # Status first and every row on screen: the app's facts and the researcher's
    # part are the columns people read, and a 52-row table scrolled inside a
    # 10-row frame hid most of the checklist. Hover a cell for its full text;
    # the CSV carries every column in full.
    _shown_cols = ["Item", "Status", "What to report", "From the app", "You add"]
    _col_cfg = {
        "Item": st.column_config.TextColumn(width="small"),
        "Status": st.column_config.TextColumn(width="medium"),
        "What to report": st.column_config.TextColumn(width="large"),
        "From the app": st.column_config.TextColumn(width="large"),
        "You add": st.column_config.TextColumn(width="medium"),
    }
    st.markdown("**TRIPOD+AI checklist (27 items, 52 sub-items)**")
    checklist_df = tracker.get_checklist_df(_TRIPOD_MAIN)
    table(checklist_df[_shown_cols], hide_index=True, column_config=_col_cfg,
          height=36 * (len(checklist_df) + 1) + 4)
    st.markdown("**TRIPOD+AI for Abstracts (item 2: 13 items)**")
    abstract_df = tracker.get_checklist_df(_TRIPOD_ABSTRACT)
    table(abstract_df[_shown_cols], hide_index=True, column_config=_col_cfg,
          height=36 * (len(abstract_df) + 1) + 4)

    st.download_button(
        "📥 Download TRIPOD+AI Checklist",
        tracker.get_checklist_df().to_csv(index=False),
        "tripod_ai_checklist.csv", "text/csv",
        key="dl_tripod",
    )

# 4c: Table 1 Preview
if table1_bundle.get("table1_df_local") is not None:
    with st.expander("📋 Table 1: Study Population", expanded=False):
        st.markdown(
            "Built from the rows the split RECORDED as the analysis cohort — the population "
            "the models were fitted and evaluated on — and the finalized predictor set. "
            "Included automatically in the LaTeX manuscript."
        )
        table1_display = table1_bundle["table1_df_local"].copy()
        table1_metadata = table1_bundle.get("table1_metadata", {})
        custom_tests = st.session_state.get('custom_table1_tests', [])

        if table1_metadata.get("denominator_note"):
            st.caption(table1_metadata["denominator_note"])
        if table1_metadata.get("tests_used"):
            st.caption("**Automatic tests used:** " + ", ".join(
                f"{var}: {test}" for var, test in table1_metadata["tests_used"].items()
            ))
        if table1_metadata.get("test_rule_note"):
            st.caption(table1_metadata["test_rule_note"])
        if custom_tests:
            st.info(f"✅ {len(custom_tests)} custom statistical test(s) attached")
            for test in custom_tests:
                p_str = format_pvalue(test['p_value'])
                note = f" ({test['note']})" if test.get('note') else ""
                st.caption(f"{test['variable']}: {test['test']} {test['statistic']}, p={p_str}{note}")

        table(table1_display, hide_index=True)

        col_t1_exp1, col_t1_exp2 = st.columns(2)
        with col_t1_exp1:
            from ml.table_one import table1_to_csv
            csv_data = table1_to_csv(table1_display)
            st.download_button("📥 Download CSV", csv_data, "table1_final.csv", "text/csv", key="dl_table1_final_csv")
        with col_t1_exp2:
            from ml.table_one import table1_test_notes, table1_to_latex
            try:
                latex_data = table1_to_latex(table1_display,
                                             notes=table1_test_notes(table1_metadata))
                st.download_button("📥 Download LaTeX", latex_data, "table1_final.tex", "text/plain", key="dl_table1_final_latex")
            except Exception:
                st.caption("LaTeX export requires standard Table 1 format")
elif (table1_bundle.get("table1_metadata") or {}).get("cohort_unavailable"):
    # The refusal is the answer: a Table 1 rebuilt from a re-derived cohort would
    # describe a population the models were never fitted on (CONTRACT-021).
    st.warning(
        "**Table 1 was not generated.** "
        + str(table1_bundle["table1_metadata"]["cohort_unavailable"])
    )

# 4d: Pre-export Manuscript Validation
validation_bundle = _cached_bundle
validation_report_text = _build_validation_report_text(validation_bundle)
validation_manuscript_context = validation_bundle['manuscript_context']
validation_methods_text = validation_bundle['methods_text']

validation_latex = st.session_state.get("latex_report", "")

validation_report = validate_manuscript_bundle(
    manuscript_context=validation_manuscript_context,
    methods_text=validation_methods_text,
    report_text=validation_report_text,
    latex_text=validation_latex,
    task_type=data_config.task_type or "regression",
    table1_df=validation_bundle['table1_df_local'],
)
# MISC-029. THE COLUMNS ARE SELECTED EXPLICITLY, and that is a decision.
# `to_rows()` grew `scored` and `declared_because` so the Guided panel can stop
# asserting more scrutiny than it applied; without this line those two would
# land in the Classic table with no code change and no test covering them.
#
# They are dropped here rather than rendered because CLASSIC IS THE HEALTHIER
# DOOR and the two must not get the same treatment.
# `_build_manuscript_context` writes every context key whose absence declares a
# check on the Guided path — `feature_names_for_manuscript`, `feature_counts`
# with its `original`, `manuscript_primary_model`, `best_metric_name` — so
# Classic's thirteen are thirteen LIVE checks and a `scored` column would be
# thirteen `True`s. Measured: driven with identical needles, Classic dissents
# 13/13 where the Guided context lets only 11/13.
#
# What is NOT built here, and it is filed rather than assumed away: if a
# Classic session ever loses one of those keys the declaration would be real
# and this table would not show it. That is MISC-032's neighbour and it waits
# on the same ruling — `exports_blocked` below reads `validation_report.passed`
# and must gate on exactly the set it gates on today.
validation_df = pd.DataFrame(validation_report.to_rows())[
    ["Status", "Check", "Location", "Detail"]]

with st.expander("🔍 Pre-export Manuscript Validation", expanded=not validation_report.passed):
    if validation_report.passed:
        st.success(f"All {len(validation_report.checks)} validation checks passed.")
    else:
        st.warning(
            f"{len(validation_report.failed_checks)} of {len(validation_report.checks)} validation checks failed. "
            "Review the report below before exporting."
        )
    table(validation_df, hide_index=True)

    validation_override = st.checkbox(
        "Allow export despite validation failures",
        value=False,
        key="manuscript_validation_override",
        help="Use this only when you intentionally want to export a draft that still contains validation failures.",
    )

exports_blocked = (not validation_report.passed) and (not validation_override)
if exports_blocked:
    st.info("Export downloads remain disabled until you review the validation report and choose to override.")

# ============================================================================
# REPORT PREVIEW (3 tabs)
# ============================================================================
st.header("📄 Report Preview")
st.caption(
    "Three kinds of content, three owners: **machine-owned** facts (manifest, "
    "seed, data hash, tables), **machine-drafted** prose compiled from the "
    "recorded workflow (Methods, Results — verify, don't rewrite from memory), "
    "and **author-owned** interpretation (Discussion scaffolds marked "
    "`[AUTHOR REQUIRED — …]`)."
)

_preview_tab_md, _preview_tab_latex, _preview_tab_pdf = st.tabs(["Markdown", "LaTeX Source", "PDF Preview"])

with _preview_tab_md:
    with st.container():
        st.markdown(report_text)

with _preview_tab_latex:
    if st.session_state.get("latex_report"):
        st.code(st.session_state["latex_report"], language="latex")
    else:
        st.info("LaTeX report could not be generated.")

with _preview_tab_pdf:
    _latex_src = st.session_state.get("latex_report")
    if not _latex_src:
        st.info("No LaTeX source available for PDF compilation.")
    else:
        # Cache PDF compilation (only recompile when LaTeX changes)
        if st.session_state.get("_pdf_cache_key") != st.session_state.get("_latex_cache_key"):
            _pdf_diag: Dict[str, Any] = {}
            with st.spinner("Compiling PDF..."):
                _pdf_bytes = _compile_latex_to_pdf(_latex_src, diagnostics=_pdf_diag)
            st.session_state["compiled_pdf"] = _pdf_bytes
            st.session_state["compiled_pdf_diagnostics"] = _pdf_diag
            st.session_state["_pdf_cache_key"] = st.session_state.get("_latex_cache_key")

        _pdf_bytes = st.session_state.get("compiled_pdf")
        if _pdf_bytes:
            import base64
            _b64 = base64.b64encode(_pdf_bytes).decode()
            st.markdown(
                f'<iframe src="data:application/pdf;base64,{_b64}" width="100%" height="800" type="application/pdf"></iframe>',
                unsafe_allow_html=True,
            )
            st.download_button("Download PDF", _pdf_bytes, "manuscript.pdf", "application/pdf",
                               key="dl_pdf_preview", disabled=exports_blocked)
        else:
            from ml.latex_report import pdf_failure_message as _pdf_failure_message
            _pdf_diag = st.session_state.get("compiled_pdf_diagnostics") or {}
            st.warning(_pdf_failure_message(_pdf_diag))
            if _pdf_diag.get("log_tail"):
                st.code(_pdf_diag["log_tail"], language="text")

# ============================================================================
# SECTION 6: SUPPORTING ARTIFACTS
# ============================================================================
st.header("📝 Supporting Artifacts")

# Methods Section — compiled from the recorded workflow
with st.expander("📄 Compiled Methods & Results Draft", expanded=False):
    st.markdown(
        "Compile a Methods/Results draft from the **recorded workflow**: every "
        "quantitative statement traces to a logged event, and nothing is "
        "written that the pipeline did not record. Passages marked "
        "`[AUTHOR REQUIRED — …]` are yours — interpretation and context belong "
        "to the authors, not the software."
    )

    if st.button("Compile Draft from Workflow", key="gen_methods", type="primary"):
        manuscript_context = _build_manuscript_context(
            selected_for_report=selected_for_report,
            selected_explain=selected_explain,
            include_results=include_results,
            best_model=best_model,
        )
        methods_text_gen = _build_methods_section_for_export(manuscript_context)
        st.session_state["methods_section"] = methods_text_gen
        st.session_state["manuscript_export_context"] = manuscript_context

    if st.session_state.get("methods_section"):
        _n_author_inputs = st.session_state["methods_section"].count("[AUTHOR REQUIRED")
        if _n_author_inputs:
            st.info(f"✍️ **{_n_author_inputs} author input(s) remain** — each is "
                    "marked `[AUTHOR REQUIRED — …]` and cites the evidence it "
                    "expects you to interpret.")
        st.markdown(st.session_state["methods_section"])
        st.download_button(
            "📥 Download Methods Section",
            st.session_state["methods_section"],
            "methods_section.md", "text/markdown",
            key="dl_methods",
            disabled=exports_blocked,
        )

# Evidence Map — the audit trail behind the draft
with st.expander("🔎 Evidence Map (what the draft is compiled from)", expanded=False):
    st.markdown(
        "Per-section traceability: which recorded workflow events supplied "
        "each part of the draft, and the key values. Sections whose sources "
        "were never recorded say **NOT RECORDED** — the draft omits them "
        "rather than inventing content."
    )
    try:
        from utils.workflow_provenance import get_provenance as _get_prov_em
        from ml.narrative_engine import NarrativeEngine as _NE_em

        _em_engine = _NE_em(_get_prov_em(), _report_ledger)
        _evidence_map_md = _em_engine.generate_evidence_map()
        st.markdown(_evidence_map_md)
        st.download_button(
            "📥 Download Evidence Map",
            _evidence_map_md,
            "evidence_map.md", "text/markdown",
            key="dl_evidence_map",
        )
    except Exception as _em_err:
        st.caption(f"Evidence map unavailable: {_em_err}")

# CONSORT-Style Flow Diagram
with st.expander("📊 Sample Flow Diagram", expanded=False):
    st.markdown("CONSORT-style diagram showing how your sample was derived.")
    if st.button("Generate Flow Diagram", key="gen_flow"):
        from ml.publication import generate_flow_diagram_mermaid
        train_n = len(st.session_state.get('X_train', []))
        val_n = len(st.session_state.get('X_val', []))
        test_n = len(st.session_state.get('X_test', []))
        n_missing_target = df[data_config.target_col].isna().sum() if data_config.target_col else 0

        # `df` is already cohort-filtered, so passing len(df) as "Total records"
        # told a participant-flow diagram — the one figure whose entire job is
        # to account for who was excluded and why — that nobody was excluded.
        from utils.cohorts import active_cohort as _flow_run
        _run = _flow_run()
        _n_total = len(df)
        _excluded, _reasons = 0, None
        if _run is not None:
            _n_total = int(_run.get("n_total") or len(df))
            _excluded = max(0, _n_total - len(df))
            _reasons = {f"Not {_run['column']} = {_run['label']}": _excluded}

        mermaid = generate_flow_diagram_mermaid(
            n_total=_n_total,
            n_excluded=_excluded,
            exclusion_reasons=_reasons,
            n_missing_target=n_missing_target,
            n_analyzed=len(df) - n_missing_target,
            n_train=train_n,
            n_val=val_n,
            n_test=test_n,
        )
        st.session_state["flow_diagram"] = mermaid
        # The TRIPOD+AI checklist above reads the diagram (item 20a); rerun so
        # it does not go on saying "not recorded yet" beside the diagram.
        st.rerun()

    if st.session_state.get("flow_diagram"):
        mermaid_code = st.session_state["flow_diagram"]
        st.text_area("Mermaid Diagram Code", value=mermaid_code, height=300, key="flow_mermaid_code",
                     help="Select all and copy, or use the download button below.")
        col_fd1, col_fd2 = st.columns(2)
        with col_fd1:
            st.download_button(
                "📥 Download Mermaid Code",
                mermaid_code,
                "flow_diagram.mmd", "text/plain",
                key="dl_flow_mermaid",
            )
        with col_fd2:
            st.link_button("🔗 Open in Mermaid Live Editor", "https://mermaid.live")
        st.caption("Paste the code into [mermaid.live](https://mermaid.live) to render as SVG/PNG for your paper.")

st.markdown("---")

# ============================================================================
# EXPORT OPTIONS
# ============================================================================
st.header("💾 Export Options")

# Export configuration
with st.expander("Export Configuration"):
    export_models = st.checkbox("Include trained model artifacts (joblib/pickle)", value=True)
    export_predictions = st.checkbox("Include predictions CSV", value=True)
    # The figures a manuscript needs ship WITH the numbers by default: an
    # export whose plots were opt-in produced a package of tables whose
    # diagnostic and calibration figures the author then had to redraw by hand,
    # from memory, outside the record.
    export_plots = st.checkbox("Include plots in zip", value=True)
    if export_plots:
        st.caption("⚠️ Plot export renders images server-side and may be slow with many models. Uncheck what you do not need.")
        st.caption("💡 Tip: You can also download any individual plot by hovering over it and clicking the 📷 camera icon.")
        plot_col1, plot_col2, plot_col3, plot_col4 = st.columns(4)
        with plot_col1:
            export_plots_train = st.checkbox("Training plots", value=True, help="Predictions, residuals, confusion matrices, ROC/PR curves")
        with plot_col2:
            export_plots_explain = st.checkbox("Explainability plots", value=True, help="Permutation importance bar charts")
        with plot_col3:
            export_plots_calibration = st.checkbox("Calibration plots", value=True, help="Reliability diagrams for classification models with calibration results")
        with plot_col4:
            export_plots_sensitivity = st.checkbox("Sensitivity plots", value=False, help="Seed sensitivity charts")
    else:
        export_plots_train = False
        export_plots_explain = False
        export_plots_calibration = False
        export_plots_sensitivity = False
    include_raw_data = st.checkbox("Include raw data sample (first 100 rows)", value=False)
    st.checkbox("Include LLM interpretations in report", value=False, key="report_include_llm")


# Helper function to save plotly figures as images
def save_plotly_fig(fig, filename: str) -> Optional[bytes]:
    """Save plotly figure as PNG bytes.

    Failures are counted for disclosure next to the ZIP download — silently
    missing figures read as 'export worked' when it did not. (The previous
    fallback retried the identical call and could not succeed either.)
    """
    try:
        return fig.to_image(format="png", width=1200, height=800)
    except Exception as e:
        logger.debug("Figure export failed for %s: %s", filename, e)
        st.session_state['_plot_export_failures'] = st.session_state.get('_plot_export_failures', 0) + 1
        return None


def calibration_result_for_plot(cal: Any):
    """Return a plottable CalibrationResult, or None.

    Page 06 stores `CalibrationResult` dataclasses; a restored session carries
    plain dicts with the bin arrays as lists. Regression calibration has no
    reliability bins to draw. Anything that does not carry all three bin arrays
    is skipped rather than drawn from missing edges.
    """
    import dataclasses as _dc
    from ml.calibration import CalibrationResult

    if isinstance(cal, dict):
        _fields = {f.name for f in _dc.fields(CalibrationResult)}
        if not {'model_name', 'task_type'} <= set(cal):
            return None
        cal = CalibrationResult(**{k: v for k, v in cal.items() if k in _fields})
    if not isinstance(cal, CalibrationResult):
        return None
    if cal.task_type != 'classification':
        return None
    if cal.bin_counts is None or cal.bin_pred_mean is None or cal.bin_true_freq is None:
        return None
    if cal.brier_score is None or cal.ece is None:
        return None
    return _dc.replace(
        cal,
        bin_counts=np.asarray(cal.bin_counts),
        bin_pred_mean=np.asarray(cal.bin_pred_mean),
        bin_true_freq=np.asarray(cal.bin_true_freq),
    )


def save_matplotlib_fig(fig, filename: str) -> Optional[bytes]:
    """Save matplotlib figure as PNG bytes."""
    try:
        import io
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=150, bbox_inches='tight')
        buf.seek(0)
        return buf.getvalue()
    except Exception:
        return None


def export_model_artifact(model_wrapper, model_key: str) -> Optional[bytes]:
    """Export trained model as bytes."""
    try:
        import joblib
        buffer = io.BytesIO()
        
        # For neural networks, export the sklearn-compatible wrapper
        if model_key == 'nn' and hasattr(model_wrapper, '_sklearn_estimator'):
            # Export the sklearn estimator (lighter weight)
            joblib.dump(model_wrapper._sklearn_estimator, buffer)
        elif hasattr(model_wrapper, 'model'):
            # Export the underlying model
            joblib.dump(model_wrapper.model, buffer)
        else:
            # Export the wrapper itself
            joblib.dump(model_wrapper, buffer)
        
        return buffer.getvalue()
    except Exception as e:
        logger.warning(f"Could not export model {model_key}: {e}")
        return None


# Build metrics CSV (used by ZIP and individual download)
comparison_data = []
for name, results in model_results.items():
    row = {'Model': name.upper()}
    row.update(results['metrics'])
    comparison_data.append(row)
comparison_df = pd.DataFrame(comparison_data)

# Build ZIP package
# Get selected_model_params from session_state (needed for export)
selected_model_params = st.session_state.get('selected_model_params', {})
zip_buffer = io.BytesIO()
st.session_state['_plot_export_failures'] = 0

with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
    # Report
    zip_file.writestr("report.md", report_text)
    
    # Metadata JSON
    metadata = generate_metadata()
    zip_file.writestr("metadata.json", json.dumps(metadata, indent=2, default=str))
    
    # Metrics CSV
    zip_file.writestr("metrics.csv", comparison_df.to_csv(index=False))

    # ── Every OTHER group that was analyzed ──────────────────────────
    # The top-level artifacts above describe the ACTIVE branch. The export used
    # to stop there, so a two-cohort study downloaded whichever run happened to
    # be open and the other one was simply not in the file. Each archived
    # branch is written from its snapshot — see `utils/cohort_export.py`:
    # nothing below swaps a branch into the live keys, so the export cannot
    # leave the researcher in a cohort they did not choose.
    _cohort_bundles = []
    try:
        from utils.cohort_export import add_cohort_bundles, comparison_csv
        from utils.cohorts import (branch_key, completed_runs,
                                   BRANCH_ARCHIVE_KEY as _ARCHIVE_KEY)
        from utils.cohorts import active_cohort as _ac
        from utils.test_lockbox import opens_by_cohort as _obc
        _archive = st.session_state.get(_ARCHIVE_KEY) or {}
        _seal_opens = {tag: sum(counts.values()) for tag, counts in _obc().items()}
        _cohort_bundles = add_cohort_bundles(
            zip_file, _archive, branch_key(_ac()),
            model_dumper=export_model_artifact,
            include_models=export_models,
            include_predictions=export_predictions,
            seal_opens=_seal_opens,
        )
        _run_now = _ac()
        # Same fallback as the report section: "everyone" is a valid place to
        # be standing when you download, and it must not erase the comparison.
        _cmp_col = _run_now["column"] if _run_now else next(
            (k[0] for k in _archive if k[0]), "")
        _banked = completed_runs(_cmp_col)
        _cmp = comparison_csv(_banked)
        if _cmp:
            zip_file.writestr("cohort_comparison.csv", _cmp)
    except Exception as _e:      # an export must not be lost to a cohort bug
        logger.warning(f"Could not write cohort bundles: {_e}")
    
    # Predictions CSV
    if export_predictions:
        for name, results in model_results.items():
            pred_df = pd.DataFrame({
                'Actual': results['y_test'],
                'Predicted': results['y_test_pred']
            })
            zip_file.writestr(f"predictions/{name}_predictions.csv", pred_df.to_csv(index=False))
    
    # Model artifacts
    if export_models:
        for model_key, model_wrapper in trained_models.items():
            model_bytes = export_model_artifact(model_wrapper, model_key)
            if model_bytes:
                zip_file.writestr(f"models/{model_key}_model.joblib", model_bytes)
                
                # For NN, also export model info
                if model_key == 'nn':
                    model_info = {
                        'type': 'neural_network',
                        'params': selected_model_params.get(model_key, {}),
                        'note': 'Use joblib.load() to load the sklearn-compatible estimator'
                    }
                    zip_file.writestr(f"models/{model_key}_info.json", json.dumps(model_info, indent=2))
    
    # Preprocessing artifacts
    preprocessing_manifest = {'global_pipeline': None, 'per_model': {}}
    if pipeline:
        try:
            import joblib
            pipeline_buffer = io.BytesIO()
            joblib.dump(pipeline, pipeline_buffer)
            zip_file.writestr("preprocessing_pipeline.joblib", pipeline_buffer.getvalue())
            preprocessing_manifest['global_pipeline'] = 'preprocessing_pipeline.joblib'
        except Exception as e:
            logger.warning(f"Could not export pipeline: {e}")

    for model_key, model_pipeline in export_ctx['pipelines_by_model'].items():
        artifact_path = f"preprocessing/{model_key}_pipeline.joblib"
        config_path = f"preprocessing/{model_key}_config.json"
        entry = {'pipeline_artifact': None, 'config_artifact': None}
        try:
            import joblib
            pipeline_buffer = io.BytesIO()
            joblib.dump(model_pipeline, pipeline_buffer)
            zip_file.writestr(artifact_path, pipeline_buffer.getvalue())
            entry['pipeline_artifact'] = artifact_path
        except Exception as e:
            logger.warning(f"Could not export preprocessing pipeline for {model_key}: {e}")
        cfg = export_ctx['configs_by_model'].get(model_key)
        if cfg is not None:
            zip_file.writestr(config_path, json.dumps(cfg, indent=2, default=str))
            entry['config_artifact'] = config_path
        preprocessing_manifest['per_model'][model_key] = entry
    
    # Plots
    if export_plots and (export_plots_train or export_plots_explain
                         or export_plots_calibration or export_plots_sensitivity):
        from sklearn.metrics import confusion_matrix as sk_confusion_matrix, roc_curve, precision_recall_curve, auc as sk_auc

        if export_plots_train:
            for name, results in model_results.items():
                # This branch is ON by default and runs on every rerun of the
                # page, so one model whose figures cannot be built must cost
                # the export those figures — counted and disclosed below the
                # download button — and not the whole page.
                try:
                    y_true = results['y_test']
                    y_pred = results['y_test_pred']

                    if data_config.task_type == 'regression':
                        fig = px.scatter(
                            x=y_true, y=y_pred,
                            labels={'x': 'Actual', 'y': 'Predicted'},
                            title=f"{name.upper()} - Predictions vs Actual"
                        )
                        fig.add_trace(go.Scatter(
                            x=[min(y_true), max(y_true)],
                            y=[min(y_true), max(y_true)],
                            mode='lines', name='Perfect', line=dict(dash='dash', color='red')
                        ))
                        plot_bytes = save_plotly_fig(fig, f"plot_{name}.png")
                        if plot_bytes:
                            zip_file.writestr(f"plots/train/{name}_predictions.png", plot_bytes)

                        residuals = np.array(y_true) - np.array(y_pred)
                        fig_res = px.histogram(residuals, nbins=30, title=f"{name.upper()} - Residual Distribution",
                                               labels={'value': 'Residual', 'count': 'Count'})
                        plot_bytes = save_plotly_fig(fig_res, f"resid_{name}.png")
                        if plot_bytes:
                            zip_file.writestr(f"plots/train/{name}_residuals.png", plot_bytes)
                    else:
                        # The outcome's own class names on both axes, and the
                        # event named, as on Train & Compare: a reader of the
                        # figure should not have to know that 1 is the event.
                        from ml.eval import confusion_matrix_figure
                        from ml.event_class import recorded_event as _recorded_event
                        fig_cm = confusion_matrix_figure(
                            y_true, y_pred, f"{name.upper()} - Confusion matrix, test set",
                            label_encoder=st.session_state.get('target_label_encoder'),
                            event=_recorded_event())
                        plot_bytes = save_plotly_fig(fig_cm, f"cm_{name}.png")
                        if plot_bytes:
                            zip_file.writestr(f"plots/train/{name}_confusion_matrix.png", plot_bytes)

                        y_proba = results.get('y_test_proba')
                        if y_proba is not None:
                            try:
                                unique_classes = np.unique(y_true)
                                if len(unique_classes) == 2:
                                    proba_pos = y_proba[:, 1] if y_proba.ndim > 1 else y_proba
                                    fpr, tpr, _ = roc_curve(y_true, proba_pos)
                                    roc_auc_val = sk_auc(fpr, tpr)
                                    fig_roc = px.area(x=fpr, y=tpr, labels=dict(x="FPR", y="TPR"),
                                                      title=f"{name.upper()} - ROC Curve (AUC={roc_auc_val:.3f})")
                                    plot_bytes = save_plotly_fig(fig_roc, f"roc_{name}.png")
                                    if plot_bytes:
                                        zip_file.writestr(f"plots/train/{name}_roc_curve.png", plot_bytes)

                                    prec, rec, _ = precision_recall_curve(y_true, proba_pos)
                                    # Average precision, the metrics table's number.
                                    from sklearn.metrics import average_precision_score
                                    pr_auc_val = average_precision_score(y_true, proba_pos)
                                    from ml.event_class import with_event as _with_event
                                    fig_pr = px.area(x=rec, y=prec, labels=dict(x="Recall", y="Precision"),
                                                     title=f"{name.upper()} - {_with_event('PR Curve')} "
                                                           f"(average precision={pr_auc_val:.3f})")
                                    plot_bytes = save_plotly_fig(fig_pr, f"pr_{name}.png")
                                    if plot_bytes:
                                        zip_file.writestr(f"plots/train/{name}_pr_curve.png", plot_bytes)
                            except Exception as e:
                                logger.debug("Could not export training plot for %s: %s", name, e)
                except Exception as e:
                    logger.debug("Could not export training plots for %s: %s", name, e)
                    st.session_state['_plot_export_failures'] = st.session_state.get('_plot_export_failures', 0) + 1

        if export_plots_explain:
            # Permutation importance (Plotly)
            perm_data = st.session_state.get('permutation_importance', {})
            for name, pi in perm_data.items():
                try:
                    fn = pi.get('feature_names', [])
                    imp = pi.get('importances_mean', [])
                    if len(fn) > 0 and len(imp) > 0:
                        sort_idx = np.argsort(imp)[::-1][:15]
                        fig_pi = px.bar(x=np.array(imp)[sort_idx], y=np.array(fn)[sort_idx],
                                        orientation='h', title=f"{name.upper()} - Permutation Importance",
                                        labels={'x': 'Importance', 'y': 'Feature'})
                        fig_pi.update_layout(yaxis=dict(autorange="reversed"))
                        plot_bytes = save_plotly_fig(fig_pi, f"pi_{name}.png")
                        if plot_bytes:
                            zip_file.writestr(f"plots/explainability/{name}_permutation_importance.png", plot_bytes)
                except Exception as e:
                    logger.debug("Could not export permutation importance for %s: %s", name, e)
            
            # SHAP plots (matplotlib)
            shap_figs = export_ctx['shap_figs']
            for fig_key, fig in shap_figs.items():
                try:
                    plot_bytes = save_matplotlib_fig(fig, f"{fig_key}.png")
                    if plot_bytes:
                        zip_file.writestr(f"plots/explainability/{fig_key}.png", plot_bytes)
                except Exception:
                    pass

        if export_plots_calibration:
            # The manuscript quotes Brier/ECE from these results; the reliability
            # diagram those numbers came from travels with them instead of being
            # redrawn by the author outside the record.
            from ml.calibration import plot_calibration_curve as _plot_calibration
            for name, cal in (st.session_state.get('calibration_results', {}) or {}).items():
                try:
                    cal_result = calibration_result_for_plot(cal)
                    if cal_result is None:
                        continue
                    plot_bytes = save_plotly_fig(_plot_calibration(cal_result), f"cal_{name}.png")
                    if plot_bytes:
                        zip_file.writestr(f"plots/calibration/{name}_calibration.png", plot_bytes)
                except Exception as e:
                    logger.debug("Could not export calibration plot for %s: %s", name, e)

        if export_plots_sensitivity:
            seed_df = st.session_state.get('sensitivity_seed_results')
            if seed_df is not None:
                try:
                    metric_cols = [c for c in seed_df.columns if c not in ('seed', '_error')]
                    if metric_cols:
                        fig_seed = px.bar(seed_df, x='seed', y=metric_cols[0], title=f"Seed Sensitivity - {metric_cols[0]}")
                        plot_bytes = save_plotly_fig(fig_seed, "seed_sensitivity.png")
                        if plot_bytes:
                            zip_file.writestr(f"plots/sensitivity/seed_sensitivity.png", plot_bytes)
                except Exception:
                    pass
    
    # Raw data sample
    if include_raw_data:
        zip_file.writestr("data_sample.csv", df.head(100).to_csv(index=False))
    
    # Feature names
    feature_names = st.session_state.get('feature_names', [])
    if feature_names:
        zip_file.writestr("feature_names.txt", "\n".join(feature_names))
    
    # Manifest with summary
    manifest = {
        'export_timestamp': datetime.now().isoformat(),
        'models_trained': list(trained_models.keys()),
        'metrics_summary': {name: results['metrics'] for name, results in model_results.items()},
        'preprocessing_available': pipeline is not None or bool(export_ctx['pipelines_by_model']),
        'permutation_importance_available': len(export_ctx['permutation_importance']) > 0,
        'export_readiness': export_ctx['readiness'],
        'best_model_by_metric': export_ctx.get('best_model_by_metric'),
        'best_metric_name': export_ctx.get('best_metric_name'),
        'manuscript_primary_model': export_ctx.get('manuscript_primary_model'),
        'preprocessing_artifacts': preprocessing_manifest
    }
    if selected_model_params:
        manifest['model_hyperparameters'] = selected_model_params
    # Reproducibility: the manuscript's supplementary section tells reviewers
    # this package contains software versions, seeds, and a data hash — make
    # that statement true.
    manifest['reproducibility'] = _build_reproducibility_manifest()
    zip_file.writestr("manifest.json", json.dumps(manifest, indent=2, default=str))

    # LaTeX manuscript (if generated)
    _latex_for_zip = st.session_state.get("latex_report")
    if _latex_for_zip:
        zip_file.writestr("manuscript.tex", _latex_for_zip)

    # Compiled PDF (if available)
    _pdf_for_zip = st.session_state.get("compiled_pdf")
    if _pdf_for_zip:
        zip_file.writestr("manuscript.pdf", _pdf_for_zip)

# ── Download buttons ──────────────────────────────────────────────────────
_n_plot_failures = st.session_state.get('_plot_export_failures', 0)
if _n_plot_failures:
    st.warning(
        f"{_n_plot_failures} figure(s) could not be rendered to PNG and are missing "
        f"from the ZIP (static image export requires a working kaleido/Chromium). "
        f"All tables, manuscripts, and data artifacts are unaffected."
    )

# Primary: ZIP (contains everything)
if exports_blocked:
    st.caption(
        "⛔ Downloads are disabled because pre-export validation failed — open "
        "**🔍 Pre-export Manuscript Validation** above to review the failed "
        "checks or apply an override."
    )
st.download_button(
    label="Download Complete Package (ZIP)",
    data=zip_buffer.getvalue(),
    file_name=f"modeling_package_{datetime.now().strftime('%Y%m%d_%H%M%S')}.zip",
    mime="application/zip",
    type="primary",
    disabled=exports_blocked,
    width="stretch",
)
if not exports_blocked:
    # Marks the final workflow step complete for the sidebar checklist —
    # previously read-only, so the progress bar could never reach 10/10.
    st.session_state['report_data'] = {'generated_at': datetime.now().isoformat()}

# Secondary: individual exports (also in the ZIP)
st.caption("Individual exports (also included in the ZIP above):")
_dl_col1, _dl_col2, _dl_col3, _dl_col4 = st.columns(4)
with _dl_col1:
    st.download_button(
        label="Report (.md)",
        data=report_text,
        file_name=f"modeling_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md",
        mime="text/markdown",
        disabled=exports_blocked,
    )
with _dl_col2:
    st.download_button(
        label="Metrics (.csv)",
        data=comparison_df.to_csv(index=False),
        file_name=f"model_metrics_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv",
        disabled=exports_blocked,
    )
with _dl_col3:
    _latex_dl = st.session_state.get("latex_report", "")
    st.download_button(
        label="Manuscript (.tex)",
        data=_latex_dl or "% No LaTeX generated yet",
        file_name="manuscript.tex",
        mime="text/plain",
        disabled=exports_blocked or not _latex_dl,
    )
with _dl_col4:
    _pdf_dl = st.session_state.get("compiled_pdf")
    if _pdf_dl:
        st.download_button(
            label="PDF (.pdf)",
            data=_pdf_dl,
            file_name="manuscript.pdf",
            mime="application/pdf",
            disabled=exports_blocked,
        )
    else:
        st.download_button(
            label="PDF (.pdf)",
            data=b"",
            file_name="manuscript.pdf",
            mime="application/pdf",
            disabled=True,
            help="PDF compilation requires pdflatex on the server",
        )

# ============================================================================
# STATE DEBUG
# ============================================================================
with st.expander("Advanced / State Debug", expanded=False):
    st.markdown("**Current State:**")
    st.write(f"• Data shape: {df.shape if df is not None else 'None'}")
    st.write(f"• Target: {data_config.target_col if data_config else 'None'}")
    st.write(f"• Features: {len(st.session_state.get('selected_features') or (data_config.feature_cols if data_config else []))}")
    st.write(f"• Trained models: {len(trained_models)}")
    st.write(f"• Dataset profile: {'Available' if profile else 'Not computed'}")
    # Both counts, both labeled: the ledger's own total is a debug fact, but
    # the resolved count on its own reads as the manuscript's addressed count
    # and is not one (`AUDIT-042`).
    st.write(
        f"• Insight ledger: {len(_report_ledger)} entries "
        f"({_report_ledger.summary()['resolved']} resolved, of which "
        f"{_report_ledger.narrative_summary()['resolved']} are narrative-worthy "
        f"— the rest are activity records)")
    st.write(f"• Git info: {get_git_info()}")
