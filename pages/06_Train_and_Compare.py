"""
Page 06: Train and Compare Models
Train models, evaluate, compare metrics, show diagnostics.
"""
import streamlit as st
import pandas as pd
import numpy as np
import time
from typing import Dict, List, Optional, Any
import logging

from utils.session_state import (
    init_session_state, get_data, get_preprocessing_pipeline,
    DataConfig, SplitConfig, ModelConfig, set_splits, add_trained_model,
    TaskTypeDetection, CohortStructureDetection, log_methodology,
    ensure_dataset_profile,
)
from utils.seed import set_global_seed
from utils.storyline import render_breadcrumb, render_page_navigation
from utils.theme import inject_custom_css, render_guidance, render_reviewer_concern, render_step_indicator, render_metric_row, render_sidebar_workflow
from ml.splits import to_numpy_1d
# What every F1 on this page is called (`ml.eval.f1_label`).
from ml.eval import f1_display_name as _f1_display_name

logger = logging.getLogger(__name__)

# Lazy imports for heavy packages - only load when needed
def _get_plotly():
    """Lazy import plotly."""
    import plotly.graph_objects as go
    import plotly.express as px
    return go, px

def torch_available() -> bool:
    """Is the optional neural-network dependency installed?"""
    import importlib.util
    return importlib.util.find_spec("torch") is not None


def _get_model_wrappers():
    """Lazy import model wrappers - these load torch/sklearn models.

    torch is optional (~1.1 GB for one model), so the NN wrapper is allowed to
    be absent: everything else must still train.
    """
    try:
        from models.nn_whuber import NNWeightedHuberWrapper
    except ImportError:
        NNWeightedHuberWrapper = None
    from models.glm import GLMWrapper
    from models.huber_glm import HuberGLMWrapper
    from models.rf import RFWrapper
    from models.registry_wrappers import RegistryModelWrapper
    return NNWeightedHuberWrapper, GLMWrapper, HuberGLMWrapper, RFWrapper, RegistryModelWrapper

def _get_eval_functions():
    """Lazy import evaluation functions."""
    from ml.eval import (
        calculate_regression_metrics, calculate_classification_metrics,
        perform_cross_validation, analyze_residuals
    )
    return calculate_regression_metrics, calculate_classification_metrics, perform_cross_validation, analyze_residuals

def _get_visualization_functions():
    """Lazy import visualization functions with fallback."""
    try:
        from visualizations import plot_training_history, plot_predictions_vs_actual, plot_residuals
        return plot_training_history, plot_predictions_vs_actual, plot_residuals
    except ImportError:
        # Fallback if visualizations module not found
        import plotly.graph_objects as go
        def plot_training_history(history):
            fig = go.Figure()
            epochs = range(1, len(history['train_loss']) + 1)
            fig.add_trace(go.Scatter(x=list(epochs), y=history['train_loss'], name='Train Loss'))
            if 'val_loss' in history:
                fig.add_trace(go.Scatter(x=list(epochs), y=history['val_loss'], name='Val Loss'))
            return fig
        def plot_predictions_vs_actual(y_true, y_pred, title=""):
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=y_true, y=y_pred, mode='markers', name='Predictions'))
            return fig
        def plot_residuals(y_true, y_pred, title=""):
            residuals = y_true - y_pred
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=y_pred, y=residuals, mode='markers', name='Residuals'))
            return fig
        return plot_training_history, plot_predictions_vs_actual, plot_residuals

init_session_state()

# Set global seed
set_global_seed(st.session_state.get('random_seed', 42))

st.set_page_config(page_title="Train & Compare", page_icon="🧠", layout="wide")
inject_custom_css()
render_sidebar_workflow(current_page="06_Train_and_Compare")
render_step_indicator(6, "Train & Compare Models")
st.title("🧠 Train & Compare Models")
st.caption("This is the center of the recommended workflow: establish a credible baseline result before deciding whether you need advanced analyses.")
render_breadcrumb("06_Train_and_Compare")
from utils.test_lockbox import (render_lockbox_status,
                                is_exploratory as _lb_is_exploratory,
                                lockbox_open_count as _lb_open_count,
                                reopen_notice as _lb_reopen_notice)
# "Exactly once" was a promise the page could not keep: both train buttons are
# re-runnable and nothing counted the openings, so a second look at the sealed
# rows was invisible (`SWEEP-008`). The count is now recorded when held-out
# metrics are computed, and this says what it says. The sentence itself is
# composed in `utils/test_lockbox` beside the chip it is appended to, so the
# two do not say the count twice (`DRIVE-069` finding 25).
_lb_opens_before = _lb_open_count()
render_lockbox_status(_lb_reopen_notice(_lb_opens_before))
render_page_navigation("06_Train_and_Compare")

# Progress indicator

# Global random seed control
with st.sidebar:
    st.header("Global Settings")
    random_seed = st.number_input(
        "Random Seed",
        min_value=0,
        max_value=9999,
        value=st.session_state.get('random_seed', 42),
        help="Controls randomness for reproducibility"
    )
    if random_seed != st.session_state.get('random_seed', 42):
        st.session_state.random_seed = random_seed
        set_global_seed(random_seed)
        st.info("Seed updated. Re-run splits and training to apply.")

# Check prerequisites
df = get_data()
if df is None:
    st.warning("Please upload data on the **Upload & Audit** page first.")
    st.stop()
if len(df) == 0 or len(df.columns) == 0:
    st.warning("Your dataset is empty. Please upload data with at least one row and one column.")
    st.stop()

# ── the next group's run inherits this one's decisions ───────────────────
# The switch button is on THIS page and promises the engineered features are
# rebuilt on the new group's rows. Do it here too, or a researcher who presses
# Train straight after switching compares two runs with different predictor
# sets and nothing on screen says so.
from utils import replay as _replay
if _replay.pending():
    with st.spinner("Rebuilding your engineered features for this group..."):
        _replay_result = _replay.run_pending_replay(df)
    _replay.render_replay_result(_replay_result)
    if _replay_result:
        df = _replay_result["frame"]

# Guardrail: Training is only for prediction mode
task_mode = st.session_state.get('task_mode')
if task_mode != 'prediction':
    st.warning("⚠️ **Model Training is only available in Prediction mode.**")
    st.info("""
    Please go to the **Upload & Audit** page and select **Prediction** as your task mode.
    Model training is used to build predictive models.
    """)
    st.stop()

data_config: DataConfig = st.session_state.get('data_config')
if data_config is None or not data_config.target_col:
    st.warning("Please configure your target and features on the **Upload & Audit** page (Step 4: Configure Analysis).")
    st.stop()

pipelines_by_model = st.session_state.get('preprocessing_pipelines_by_model', {})
pipeline = get_preprocessing_pipeline()
if pipeline is None and not pipelines_by_model:
    _waiting = _replay.decisions_pending()
    if _waiting and _waiting.get("preprocess"):
        # The cohort switch landed here. The settings are not gone — they are
        # waiting on the page that owns them, and this message has to say so
        # or "pipelines need rebuilding" reads as "your choices were reset".
        _src = f"the {_waiting['from_label']} run" if _waiting.get("from_label") else "the previous run"
        st.warning(
            f"Your preprocessing settings from {_src} are waiting on the "
            f"**Preprocess** page. Open it and click **🔨 Build Pipelines** to refit "
            f"them on this group's rows — the settings carry over, the fitted "
            f"numbers do not.")
    else:
        st.warning("Please build your preprocessing pipelines first — open the **Preprocess** page "
                   "and click **🔨 Build Pipelines**. (If you just changed data or configuration, "
                   "downstream results were reset and pipelines need rebuilding.)")
    st.stop()

# Get final detection values
task_type_detection: TaskTypeDetection = st.session_state.get('task_type_detection', TaskTypeDetection())
cohort_structure_detection: CohortStructureDetection = st.session_state.get('cohort_structure_detection', CohortStructureDetection())

task_type_final = task_type_detection.final if task_type_detection.final else data_config.task_type
cohort_type_final = cohort_structure_detection.final if cohort_structure_detection.final else 'cross_sectional'
entity_id_final = cohort_structure_detection.entity_id_final

# Use final task type for downstream logic
if task_type_final:
    data_config.task_type = task_type_final

# `DRIVE-073`. Three surfaces on this page read `dataset_profile` — the
# model-suitability badges, the class-imbalance card and its rebalancing control
# — and applying a feature selection on page 04 clears it, so all three
# disappeared with nothing on screen saying why. Recomputed here, against the
# feature set this page is about to train on, before anything reads it.
ensure_dataset_profile()

# Split configuration
st.header("Data Splitting")

# Longitudinal data handling
use_group_split = False
if cohort_type_final == 'longitudinal' and entity_id_final:
    st.info(f"Longitudinal data detected. Entity ID: `{entity_id_final}`. Using group-based splitting to prevent data leakage.")
    use_group_split = True
    if entity_id_final not in df.columns:
        st.error(f"Entity ID column '{entity_id_final}' not found in data. Please check Upload & Audit page.")
        st.stop()
elif cohort_type_final == 'longitudinal' and not entity_id_final:
    st.warning("Longitudinal data detected but no entity ID column found. Consider selecting an entity ID in Upload & Audit page.")
    if data_config.datetime_col:
        st.info("Using time-based split as fallback for longitudinal data.")

# Time-series split option
use_time_split = False
if data_config.datetime_col:
    time_split_default = st.session_state.get('train_use_time_split')
    if time_split_default is None:
        time_split_default = (cohort_type_final == 'longitudinal' and not entity_id_final)
    use_time_split = st.checkbox(
        "Use Time-Based Split",
        value=time_split_default,
        disabled=use_group_split,
        key="train_use_time_split",
        help="Split data chronologically instead of randomly (recommended for time-series)"
    )
    if not use_time_split and not use_group_split:
        st.warning("Datetime column detected but random split selected. Consider using time-based split for time-series data.")

col1, col2, col3 = st.columns(3)

# Read split sizes from session_state or use defaults
split_config_existing = st.session_state.get('split_config')
train_size_default = int((split_config_existing.train_size * 100) if split_config_existing and split_config_existing.train_size else 70)
val_size_default = int((split_config_existing.val_size * 100) if split_config_existing and split_config_existing.val_size else 15)
test_size_default = int((split_config_existing.test_size * 100) if split_config_existing and split_config_existing.test_size else 15)

# The upload lockbox owns the test set for random/stratified splits (group and
# time splits draw their own, disclosed at split time). When it governs, lock
# the Test % control to the lockbox fraction so a live slider can never
# contradict the actual held-out set — the source of a subtle "why didn't that
# do anything?" confusion.
from utils.test_lockbox import get_lockbox as _slider_get_lockbox, is_exploratory as _slider_is_exploratory
_slider_lb = None if _slider_is_exploratory() else _slider_get_lockbox()
_test_governed_by_lockbox = _slider_lb is not None and not use_group_split and not use_time_split

with col1:
    train_size = st.slider("Train %", 50, 90, train_size_default, key="train_split_train_pct") / 100
with col2:
    val_size = st.slider("Val %", 5, 30, val_size_default, key="train_split_val_pct") / 100
with col3:
    if _test_governed_by_lockbox:
        _lb_pct = int(round(_slider_lb['fraction'] * 100))
        st.slider("Test %", 5, 30, min(max(_lb_pct, 5), 30), disabled=True,
                  key="train_split_test_pct_locked",
                  help="Fixed at upload by the test-set lockbox. Change it on Upload & Audit.")
        test_size = float(_slider_lb['fraction'])
    else:
        test_size = st.slider("Test %", 5, 30, test_size_default, key="train_split_test_pct") / 100

if _test_governed_by_lockbox:
    # In a cohort run the study-wide n is not this run's test set, and printing
    # it here put two different numbers on one screen.
    from utils.cohorts import active_cohort as _slider_cohort
    _run = _slider_cohort()
    _here_labels = (list(set(_slider_lb["labels"]) & set(_run["labels"]))
                    if _run is not None else list(_slider_lb["labels"]))
    _n_test_here = len(_here_labels)
    # Held out is not the same as scoreable, and this caption sits at the far
    # end of the pipeline — every row-dropping step upstream has already run by
    # the time it renders. Printing the SEALED count here was the second
    # instance of STATE-102, found by tests/test_scoreable_locality.py rather
    # than by reading: the same helper the chip uses, at the same distance from
    # the seal, is what makes the two numbers agree.
    from utils.test_lockbox import _scoreable_here as _score
    _n_scoreable_here = _score(_here_labels)
    _whose = f" for {_run['column']} = {_run['label']}" if _run is not None else ""
    st.caption(
        f"🔒 Test set is locked at {test_size:.0%} (n={_n_test_here:,}{_whose}) by the upload "
        f"lockbox — held out since before feature engineering. Train % and Val % divide the "
        f"remaining {1 - test_size:.0%}. Change the holdout on Upload & Audit."
    )
    if _n_scoreable_here is not None and _n_scoreable_here < _n_test_here:
        st.warning(
            f"⚖️ Of those {_n_test_here:,} held-out rows, **{_n_scoreable_here:,}** still "
            f"have a value for the outcome. Performance will be measured on "
            f"{_n_scoreable_here:,} rows — not {_n_test_here:,}. Something after the "
            f"seal removed or blanked the rest; check what before reporting."
        )
    if abs(train_size + val_size - (1.0 - test_size)) > 0.01:
        st.error(f"With the lockbox holding out {test_size:.0%} for test, "
                 f"Train % + Val % must sum to {1.0 - test_size:.0%}.")
        st.stop()
else:
    if _slider_lb is not None:
        st.caption(
            f"🔒 A {_slider_lb['fraction']:.0%} lockbox test set exists, but this "
            f"group/time split draws its own test set instead (disclosed at split time)."
        )
    if abs(train_size + val_size + test_size - 1.0) > 0.01:
        st.error("Splits must sum to 100%")
        st.stop()

split_config = SplitConfig(
    train_size=train_size,
    val_size=val_size,
    test_size=test_size,
    random_state=st.session_state.get('random_seed', 42),
    stratify=(task_type_final == 'classification' and not use_time_split and not use_group_split),
    use_time_split=use_time_split,
    datetime_col=data_config.datetime_col if use_time_split else None
)

# Target trimming — regression only, runs before the split
if task_type_final == 'regression':
    trim_enabled_default = getattr(st.session_state.get('split_config'), 'target_trim_enabled', False)
    trim_enabled = st.checkbox(
        "Enable target trimming before split",
        value=trim_enabled_default,
        key="train_target_trim_enabled",
        help="Removes entire rows where the target falls outside a quantile range. "
             "Applied before splitting so train and test share the same population. "
             "Distinct from feature clipping (Preprocess page), which caps values without removing rows.",
    )
    if trim_enabled:
        trim_col1, trim_col2 = st.columns(2)
        trim_lower_default = getattr(st.session_state.get('split_config'), 'target_trim_lower', 0.0)
        trim_upper_default = getattr(st.session_state.get('split_config'), 'target_trim_upper', 1.0)
        with trim_col1:
            trim_lower = st.number_input(
                "Lower quantile",
                min_value=0.0, max_value=0.49, value=float(trim_lower_default) if trim_lower_default > 0.0 else 0.05,
                step=0.01, format="%.2f",
                key="train_target_trim_lower",
                help="Rows where the target is below this quantile are removed. Common preset: 0.05.",
            )
        with trim_col2:
            trim_upper = st.number_input(
                "Upper quantile",
                min_value=0.51, max_value=1.0, value=float(trim_upper_default) if trim_upper_default < 1.0 else 0.95,
                step=0.01, format="%.2f",
                key="train_target_trim_upper",
                help="Rows where the target is above this quantile are removed. Common preset: 0.95.",
            )
        st.caption(
            f"Rows with target outside the [{trim_lower:.2f}, {trim_upper:.2f}] quantile range will be "
            f"**removed** (not capped). This reduces sample size and redefines the prediction population."
        )
        split_config.target_trim_enabled = True
        split_config.target_trim_lower = trim_lower
        split_config.target_trim_upper = trim_upper
    else:
        split_config.target_trim_enabled = False
        split_config.target_trim_lower = 0.0
        split_config.target_trim_upper = 1.0

    # Target variable transformation — regression only
    _transform_options = ['none', 'log1p', 'yeo-johnson', 'box-cox']
    _transform_labels = {'none': 'None', 'log1p': 'Log (log1p)', 'yeo-johnson': 'Yeo-Johnson', 'box-cox': 'Box-Cox'}
    _transform_default = getattr(st.session_state.get('split_config'), 'target_transform', 'none')
    _transform_idx = _transform_options.index(_transform_default) if _transform_default in _transform_options else 0
    target_transform_sel = st.selectbox(
        "Target variable transformation",
        options=_transform_options,
        index=_transform_idx,
        format_func=lambda x: _transform_labels[x],
        key="train_target_transform",
        help=(
            "Transforms the target variable before training. Predictions are automatically "
            "back-transformed before evaluation. All metrics are reported on the original scale."
        ),
    )
    if target_transform_sel == 'box-cox':
        st.caption(
            "⚠️ Box-Cox requires strictly positive target values (y > 0). "
            "An error will be shown at training time if this is violated."
        )
    split_config.target_transform = target_transform_sel

    # Before/after preview. A transform you cannot see is a transform you cannot
    # judge — this shows the shape change the selected option actually makes to
    # this target, and refuses up front when the option is undefined on the data
    # (log on values <= -1, Box-Cox on values <= 0) instead of erroring out
    # minutes later at training time.
    _pv_target = data_config.target_col
    if target_transform_sel != 'none' and _pv_target in df.columns:
        _pv_series = pd.to_numeric(df[_pv_target], errors='coerce').dropna()
        if trim_enabled and len(_pv_series) > 1:
            _pv_lo = float(_pv_series.quantile(trim_lower))
            _pv_hi = float(_pv_series.quantile(trim_upper))
            _pv_series = _pv_series[(_pv_series >= _pv_lo) & (_pv_series <= _pv_hi)]
        _pv_vals = _pv_series.to_numpy(dtype=float)

        # Cap the preview sample: Box-Cox/Yeo-Johnson each run a 1-D MLE search,
        # ~6s on a million rows and paid on every rerun. 50k fixes lambda to
        # three decimals and keeps this under a quarter second.
        _pv_n_full = len(_pv_vals)
        _pv_sampled = _pv_n_full > 50_000
        if _pv_sampled:
            _pv_vals = np.random.default_rng(0).choice(_pv_vals, size=50_000, replace=False)

        _pv_block = None
        if _pv_n_full < 10:
            _pv_block = f"Only {_pv_n_full} usable numeric target value(s) — too few to preview."
        elif target_transform_sel == 'log1p' and np.any(_pv_vals <= -1):
            _pv_block = (
                f"Log (log1p) is undefined at or below -1, and {int((_pv_vals <= -1).sum()):,} "
                f"row(s) fall there (minimum = {_pv_vals.min():.4g}). Training would stop with this "
                f"error. Yeo-Johnson is defined for every real value."
            )
        elif target_transform_sel == 'box-cox' and np.any(_pv_vals <= 0):
            _pv_block = (
                f"Box-Cox requires strictly positive values, and {int((_pv_vals <= 0).sum()):,} "
                f"row(s) are at or below zero (minimum = {_pv_vals.min():.4g}). Training would stop "
                f"with this error. Yeo-Johnson handles zero and negative values."
            )

        if _pv_block:
            st.warning(
                f"⚠️ **{_transform_labels[target_transform_sel]} cannot be applied to "
                f"`{_pv_target}`.** {_pv_block}"
            )
        else:
            @st.cache_data(show_spinner=False)
            def _preview_target_transform(values, method):
                """Transformed values plus a label naming the fitted parameter."""
                if method == 'log1p':
                    return np.log1p(values), "log1p(y)"
                from sklearn.preprocessing import PowerTransformer
                _pt = PowerTransformer(method=method, standardize=False)
                _out = _pt.fit_transform(values.reshape(-1, 1)).ravel()
                return _out, f"{method} (λ = {float(_pt.lambdas_[0]):.3f})"

            _pv_after, _pv_label = None, ""
            try:
                _pv_after, _pv_label = _preview_target_transform(_pv_vals, target_transform_sel)
            except Exception as _pv_exc:
                # Box-Cox raises on a constant target, among others.
                st.warning(
                    f"⚠️ Could not fit {_transform_labels[target_transform_sel]} on `{_pv_target}`: "
                    f"{type(_pv_exc).__name__}: {str(_pv_exc)[:140]}"
                )

            if _pv_after is not None and not np.isfinite(_pv_after).all():
                st.warning(
                    f"⚠️ {_transform_labels[target_transform_sel]} produced non-finite values on "
                    f"`{_pv_target}`. Choose a different transform."
                )
            elif _pv_after is not None:
                _, _pv_px = _get_plotly()
                _pv_skew_before = float(pd.Series(_pv_vals).skew())
                _pv_skew_after = float(pd.Series(_pv_after).skew())

                _pv_col1, _pv_col2 = st.columns(2)
                with _pv_col1:
                    _pv_fig_before = _pv_px.histogram(
                        x=_pv_vals, nbins=40,
                        title=f"Before — {_pv_target} (skew {_pv_skew_before:+.2f})",
                        labels={"x": _pv_target},
                    )
                    _pv_fig_before.update_layout(
                        template="plotly_white", height=280, showlegend=False,
                        yaxis_title="Count", margin=dict(l=10, r=10, t=45, b=10),
                    )
                    st.plotly_chart(_pv_fig_before, key="target_transform_preview_before")
                with _pv_col2:
                    _pv_fig_after = _pv_px.histogram(
                        x=_pv_after, nbins=40,
                        title=f"After — {_pv_label} (skew {_pv_skew_after:+.2f})",
                        labels={"x": f"transformed {_pv_target}"},
                    )
                    _pv_fig_after.update_layout(
                        template="plotly_white", height=280, showlegend=False,
                        yaxis_title="Count", margin=dict(l=10, r=10, t=45, b=10),
                    )
                    st.plotly_chart(_pv_fig_after, key="target_transform_preview_after")

                _pv_verdict = (
                    f"Skew {_pv_skew_before:+.2f} → {_pv_skew_after:+.2f}: closer to symmetric."
                    if abs(_pv_skew_after) < abs(_pv_skew_before) - 0.1 else
                    f"Skew {_pv_skew_before:+.2f} → {_pv_skew_after:+.2f}: no material gain in symmetry, "
                    f"so the extra back-transform step may not be earning its keep."
                )
                st.caption(
                    f"{_pv_verdict} Preview is fitted on "
                    f"{'a 50,000-row sample of the ' if _pv_sampled else 'all '}"
                    f"{_pv_n_full:,} target values"
                    f"{' after trimming' if trim_enabled else ''}; at training time the transform is "
                    f"fitted on training rows only, so the fitted parameter may differ slightly."
                )

st.session_state.split_config = split_config

# Cross-validation option - read from session_state.
# Default ON: the tutorial this app is written for describes cross-validation as
# the routine way to read a model's spread, not as an extra. The neural network
# is still excluded from the fold loop below (PyTorch models run their own
# validation loop), which is a skip the record states rather than a silent one.
use_cv_default = st.session_state.get('use_cv', True)
use_cv = st.checkbox("Enable Cross-Validation", value=use_cv_default, key="train_use_cv")
if use_cv:
    cv_folds_default = st.session_state.get('cv_folds', 5)
    cv_folds = st.slider("CV Folds", 3, 10, cv_folds_default, key="train_cv_folds")
    st.session_state.use_cv = True
    st.session_state.cv_folds = cv_folds
else:
    st.session_state.use_cv = False

# Prepare data splits
if st.button("Prepare Splits", type="primary"):
    try:
        t0 = time.perf_counter()
        # sklearn's splitters and LabelEncoder used to be imported here; they
        # moved into ml/splits.py with the logic that used them.

        # Get feature columns - use engineered features if applied
        target_col = data_config.target_col
        # A predictor that is constant inside this cohort carries no signal in
        # it. `dropped_features` has always recorded them; nothing applied them
        # until now. The shared selection is untouched — this is the working
        # list for this group's fit.
        from utils.cohorts import (active_cohort, constant_in_cohort,
                                   training_features)
        _selected = st.session_state.get('selected_features') or data_config.feature_cols
        feature_cols = training_features(_selected)
        _flat_here = constant_in_cohort(_selected)
        if _flat_here:
            _run_now = active_cohort()
            st.info(
                f"🚻 {len(_flat_here)} predictor{'' if len(_flat_here) == 1 else 's'} "
                f"({', '.join(map(str, _flat_here[:6]))}"
                f"{'…' if len(_flat_here) > 6 else ''}) "
                f"{'is' if len(_flat_here) == 1 else 'are'} constant inside "
                f"{_run_now['column']} = {_run_now['label']}, so "
                f"{'it is' if len(_flat_here) == 1 else 'they are'} left out of "
                f"this group's models. Your feature selection is unchanged — the "
                f"other group may lose a different set, which is why the "
                f"comparison table names both."
            )

        # Reconcile the feature list against the actual data. If features were
        # engineered and later dropped (e.g. Feature Selection or a Reset/Skip
        # removed an engineered column), the stored list can name columns that
        # no longer exist — blindly indexing would raise a cryptic KeyError.
        _missing_fc = [c for c in feature_cols if c not in df.columns]
        if _missing_fc:
            feature_cols = [c for c in feature_cols if c in df.columns]
            st.warning(
                f"⚠️ {len(_missing_fc)} selected feature(s) are no longer in the "
                f"data and were dropped: {', '.join(map(str, _missing_fc[:8]))}"
                f"{'…' if len(_missing_fc) > 8 else ''}. This happens when features "
                f"were engineered and later removed. Re-visit Preprocess to reconfigure."
            )
        if not feature_cols:
            st.error(
                "None of the selected features exist in the current data. "
                "Re-run Feature Selection (or Skip it) before training."
            )
            st.stop()

        # ── the split ────────────────────────────────────────────────
        # Extracted to ml/splits.py (L6). What used to be ~230 lines of
        # branch selection here is now one call, and the same call is what
        # the headless path and the Guided door use — so a change to the
        # leakage semantics lands in one place for every consumer.
        from ml.splits import SplitError, SplitSpec, make_split

        from utils.test_lockbox import (get_lockbox as _get_lockbox,
                                        is_exploratory as _lb_exploratory)
        _lockbox = None if _lb_exploratory() else _get_lockbox()
        _lb_labels = list(_lockbox["labels"]) if _lockbox else None

        _spec = SplitSpec(
            train_size=train_size, val_size=val_size, test_size=test_size,
            random_state=getattr(split_config, "random_state", 42),
            stratify=bool(getattr(split_config, "stratify", False)),
            use_time_split=bool(split_config.use_time_split),
            datetime_col=data_config.datetime_col,
            entity_id_col=entity_id_final,
            use_group_split=bool(use_group_split and entity_id_final),
            target_trim_enabled=bool(getattr(split_config, "target_trim_enabled", False)),
            target_trim_lower=float(getattr(split_config, "target_trim_lower", 0.0)),
            target_trim_upper=float(getattr(split_config, "target_trim_upper", 1.0)),
        )

        # The engine decides which branch applies; the page only reports it.
        try:
            _split = make_split(df, feature_cols, target_col, task_type_final,
                                _spec, _lb_labels)
        except SplitError as _e:
            st.error(str(_e))
            st.stop()

        # Disclosures the engine produced, surfaced rather than re-derived.
        for _note in _split.notes:
            (st.warning if "does not apply" in _note or "falling back" in _note
             else st.info)(_note)

        X_train, X_val, X_test = _split.X_train, _split.X_val, _split.X_test
        y_train, y_val, y_test = _split.y_train, _split.y_val, _split.y_test
        le = _split.label_encoder
        _lockbox_applicable = _split.lockbox_applied
        n_after_notna = int(df[target_col].notna().sum())
        n_trimmed_rows = _split.n_trimmed_rows

        if le is not None:
            st.session_state["target_label_encoder"] = le
        else:
            st.session_state.pop("target_label_encoder", None)

        # T0-BUILD-006. Which level is the event was decided by the alphabet and
        # was never rendered, offered or recorded anywhere. The engine now states
        # it in `notes` (surfaced above) and hands back the mapping; the record
        # keeps it so the Methods section can name the class its metrics are about.
        if _split.class_encoding:
            st.session_state["target_class_encoding"] = _split.class_encoding
            if task_type_final == 'classification':
                log_methodology(
                    step='Model Training',
                    action=(
                        f"Outcome levels encoded alphabetically; "
                        f"{_split.class_encoding.get('positive_class')!r} is class 1 "
                        f"(the event every classification metric describes)"
                    ),
                    details=_split.class_encoding,
                )
        else:
            st.session_state.pop("target_class_encoding", None)

        # What "F1" means for this outcome, named once for every surface that
        # prints it (`ml.eval.f1_label`): the positive class's F1 for two
        # classes, macro F1 for more. The positive class is the encoded label
        # that sorts last; a text outcome is named by its original level, and
        # the label says when that level was chosen alphabetically.
        from ml.eval import F1_LABEL_KEY as _F1_LABEL_KEY, f1_label as _f1_label
        if task_type_final == 'classification':
            _f1_classes_all = np.unique(np.concatenate(
                [np.asarray(y_train), np.asarray(y_test)]
                + ([np.asarray(y_val)] if y_val is not None else [])))
            _f1_pos_name = ((_split.class_encoding or {}).get('positive_class')
                            if len(_f1_classes_all) == 2 else None)
            st.session_state['f1_classes'] = _f1_classes_all.tolist()
            st.session_state[_F1_LABEL_KEY] = _f1_label(
                _f1_classes_all, _f1_pos_name, target=target_col,
                assigned_by=(_split.class_encoding or {}).get('assigned_by'))
        else:
            st.session_state.pop('f1_classes', None)
            st.session_state.pop(_F1_LABEL_KEY, None)

        # CV must inherit the split's leakage semantics or the folds leak what
        # the split was careful about.
        st.session_state["cv_strategy"] = _split.cv_strategy
        st.session_state["cv_groups_train"] = _split.cv_groups_train

        if _split.strategy == "grouped":
            st.info(
                f"Group-based split: {len(set(df.loc[_split.train_labels, entity_id_final]))} "
                f"train groups, "
                f"{len(set(df.loc[_split.val_labels, entity_id_final]))} val groups, "
                f"{len(set(df.loc[_split.test_labels, entity_id_final]))} test groups")
        elif _split.strategy == "chronological":
            _dates = df.loc[_split.train_labels, data_config.datetime_col]
            st.info(f"Time-based split: Train={_dates.min()} to {_dates.max()}")

        if n_trimmed_rows:
            log_methodology(
                step='Model Training',
                action=(
                    f"Target trimmed before split: {n_trimmed_rows} rows removed "
                    f"(quantiles [{_spec.target_trim_lower:.2f}, {_spec.target_trim_upper:.2f}])"
                ),
                details={
                    'target_trim_enabled': True,
                    'target_trim_lower': _spec.target_trim_lower,
                    'target_trim_upper': _spec.target_trim_upper,
                    'n_before_trim': n_after_notna,
                    'n_after_trim': len(_split.X_train) + len(_split.X_val) + len(_split.X_test),
                    'rows_removed': n_trimmed_rows,
                },
            )
        
        # Use the same feature list we used above for X
        feature_names = list(feature_cols)

        # Target transformation (regression only, applied after split, stored in session_state)
        _target_transform = getattr(split_config, 'target_transform', 'none')
        _y_train_np = to_numpy_1d(y_train)
        _y_val_np = to_numpy_1d(y_val)
        _y_test_np = to_numpy_1d(y_test)

        if task_type_final == 'regression' and _target_transform != 'none':
            if _target_transform == 'log1p':
                if np.any(_y_train_np <= -1):
                    st.error("Log (log1p) transform requires all target values > -1. Check your data.")
                    st.stop()
                y_train_t = np.log1p(_y_train_np)
                y_val_t = np.log1p(_y_val_np)
                y_test_t = np.log1p(_y_test_np)
                transformer_obj = 'log1p'
            else:
                from sklearn.preprocessing import PowerTransformer
                if _target_transform == 'box-cox' and np.any(_y_train_np <= 0):
                    st.error(
                        "Box-Cox transform requires all target values > 0. "
                        "Your training set contains non-positive values. "
                        "Use Yeo-Johnson or a different transform."
                    )
                    st.stop()
                pt = PowerTransformer(method=_target_transform, standardize=False)
                pt.fit(_y_train_np.reshape(-1, 1))
                y_train_t = pt.transform(_y_train_np.reshape(-1, 1)).ravel()
                y_val_t = pt.transform(_y_val_np.reshape(-1, 1)).ravel()
                y_test_t = pt.transform(_y_test_np.reshape(-1, 1)).ravel()
                transformer_obj = pt

            st.session_state['target_transformer'] = transformer_obj
            st.session_state['y_train_original'] = _y_train_np
            st.session_state['y_val_original'] = _y_val_np
            st.session_state['y_test_original'] = _y_test_np
            set_splits(X_train, X_val, X_test, y_train_t, y_val_t, y_test_t, feature_names)
            log_methodology(
                step='Model Training',
                action=f'Target variable transformed using {_target_transform}',
                details={'target_transform': _target_transform},
            )
            # A target transform is the action that actually addresses the
            # target-skew insight (Preprocess feature transforms do not).
            try:
                from utils.insight_ledger import get_ledger as _split_ledger_get
                _split_ledger = _split_ledger_get()
                _ts_ins = _split_ledger.get("eda_target_skew")
                if _ts_ins and not _ts_ins.resolved:
                    _split_ledger.resolve(
                        "eda_target_skew",
                        resolved_by=f"Target transformed using {_target_transform} before model fitting",
                        resolved_on_page="06_Train_and_Compare",
                        resolution_details={"action_type": "target_transform",
                                            "method": _target_transform},
                    )
            except Exception:
                pass
        else:
            # No transform: clear any stale transformer state from a previous run
            st.session_state.pop('target_transformer', None)
            st.session_state.pop('y_train_original', None)
            st.session_state.pop('y_val_original', None)
            st.session_state.pop('y_test_original', None)
            set_splits(X_train, X_val, X_test, _y_train_np, _y_val_np, _y_test_np, feature_names)

        elapsed = time.perf_counter() - t0
        st.session_state.setdefault("last_timings", {})["Prepare Splits"] = round(elapsed, 2)

        # Store row identity for explainability — LABELS, and only labels.
        #
        # One expression per partition now, where there used to be a branch per
        # split strategy; the branches only existed because each one carried its
        # own index bookkeeping. Positions used to be stored alongside and were
        # what page 07 read: offsets into THIS frame, dereferenced later against
        # whatever get_data() returned then. Any row-set change in between made
        # them name different people with no error (CONTRACT-001), so they are
        # gone. Readers go through utils.session_state.get_split_rows, which
        # resolves these labels against the current frame and refuses when one
        # of them is missing.
        st.session_state.train_row_labels = list(_split.train_labels)
        st.session_state.val_row_labels = list(_split.val_labels)
        st.session_state.test_row_labels = list(_split.test_labels)
        # What the trim actually did, so no downstream page re-derives it.
        st.session_state["split_trim_record"] = _split.trim_record
        # Positions cannot outlive the frame they index into.
        for _stale in ("train_indices", "val_indices", "test_indices"):
            st.session_state.pop(_stale, None)
        
        # Record the split in workflow provenance — without this the generated
        # Methods section contains no train/val/test statement and no seed.
        try:
            from utils.workflow_provenance import get_provenance
            # Read the strategy the split ACTUALLY used, rather than
            # re-deriving it from the same inputs. The two can disagree: when
            # too few sealed rows survive the current filters the engine falls
            # back to a fresh random split, and a re-derivation would still
            # record "lockbox" in the Methods section. Provenance may only
            # assert what happened.
            _split_strategy = {
                "grouped": "grouped",
                "chronological": "time-based",
                "stratified": "stratified random",
                "random": "random",
                "lockbox": ("stratified random"
                            if (split_config.stratify and task_type_final == 'classification')
                            else "random"),
            }.get(_split.strategy, _split.strategy)
            if _lockbox_applicable:
                _split_strategy += " (test set locked at upload, before feature engineering/selection)"
            get_provenance().record_split(
                strategy=_split_strategy,
                train_n=len(X_train), val_n=len(X_val), test_n=len(X_test),
                random_seed=int(getattr(split_config, 'random_state', 42)),
                target_transform=_target_transform or "none",
                # These are the names the page itself writes at :312-318. They
                # were `trim_target` / `trim_lower` / `trim_upper` here — names
                # SplitConfig has never had — so getattr's default was recorded
                # instead and the Methods section stated that no rows were
                # removed while the screen said they were.
                target_trim_enabled=bool(getattr(split_config, 'target_trim_enabled', False)),
                target_trim_lower=float(getattr(split_config, 'target_trim_lower', 0.0)),
                target_trim_upper=float(getattr(split_config, 'target_trim_upper', 1.0)),
            )
        except Exception:
            logger.exception("Failed to record split provenance")

        _n_tr, _n_va, _n_te = len(X_train), len(X_val), len(X_test)
        _n_all = max(1, _n_tr + _n_va + _n_te)
        st.success(
            f"✅ Splits ready — Train {_n_tr:,} ({_n_tr/_n_all:.0%}) · "
            f"Val {_n_va:,} ({_n_va/_n_all:.0%}) · Test {_n_te:,} ({_n_te/_n_all:.0%})"
        )
        # This caption used to say the test set was scored a single time, at
        # the end — the chip's unenforced promise in another voice, beside a
        # button that can be pressed again (`SWEEP-008`). What the page can say
        # without counting is what each partition is FOR; the count itself is
        # on the chip above.
        st.caption("Train fits each model · Validation tunes it · Test is what "
                   "the final numbers are reported on.")
        # Guardrails for small evaluation sets
        if len(X_test) < 5:
            st.error(
                f"⛔ **Test set too small** ({len(X_test)} samples). "
                f"Metrics will be unreliable. Increase your dataset size or adjust split ratios."
            )
        elif len(X_test) < 20:
            st.warning(
                f"⚠️ **Small test set** ({len(X_test)} samples). "
                f"Performance metrics may have high variance. Consider a larger test proportion or using cross-validation."
            )
        if len(X_val) < 10:
            st.warning(
                f"⚠️ **Small validation set** ({len(X_val)} samples). "
                f"Early stopping and validation-based decisions may be unreliable."
            )
    except Exception as e:
        st.error(f"Error preparing splits: {e}")
        logger.exception(e)

# Check if splits are ready
splits = st.session_state.get('X_train')
if splits is None:
    st.stop()

X_train = st.session_state.X_train
X_val = st.session_state.X_val
X_test = st.session_state.X_test
y_train = st.session_state.y_train
y_val = st.session_state.y_val
y_test = st.session_state.y_test

# Info banner when a target transform is active
_active_transformer = st.session_state.get('target_transformer')
if _active_transformer is not None:
    _transform_display = {
        'log1p': 'Log (log1p)',
        'yeo-johnson': 'Yeo-Johnson',
        'box-cox': 'Box-Cox',
    }
    _tname = _transform_display.get(
        _active_transformer if isinstance(_active_transformer, str) else getattr(_active_transformer, 'method', ''),
        'Power transform',
    )
    st.info(
        f"**Target transform active: {_tname}.** "
        "Models train on the transformed target. All metrics below are reported on the "
        "original (back-transformed) scale."
    )

# Small sample size warning
n_train = len(X_train)
if n_train < 50:
    st.caption(f"⚠️ Training set: {n_train} samples. KNN limited to {n_train - 1} neighbors max; neural nets may overfit. Simpler models recommended.")

# Coaching companion (model-aware when models selected)
from utils.coaching_ui import render_page_coaching
render_page_coaching("06_Train_and_Compare")

# Model selection and configuration
st.header("Model Configuration")
_prep_pipes = st.session_state.get("preprocessing_pipelines_by_model") or {}
_prep_models = [k for k in _prep_pipes.keys() if k != "default"]
if _prep_models:
    st.caption("Models with preprocessing pipelines are pre-selected. Adjust as needed.")

# Get registry and filter by task type (cached)
@st.cache_resource
def _get_registry_cached():
    """Cached registry access."""
    from ml.model_registry import get_registry
    return get_registry()

registry = _get_registry_cached()
available_models = {
    k: v for k, v in registry.items()
    if (task_type_final == 'regression' and v.capabilities.supports_regression) or
       (task_type_final == 'classification' and v.capabilities.supports_classification)
}

# The previous group's model picks and hyperparameter choices, parked by the
# cohort switch. Claimed here — past the pipeline gate, before any checkbox —
# because the widgets below render on this run and only a value written on
# the run its widget renders survives.
_carried_models = _replay.claim_for_train_page()
if _carried_models:
    _src = f"the {_carried_models['from_label']} run" if _carried_models.get("from_label") else "the previous run"
    st.caption(
        f"🔁 Carried from {_src}: "
        + "; ".join(filter(None, [
            f"model picks ({', '.join(m.upper() for m in _carried_models['picks'])})" if _carried_models["picks"] else "",
            f"hyperparameter settings for {', '.join(m.upper() for m in _carried_models['hyperparams'])}" if _carried_models["hyperparams"] else "",
        ]))
        + ". Hyperparameters tuned by Optuna on the previous group were not carried; run the optimization again here if you want them tuned for this group."
    )

# Sync Train & Compare selections from Preprocessing (before any checkbox)
# Only set if not already set to avoid widget conflicts
_prep_built_sync = st.session_state.get("preprocess_built_model_keys", [])
for _k in _prep_built_sync:
    if _k not in available_models:
        continue
    _key = f"train_model_{_k}"
    # Only set if key doesn't exist to avoid widget default value conflicts
    if _key not in st.session_state:
        st.session_state[_key] = True

# Initialize model_config and tracking variables
model_config = st.session_state.get('model_config', ModelConfig())
models_to_train = []
selected_model_params = st.session_state.get('selected_model_params', {})

# Check if data has been preprocessed
_prep_built = st.session_state.get("preprocess_built_model_keys", [])
_has_preprocessing = len(_prep_built) > 0 or pipeline is not None

# Training resolves `get_preprocessing_pipeline(model_key) or pipeline`, and
# that fallback is NOT generic: set_preprocessing_pipelines() takes the
# 'default' entry if Preprocess built one, and otherwise the FIRST model's
# pipeline. So a model added here but never prepared on Preprocess is trained
# with another model's preprocessing — PCA and all — which then makes page 07
# explain PC1 and PC2 for a model the researcher believes saw raw features.
# Naming the owner is the difference between an informed choice and a silent one.
_prep_by_model = st.session_state.get("preprocessing_pipelines_by_model", {}) or {}
_prep_is_generic = "default" in _prep_by_model
_prep_fallback_owner = (
    None if _prep_is_generic or not _prep_by_model else next(iter(_prep_by_model))
)

# Warning banner for unprocessed data
if not _has_preprocessing:
    st.warning("⚠️ **Warning:** You are about to train models with unprocessed data. It is recommended to preprocess your data first in the Preprocess page to ensure optimal model performance.")

# Group models by family, ordered by explainability (high -> medium -> low)
# Define explainability order: Linear (high) > Probabilistic (high) > Trees (medium) > Distance (medium) > Boosting (low) > Margin (low) > Neural Net (low)
EXPLAINABILITY_ORDER = {
    'Linear': 1,
    'Probabilistic': 2,
    'Trees': 3,
    'Distance': 4,
    'Boosting': 5,
    'Margin': 6,
    'Neural Net': 7
}

# Family-based model selection grouped by explainability
# Group models by family
model_groups = {}
for key, spec in available_models.items():
    group = spec.group
    if group not in model_groups:
        model_groups[group] = []
    model_groups[group].append((key, spec))

# Sort groups by explainability order (most explainable first)
sorted_groups = sorted(model_groups.keys(), key=lambda g: EXPLAINABILITY_ORDER.get(g, 999))

# Coach viability verdicts: shape reasoning visible at the moment of choice
_viability = {}
try:
    from ml.model_coach import model_viability as _model_viability
    _profile_tc = st.session_state.get("dataset_profile")
    if _profile_tc:
        # The realized training size, not the profile's row count: every
        # verdict below is a claim about how much data the model is FITTED
        # on, and the profile counts rows with no outcome value that never
        # reach a fit — 20,904 on the badges beside a 4,407-row training set
        # (`DRIVE-070`).
        _viability = _model_viability(
            _profile_tc,
            probe=st.session_state.get("coach_probe_result"),
            n_train=len(X_train),
        )
except Exception:
    _viability = {}
    from utils.coaching_ui import report_coach_failure
    report_coach_failure(
        "The Model Coach's notes on how well each model suits this data "
        "could not be computed.", logger)
_VIAB_ICONS = {"good": "✓", "ok": "△", "poor": "✗"}

# Display models by group, ordered by explainability — card layout
_GROUP_ICONS_TC = {
    "Linear": "📏", "Trees": "🌳", "Distance": "📍", "Boosting": "🚀",
    "Margin": "🔲", "Probabilistic": "🎲", "Neural Net": "🧠",
}
_EXPLAIN_LABELS = {
    "Linear": "High explainability", "Probabilistic": "High explainability",
    "Trees": "Medium explainability", "Distance": "Medium explainability",
    "Boosting": "Low-medium explainability", "Margin": "Low explainability",
    "Neural Net": "Low explainability",
}

for group_name in sorted_groups:
    icon = _GROUP_ICONS_TC.get(group_name, "📦")
    explain = _EXPLAIN_LABELS.get(group_name, "")
    st.markdown(f"#### {icon} {group_name}" + (f" <span style='font-size:0.8rem; color:#94a3b8; margin-left:0.5rem;'>({explain})</span>" if explain else ""), unsafe_allow_html=True)
    group_models = model_groups[group_name]
    cols = st.columns(min(len(group_models), 3))

    for idx, (model_key, spec) in enumerate(group_models):
        checkbox_key = f"train_model_{model_key}"
        if checkbox_key not in st.session_state:
            st.session_state[checkbox_key] = False

        with cols[idx % len(cols)]:
            is_selected = st.session_state[checkbox_key]
            # The badge describes the pipeline this model will ACTUALLY be
            # trained with, in the four states that resolution can be in.
            # "Preprocessed"/"No pipeline" collapsed the middle two, so
            # borrowing another model's preprocessing looked identical to
            # having none, and a generic shared pipeline looked like a problem.
            if model_key in _prep_built:
                prep_badge, prep_color = "✅ Tuned for this model", "#22c55e"
            elif _prep_is_generic:
                prep_badge, prep_color = "✅ Shared pipeline", "#22c55e"
            elif _prep_fallback_owner:
                prep_badge = f"⚠️ Would use {_prep_fallback_owner.upper()}'s"
                prep_color = "#f59e0b"
            else:
                prep_badge, prep_color = "⚠️ No pipeline", "#f59e0b"
            border = "#667eea" if is_selected else "#e2e8f0"
            bg = "#f0f0ff" if is_selected else "#fff"
            notes = "; ".join(spec.capabilities.notes) if spec.capabilities.notes else ""
            st.markdown(f"""
            <div style="border: 2px solid {border}; border-radius: 10px; padding: 0.75rem;
                        background: {bg}; margin-bottom: 0.4rem; min-height: 80px;">
                <strong>{spec.name}</strong>
                <span style="float:right; font-size:0.7rem; color:{prep_color};">{prep_badge if _has_preprocessing else ""}</span>
                {"<br/><span style='font-size:0.78rem; color:#64748b;'>" + notes + "</span>" if notes else ""}
            </div>
            """, unsafe_allow_html=True)
            is_selected = st.checkbox("Select", value=is_selected, key=checkbox_key,
                                      label_visibility="collapsed")
            if model_key in _viability:
                _verdict, _clause = _viability[model_key]
                st.caption(f"{_VIAB_ICONS.get(_verdict, '·')} {_clause}")

        if is_selected:
            models_to_train.append(model_key)
            
            # Hyperparameter controls
            if spec.hyperparam_schema:
                with st.expander(f"{spec.name} Hyperparameters"):
                    params = {}
                    automl_best = st.session_state.get("nn_automl_best_params", {}) if model_key == "nn" else {}

                    # NN recommendation card (#95)
                    if model_key == "nn" and X_train is not None:
                        try:
                            from ml.nn_recommender import recommend_nn_config
                            _profile = st.session_state.get("dataset_profile")
                            _target_prof = _profile.target_profile if _profile else None
                            _p_n = _profile.p_n_ratio if _profile else (X_train.shape[1] / max(1, len(X_train)))
                            # `MISC-105`: with no EDA profile this passed None,
                            # and the recommender's abundance tests are all
                            # False for None — a 50k-row run got the small-data
                            # scheduler. The sizes are in hand here, so the
                            # level is computed rather than left unstated.
                            if _profile is not None:
                                _data_suff = _profile.data_sufficiency
                            else:
                                from ml.dataset_profile import assess_data_sufficiency
                                _data_suff, _ = assess_data_sufficiency(
                                    len(X_train), X_train.shape[1], task_type_final)
                            _n_eng = len(st.session_state.get("engineered_feature_names", []))
                            _rec = recommend_nn_config(
                                n_samples=len(X_train),
                                n_features=X_train.shape[1],
                                target_profile=_target_prof,
                                data_sufficiency=_data_suff,
                                p_n_ratio=_p_n,
                                task_type=task_type_final,
                                has_engineered_interactions=_n_eng > 0,
                            )
                            st.session_state["nn_recommended_params"] = _rec.params
                            st.session_state["nn_config_reasoning"] = _rec.reasoning

                            # Determine display values
                            _n = len(X_train)
                            _p = X_train.shape[1]
                            _ratio = _n / max(_p, 1)
                            _skew_str = ""
                            if _target_prof and _target_prof.skewness is not None:
                                _skew_str = f", target skew {abs(_target_prof.skewness):.2f}"

                            with st.container(border=True):
                                st.markdown(
                                    f"**Recommended Configuration** — "
                                    f"{_n:,} samples, {_p} features, "
                                    f"ratio {_ratio:.0f}:1{_skew_str}"
                                )
                                # Show key recommendations
                                _key_params = [
                                    "num_layers", "layer_width", "lr", "dropout",
                                    "loss_function", "use_batchnorm", "lr_scheduler"
                                ]
                                for _rk in _key_params:
                                    if _rk in _rec.reasoning:
                                        st.caption(f"  {_rk}: {_rec.reasoning[_rk]}")

                                _use_rec = st.checkbox(
                                    "Use recommended configuration",
                                    value=st.session_state.get("nn_use_recommended", True),
                                    key="nn_use_recommended_cb"
                                )
                                st.session_state["nn_use_recommended"] = _use_rec
                                if _use_rec:
                                    automl_best = _rec.params
                                    st.session_state["nn_config_source"] = "recommended"
                                else:
                                    st.session_state["nn_config_source"] = "custom"
                        except Exception:
                            # It must not block training, and it must not
                            # vanish without a word either.
                            from utils.coaching_ui import report_coach_failure
                            report_coach_failure(
                                "The recommended neural-network configuration "
                                "could not be computed.", logger)

                    # Get training sample size for KNN validation
                    n_train_samples = len(X_train) if X_train is not None else 1000
                    
                    for param_name, param_def in spec.hyperparam_schema.items():
                        param_key = f"{model_key}_{param_name}"
                        default_val = automl_best.get(param_name, param_def['default'])
                        if param_def['type'] == 'int':
                            # Dynamic max for n_neighbors based on training sample size
                            max_val = param_def['max']
                            if param_name == 'n_neighbors' and 'knn' in model_key:
                                max_val = min(param_def['max'], n_train_samples - 1)
                                if max_val < param_def['max']:
                                    st.caption(f"Max limited to {max_val} (training set has {n_train_samples} samples)")
                                # Also adjust default if needed
                                if default_val > max_val:
                                    default_val = max(1, min(5, max_val))
                            
                            params[param_name] = st.number_input(
                                param_def.get('help', param_name),
                                min_value=param_def['min'],
                                max_value=max(1, max_val),  # Ensure max is at least 1
                                value=min(default_val, max(1, max_val)),  # Ensure value doesn't exceed max
                                key=param_key
                            )
                        elif param_def['type'] == 'float':
                            format_str = "%.4f" if param_def.get('log', False) else "%.2f"
                            params[param_name] = st.number_input(
                                param_def.get('help', param_name),
                                min_value=param_def['min'],
                                max_value=param_def['max'],
                                value=default_val,
                                format=format_str,
                                key=param_key
                            )
                        elif param_def['type'] == 'select':
                            options = param_def['options']
                            default_val = automl_best.get(param_name, param_def['default'])
                            default_idx = options.index(default_val) if default_val in options else options.index(param_def['default'])
                            params[param_name] = st.selectbox(
                                param_def.get('help', param_name),
                                options=options,
                                index=default_idx,
                                key=param_key
                            )
                        elif param_def['type'] == 'bool':
                            params[param_name] = st.checkbox(
                                param_def.get('help', param_name),
                                value=bool(automl_best.get(param_name, param_def['default'])),
                                key=param_key
                            )
                        elif param_def['type'] == 'float_or_none':
                            use_none = st.checkbox(
                                f"{param_def.get('help', param_name)} = disabled",
                                value=default_val is None,
                                key=f"{param_key}_none"
                            )
                            if use_none:
                                params[param_name] = None
                            else:
                                format_str = "%.4f" if param_def.get('log', False) else "%.1f"
                                params[param_name] = st.number_input(
                                    param_def.get('help', param_name),
                                    min_value=param_def['min'],
                                    max_value=param_def['max'],
                                    value=param_def['min'] if default_val is None else float(default_val),
                                    format=format_str,
                                    key=param_key
                                )
                        elif param_def['type'] == 'int_or_none':
                            # Special handling for max_depth=None
                            use_none = st.checkbox(f"{param_name} = None (unlimited)", value=param_def['default'] is None, key=f"{param_key}_none")
                            if use_none:
                                params[param_name] = None
                            else:
                                params[param_name] = st.number_input(
                                    param_def.get('help', param_name),
                                    min_value=param_def['min'],
                                    max_value=param_def['max'],
                                    value=param_def['min'] if param_def['default'] is None else param_def['default'],
                                    key=param_key
                                )
                    
                    selected_model_params[model_key] = params

                    # Track NN recommendation modifications (#95)
                    if model_key == "nn" and st.session_state.get("nn_config_source") == "recommended":
                        _rec_params = st.session_state.get("nn_recommended_params", {})
                        _mods = {k: params[k] for k in params if k in _rec_params and params[k] != _rec_params[k]}
                        if _mods:
                            st.session_state["nn_config_source"] = "recommended+modified"
                            st.session_state["nn_config_modifications"] = _mods

st.session_state.model_config = model_config

# Pre-training reminder
with st.expander("Pre-training Tips", expanded=False):
    st.markdown("**Tip:** Ensure your preprocessing pipeline matches your selected models. Linear models and neural nets require scaling; tree models do not.")

# Check Optuna availability
_has_optuna = False
try:
    import optuna
    _has_optuna = True
except Exception:
    pass

# Generic Optuna optimization function
def optimize_model_hyperparameters(model_name, spec, X_train_transformed, y_train, X_val_transformed, y_val, task_type, random_seed, n_trials=30, progress_callback=None):
    """
    Generic function to optimize hyperparameters for any model using Optuna.
    
    Returns:
        dict: Best hyperparameters found
    """
    if not _has_optuna:
        return None
    
    if not spec.hyperparam_schema:
        return None  # No hyperparameters to optimize
    
    NNWeightedHuberWrapper, GLMWrapper, HuberGLMWrapper, RFWrapper, RegistryModelWrapper = _get_model_wrappers()
    
    def _objective(trial):
        # Suggest hyperparameters based on schema
        params = {}
        n_train_samples = len(X_train)
        
        for param_name, param_def in spec.hyperparam_schema.items():
            if param_def['type'] == 'int':
                max_val = param_def['max']
                # Dynamic max for n_neighbors based on training sample size
                if param_name == 'n_neighbors' and 'knn' in model_name:
                    max_val = min(max_val, n_train_samples - 1)
                params[param_name] = trial.suggest_int(param_name, param_def['min'], max(1, max_val))
            elif param_def['type'] == 'float':
                log_scale = param_def.get('log', False)
                min_val = param_def['min']
                max_val = param_def['max']
                # Optuna requires min > 0 for log=True
                if log_scale and min_val <= 0:
                    # Use a small positive value instead
                    min_val = max(1e-5, min_val)
                params[param_name] = trial.suggest_float(param_name, min_val, max_val, log=log_scale)
            elif param_def['type'] == 'select':
                selected_value = trial.suggest_categorical(param_name, param_def['options'])
                # Special handling for SVR/SVC gamma parameter: convert numeric strings to floats
                if param_name == 'gamma' and selected_value not in ['scale', 'auto']:
                    try:
                        params[param_name] = float(selected_value)
                    except (ValueError, TypeError):
                        params[param_name] = selected_value
                else:
                    params[param_name] = selected_value
            elif param_def['type'] == 'bool':
                params[param_name] = trial.suggest_categorical(param_name, [True, False])
            elif param_def['type'] == 'float_or_none':
                use_none = trial.suggest_categorical(f"{param_name}_use_none", [False, True])
                if use_none:
                    params[param_name] = None
                else:
                    log_scale = param_def.get('log', False)
                    min_val = max(1e-5, param_def['min']) if log_scale else param_def['min']
                    params[param_name] = trial.suggest_float(param_name, min_val, param_def['max'], log=log_scale)
            elif param_def['type'] == 'int_or_none':
                # For int_or_none, suggest int with option for None
                use_none = trial.suggest_categorical(f"{param_name}_use_none", [False, True])
                if use_none:
                    params[param_name] = None
                else:
                    params[param_name] = trial.suggest_int(param_name, param_def['min'], param_def['max'])
        
        # Special handling for neural network
        if model_name == 'nn':
            num_layers = params.get('num_layers', 2)
            layer_width = params.get('layer_width', 32)
            pattern = params.get('architecture_pattern', 'constant')
            
            if pattern == 'constant':
                hidden_layers = [layer_width] * num_layers
            elif pattern == 'pyramid':
                hidden_layers = [layer_width * (2 ** i) for i in range(num_layers)]
            elif pattern == 'funnel':
                max_width = layer_width * (2 ** (num_layers - 1))
                hidden_layers = [max_width // (2 ** i) for i in range(num_layers)]
            else:
                hidden_layers = [layer_width] * num_layers
            
            if NNWeightedHuberWrapper is None:
                raise RuntimeError(
                    "The neural network needs the optional 'torch' package. "
                    "Install it with:  uv pip install torch"
                )
            model = NNWeightedHuberWrapper(
                hidden_layers=hidden_layers,
                dropout=params.get('dropout', 0.1),
                task_type=task_type,
                activation=params.get('activation', 'relu'),
                loss_function=params.get('loss_function', 'mse'),
                use_batchnorm=params.get('use_batchnorm', False)
            )
            res = model.fit(
                X_train_transformed, y_train, X_val_transformed, y_val,
                epochs=params.get('epochs', 200),
                batch_size=params.get('batch_size', 256),
                lr=params.get('lr', 0.001),
                weight_decay=params.get('weight_decay', 1e-5),
                patience=params.get('patience', 30),
                random_seed=random_seed,
                lr_scheduler=params.get('lr_scheduler', 'reduce_on_plateau'),
                grad_clip_norm=params.get('grad_clip_norm', None)
            )
            hist = res.get("history", {}) if isinstance(res, dict) else {}
            if task_type == "regression":
                vlm = hist.get("val_rmse", [])
                return vlm[-1] if vlm else float("inf")
            else:
                vlm = hist.get("val_accuracy", [])
                return 1.0 - (vlm[-1] if vlm else 1.0)  # Convert to minimize
        else:
            # For sklearn-based models
            estimator = spec.factory(task_type, random_seed)
            for param_name, param_value in params.items():
                if hasattr(estimator, param_name):
                    # Special handling for SVR/SVC gamma parameter: convert numeric strings to floats
                    if param_name == 'gamma' and isinstance(param_value, str) and param_value not in ['scale', 'auto']:
                        try:
                            param_value = float(param_value)
                        except (ValueError, TypeError):
                            pass  # Keep original value if conversion fails
                    setattr(estimator, param_name, param_value)
            
            # Fit and evaluate
            estimator.fit(X_train_transformed, y_train)
            
            if task_type == "regression":
                from sklearn.metrics import mean_squared_error
                y_pred = estimator.predict(X_val_transformed)
                return np.sqrt(mean_squared_error(y_val, y_pred))
            else:
                from sklearn.metrics import accuracy_score
                y_pred = estimator.predict(X_val_transformed)
                return 1.0 - accuracy_score(y_val, y_pred)  # Convert to minimize
    
    direction = "minimize"  # Always minimize (we convert accuracy to error)
    # NO PRUNER AND NO TIMEOUT HERE, DELIBERATELY, AND THIS IS THE RECORD OF WHY.
    #
    # Both are the obvious way to make an expensive search cheaper, and both
    # would change which trials finish and therefore which hyperparameters win
    # — a MODEL RESULT change, not a resource one, so neither belongs in the
    # same change as the trial-count control. They are worth doing; they are
    # worth doing where a reviewer can weigh the selection they alter.
    #
    # One correction for whoever picks that up: Optuna's default is not "no
    # pruner". `create_study` attaches a `MedianPruner` already. It is inert
    # because pruning requires the objective to call `trial.report()` and
    # `trial.should_prune()`, and nothing in this repository does — so
    # instrumenting the objective is the work, not passing `pruner=`.
    #
    # The sampler is likewise the default `TPESampler`, whose first 10 trials
    # are random draws (`n_startup_trials=10`), which is why the slider's help
    # text says a budget at or below 10 is pure random search. It is also
    # unseeded, so the search is not reproducible between two runs of the same
    # configuration — a separate, pre-existing fact about this path.
    study = optuna.create_study(direction=direction)
    _callbacks = []
    if progress_callback is not None:
        def _optuna_progress(study_obj, trial):
            try:
                progress_callback(trial.number + 1, n_trials, study_obj.best_value)
            except Exception:
                pass
        _callbacks.append(_optuna_progress)
    study.optimize(_objective, n_trials=n_trials, show_progress_bar=False, callbacks=_callbacks)

    return study.best_params

def _train_models(models_to_train, selected_model_params, use_optimization=False):
    """Train models with optional hyperparameter optimization."""
    # Lazy import model wrappers and evaluation functions only when training
    NNWeightedHuberWrapper, GLMWrapper, HuberGLMWrapper, RFWrapper, RegistryModelWrapper = _get_model_wrappers()
    calculate_regression_metrics, calculate_classification_metrics, perform_cross_validation, analyze_residuals = _get_eval_functions()
    from sklearn.pipeline import Pipeline as SklearnPipeline
    
    progress_container = st.container()
    random_seed = st.session_state.get('random_seed', 42)

    # How many Optuna trials this run is allowed, read the same way as the seed
    # above. The call site below used to pass the literal 30, which made the
    # `n_trials=30` default in `optimize_model_hyperparameters`'s own signature
    # unreachable — no session value, no config, nothing short of editing this
    # file could change it. 30 stays the DEFAULT, so a run that leaves the
    # slider alone reproduces every earlier result exactly.
    n_optuna_trials = st.session_state.get('optuna_trials', 30)

    # Training time warning with cancel option
    slow_models = {'nn', 'extratrees', 'svc', 'svr'}
    has_slow = any(m in slow_models for m in models_to_train)
    
    # T0-LIVE-002: there used to be a "Cancel Training" button here. It set
    # st.session_state.cancel_training, which nothing in the repository read, so
    # training ran to completion regardless.
    #
    # It has been removed rather than wired, because wiring it would still have
    # overstated the control. Streamlit runs one script per session on one
    # thread: while this loop is training, the script is blocked, no widget is
    # interactive, and the button cannot be clicked at all. Checking the flag
    # between models would make the code look answerable without making the
    # button reachable.
    #
    # Real cancellation needs something that owns the work — turbotab/jobs.py,
    # where cancel sets a token the worker checks, and a job that ignores it is
    # reported as finished rather than as cancelled. That is the component whose
    # absence caused the migration (PRODUCT_VISION.md §05).
    #
    # A button that claims control it does not have is the app asserting
    # something false, which outranks the convenience of appearing to offer it.
    if has_slow or use_optimization:
        # The run's own quote, taken above the button, rather than "may take
        # several minutes" — which was the same sentence for every dataset.
        _cost_state = st.session_state.get('_train_cost') or {}
        _run_seconds = _cost_state.get('optimized' if use_optimization else 'standard')
        if _run_seconds is not None and _cost_state.get('per_model'):
            from ml.cost_model import humanize_seconds as _humanize_run
            _how_long = (f"{_humanize_run(_run_seconds)} on this machine "
                         f"({_cost_state.get('provenance', '')})"
                         f"{', a floor — Optuna explores larger settings than the ones timed' if use_optimization else ''}")
        else:
            _how_long = "not estimated — the sample fits could not be timed"
        st.warning(
            f"⏱️ **Training in progress: {_how_long}.** Training progress is shown below.\n\n"
            f"This cannot be interrupted once started — close the tab to abandon the run."
        )

    # One TRAINING RUN is one opening of the sealed set, however many models it
    # scores. Both train buttons are re-runnable and nothing counted the
    # openings, so the chip and this page went on saying "opened once" while a
    # researcher iterated against the held-out metric (`SWEEP-008`).
    _opened_this_run = False

    for model_name in models_to_train:
        with progress_container:
            if use_optimization:
                st.subheader(f"Optimizing and Training {model_name.upper()}")
                # This said "typically takes 2-5 minutes with optimization" for
                # every model in `slow_models`. That is not a missing
                # disclosure, it is a specific WRONG one, and for the model it
                # matters most on it is wrong by roughly sixty times: SVC is
                # built with `probability=True` (ml/model_registry.py), so one
                # "SVC fit" is six libsvm solves — five Platt calibration folds
                # plus the final one — and libsvm is superquadratic in n. One
                # such fit measured 9.1 minutes at 20,000 rows x 120 features
                # against 79 seconds without the flag, which puts a 30-trial
                # search there in hours. The line now states the work the run
                # will actually do, in the trial count actually in force,
                # rather than a constant that was never measured.
                if model_name == 'svc':
                    st.info(
                        f"⏱️ SVC with optimization is {n_optuna_trials} trials x 6 "
                        f"internal calibration fits = {n_optuna_trials * 6:,} kernel "
                        f"solves. A single SVC fit measured 9.1 min at 20,000 rows "
                        f"x 120 features; at that shape expect **hours, not "
                        f"minutes**. Lower the Optuna Trials slider or deselect SVC "
                        f"to cut this."
                    )
                elif model_name in slow_models:
                    st.info(
                        f"⏱️ {model_name.upper()} is one of the slower models: "
                        f"{n_optuna_trials} Optuna trials, each a full fit on "
                        f"{len(X_train):,} training rows. Expect minutes, and more "
                        f"as rows or trials rise."
                    )
                else:
                    st.info(
                        f"⏱️ Hyperparameter optimization in progress: "
                        f"{n_optuna_trials} trials, one fit each."
                    )
            else:
                st.subheader(f"Training {model_name.upper()}")
                # The quote this model got above the button, restated as it
                # starts. This line used to read "30-90 seconds" for four
                # models regardless of the data; a model with no quote gets
                # no number, which is the honest absence.
                _cost_state = st.session_state.get('_train_cost') or {}
                _quoted = (_cost_state.get('per_model') or {}).get(model_name)
                if _quoted:
                    from ml.cost_model import humanize_seconds as _humanize_seconds
                    st.info(
                        f"⏱️ {model_name.upper()}: "
                        f"{_humanize_seconds(_quoted['fit'] + _quoted['cv'])} on this "
                        f"machine, {_cost_state.get('provenance', '')}."
                    )
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            try:
                # Get model spec from registry
                spec = registry.get(model_name)
                model_pipeline = get_preprocessing_pipeline(model_name) or pipeline
                if model_pipeline is None:
                    st.error("Preprocessing pipeline not found for this model.")
                    continue

                # Backstop: a preprocessing pipeline built on a since-changed
                # feature set still names its old columns and would crash at
                # fit() ("Some column names are not columns of the dataframe").
                # Rebuild it against the columns actually present, dropping the
                # stale ones, so a state drift self-heals loudly instead of
                # failing the whole run.
                if isinstance(X_train, pd.DataFrame):
                    from ml.pipeline import reconcile_pipeline_columns
                    model_pipeline, _dropped_cols = reconcile_pipeline_columns(
                        model_pipeline, X_train.columns
                    )
                    # The pipeline was built on page 05 over the whole
                    # study's predictors, so a column this cohort drops on
                    # purpose reaches here looking exactly like a state drift.
                    # Telling the researcher to "reconfigure intentionally"
                    # about a decision the app just made for them, on every
                    # training run, is how a correct app teaches distrust.
                    from utils.cohorts import active_cohort as _ac
                    _run_now = _ac()
                    _intended = {str(c) for c in ((_run_now or {}).get('dropped_features') or [])}
                    _unexpected = [c for c in _dropped_cols if str(c) not in _intended]
                    if _unexpected:
                        st.warning(
                            f"⚠️ {model_name.upper()}'s preprocessing referenced "
                            f"features no longer in the data "
                            f"({', '.join(map(str, _unexpected[:8]))}"
                            f"{'…' if len(_unexpected) > 8 else ''}) and was rebuilt "
                            f"without them. Re-run Preprocess to reconfigure intentionally."
                        )

                # Fit preprocessing on training data only. y is required by
                # Target Encoding and ignored by every other step. It must be
                # fit_transform, not fit-then-transform: only fit_transform
                # gives the training rows their cross-fitted encodings instead
                # of ones computed from their own target values.
                X_train_model = model_pipeline.fit_transform(X_train, y_train)
                X_val_model = model_pipeline.transform(X_val)
                X_test_model = model_pipeline.transform(X_test)
                if hasattr(X_train_model, 'toarray'):
                    X_train_model = X_train_model.toarray()
                    X_val_model = X_val_model.toarray()
                    X_test_model = X_test_model.toarray()
                
                # Optimize hyperparameters if requested
                if use_optimization and spec and spec.hyperparam_schema:
                    status_text.text(f"Running Optuna hyperparameter optimization for {model_name.upper()}...")
                    _optuna_bar = st.progress(0, text="Optuna: starting trials...")

                    def _optuna_ui_progress(done, total, best_value):
                        _optuna_bar.progress(
                            min(done / total, 1.0),
                            text=f"Optuna {model_name.upper()}: trial {done}/{total} "
                                 f"(best objective so far: {best_value:.4f})",
                        )

                    best_params = optimize_model_hyperparameters(
                        model_name, spec, X_train_model, y_train, X_val_model, y_val,
                        task_type_final, random_seed, n_trials=n_optuna_trials,
                        progress_callback=_optuna_ui_progress,
                    )
                    _optuna_bar.empty()
                    if best_params:
                        # Update selected_model_params with optimized values
                        selected_model_params[model_name] = best_params
                        st.success(f"Optimization complete! Best parameters found for {model_name.upper()}")
                    else:
                        st.warning(f"Could not optimize {model_name}. Using default parameters.")
                
                # Handle existing wrappers (nn, rf, glm, huber) with special logic
                if model_name == 'nn':
                    params = selected_model_params.get(model_name, {})
                    
                    # Compute hidden_layers from architecture parameters
                    num_layers = params.get('num_layers', 2)
                    layer_width = params.get('layer_width', 32)
                    pattern = params.get('architecture_pattern', 'constant')
                    
                    if pattern == 'constant':
                        hidden_layers = [layer_width] * num_layers
                    elif pattern == 'pyramid':
                        # Increasing width: 32 -> 64 -> 128
                        hidden_layers = [layer_width * (2 ** i) for i in range(num_layers)]
                    elif pattern == 'funnel':
                        # Decreasing width: 128 -> 64 -> 32
                        max_width = layer_width * (2 ** (num_layers - 1))
                        hidden_layers = [max_width // (2 ** i) for i in range(num_layers)]
                    else:
                        hidden_layers = [layer_width] * num_layers
                    
                    status_text.text(f"Architecture: {hidden_layers} ({pattern})")
                    
                    if NNWeightedHuberWrapper is None:
                        raise RuntimeError(
                            "The neural network needs the optional 'torch' package. "
                            "Install it with:  uv pip install torch"
                        )
                    model = NNWeightedHuberWrapper(
                        hidden_layers=hidden_layers,
                        dropout=params.get('dropout', model_config.nn_dropout),
                        task_type=task_type_final,
                        activation=params.get('activation', 'relu'),
                        loss_function=params.get('loss_function', 'mse'),
                        use_batchnorm=params.get('use_batchnorm', False)
                    )
                    def progress_cb(epoch, train_loss, val_loss, val_metric):
                        epochs = params.get('epochs', model_config.nn_epochs)
                        progress = epoch / epochs
                        progress_bar.progress(progress)
                        if task_type_final == 'regression':
                            status_text.text(f"Epoch {epoch}/{epochs} | Loss: {train_loss:.4f} | Val RMSE: {val_metric:.4f}")
                        else:
                            status_text.text(f"Epoch {epoch}/{epochs} | Loss: {train_loss:.4f} | Val Accuracy: {val_metric:.4f}")

                    results = model.fit(
                        X_train_model, y_train, X_val_model, y_val,
                        epochs=params.get('epochs', model_config.nn_epochs),
                        batch_size=params.get('batch_size', model_config.nn_batch_size),
                        lr=params.get('lr', model_config.nn_lr),
                        weight_decay=params.get('weight_decay', model_config.nn_weight_decay),
                        patience=params.get('patience', model_config.nn_patience),
                        progress_callback=progress_cb,
                        random_seed=st.session_state.get('random_seed', 42),
                        lr_scheduler=params.get('lr_scheduler', 'reduce_on_plateau'),
                        grad_clip_norm=params.get('grad_clip_norm', None)
                    )
                    
                    # Store architecture info in results for reporting
                    results['architecture'] = model.get_architecture_summary()
                
                elif model_name == 'rf':
                    params = selected_model_params.get(model_name, {})
                    model = RFWrapper(
                        n_estimators=params.get('n_estimators', model_config.rf_n_estimators),
                        max_depth=params.get('max_depth', model_config.rf_max_depth),
                        min_samples_leaf=params.get('min_samples_leaf', model_config.rf_min_samples_leaf),
                        task_type=task_type_final
                    )
                    if st.session_state.get('use_class_weight', False) and task_type_final == 'classification':
                        model.model.class_weight = 'balanced'
                    results = model.fit(X_train_model, y_train, X_val_model, y_val)
                
                elif model_name == 'glm':
                    model = GLMWrapper(task_type=task_type_final)
                    results = model.fit(X_train_model, y_train, X_val_model, y_val)
                
                elif model_name == 'huber':
                    params = selected_model_params.get(model_name, {})
                    model = HuberGLMWrapper(
                        epsilon=params.get('epsilon', model_config.huber_epsilon),
                        alpha=params.get('alpha', model_config.huber_alpha)
                    )
                    results = model.fit(X_train_model, y_train, X_val_model, y_val)
                
                else:
                    # New registry models: create estimator and wrap
                    if spec is None:
                        st.error(f"Model spec not found for {model_name}")
                        continue
                    
                    params = selected_model_params.get(model_name, spec.default_params.copy())
                    random_seed = st.session_state.get('random_seed', 42)
                    
                    # Create estimator from factory
                    estimator = spec.factory(task_type_final, random_seed)
                    
                    # Special handling for KNN: ensure n_neighbors <= training samples
                    if 'knn' in model_name and 'n_neighbors' in params:
                        n_train_samples = len(X_train_model)
                        original_n_neighbors = params['n_neighbors']
                        if original_n_neighbors > n_train_samples:
                            adjusted_n_neighbors = max(1, n_train_samples - 1)
                            params['n_neighbors'] = adjusted_n_neighbors
                            st.warning(f"""
                            **KNN adjusted:** n_neighbors reduced from {original_n_neighbors} to {adjusted_n_neighbors} 
                            because training set only has {n_train_samples} samples.
                            """)
                    
                    # Set hyperparameters
                    for param_name, param_value in params.items():
                        if hasattr(estimator, param_name):
                            # Special handling for SVR/SVC gamma parameter: convert numeric strings to floats
                            if param_name == 'gamma' and isinstance(param_value, str) and param_value not in ['scale', 'auto']:
                                try:
                                    param_value = float(param_value)
                                except (ValueError, TypeError):
                                    pass  # Keep original value if conversion fails
                            setattr(estimator, param_name, param_value)
                    
                    # Apply class weighting if enabled
                    use_class_weight = st.session_state.get('use_class_weight', False)
                    if use_class_weight and task_type_final == 'classification':
                        if spec.capabilities.supports_class_weight and hasattr(estimator, 'class_weight'):
                            estimator.class_weight = 'balanced'

                    # Wrap in generic wrapper
                    model = RegistryModelWrapper(estimator, spec.name)

                    # Fit model (pass sample_weight for XGBoost)
                    fit_kwargs = {}
                    if use_class_weight and task_type_final == 'classification' and spec.capabilities.supports_sample_weight_balancing:
                        from sklearn.utils.class_weight import compute_sample_weight
                        fit_kwargs['sample_weight'] = compute_sample_weight('balanced', y_train)
                    results = model.fit(X_train_model, y_train, X_val_model, y_val, **fit_kwargs)
                
                # Evaluate on test set
                y_test_pred = model.predict(X_test_model)

                # Back-transform predictions if a target transformer is active (regression only)
                _bt_transformer = st.session_state.get('target_transformer')
                if task_type_final == 'regression' and _bt_transformer is not None:
                    if _bt_transformer == 'log1p':
                        y_test_pred = np.expm1(y_test_pred)
                    else:
                        y_test_pred = _bt_transformer.inverse_transform(
                            y_test_pred.reshape(-1, 1)
                        ).ravel()
                    # Use original-scale y_test for metric computation
                    y_test_eval = st.session_state.get('y_test_original', y_test)
                else:
                    y_test_eval = y_test

                _test_scoring = None
                if task_type_final == 'regression':
                    test_metrics = calculate_regression_metrics(y_test_eval, y_test_pred)
                    # MINE-027. Metrics computed on a SUBSET of the held-out set
                    # are not the held-out metrics, and the denominator has to
                    # reach the person reading the number. It travels BESIDE the
                    # metrics, never inside them: everything downstream iterates
                    # `metrics` and rendered the counts as two more model scores.
                    from ml.eval import regression_scoring_disclosure
                    _test_scoring = regression_scoring_disclosure(y_test_eval, y_test_pred)
                    if _test_scoring:
                        st.warning(
                            f"{model_name.upper()}: {_test_scoring['n_dropped_nonfinite']} of "
                            f"{_test_scoring['n_pairs']} "
                            f"test prediction(s) were non-finite and could not be "
                            f"scored. The metrics below are computed on the "
                            f"remaining {_test_scoring['n_scored']} row(s), "
                            f"not on the full held-out set — usually a degenerate "
                            f"target back-transform. Report them with that N or "
                            f"drop the target transform."
                        )
                else:
                    y_test_proba = model.predict_proba(X_test_model) if model.supports_proba() else None
                    # The probability columns are the fitted model's classes;
                    # log loss needs them when the test set lacks one. F1 is
                    # scored over the outcome's classes (`ml.eval.f1_metric`).
                    _proba_cls = getattr(getattr(model, 'model', model), 'classes_', None)
                    test_metrics = calculate_classification_metrics(
                        y_test, y_test_pred, y_test_proba,
                        classes=st.session_state.get('f1_classes'),
                        proba_classes=_proba_cls)

                # Recorded HERE, at the line where a held-out number comes into
                # existence, rather than at the button — a run that fails before
                # scoring anything has not opened anything.
                if not _opened_this_run:
                    from utils.test_lockbox import record_lockbox_open
                    record_lockbox_open("Train & Compare")
                    _opened_this_run = True

                # Compute train-set metrics for overfitting assessment (#92)
                try:
                    y_train_pred = model.predict(X_train_model)
                    if task_type_final == 'regression' and _bt_transformer is not None:
                        if _bt_transformer == 'log1p':
                            y_train_pred = np.expm1(y_train_pred)
                        else:
                            y_train_pred = _bt_transformer.inverse_transform(
                                y_train_pred.reshape(-1, 1)
                            ).ravel()
                        y_train_eval = st.session_state.get('y_train_original', y_train)
                    else:
                        y_train_eval = y_train

                    if task_type_final == 'regression':
                        train_metrics = calculate_regression_metrics(y_train_eval, y_train_pred)
                    else:
                        y_train_proba = model.predict_proba(X_train_model) if model.supports_proba() else None
                        train_metrics = calculate_classification_metrics(
                            y_train, y_train_pred, y_train_proba,
                            classes=st.session_state.get('f1_classes'),
                            proba_classes=getattr(getattr(model, 'model', model), 'classes_', None))
                except Exception:
                    train_metrics = {}

                # Cross-validation if enabled (skip for NN - PyTorch models don't implement sklearn interface)
                cv_results = None
                if use_cv and model_name != 'nn':
                    try:
                        from sklearn.base import clone as _sklearn_clone
                        from ml.eval import make_cv_pipeline
                        _cv_estimator = _sklearn_clone(model.get_model())
                        _cv_y_train = y_train
                        _cv_transformer = st.session_state.get('target_transformer')
                        if task_type_final == 'regression' and _cv_transformer is not None:
                            from sklearn.compose import TransformedTargetRegressor
                            _y_train_orig = st.session_state.get('y_train_original', y_train)
                            if _cv_transformer == 'log1p':
                                _cv_estimator = TransformedTargetRegressor(
                                    regressor=_cv_estimator,
                                    func=np.log1p,
                                    inverse_func=np.expm1,
                                )
                            else:
                                _cv_estimator = TransformedTargetRegressor(
                                    regressor=_cv_estimator,
                                    transformer=_sklearn_clone(_cv_transformer),
                                )
                            _cv_y_train = _y_train_orig
                        # CV on RAW training data with the preprocessing re-fit
                        # inside each fold — scoring the pre-transformed matrix
                        # leaked every fold's held-out rows into the transformer
                        # statistics and optimistically biased CV scores.
                        _cv_full = make_cv_pipeline(model_pipeline, _cv_estimator)
                        cv_results = perform_cross_validation(
                            _cv_full, X_train, _cv_y_train,
                            cv_folds=cv_folds, task_type=data_config.task_type,
                            cv_strategy=st.session_state.get('cv_strategy', 'standard'),
                            groups=st.session_state.get('cv_groups_train'),
                        )
                    except Exception as cv_error:
                        st.warning(f"Cross-validation failed for {model_name}: {cv_error}. Skipping CV.")
                        logger.warning(f"CV failed for {model_name}: {cv_error}")
                elif use_cv and model_name == 'nn':
                    st.info("Cross-validation skipped for Neural Network (PyTorch models use their own validation loop during training)")
                
                # Store results (y_test and y_test_pred are always on original scale)
                model_results = {
                    'metrics': test_metrics,
                    # NOT a metric, and deliberately not in `metrics`: how many
                    # held-out pairs the metrics above could not be computed on
                    # (`MINE-027`). None on the ordinary path.
                    'test_scoring': _test_scoring,
                    'train_metrics': train_metrics,
                    'history': results.get('history', {}),
                    # Why a fit is not a usable maximum-likelihood fit (the
                    # unpenalized GLM under separation); shown under the table.
                    'fit_warnings': results.get('fit_warnings') or [],
                    'y_test_pred': y_test_pred,
                    'y_test': y_test_eval,
                    'y_test_proba': y_test_proba if data_config.task_type == 'classification' else None,
                    'cv_results': cv_results
                }
                
                add_trained_model(model_name, model, model_results)

                # Store fitted estimator for explainability
                # For explainability, we need a pipeline that can handle raw data
                # Store both the fitted model and the preprocessing pipeline
                if model_name == 'nn':
                    # NN needs special handling - store sklearn-compatible wrapper
                    fitted_estimator = model.get_sklearn_estimator()
                    if not (hasattr(fitted_estimator, 'is_fitted_') and fitted_estimator.is_fitted_):
                        fitted_estimator.fit(X_train_model[:1], y_train[:1])
                    st.session_state.fitted_estimators[model_name] = fitted_estimator
                else:
                    # For sklearn models, store the fitted model
                    sklearn_model = model.get_model()
                    st.session_state.fitted_estimators[model_name] = sklearn_model
                
                # Store preprocessing pipeline for all models (needed for explainability)
                st.session_state.fitted_preprocessing_pipelines[model_name] = model_pipeline
                from ml.pipeline import get_feature_names_after_transform
                # The SAME working list the split used. This site re-read the
                # selection from scratch, so filtering only at the split would
                # have left `feature_names_by_model` naming a column the model
                # was never fitted on — and pages 06 and 10 both print it.
                from utils.cohorts import training_features as _training_features
                st.session_state.feature_names_by_model[model_name] = get_feature_names_after_transform(
                    model_pipeline,
                    _training_features(st.session_state.get('selected_features')
                                       or data_config.feature_cols)
                )
                
                progress_bar.progress(1.0)
                st.success(f"{model_name.upper()} training complete!")
                
            except Exception as e:
                with st.expander(f"Error training {model_name.upper()}", expanded=True):
                    st.error(f"Training failed: {str(e)}")
                    st.code(str(e), language='python')
                    logger.exception(e)
    
    # Log methodology action after all models are trained
    trained_models = st.session_state.get('trained_models', {})
    model_results = st.session_state.get('model_results', {})
    if trained_models:
        # Get best model and metrics
        best_model_name = None
        best_metric_value = None
        task_type_final_local = st.session_state.get('task_type_detection', TaskTypeDetection()).final or data_config.task_type
        
        for name, results in model_results.items():
            metrics = results.get('metrics', {})
            if task_type_final_local == 'regression':
                metric_val = metrics.get('RMSE', float('inf'))
                if best_metric_value is None or metric_val < best_metric_value:
                    best_metric_value = metric_val
                    best_model_name = name
            else:
                metric_val = metrics.get('Accuracy', 0)
                if best_metric_value is None or metric_val > best_metric_value:
                    best_metric_value = metric_val
                    best_model_name = name
        
        log_methodology(
            step='Model Training',
            action=f"Trained {len(trained_models)} models with validation",
            details={
                'models': list(trained_models.keys()),
                'best_model': best_model_name,
                'best_metric_value': best_metric_value,
                'use_cv': st.session_state.get('use_cv', False),
                'cv_folds': st.session_state.get('cv_folds', 5) if st.session_state.get('use_cv', False) else None,
                'hyperparameter_optimization': use_optimization,
                # The COUNT, not just the flag. ml/publication.py hardcoded
                # "(30 trials per model)" into the Methods section, which was
                # accidentally true only for as long as the call site above
                # hardcoded 30 as well. With the count now a slider, a run at
                # 50 trials would have produced a manuscript asserting 30 —
                # the same class of fault `AUDIT-026` fixed for cross-
                # validation, where Methods described a fold loop the run
                # never ran. Recorded here so both methods generators read the
                # number this run used rather than a literal.
                'hyperopt_trials': n_optuna_trials if use_optimization else None,
                'class_weight_balanced': st.session_state.get('use_class_weight', False),
            }
        )
        try:
            from utils.workflow_provenance import get_provenance
            from ml.holdout_selection import criterion_phrase
            # CONTRACT-010. This read `st.session_state['task_type']`, a key
            # nothing in the repository writes, so the ternary always took the
            # 'Accuracy' branch and every regression study recorded 'the held-out
            # Accuracy' as its selection criterion — an accuracy no regression
            # run ever computed. The resolved task type is the local the ranking
            # loop above uses; the record now reads the same one.
            _selection_metric = 'RMSE' if task_type_final_local == 'regression' else 'Accuracy'
            _model_results_local = st.session_state.get('model_results', {})
            # AUDIT-030. This recorded `validation <metric>` and the loop above
            # ranks `results['metrics']`, which is the TEST dict written at
            # :1496 from `test_metrics`. No per-model validation score is stored
            # anywhere, so the word named a split this ranking never saw. The
            # record now says what was compared, and `selected_on_holdout` says
            # what that comparison costs — a recorded fact rather than a word the
            # manuscript would have to parse back out of prose.
            get_provenance().record_training(
                models_trained=list(trained_models.keys()),
                primary_model=best_model_name or '',
                selection_criteria=criterion_phrase(_selection_metric),
                selected_on_holdout=len(trained_models) >= 2,
                use_cv=st.session_state.get('use_cv', False),
                cv_folds=st.session_state.get('cv_folds', 5) if st.session_state.get('use_cv', False) else None,
                # AUDIT-026. The checkbox above says what was ASKED FOR; this
                # says what a fold loop actually scored. `cv_results` is written
                # for every trained model at :1502 — `None` when CV was skipped
                # for the neural network (:1455) or raised and was swallowed
                # (:1489) — so this list is always derivable here and is a
                # positive record rather than an absence. Always a list, never
                # None, because this call site DID look.
                cv_models_run=[
                    name for name, res in _model_results_local.items()
                    if isinstance(res, dict) and res.get('cv_results')
                ],
                # The list above cannot distinguish a fold loop that finished
                # from one that lost a fold — both leave a truthy `cv_results`.
                # `ml.publication.generate_methods_section` derives the third
                # state from the per-model dicts, but page 10 reaches
                # ml/narrative_engine.py FIRST and falls back to publication.py
                # only when this record is empty, so the narrative needs the
                # incompleteness recorded here or it silently reports a complete
                # k-fold design. Same reason `hyperopt_trials` is recorded.
                cv_incomplete={
                    name: [res['cv_results']['fold_failures']['n_scored'],
                           res['cv_results']['fold_failures']['n_folds']]
                    for name, res in _model_results_local.items()
                    if isinstance(res, dict)
                    and isinstance(res.get('cv_results'), dict)
                    and res['cv_results'].get('fold_failures')
                },
                use_hyperopt=use_optimization,
                # Same reason as `hyperopt_trials` in the methodology log
                # above: `use_hyperopt` is the flag, and the flag alone let
                # ml/narrative_engine.py describe the search without ever
                # naming what it cost. The NarrativeEngine is the PRIMARY
                # methods path (pages/10 falls back to
                # ml.publication.generate_methods_section only when this
                # record is empty), so the count has to reach both.
                hyperopt_trials=n_optuna_trials if use_optimization else None,
                class_weight_balanced=st.session_state.get('use_class_weight', False),
                hyperparameters={name: selected_model_params.get(name, {}) for name in trained_models.keys()},
                metrics_by_model={name: res.get('metrics', {}) for name, res in _model_results_local.items()} if _model_results_local else {},
                nn_config_source=st.session_state.get('nn_config_source', ''),
                nn_config_reasoning=st.session_state.get('nn_config_reasoning', {}),
                nn_config_modifications=st.session_state.get('nn_config_modifications', {}),
            )
        except Exception:
            pass  # Provenance recording should never break the workflow

        # Resolve EDA insights that are addressed by completing training
        from utils.insight_ledger import get_ledger as _get_tc_ledger
        _tc_ledger = _get_tc_ledger()
        _trained_names = list(trained_models.keys())
        for _resolve_id, _resolve_msg, _resolve_details in [
            ("eda_class_imbalance",
             f"Training completed with models: {', '.join(_trained_names)}. Evaluate metrics beyond accuracy.",
             {"action_type": "training", "method": "model_comparison",
              "models_trained": _trained_names,
              "result": {"best_model": best_model_name, "best_metric": best_metric_value}}),
            ("eda_target_skew",
             f"Training completed with models: {', '.join(_trained_names)}. Review residual distributions.",
             {"action_type": "acknowledgment", "method": "accepted_risk",
              "models_trained": _trained_names}),
        ]:
            _ins = _tc_ledger.get(_resolve_id)
            if _ins and not _ins.resolved:
                _tc_ledger.resolve(
                    _resolve_id,
                    resolved_by=_resolve_msg,
                    resolved_on_page="06_Train_and_Compare",
                    resolution_details=_resolve_details,
                )

        # Auto-acknowledge remaining unresolved UPSTREAM insights at the
        # training gate — proceeding to train means the user made those
        # upstream decisions. Scoped so that retraining never sweeps
        # explainability/sensitivity insights, and blockers are never
        # bulk-acknowledged (the ledger skips them regardless).
        try:
            _tc_ledger.auto_acknowledge_gate(
                gate_name="Training completed",
                source_pages=["02_EDA", "03_Feature_Engineering",
                              "04_Feature_Selection", "05_Preprocess"],
            )
        except Exception:
            pass

        # Post-training coaching: detect complexity tradeoffs and other patterns
        try:
            from ml.model_coach import run_post_training_diagnostics
            from utils.insight_ledger import Insight
            _diagnostics = run_post_training_diagnostics(
                model_results=model_results,
                task_type=task_type_final_local,
                bootstrap_results=st.session_state.get("bootstrap_results"),
                # COACH-003: nothing ever writes st.session_state['primary_model'],
                # so this always passed ''. best_model_name is resolved at :1727-1742.
                primary_model=best_model_name or "",
            )
            for diag in _diagnostics:
                _tc_ledger.upsert(Insight(
                    id=diag['id'],
                    source_page="06_Train_and_Compare",
                    category="model_selection",
                    severity=diag['severity'],
                    finding=diag['finding'],
                    implication=diag['implication'],
                    recommended_action=diag['recommended_action'],
                    manuscript_text=diag.get('manuscript_text', ''),
                    relevant_pages=["06_Train_and_Compare", "10_Report_Export"],
                    tripod_keys=["model_building"],
                    model_scope=diag.get('model_scope', []),
                    metadata=diag.get('metadata', {}),
                ))
        except Exception:
            # Coaching diagnostics should never break the workflow, and a
            # failure must not read as "nothing to report".
            from utils.coaching_ui import report_coach_failure
            report_coach_failure(
                "The post-training coaching could not be computed.", logger)

# Class imbalance handling toggle
if task_type_final == 'classification':
    profile = st.session_state.get('dataset_profile')
    if profile and profile.target_profile and profile.target_profile.is_imbalanced:
        st.markdown("---")
        st.subheader("⚖️ Class Imbalance Handling")
        severity = profile.target_profile.imbalance_severity
        ratio = profile.target_profile.class_balance_ratio

        # `GUIDED-049`. THE SHELF IS NOT SHORTENED — the toggle stays, because
        # rebalancing is defensible for a classifier read at a fixed operating
        # point and this app cannot yet tell one from a risk model. What
        # changes is that it is OFFERED WITH THE CITATION rather than
        # recommended, and it no longer defaults on. The removed text said
        # "Without correction, models will favor the majority class", which
        # asserts the thing the cited replication disproves.
        from ml import imbalance_advice as _imbalance
        _adv = _imbalance.advice(st.session_state.get("model_purpose"))

        st.warning(f"""
        **{severity.title()} class imbalance detected** (ratio: {ratio:.1f}:1).
        {_adv["advisory"]}
        """)
        st.caption("Instead: " + " · ".join(_adv["instead"]))

        use_class_weight = st.toggle(
            "Apply class weighting anyway",
            value=False,
            key="use_class_weight",
            help=("Sets class_weight='balanced' for supported models. "
                  + _adv["offered_note"]
                  + " Unsupported models (kNN, Naive Bayes, LDA, Neural Net) "
                    "are unaffected.")
        )

        if use_class_weight:
            affected = [m for m in models_to_train if registry.get(m) and registry[m].capabilities.supports_class_weight]
            xgb_affected = [m for m in models_to_train if registry.get(m) and registry[m].capabilities.supports_sample_weight_balancing]
            unaffected = [m for m in models_to_train if m not in affected and m not in xgb_affected]

            if affected or xgb_affected:
                all_affected = affected + xgb_affected
                st.caption(f"✅ Will apply to: {', '.join(m.upper() for m in all_affected)}")
            if unaffected:
                st.caption(f"⚠️ Not supported by: {', '.join(m.upper() for m in unaffected)} (these models will train without class weighting)")

        # Toggle widget manages session_state['use_class_weight'] via its key param
    else:
        st.session_state['use_class_weight'] = False

# Training section with two buttons
st.markdown("---")
st.header("Train Models")

# Training a model that was never prepared on Preprocess is allowed on purpose
# — but it silently borrows the first prepared model's pipeline, so if that one
# had PCA or a log transform, this model gets it too and page 07 will explain
# the wrong features. Say whose preprocessing it would use, before it runs.
_borrowers = [m for m in models_to_train
              if m not in _prep_built and _prep_fallback_owner]
if _borrowers:
    _names = ", ".join(m.upper() for m in _borrowers[:6])
    st.warning(
        f"**{len(_borrowers)} selected "
        f"model{'' if len(_borrowers) == 1 else 's'} "
        f"({_names}) {'has' if len(_borrowers) == 1 else 'have'} no "
        f"preprocessing of {'its' if len(_borrowers) == 1 else 'their'} own.** "
        f"{'It' if len(_borrowers) == 1 else 'They'} will be trained with "
        f"**{_prep_fallback_owner.upper()}'s** pipeline, including any transform "
        f"chosen for that model specifically — a PCA or log step meant for "
        f"{_prep_fallback_owner.upper()} would be applied here too, and "
        f"Explainability would then describe those components rather than your "
        f"predictors. To give {'it' if len(_borrowers) == 1 else 'them'} "
        f"{'its' if len(_borrowers) == 1 else 'their'} own, select "
        f"{'it' if len(_borrowers) == 1 else 'them'} on **Preprocess** and "
        f"rebuild.",
        icon="🔀",
    )

# Wide-feature advisory: training itself stays fast, but downstream
# explainability (permutation importance) scales with feature count, and
# p >> n modeling without selection is hard to defend in a manuscript.
_n_train_features = len(st.session_state.get('selected_features')
                        or st.session_state.get('feature_names') or [])
if models_to_train and _n_train_features > 500:
    st.info(
        f"📐 You are about to train on **{_n_train_features:,} features**. "
        f"Models will train, but permutation importance on the Explainability "
        f"page will take minutes per model at this width, and reviewers will "
        f"expect a feature-selection rationale when features vastly outnumber "
        f"samples. The Feature Selection page can cut this to a defensible "
        f"subset first."
    )

if models_to_train:
    # ── the Optuna budget, and what the two buttons cost ──────────────────
    #
    # The trial count was the literal 30 at the call site inside
    # `_train_models`, which also made the `n_trials=30` default in
    # `optimize_model_hyperparameters`'s signature unreachable: nothing short
    # of editing this file could change it. 30 REMAINS THE DEFAULT — this is a
    # resource control, not a methods change, and a run that leaves the slider
    # alone samples the identical trial sequence and selects the identical
    # hyperparameters as before.
    #
    # The range is not invented. docs/deployment-attic/compute_config.py — an
    # abandoned tiering module nothing imports — sized the same knob at 15 for
    # a "University VM 4-8 GB", 30 for a "Departmental server 16-32 GB", and
    # 100 for enterprise. The shipped hardcode is the DEPARTMENTAL SERVER
    # value; the researcher this app targets is on a 32 GB laptop with a
    # browser competing for RAM, and was never that tier's audience. The
    # slider spans the tiers the attic already reasoned about.
    _n_trials_default = st.session_state.get('optuna_trials', 30)
    optuna_trials = st.slider(
        "Optuna Trials", 5, 100, _n_trials_default, key="train_optuna_trials",
        help=(
            "Trials per tunable model for the optimization button. Each trial is "
            "ONE fit on the training split, scored on the held-out validation "
            "split — the search does not cross-validate, so folds are added "
            "after tuning rather than multiplied into it. Optuna's default TPE "
            "sampler draws its first 10 trials at random, so anything at or "
            "below 10 is pure random search. 30 is the shipped default and "
            "reproduces earlier runs exactly."
        ),
    )
    st.session_state.optuna_trials = optuna_trials

    # What the click costs, BEFORE the click, in fits — the unit this app
    # already uses for the same job (pages/08_Sensitivity_Analysis.py states a
    # seed sweep as a model count and then its factorization;
    # pages/04_Feature_Selection.py and pages/07_Explainability.py name the
    # cost formula and then the lever that shrinks it). The optimized button
    # carried only "this will take significantly longer", which is a mood.
    #
    # THE THREE TERMS ARE ADDITIVE, NOT NESTED, and writing them out is the
    # point. The Optuna objective fits ONCE on the pre-transformed training
    # matrix and scores the validation split; it never enters a fold loop. So
    # per tunable model the count is `trials + 1 final fit + cv_folds`
    # — 30 + 1 + 5 = 36 at the defaults. Stating it as trials x models x folds
    # would report 900 fits for a six-model run whose true cost is about 216,
    # in a caption whose only purpose is to be trusted.
    _tunable_to_train = [m for m in models_to_train
                         if registry.get(m) and registry[m].hyperparam_schema]

    def _probe_estimator_for(model_name, params):
        """The unfitted estimator `_train_models` will build for this model.

        The same branches with the same parameters, so the sample fit that
        prices the run is a sample of the run — a probe of a default forest
        would say nothing about the 1,000-tree one the user configured.
        None for the neural network, which is not timed (its cost is epochs
        and it states them itself while it trains).
        """
        if model_name == 'nn':
            return None
        params = dict(params) if params else {}
        _seed = st.session_state.get('random_seed', 42)
        _balanced = (st.session_state.get('use_class_weight', False)
                     and task_type_final == 'classification')
        if model_name == 'rf':
            from models.rf import RFWrapper as _RF
            est = _RF(
                n_estimators=params.get('n_estimators', model_config.rf_n_estimators),
                max_depth=params.get('max_depth', model_config.rf_max_depth),
                min_samples_leaf=params.get('min_samples_leaf', model_config.rf_min_samples_leaf),
                task_type=task_type_final,
            ).get_model()
            if _balanced:
                est.class_weight = 'balanced'
            return est
        if model_name == 'glm':
            from models.glm import GLMWrapper as _GLM
            return _GLM(task_type=task_type_final).get_model()
        if model_name == 'huber':
            from models.huber_glm import HuberGLMWrapper as _Huber
            return _Huber(epsilon=params.get('epsilon', model_config.huber_epsilon),
                          alpha=params.get('alpha', model_config.huber_alpha)).get_model()
        spec = registry.get(model_name)
        if spec is None:
            return None
        if not params:
            params = dict(spec.default_params)
        estimator = spec.factory(task_type_final, _seed)
        for param_name, param_value in params.items():
            if hasattr(estimator, param_name):
                if (param_name == 'gamma' and isinstance(param_value, str)
                        and param_value not in ['scale', 'auto']):
                    try:
                        param_value = float(param_value)
                    except (ValueError, TypeError):
                        pass
                setattr(estimator, param_name, param_value)
        if _balanced and spec.capabilities.supports_class_weight and hasattr(estimator, 'class_weight'):
            estimator.class_weight = 'balanced'
        return estimator

    def _probe_pipeline_for(model_name):
        """The preprocessing the run will push this model's rows through —
        resolved and reconciled exactly as `_train_models` does it."""
        _pipe = get_preprocessing_pipeline(model_name) or pipeline
        if _pipe is not None and isinstance(X_train, pd.DataFrame):
            from ml.pipeline import reconcile_pipeline_columns as _reconcile
            _pipe, _ = _reconcile(_pipe, X_train.columns)
        return _pipe
    # The same predicate the model picker gates its hyperparameter expander on
    # and the same one `_train_models` optimizes on, so this count cannot drift
    # from what the run does. Gaussian NB, LDA and GLM ship an empty schema and
    # cost zero trials however long the search runs.
    _untunable_to_train = [m for m in models_to_train if m not in _tunable_to_train]
    # `cv_folds` is bound only inside `if use_cv:` far above, so the bare local
    # is undefined whenever the box is unchecked and reading it here would
    # NameError the whole page. Read the recorded value and gate on the
    # checkbox, which is also what makes the number right rather than merely
    # non-crashing. The neural network is excluded because the fold loop skips
    # it outright (PyTorch models run their own validation loop).
    _cv_models_to_run = [m for m in models_to_train if m != 'nn'] if use_cv else []
    _cv_folds_planned = st.session_state.get('cv_folds', 5)
    _cv_fits = len(_cv_models_to_run) * _cv_folds_planned
    _fits_standard = len(models_to_train) + _cv_fits
    _fits_optimized = len(_tunable_to_train) * optuna_trials + _fits_standard

    _cv_clause = (
        f" + {len(_cv_models_to_run)} "
        f"model{'' if len(_cv_models_to_run) == 1 else 's'} × "
        f"{_cv_folds_planned} CV folds"
        if _cv_models_to_run else ""
    )
    _untunable_clause = (
        f" {', '.join(m.upper() for m in _untunable_to_train[:4])}"
        f"{'…' if len(_untunable_to_train) > 4 else ''} "
        f"{'has' if len(_untunable_to_train) == 1 else 'have'} no tunable "
        f"hyperparameters and {'costs' if len(_untunable_to_train) == 1 else 'cost'} "
        f"no trials."
        if _untunable_to_train else ""
    )
    # SVC is singled out the way pages/04 singles out RFE: one selected item
    # dominates the total, and the caption is useless if it hides that. Every
    # SVC fit is six libsvm solves because the factory sets probability=True,
    # and a measured single fit at 20,000 x 120 took 9.1 minutes.
    _svc_clause = (
        f" SVC alone is {optuna_trials * 6:,} kernel solves — each of its fits "
        f"runs 6 internal calibration fits, and one measured 9.1 min at "
        f"20,000 rows × 120 features."
        if 'svc' in _tunable_to_train else ""
    )
    st.caption(
        f"**Train Models** runs {_fits_standard} "
        f"fit{'' if _fits_standard == 1 else 's'} "
        f"({len(models_to_train)} final "
        f"fit{'' if len(models_to_train) == 1 else 's'}{_cv_clause}). "
        f"**Train Models with Hyperparameter Optimization** runs {_fits_optimized} "
        f"({len(_tunable_to_train)} tunable "
        f"model{'' if len(_tunable_to_train) == 1 else 's'} × {optuna_trials} "
        f"Optuna trial{'' if optuna_trials == 1 else 's'}, then the same "
        f"{_fits_standard})."
        f"{_untunable_clause}{_svc_clause}"
    )

    # ── the same click in seconds and bytes, measured on this machine ─────
    #
    # F-10 in the omics audit. The fit counts above were the only cost this
    # page stated before the click, and inside the run it said "30-90
    # seconds" for four models whatever the data. The seconds now come from
    # a sample fit of each selected model, on this machine, through its own
    # preprocessing, with the sample size and the extrapolation stated — see
    # ml/cost_model.py for why a probe and not a formula. The bytes are
    # arithmetic: one copy of the training matrix per fold worker.
    from utils.fit_cost import price_training_run as _price_training_run
    from utils.host_resources import cpu_count as _cpu_count
    _probe_estimators, _probe_pipelines, _not_probed = {}, {}, []
    for _m in models_to_train:
        _pipe = _probe_pipeline_for(_m)
        _est = _probe_estimator_for(_m, selected_model_params.get(_m))
        if _est is None or _pipe is None:
            _not_probed.append(_m)
            continue
        _probe_estimators[_m] = _est
        _probe_pipelines[_m] = _pipe
    _price = _price_training_run(
        _probe_estimators, _probe_pipelines, X_train, y_train,
        task_type=task_type_final,
        cv_folds=_cv_folds_planned if use_cv else 0,
        cv_models=_cv_models_to_run,
        optuna_trials={_m: optuna_trials for _m in _tunable_to_train},
        not_probed=_not_probed,
    )
    if _price is not None:
        st.caption(f"⏱️ {_price.time_sentence(optimized_available=bool(_tunable_to_train))}")
        _memory_line = _price.memory_sentence(_cpu_count())
        if _memory_line:
            st.caption(f"💾 {_memory_line}")
        # Read back by `_train_models` to quote each model as it starts.
        st.session_state['_train_cost'] = _price.as_state()
    else:
        st.session_state.pop('_train_cost', None)

    col1, col2 = st.columns(2)

    with col1:
        train_standard = st.button("Train Models", type="primary", key="train_models_button", width="stretch")

    with col2:
        train_optimized = st.button(
            "Train Models with Hyperparameter Optimization",
            type="secondary",
            key="train_models_optimized_button",
            width="stretch",
            help=(
                f"⚠️ Searches hyperparameters with Optuna: "
                f"{len(_tunable_to_train)} tunable model(s) × {optuna_trials} "
                f"trials = {len(_tunable_to_train) * optuna_trials} extra fits on "
                f"top of the standard run. Lower the Optuna Trials slider above to "
                f"shrink it."
            )
        )
    
    if train_standard:
        _train_models(models_to_train, selected_model_params, use_optimization=False)
    elif train_optimized:
        if not _has_optuna:
            st.error("Optuna is not installed. Please install it with `pip install optuna` to use hyperparameter optimization.")
        else:
            _train_models(models_to_train, selected_model_params, use_optimization=True)
elif not models_to_train:
    st.info("Please select at least one model to train.")

# Results comparison
if st.session_state.get('trained_models'):
    # Lazy import plotly and visualization functions for results display
    go, px = _get_plotly()
    plot_training_history, plot_predictions_vs_actual, plot_residuals = _get_visualization_functions()
    calculate_regression_metrics, calculate_classification_metrics, perform_cross_validation, analyze_residuals = _get_eval_functions()
    
    st.header("Results Comparison")
    
    # ================================================================
    # TRAINING CONFIGURATION SUMMARY
    # ================================================================
    st.markdown("### What You're Training On")
    
    # Get dataset statistics
    X_train_data = st.session_state.get("X_train")
    X_val_data = st.session_state.get("X_val")
    X_test_data = st.session_state.get("X_test")
    
    n_train = len(X_train_data) if X_train_data is not None else 0
    n_val = len(X_val_data) if X_val_data is not None else 0
    n_test = len(X_test_data) if X_test_data is not None else 0
    n_total = n_train + n_val + n_test
    
    # Get feature information
    selected_features = st.session_state.get('selected_features')
    feature_cols = data_config.feature_cols if data_config else []
    # What was FITTED, not what was selected. `set_splits` stored the list the
    # split was actually built from — the selection minus this cohort's constant
    # predictors, minus any column that had left the frame — so a one-group run
    # no longer reports "Training on these: 8" over a model fitted on 7.
    _fitted_on = st.session_state.get('feature_names')
    n_features_used = (
        len(_fitted_on) if _fitted_on
        else (len(selected_features) if selected_features else len(feature_cols)))
    n_original_features = len(feature_cols)
    n_engineered = len(st.session_state.get('engineered_feature_names', []))
    
    # Get target information
    target_name = data_config.target_col if data_config else "Unknown"
    task_type_display = task_type_final if task_type_final else (data_config.task_type if data_config else "Unknown")
    
    st.markdown(f"""
    **Dataset:**
    - Total samples: {n_total:,} ({n_train:,} train, {n_val:,} val, {n_test:,} test)
    - Original features: {n_original_features}
    - Engineered features: {n_engineered}
    - **Selected features: {n_features_used}** ← Training on these
    
    **Target:** {target_name} ({task_type_display})
    
    **Preprocessing:** Per-model pipelines (see Preprocessing page)
    """)
    
    if n_engineered > 0:
        engineered_names = st.session_state.get('engineered_feature_names', [])
        st.info(f"🧬 **{n_engineered} engineered features** included: {', '.join(engineered_names[:5])}{'...' if len(engineered_names) > 5 else ''}")
    
    st.markdown("---")
    
    # How to read results explainer
    with st.expander("How to Read These Results", expanded=False):
        if task_type_final == 'regression':
            st.markdown("""
            **Metrics:**
            - **RMSE (Root Mean Squared Error):** Average prediction error in target units. Lower is better.
            - **MAE (Mean Absolute Error):** Average absolute error. Less sensitive to outliers than RMSE.
            - **R² (R-squared):** Proportion of variance explained. 1.0 = perfect, 0 = no better than mean.
            - **MedianAE:** Median absolute error. Robust to outliers.
            
            **Cross-Validation vs Holdout:**
            - **Holdout:** Single train/test split. Fast but may be noisy.
            - **Cross-Validation:** Multiple splits. More stable estimate but slower.
            """)
        else:
            st.markdown("""
            **Metrics:**
            - **Accuracy:** Proportion of correct predictions. Can be misleading with class imbalance.
            - **F1:** Harmonic mean of precision and recall. For two classes it is the F1 of the positive class (the class shown in the column name); for more classes it is macro F1, the unweighted mean of each class's F1. Better than accuracy for imbalanced data.
            - **ROC-AUC:** Area under ROC curve. Measures separability of classes.
            - **Average precision (PR-AUC):** The precision-recall curve summarized as average precision (step-wise, not the trapezoidal area). Better for imbalanced data than ROC-AUC.
            - **Log Loss:** Penalizes confident wrong predictions. Lower is better.
            
            **Calibration:**
            - Well-calibrated models: predicted probabilities match actual frequencies
            - Important for medical decision-making
            - Check calibration plots if available
            """)
    
    # Metrics table with native copy support
    from utils.table_export import table

    comparison_data = []
    for name, results in st.session_state.model_results.items():
        row = {'Model': name.upper()}
        # Add train metrics columns for overfitting assessment (#92)
        train_m = results.get('train_metrics', {})
        if data_config.task_type == 'regression':
            if train_m.get('R2') is not None:
                row['Train R²'] = round(train_m['R2'], 4)
            if train_m.get('RMSE') is not None:
                row['Train RMSE'] = round(train_m['RMSE'], 4)
        else:
            if train_m.get('Accuracy') is not None:
                row['Train Acc'] = round(train_m['Accuracy'], 4)
            if train_m.get('F1') is not None:
                row['Train F1'] = round(train_m['F1'], 4)
        row.update(results['metrics'])
        comparison_data.append(row)

    comparison_df = pd.DataFrame(comparison_data)

    if data_config.task_type == 'regression':
        comparison_df = comparison_df.sort_values('RMSE')
    else:
        comparison_df = comparison_df.sort_values('Accuracy', ascending=False)

    # ================================================================
    # PERFORMANCE SPREAD SUMMARY (#92)
    # ================================================================
    if len(comparison_data) >= 2:
        try:
            from ml.model_coach import _get_model_info, _model_display_name_coach
            _spread_info = _get_model_info()
            _spread_vals = {}
            _lower_is_better = True
            if data_config.task_type == 'regression':
                _spread_metric = 'RMSE'
                _spread_vals = {r['Model']: r.get('RMSE') for r in comparison_data if r.get('RMSE') is not None}
                if _spread_vals:
                    _best_key = min(_spread_vals, key=_spread_vals.get)
                    _worst_key = max(_spread_vals, key=_spread_vals.get)
                    _best_val = _spread_vals[_best_key]
                    _worst_val = _spread_vals[_worst_key]
                    _lower_is_better = True
            else:
                _spread_metric = 'F1' if any(r.get('F1') is not None for r in comparison_data) else 'Accuracy'
                _spread_vals = {r['Model']: r.get(_spread_metric) for r in comparison_data if r.get(_spread_metric) is not None}
                if _spread_vals:
                    _best_key = max(_spread_vals, key=_spread_vals.get)
                    _worst_key = min(_spread_vals, key=_spread_vals.get)
                    _best_val = _spread_vals[_best_key]
                    _worst_val = _spread_vals[_worst_key]
                    _lower_is_better = False

            if _spread_vals and len(_spread_vals) >= 2:
                _spread = abs(_best_val - _worst_val)
                # Find simplest competitive model (highest interpretability within 5% of best)
                _interp_rank = {'high': 0, 'medium': 1, 'low': 2}
                _simplest_key = None
                _simplest_val = None
                for _mk, _mv in _spread_vals.items():
                    _mk_lower = _mk.lower()
                    _m_interp = _spread_info.get(_mk_lower, {}).get('interpretability', 'medium')
                    if _lower_is_better:
                        _within_tol = _mv <= _best_val * 1.05
                    else:
                        _within_tol = _mv >= _best_val * 0.95
                    if _within_tol:
                        if _simplest_key is None or _interp_rank.get(_m_interp, 1) < _interp_rank.get(
                            _spread_info.get(_simplest_key.lower(), {}).get('interpretability', 'medium'), 1
                        ):
                            _simplest_key = _mk
                            _simplest_val = _mv

                # Only show spread summary; don't flag convergence if spread is large
                _all_vals = list(_spread_vals.values())
                _min_display = min(_all_vals)
                _max_display = max(_all_vals)
                _spread_metric_name = (_f1_display_name() if _spread_metric == 'F1'
                                       else _spread_metric)
                _summary = (
                    f"All {len(_spread_vals)} models achieve {_spread_metric_name} between "
                    f"{_min_display:.3f} and {_max_display:.3f} (spread: {_spread:.3f}). "
                    f"**Best:** {_best_key} ({_best_val:.3f})."
                )
                if _simplest_key and _simplest_key != _best_key:
                    _summary += f" **Simplest competitive:** {_simplest_key} ({_simplest_val:.3f})."
                st.info(_summary)
        except Exception:
            from utils.coaching_ui import report_coach_failure
            report_coach_failure(
                "The performance spread summary and the simplest competitive "
                "model could not be computed.", logger)

    # Model metrics table with export option
    _xte = st.session_state.get('X_test')
    _xtr = st.session_state.get('X_train')
    _n_te = len(_xte) if _xte is not None else 0
    _n_tr = len(_xtr) if _xtr is not None else 0
    st.caption(
        f"Data scope: unprefixed metrics are computed on the held-out test set "
        f"(n={_n_te}); 'Train'-prefixed columns use the training rows (n={_n_tr})."
    )
    # Columns named for what they hold: 'PR-AUC' is average precision
    # (`METRIC_DISPLAY_NAMES`), and the F1 columns name their class
    # (`ml.eval.f1_label`).
    from ml.eval import METRIC_DISPLAY_NAMES
    _f1_name_06 = _f1_display_name()
    table(comparison_df.rename(columns=METRIC_DISPLAY_NAMES)
          .rename(columns={'F1': _f1_name_06, 'Train F1': f'Train {_f1_name_06}'}),
          key="model_metrics")
    # A model whose fit is not a usable maximum-likelihood fit says so here,
    # beside its metrics, on every rerun (`models.glm`).
    for _fw_name, _fw_res in st.session_state.model_results.items():
        for _fw_msg in (_fw_res.get('fit_warnings') or []):
            st.warning(f"⚠️ {_fw_name.upper()}: {_fw_msg}")

    # ================================================================
    # BOOTSTRAP CONFIDENCE INTERVALS
    # ================================================================
    _analysis_tabs = st.tabs(["📊 Bootstrap CIs", "📏 Baselines", "📐 Calibration"])
    with _analysis_tabs[0]:
        st.markdown("""
        **Why this matters:** Point estimates (e.g., "RMSE = 0.82") aren't sufficient for publication.
        Confidence intervals show the uncertainty in your estimates. Reviewers expect these.
        """)

        if st.button("Compute Bootstrap CIs (1000 resamples)", key="compute_bootstrap_cis"):
            from ml.bootstrap import (
                bootstrap_all_regression_metrics, bootstrap_all_classification_metrics,
                format_metric_with_ci,
            )
            bootstrap_results = {}
            progress = st.progress(0)
            model_names_list = list(st.session_state.model_results.keys())
            for i, name in enumerate(model_names_list):
                results = st.session_state.model_results[name]
                y_test_local = np.array(results["y_test"])
                y_pred_local = np.array(results["y_test_pred"])

                # A model whose stored predictions contain NaN/inf (diverged
                # NN, degenerate target-transform back-mapping) must not crash
                # the whole CI run — resample the finite pairs and say so.
                _finite_local = np.isfinite(
                    np.asarray(y_test_local, dtype=float)
                ) & np.isfinite(np.asarray(y_pred_local, dtype=float))
                if not _finite_local.all():
                    _n_dropped = int((~_finite_local).sum())
                    if int(_finite_local.sum()) < 10:
                        st.warning(
                            f"⚠️ {name.upper()}: too few finite predictions for "
                            f"bootstrap CIs ({_n_dropped} non-finite) — skipped. "
                            f"Inspect this model's training."
                        )
                        progress.progress((i + 1) / len(model_names_list))
                        continue
                    st.caption(
                        f"⚠️ {name.upper()}: {_n_dropped} non-finite prediction(s) "
                        f"excluded from bootstrap CIs."
                    )
                    y_test_local = y_test_local[_finite_local]
                    y_pred_local = y_pred_local[_finite_local]

                if data_config.task_type == "regression":
                    cis = bootstrap_all_regression_metrics(y_test_local, y_pred_local, n_resamples=1000)
                else:
                    y_proba_local = None
                    model_obj = st.session_state.trained_models.get(name)
                    if model_obj and hasattr(model_obj, 'supports_proba') and model_obj.supports_proba():
                        pipeline_local = st.session_state.get("fitted_preprocessing_pipelines", {}).get(name)
                        if pipeline_local is not None:
                            try:
                                X_test_local = pipeline_local.transform(st.session_state.get("X_test"))
                                y_proba_local = model_obj.predict_proba(X_test_local)
                                if y_proba_local is not None and y_proba_local.ndim == 2 and y_proba_local.shape[1] == 2:
                                    y_proba_local = y_proba_local[:, 1]
                            except Exception:
                                pass
                    # Keep probabilities aligned with the finite-filtered labels.
                    if (
                        y_proba_local is not None
                        and not _finite_local.all()
                        and len(y_proba_local) == len(_finite_local)
                    ):
                        y_proba_local = np.asarray(y_proba_local)[_finite_local]
                    cis = bootstrap_all_classification_metrics(y_test_local, y_pred_local, y_proba=y_proba_local, n_resamples=1000)

                bootstrap_results[name] = cis
                progress.progress((i + 1) / len(model_names_list))

            st.session_state["bootstrap_results"] = bootstrap_results

        if st.session_state.get("bootstrap_results"):
            from ml.bootstrap import format_metric_with_ci
            ci_rows = []
            for name, cis in st.session_state["bootstrap_results"].items():
                row = {"Model": name.upper()}
                for metric_name, result in cis.items():
                    row[metric_name] = format_metric_with_ci(result, decimal_places=4)
                ci_rows.append(row)
            ci_df = pd.DataFrame(ci_rows)
            table(ci_df.rename(columns={'F1': _f1_display_name()}), key="bootstrap_ci")
            _xte_ci = st.session_state.get('X_test')
            st.caption(f"Format: estimate [95% CI lower, upper] via BCa bootstrap "
                       f"(1000 resamples) on the held-out test set "
                       f"(n={len(_xte_ci) if _xte_ci is not None else 0})")

    # ================================================================
    # BASELINE MODEL COMPARISON
    # ================================================================
    with _analysis_tabs[1]:
        st.markdown("""
        **Why this matters:** Reviewers need to see that your model outperforms trivial baselines.
        Without this comparison, they can't tell if your model actually adds value.
        """)

        # Baselines are advertised as automatic: compute them whenever models
        # exist and no (current) baseline results do — reset_downstream_results
        # clears them when the data or configuration changes.
        _baselines_missing = (
            st.session_state.get("baseline_results") is None
            and bool(st.session_state.get("model_results"))
        )
        if st.button("Recompute Baseline Models", key="train_baselines") or _baselines_missing:
            from ml.baseline_models import train_baseline_models
            X_train_base = st.session_state.get("X_train")
            X_test_base = st.session_state.get("X_test")
            # When a target transform is active, y_train/y_test hold the
            # transformed target while the model leaderboard reports on the
            # original (back-transformed) scale. Baselines must use the
            # original scale to be comparable.
            y_train_base = st.session_state.get("y_train_original")
            if y_train_base is None:
                y_train_base = st.session_state.get("y_train")
            y_test_base = st.session_state.get("y_test_original")
            if y_test_base is None:
                y_test_base = st.session_state.get("y_test")

            if X_train_base is not None and y_test_base is not None:
                # MODELS-009. The baselines get their OWN preprocessing, stated
                # below the table. They used to be transformed through whichever
                # per-model pipeline was first in insertion order — checkbox
                # order — so the comparator the headline claim is made against
                # moved with the order the analyst ticked the boxes, and a bare
                # except silently computed it on raw arrays instead.
                from ml.baseline_models import prepare_baseline_matrices
                try:
                    X_train_t, X_test_t, _baseline_prep = prepare_baseline_matrices(
                        X_train_base, X_test_base)
                except Exception as _baseline_err:
                    X_train_t = None
                    st.warning(
                        f"Baselines were not computed: the baseline preprocessing "
                        f"could not be fitted ({_baseline_err}). A baseline "
                        f"computed on untransformed data is not the comparator "
                        f"this table claims, so no number is shown."
                    )

                if X_train_t is not None:
                    baselines = train_baseline_models(
                        X_train_t, np.array(y_train_base),
                        X_test_t, np.array(y_test_base),
                        task_type=data_config.task_type or "regression",
                        preprocessing_description=_baseline_prep,
                    )
                    st.session_state["baseline_results"] = baselines

        if st.session_state.get("baseline_results"):
            baselines = st.session_state["baseline_results"]
            _xte_b = st.session_state.get('X_test')
            _bl_prep_note = next(
                (b.get("preprocessing") for b in baselines.values() if b.get("preprocessing")),
                "")
            st.caption(f"Baselines are evaluated on the same held-out test set "
                       f"(n={len(_xte_b) if _xte_b is not None else 0}), on the original target scale."
                       + (f" Baseline features: {_bl_prep_note} — the baselines' own "
                          f"preprocessing, not any trained model's pipeline."
                          if _bl_prep_note else ""))
            for bname, bres in baselines.items():
                st.markdown(f"**{bname}:** {bres['description']}")
                cols_b = st.columns(len(bres["metrics"]))
                for i, (mname, mval) in enumerate(bres["metrics"].items()):
                    ci = bres.get("bootstrap_cis", {}).get(mname)
                    with cols_b[i]:
                        if ci:
                            st.metric(mname, f"{mval:.4f}", help=f"95% CI: [{ci.ci_lower:.4f}, {ci.ci_upper:.4f}]")
                        else:
                            st.metric(mname, f"{mval:.4f}")

    # ================================================================
    # CALIBRATION ANALYSIS
    # ================================================================
    with _analysis_tabs[2]:
        st.markdown("""
        **Why this matters:** A model that says "70% chance of event" should be right about 70% of the time.
        Poor calibration means predicted probabilities are unreliable — critical for clinical decisions.
        """)

        _calibration_by_model = {}
        if data_config.task_type == "classification":
            for name, results in st.session_state.model_results.items():
                model_obj = st.session_state.trained_models.get(name)
                if model_obj and hasattr(model_obj, 'supports_proba') and model_obj.supports_proba():
                    pipeline_local = st.session_state.get("fitted_preprocessing_pipelines", {}).get(name)
                    if pipeline_local is not None:
                        try:
                            from ml.calibration import calibration_classification, plot_calibration_curve
                            X_test_local = pipeline_local.transform(st.session_state.get("X_test"))
                            y_proba_local = model_obj.predict_proba(X_test_local)
                            if y_proba_local is not None and y_proba_local.ndim == 2:
                                if y_proba_local.shape[1] != 2:
                                    # Reliability curves / Brier as computed here are
                                    # defined for binary outcomes; a one-vs-rest slice
                                    # against multiclass labels produces invalid numbers.
                                    st.caption(f"{name.upper()}: calibration curves are shown for binary "
                                               f"classification only ({y_proba_local.shape[1]} classes detected).")
                                    continue
                                y_proba_pos = y_proba_local[:, 1]
                                cal = calibration_classification(np.array(results["y_test"]), y_proba_pos, model_name=name.upper())
                                _calibration_by_model[name] = cal
                                fig_cal = plot_calibration_curve(cal)
                                st.plotly_chart(fig_cal, key=f"cal_{name}")
                                st.caption(f"Brier Score: {cal.brier_score:.4f} | ECE: {cal.ece:.4f} | MCE: {cal.mce:.4f}")
                        except Exception as e:
                            st.caption(f"Could not compute calibration for {name}: {e}")
        else:
            for name, results in st.session_state.model_results.items():
                # One model's bad predictions (a diverged NN emits NaN) must
                # not crash the whole results section — mirror the per-model
                # try/except the classification branch above already has.
                try:
                    from ml.calibration import calibration_regression
                    _yt = np.asarray(results["y_test"], dtype=float)
                    _yp = np.asarray(results["y_test_pred"], dtype=float)
                    _n_bad = int((~(np.isfinite(_yt) & np.isfinite(_yp))).sum())
                    cal = calibration_regression(_yt, _yp, model_name=name.upper())
                    _calibration_by_model[name] = cal
                    st.markdown(f"**{name.upper()}:** Calibration slope = {cal.calibration_slope:.3f}, "
                               f"calibration-in-the-large = {cal.calibration_intercept:.3f} "
                               f"(perfect: slope = 1, calibration-in-the-large = 0)")
                    if _n_bad:
                        st.caption(
                            f"⚠️ {name.upper()}: {_n_bad} non-finite prediction(s) "
                            f"excluded from calibration — inspect this model's "
                            f"training (it may have diverged)."
                        )
                except Exception as e:
                    st.warning(f"⚠️ Could not compute calibration for {name.upper()}: {e}")
            st.caption("Calibration-in-the-large is the mean of observed minus predicted: it measures "
                      "systematic over/under-prediction (above 0 = the model under-predicts on average). "
                      "The calibration slope is the slope of observed on predicted: "
                      "slope < 1 = predictions too extreme; slope > 1 = predictions too conservative.")
        # Persist for Report Export — previously computed here but never stored,
        # so calibration silently never reached the manuscript.
        if _calibration_by_model:
            st.session_state["calibration_results"] = _calibration_by_model
    
    # CV results if available
    if use_cv:
        st.subheader("Cross-Validation Results")
        # A fold that dies inside `cross_val_score` comes back as a NaN and
        # poisons the mean and the SD (`ml.eval.cv_fold_disclosure`). This table
        # used to print that NaN under "Mean Score", where it reads as a
        # measurement rather than as the absence it is — the same defect as a
        # 999.0 VIF sentinel. Incomplete rows now state the absence, carry the
        # fold count they actually earned, and are explained underneath.
        from ml.eval import describe_fold_failures as _describe_fold_failures
        cv_data = []
        _cv_incomplete = []
        # The metric the folds were scored on. A session saved before CV
        # recorded it carries none, and the header says so rather than guess.
        _cv_metric, _cv_definition = "score (metric not recorded)", None
        for _r in st.session_state.model_results.values():
            if (_r.get('cv_results') or {}).get('metric'):
                _cv_metric = _r['cv_results']['metric']
                _cv_definition = _r['cv_results'].get('metric_definition')
                break
        for name, results in st.session_state.model_results.items():
            if results.get('cv_results'):
                _cv = results['cv_results']
                _failed = _cv.get('fold_failures')
                _n_folds = (_failed['n_folds'] if _failed
                            else len(_cv.get('scores', [])) or _cv.get('folds'))
                _n_scored = _failed['n_scored'] if _failed else _n_folds
                cv_data.append({
                    'Model': name.upper(),
                    f'Mean CV {_cv_metric}': '—' if _failed else f"{_cv['mean']:.4f}",
                    f'SD of {_cv_metric} across folds': '—' if _failed else f"{_cv['std']:.4f}",
                    # A session restored from before this record existed knows
                    # neither count; '—' rather than an invented denominator.
                    'Folds Scored': f"{_n_scored} / {_n_folds}" if _n_folds else '—',
                })
                if _failed:
                    _cv_incomplete.append((name, _failed))
        if cv_data:
            cv_df = pd.DataFrame(cv_data)
            st.dataframe(cv_df, width="stretch")
            if _cv_definition:
                st.caption(f"Mean CV {_cv_metric} is {_cv_definition}.")
            for _name, _failed in _cv_incomplete:
                st.warning("⚠️ " + _describe_fold_failures(_name.upper(), _failed))

            # Boxplot of CV scores
            fig = go.Figure()
            for name, results in st.session_state.model_results.items():
                if results.get('cv_results'):
                    # Plotly drops the NaN fold silently, so a model that lost a
                    # fold would otherwise draw a TIGHTER box than the models
                    # that finished and look like the most stable of the set.
                    # The trace name carries its own denominator.
                    _failed = results['cv_results'].get('fold_failures')
                    _label = name.upper()
                    if _failed:
                        _label += f" ({_failed['n_scored']}/{_failed['n_folds']} folds)"
                    fig.add_trace(go.Box(
                        y=results['cv_results']['scores'],
                        name=_label
                    ))
            fig.update_layout(title=f"CV {_cv_metric} by fold",
                              yaxis_title=f"{_cv_metric} (one value per fold)")
            st.plotly_chart(fig, width="stretch")
            if _cv_incomplete:
                st.caption(
                    "Boxes labeled with a fold count are drawn over the folds "
                    "that completed only — they are not distributions over the "
                    "full fold loop and their spread is understated."
                )

            # Pairwise statistical comparison (paired t or Wilcoxon on fold-level metrics)
            from ml.eval import compare_models_paired_cv
            cv_names = [n for n, r in st.session_state.model_results.items() if r.get("cv_results")]
            paired = compare_models_paired_cv(
                cv_names,
                st.session_state.model_results,
                task_type=data_config.task_type if data_config else "regression",
            )
            if paired:
                with st.expander("Statistical comparison of models (CV)", expanded=False):
                    st.caption("Pairwise paired tests on fold-level CV scores. Mean Δ = mean(A) − mean(B); p < 0.05 suggests a significant difference. "
                               "A pair reads — throughout when either model lost a fold: ml/stats_tests.py drops the unpaired folds and would still return a p, but a test over the folds that survived is not a test over the fold loop, and it is not reported as one.")
                    rows = []
                    _pair_incomplete = False
                    for (ma, mb), v in paired.items():
                        mean_d, stat, p, tname = v["mean_delta"], v["stat"], v["p"], v["test_name"]
                        # A dead fold in EITHER model unpairs that fold. The
                        # statistic is still computed — `paired_location_test`
                        # strips the NaNs — but it is then a test over a
                        # different, smaller and self-selected set of folds than
                        # the header claims, so the whole comparison is withheld
                        # rather than the Mean Δ alone. Blanking only Mean Δ left
                        # a real-looking p and a confident "Significant: No"
                        # beside the hole, which is the survivor statistic this
                        # release exists to stop publishing.
                        _complete = v.get("n_paired") == v.get("n_folds")
                        if not _complete:
                            _pair_incomplete = True
                        _p_ok = _complete and p is not None and np.isfinite(p)
                        rows.append({
                            "Model A": ma.upper(),
                            "Model B": mb.upper(),
                            "Mean Δ": round(mean_d, 4) if (_complete and np.isfinite(mean_d)) else None,
                            "Test": tname if _complete else "not run — unpaired folds",
                            "Folds Paired": f"{v.get('n_paired', '?')} / {v.get('n_folds', '?')}",
                            "p": round(p, 4) if _p_ok else None,
                            "Significant": ("Yes" if (_p_ok and p < 0.05) else "No") if _complete else None,
                        })
                    st.dataframe(pd.DataFrame(rows), width="stretch")
                    if _pair_incomplete:
                        st.warning(
                            "One or more pairs could not be compared: a fold that "
                            "produced no score for either model leaves that fold "
                            "unpaired, and the remaining folds are not a random "
                            "subset — they are the ones both models survived. No "
                            "p-value is reported for those pairs."
                        )
    # ================================================================
    # MODEL SELECTION GUIDANCE
    # ================================================================
    st.markdown("---")
    st.markdown("### 🎯 How to Choose Your Model")

    # Surface all post-training coaching insights (#87)
    try:
        from utils.insight_ledger import get_ledger as _get_guidance_ledger
        _guidance_ledger = _get_guidance_ledger()
        _coaching_ids = ['train_prefer_simpler', 'train_low_performance', 'train_cv_variance']
        # Also check for per-model overfit insights
        for _mkey in st.session_state.get('model_results', {}):
            _coaching_ids.append(f'train_overfit_{_mkey}')
        _coaching_insights = [
            _guidance_ledger.get(iid) for iid in _coaching_ids
            if _guidance_ledger.get(iid) and not _guidance_ledger.get(iid).resolved
        ]
        if _coaching_insights:
            st.subheader("📋 Post-Training Coaching")
            _severity_map = {'blocker': 'error', 'warning': 'warning', 'info': 'info', 'opportunity': 'info'}
            for _insight in _coaching_insights:
                _st_fn = getattr(st, _severity_map.get(_insight.severity, 'info'))
                _st_fn(
                    f"**{_insight.finding}**\n\n"
                    f"→ {_insight.recommended_action}"
                )
    except Exception:
        from utils.coaching_ui import report_coach_failure
        report_coach_failure("The post-training coaching could not be shown.", logger)

    # Helper function for complexity description
    def get_model_complexity(model_name: str) -> str:
        """Return human-readable complexity description."""
        simple_models = ['LOGISTIC', 'RIDGE', 'LASSO', 'ELASTIC_NET']
        moderate_models = ['RF', 'RANDOM_FOREST', 'SVM_LINEAR']
        complex_models = ['XGB', 'LGBM', 'NN', 'SVM_RBF']
        
        if model_name in simple_models:
            return "Simple, highly interpretable"
        elif model_name in moderate_models:
            return "Moderate complexity, good interpretability"
        elif model_name in complex_models:
            return "Complex, black-box (use SHAP for interpretation)"
        else:
            return "Unknown complexity"
    
    # Get top 3 models by performance (metric keys must match ml/eval.py output)
    if task_type_final == 'classification':
        metric_col = 'ROC-AUC' if 'ROC-AUC' in comparison_df.columns else 'Accuracy'
    else:
        metric_col = 'R2'

    # Check if the metric column exists in the comparison_df
    if metric_col in comparison_df.columns and len(comparison_df) > 0:
        top_models = comparison_df.nlargest(3, metric_col)

        # Check if top models have overlapping confidence intervals
        if len(top_models) >= 2:
            # Display names are upper-cased model keys; bootstrap_results is
            # keyed by the lower-case model key
            model1_name = top_models.iloc[0]['Model']
            model2_name = top_models.iloc[1]['Model']

            bootstrap_results = st.session_state.get("bootstrap_results", {})

            if bootstrap_results:
                # Get BootstrapResult objects (bootstrap metric keys differ from display keys)
                metric_name = {'R2': 'R2', 'ROC-AUC': 'AUC', 'Accuracy': 'Accuracy'}[metric_col]
                model1_result = bootstrap_results.get(model1_name.lower(), {}).get(metric_name)
                model2_result = bootstrap_results.get(model2_name.lower(), {}).get(metric_name)
                
                # Extract CI bounds from BootstrapResult dataclass
                from ml.bootstrap import BootstrapResult
                if isinstance(model1_result, BootstrapResult) and isinstance(model2_result, BootstrapResult):
                    model1_ci = [model1_result.ci_lower, model1_result.ci_upper]
                    model2_ci = [model2_result.ci_lower, model2_result.ci_upper]
                    
                    # Check for overlap
                    ci_overlap = (model1_ci[0] <= model2_ci[1] and model2_ci[0] <= model1_ci[1])
                else:
                    # Bootstrap results incomplete, skip CI analysis
                    ci_overlap = None
                
                if ci_overlap is not None:
                    if ci_overlap:
                        st.info(f"""
                        **Overlapping Confidence Intervals**

                        The 95% bootstrap confidence intervals of your top models ({model1_name}, {model2_name}) overlap.
                        Overlap is not a test of the difference between them. It does not show that the two perform
                        the same: both models are scored on the same test rows, and a paired comparison can find a
                        reliable difference even when the separate intervals overlap. It does show that the ranking
                        rests on two uncertain point estimates, so weigh the criteria below alongside it.
                        
                        **Decision Framework:**
                        
                        1. **Interpretability** → Choose simpler model
                           - Order: Logistic Regression > Ridge/LASSO > Random Forest > Gradient Boosting > Neural Networks
                           - For publication: Simpler models are easier to explain to reviewers
                        
                        2. **Deployment** → Choose faster model
                           - Logistic/Ridge: Near-instant predictions
                           - Random Forest/XGBoost: Fast but larger memory footprint
                           - Neural Networks: Slower, requires PyTorch/TensorFlow
                        
                        3. **Calibration** → Check the Explainability page
                           - Well-calibrated models have predicted probabilities that match observed frequencies
                           - Important for risk prediction and clinical applications
                        
                        4. **Robustness** → Check Sensitivity Analysis (next page)
                           - Some models are more sensitive to random seed or feature dropout
                        
                        **Our Recommendation:**
                        """)
                        
                        # Auto-recommend based on overlap
                        if model1_name in ['LOGISTIC', 'RIDGE', 'LASSO']:
                            st.success(f"✅ **{model1_name}**: Best balance of performance, interpretability, and deployability.")
                        elif model1_name in ['RF', 'RANDOM_FOREST']:
                            st.success(f"✅ **{model1_name}**: Excellent choice. Robust, feature importances available, widely trusted.")
                        else:
                            st.success(f"✅ **{model1_name}**: Best performer, but consider if interpretability is important.")
                        
                        # Show all top 3
                        st.markdown("**Top 3 Models:**")
                        for idx, (_, row) in enumerate(top_models.iterrows(), 1):
                            model_name = row['Model']
                            metric_val = row[metric_col]
                            complexity = get_model_complexity(model_name)
                            st.markdown(f"{idx}. **{model_name}**: {metric_val:.3f} — {complexity}")
                    
                    else:
                        st.success(f"""
                        **Non-overlapping Confidence Intervals**

                        **{model1_name}** has the best score, and its 95% bootstrap confidence interval does not
                        overlap {model2_name}'s. That is consistent with a real difference, but separate intervals
                        are not a test of it: report the difference between the models and its uncertainty rather
                        than calling one significantly better.
                        
                        → **Recommendation:** Use {model1_name} unless you have specific concerns about interpretability or deployment.
                        """)
            else:
                st.info("💡 **Tip:** Compute Bootstrap CIs above to get statistical guidance on model selection.")
        
        else:
            st.info("Train multiple models to see comparison and recommendations.")
    else:
        st.info("Train models to see selection guidance.")

    # ── same question, next group ────────────────────────────────────────
    # Only renders when a cohort run is active. Banks this run's headline
    # number so the next group can be put beside it, with the caveats that
    # stop two AUCs 0.04 apart from being read as a finding.
    _cohort_metrics = {}
    try:
        _cm = ('ROC-AUC' if 'ROC-AUC' in comparison_df.columns else 'Accuracy') \
            if task_type_final == 'classification' else 'R2'
        if _cm in comparison_df.columns and len(comparison_df) > 0:
            _best_row = comparison_df.nlargest(1, _cm).iloc[0]
            _cohort_metrics = {"Best model": str(_best_row['Model']),
                               _cm: float(_best_row[_cm])}
    except Exception:
        _cohort_metrics = {}
    from utils.cohort_ui import render_next_cohort
    render_next_cohort(task_type_final, _cohort_metrics)

    # ================================================================
    # DIAGNOSTIC ASSISTANT FOR POOR PERFORMANCE
    # ================================================================
    # Check if we have model results and comparison data
    if len(comparison_df) > 0 and metric_col in comparison_df.columns:
        best_metric = comparison_df[metric_col].max()
        
        # Define poor performance thresholds
        if task_type_final == 'classification':
            poor_threshold = 0.65
            metric_name = 'AUC'
        else:
            poor_threshold = 0.40
            metric_name = 'R²'
        
        # Trigger diagnostics if performance is poor
        if best_metric < poor_threshold:
            st.markdown("---")
            st.error(f"""
            ⚠️ **Poor Model Performance Detected**
            
            Your best model achieved {metric_name} = {best_metric:.2f}, which is below the acceptable threshold ({poor_threshold:.2f}).
            """)
            
            st.markdown("### 🔍 Diagnostic Analysis")
            
            # Run diagnostics
            diagnostics = []
            
            # Get the raw data
            df = get_data()
            target = data_config.target_col if data_config else None
            feature_cols = st.session_state.get('selected_features') or (data_config.feature_cols if data_config else None)
            
            if df is not None and target and feature_cols:
                # Check 1: Feature-target correlations
                numeric_features = df[feature_cols].select_dtypes(include=[np.number]).columns
                if len(numeric_features) > 0:
                    try:
                        correlations = df[numeric_features].corrwith(df[target]).abs()
                        max_corr = correlations.max()
                        
                        if max_corr < 0.1:
                            diagnostics.append({
                                'issue': 'Weak Features',
                                'severity': 'HIGH',
                                'description': f'No feature has correlation >0.1 with target (max: {max_corr:.3f})',
                                'action': 'Review EDA for feature-target relationships. Consider Feature Engineering or collect more informative data.'
                            })
                    except Exception:
                        pass  # Skip if correlation calculation fails
                
                # Check 2: Sample size
                n_samples = len(df)
                n_features = len(feature_cols) if feature_cols else 0
                samples_per_feature = n_samples / n_features if n_features > 0 else 0
                
                if samples_per_feature < 10:
                    diagnostics.append({
                        'issue': 'Insufficient Data',
                        'severity': 'HIGH',
                        'description': f'Only {samples_per_feature:.1f} samples per feature (need ≥10-20)',
                        'action': 'Reduce features via Feature Selection or collect more samples. Consider this a pilot study.'
                    })
                
                # Check 3: Class imbalance (classification only)
                if task_type_final == 'classification':
                    try:
                        class_counts = df[target].value_counts()
                        minority_pct = (class_counts.min() / class_counts.sum()) * 100
                        
                        if minority_pct < 10:
                            diagnostics.append({
                                'issue': 'Severe Class Imbalance',
                                'severity': 'HIGH',
                                'description': f'Minority class is only {minority_pct:.1f}% of data',
                                # `GUIDED-049`: "consider class weights" was the contraindicated
                # half; penalization is the registry's named remedy and was absent.
                'action': ('Use stratified splits (already done), penalize the fit '
                           '(ridge/LASSO), or collect more minority samples. '
                           'Rebalancing is contraindicated for a risk model.')
                            })
                    except Exception:
                        pass  # Skip if class imbalance check fails
                
                # Check 4: Missing data
                try:
                    missing_pct = (df.isnull().sum().sum() / (df.shape[0] * df.shape[1])) * 100
                    if missing_pct > 20:
                        diagnostics.append({
                            'issue': 'High Missing Data',
                            'severity': 'MEDIUM',
                            'description': f'{missing_pct:.1f}% of data is missing',
                            'action': 'Review Preprocessing step. Consider multiple imputation or dropping high-missingness features.'
                        })
                except Exception:
                    pass  # Skip if missing data check fails
            
            # Display diagnostics
            if diagnostics:
                for diag in diagnostics:
                    severity_icon = '🔴' if diag['severity'] == 'HIGH' else '🟡'
                    st.markdown(f"""
**{severity_icon} {diag['issue']}**  
{diag['description']}

**→ Action:** {diag['action']}
""")
            else:
                # No specific issues detected, provide general guidance
                if df is not None:
                    n_samples = len(df)
                else:
                    n_samples = "unknown"
                    
                st.info(f"""
**No obvious data quality issues detected.**

Poor performance may be due to:
- Inherent unpredictability of the outcome
- Missing important features not in your dataset
- Need for more complex feature engineering
- Small dataset size (current: {n_samples} samples)

**Recommendation:** Frame this as an exploratory/pilot study. Report confidence intervals and discuss limitations.
""")

    # Model diagnostics (one tab per model so pred-vs-actual etc. visible for all)
    st.header("Model Diagnostics")
    model_names = list(st.session_state.trained_models.keys())
    if not model_names:
        st.info("No models to show.")
    else:
        tabs = st.tabs([f"{n.upper()}" for n in model_names])
        _fn_by_model = st.session_state.get("feature_names_by_model", {})
        for tab, name in zip(tabs, model_names):
            with tab:
                model = st.session_state.trained_models[name]
                results = st.session_state.model_results[name]
                _feats = _fn_by_model.get(name) or (st.session_state.get('selected_features') or (data_config.feature_cols if data_config else []))
                _n_test = len(results.get("y_test", []))
                _task = data_config.task_type if data_config else None
                from utils.llm_ui import gather_session_context
                from utils.insight_ledger import MODEL_TO_FAMILY
                _bg = gather_session_context()
                _model_family = MODEL_TO_FAMILY.get(name, "")

                fitted_prep = st.session_state.get("fitted_preprocessing_pipelines", {}).get(name)
                if fitted_prep is not None:
                    from ml.pipeline import get_pipeline_recipe
                    st.subheader("Preprocessing used")
                    st.caption(f"Pipeline for **{name.upper()}**")
                    # The row filter is part of the recipe, and it is not on the
                    # fitted object: without the mode this recipe silently drops
                    # the "rows filtered to NHANES range" line the export keeps.
                    _recipe_cfg = ((st.session_state.get("preprocessing_config_by_model") or {}).get(name)
                                   or st.session_state.get("preprocessing_config") or {})
                    st.code(
                        get_pipeline_recipe(
                            fitted_prep,
                            plausibility_mode=_recipe_cfg.get("plausibility_mode")),
                        language=None)
                    st.markdown("---")

                st.subheader("Test Set Metrics")
                metrics = results["metrics"]
                metric_cols = st.columns(len(metrics))
                for i, (metric_name, metric_value) in enumerate(metrics.items()):
                    with metric_cols[i]:
                        st.metric(_f1_display_name() if metric_name == 'F1' else metric_name,
                                  f"{metric_value:.4f}")
                _scoring = results.get("test_scoring")
                if _scoring:
                    # `MINE-027`: these tiles are not the held-out metrics unless
                    # the denominator is stated with them.
                    st.caption(
                        f"Computed on {_scoring['n_scored']} of "
                        f"{_scoring['n_pairs']} held-out rows; "
                        f"{_scoring['n_dropped_nonfinite']} non-finite "
                        f"prediction pair(s) could not be scored."
                    )

                if name == "nn" and results.get("history", {}).get("train_loss"):
                    st.subheader("Learning Curves")
                    st.plotly_chart(plot_training_history(results["history"]), width="stretch", key=f"diag_lc_{name}")
                    from ml.plot_narrative import narrative_learning_curves
                    from utils.llm_ui import build_llm_context, render_interpretation_with_llm_button
                    nar = narrative_learning_curves(results["history"])
                    if nar:
                        st.markdown(f"**Summary:** {nar}")
                    h = results["history"]
                    tl, vl = h.get("train_loss", []), h.get("val_loss", h.get("train_loss", []))
                    stats_summary = f"train_loss={tl[-1]:.4f}; val_loss={vl[-1]:.4f}" if tl else ""
                    _bg_lc = {k: v for k, v in _bg.items() if k not in ("feature_names", "sample_size", "task_type")}
                    ctx = build_llm_context("learning_curves", stats_summary, model_name=name, model_family=_model_family, existing=nar or "", metrics=results.get("metrics"), feature_names=_feats, sample_size=_n_test, task_type=_task, **_bg_lc)
                    render_interpretation_with_llm_button(ctx, key=f"llm_lc_{name}", result_session_key=f"llm_result_lc_{name}", plot_type="learning_curves")

                if data_config.task_type == "regression":
                    st.subheader("Predictions vs Actual")
                    st.plotly_chart(
                        plot_predictions_vs_actual(results["y_test"], results["y_test_pred"], title=f"{name.upper()} Predictions"),
                        width="stretch",
                        key=f"diag_pva_{name}",
                    )
                    st.caption("The dashed red line (y = x) represents perfect agreement. Points closer to it indicate better predictions.")
                    from ml.eval import analyze_pred_vs_actual
                    from ml.plot_narrative import narrative_pred_vs_actual
                    from utils.llm_ui import build_llm_context, render_interpretation_with_llm_button
                    pva_stats = analyze_pred_vs_actual(results["y_test"], results["y_test_pred"])
                    nar = narrative_pred_vs_actual(pva_stats, model_name=name)
                    if nar:
                        st.markdown(f"**Summary:** {nar}")
                    stats_summary = f"corr={pva_stats.get('correlation', 0):.3f}; mean_err={pva_stats.get('mean_error', 0):.4f}"
                    _bg_pva = {k: v for k, v in _bg.items() if k not in ("feature_names", "sample_size", "task_type")}
                    ctx = build_llm_context("pred_vs_actual", stats_summary, model_name=name, model_family=_model_family, existing=nar or "", metrics=results.get("metrics"), feature_names=_feats, sample_size=_n_test, task_type=_task, **_bg_pva)
                    render_interpretation_with_llm_button(ctx, key=f"llm_pva_{name}", result_session_key=f"llm_result_pva_{name}", plot_type="pred_vs_actual")

                    st.subheader("Residuals")
                    st.plotly_chart(
                        plot_residuals(results["y_test"], results["y_test_pred"], title=f"{name.upper()} Residuals"),
                        width="stretch",
                        key=f"diag_resid_{name}",
                    )
                    from ml.eval import analyze_residuals_extended
                    from ml.plot_narrative import narrative_residuals
                    resid_stats = analyze_residuals_extended(results["y_test"], results["y_test_pred"])
                    nar = narrative_residuals(resid_stats, model_name=name)
                    if nar:
                        st.markdown(f"**Summary:** {nar}")
                    else:
                        res_basic = analyze_residuals(results["y_test"], results["y_test_pred"])
                        st.caption(f"Mean residual: {res_basic['mean_residual']:.4f} | Std: {res_basic['std_residual']:.4f}")
                    stats_summary = f"skew={resid_stats.get('skew', 0):.3f}; iqr={resid_stats.get('iqr', 0):.4f}; rvp={resid_stats.get('residual_vs_predicted_corr', 0):.3f}"
                    _bg_res = {k: v for k, v in _bg.items() if k not in ("feature_names", "sample_size", "task_type")}
                    ctx = build_llm_context("residuals", stats_summary, model_name=name, model_family=_model_family, existing=nar or "", metrics=results.get("metrics"), feature_names=_feats, sample_size=_n_test, task_type=_task, **_bg_res)
                    render_interpretation_with_llm_button(ctx, key=f"llm_resid_{name}", result_session_key=f"llm_result_resid_{name}", plot_type="residuals")

                    # ── Stratified residual analysis ────────────────────────
                    st.subheader("Residuals by Target Range")
                    from ml.eval import analyze_residuals_stratified
                    from ml.plot_narrative import narrative_residuals_stratified
                    import pandas as pd

                    _strat_col1, _strat_col2 = st.columns([1, 3])
                    with _strat_col1:
                        _n_bins = st.slider(
                            "Number of bins", min_value=3, max_value=10, value=5,
                            key=f"strat_bins_{name}",
                        )
                        _custom_input = st.text_input(
                            "Custom edges (comma-separated, optional)",
                            key=f"strat_edges_{name}",
                            help="e.g. 0,50,100,200 — overrides bin count",
                        )
                        _custom_edges = None
                        if _custom_input.strip():
                            try:
                                _custom_edges = [float(x.strip()) for x in _custom_input.split(",") if x.strip()]
                            except ValueError:
                                st.error("Edges must be comma-separated numbers.")
                                _custom_edges = None

                    strat_stats = analyze_residuals_stratified(
                        results["y_test"], results["y_test_pred"],
                        n_bins=_n_bins,
                        custom_edges=_custom_edges,
                    )
                    strat_bins = strat_stats.get("bins", [])

                    with _strat_col2:
                        if strat_bins:
                            _rows = []
                            for b in strat_bins:
                                direction_icon = {"over": "\u2191 Over", "under": "\u2193 Under", "balanced": "\u2194 Balanced"}
                                _rows.append({
                                    "Range": b["range"],
                                    "n": b["n"],
                                    "MAE": round(b["mae"], 4),
                                    "RMSE": round(b["rmse"], 4),
                                    "Mean Bias": round(b["mean_bias"], 4),
                                    "Direction": direction_icon.get(b["bias_direction"], b["bias_direction"]),
                                })
                            st.dataframe(pd.DataFrame(_rows), width="stretch", hide_index=True)

                    if strat_bins:
                        import plotly.graph_objects as go
                        _fig_strat = go.Figure()
                        _fig_strat.add_trace(go.Bar(
                            x=[b["range"] for b in strat_bins],
                            y=[b["mean_bias"] for b in strat_bins],
                            marker_color=["#e74c3c" if b["bias_direction"] == "over"
                                          else "#3498db" if b["bias_direction"] == "under"
                                          else "#95a5a6" for b in strat_bins],
                            text=[f"n={b['n']}" for b in strat_bins],
                            textposition="outside",
                        ))
                        _fig_strat.update_layout(
                            title=f"{name.upper()} — Mean Bias by Target Range",
                            xaxis_title="Target Range",
                            yaxis_title="Mean Bias (pred − actual)",
                            showlegend=False,
                            height=350,
                        )
                        _fig_strat.add_hline(y=0, line_dash="dash", line_color="gray")
                        st.plotly_chart(_fig_strat, width="stretch", key=f"strat_bias_{name}")

                        nar_strat = narrative_residuals_stratified(strat_stats, model_name=name)
                        if nar_strat:
                            st.markdown(f"**Summary:** {nar_strat}")

                else:
                    st.subheader("Classification Performance")
                    from sklearn.metrics import confusion_matrix as sk_confusion_matrix, roc_curve, precision_recall_curve, auc
                    from ml.eval import analyze_confusion_matrix
                    from ml.plot_narrative import narrative_confusion_matrix
                    from utils.llm_ui import build_llm_context, render_interpretation_with_llm_button

                    # ROC and PR curves (if model supports probability predictions)
                    if model.supports_proba() and "y_test_proba" in results:
                        y_proba = results["y_test_proba"]
                        y_true = results["y_test"]

                        # Handle binary vs multiclass
                        unique_classes = np.unique(y_true)
                        if len(unique_classes) == 2:
                            # Binary: ROC curve
                            proba_pos = y_proba[:, 1] if y_proba.ndim > 1 else y_proba
                            fpr, tpr, _ = roc_curve(y_true, proba_pos)
                            roc_auc = auc(fpr, tpr)
                            fig_roc = px.area(x=fpr, y=tpr, labels=dict(x="False Positive Rate", y="True Positive Rate"),
                                              title=f"ROC Curve (AUC = {roc_auc:.3f})")
                            fig_roc.add_shape(type="line", x0=0, x1=1, y0=0, y1=1, line=dict(dash="dash", color="gray"))
                            fig_roc.update_layout(template="plotly_white")
                            st.plotly_chart(fig_roc, key=f"diag_roc_{name}")

                            # Precision-Recall curve
                            prec, rec, _ = precision_recall_curve(y_true, proba_pos)
                            # Average precision, the same number as the metrics
                            # table, not the trapezoidal area (`METRIC_DISPLAY_NAMES`).
                            from sklearn.metrics import average_precision_score
                            pr_auc = average_precision_score(y_true, proba_pos)
                            fig_pr = px.area(x=rec, y=prec, labels=dict(x="Recall", y="Precision"),
                                             title=f"Precision-Recall Curve (average precision = {pr_auc:.3f})")
                            baseline = np.mean(y_true == unique_classes[1]) if len(unique_classes) == 2 else 0.5
                            fig_pr.add_shape(type="line", x0=0, x1=1, y0=baseline, y1=baseline, line=dict(dash="dash", color="gray"))
                            fig_pr.update_layout(template="plotly_white")
                            st.plotly_chart(fig_pr, key=f"diag_pr_{name}")

                            # LLM interpretation for ROC + PR (combined)
                            _bg_roc = {k: v for k, v in _bg.items() if k not in ("feature_names", "sample_size", "task_type")}
                            _class_balance = f"class balance: {np.mean(y_true == unique_classes[1]):.1%} positive" if len(unique_classes) == 2 else ""
                            roc_pr_summary = f"ROC AUC={roc_auc:.3f}; average precision (PR-AUC)={pr_auc:.3f}; {_class_balance}"
                            ctx_roc = build_llm_context("roc_curve", roc_pr_summary, model_name=name, model_family=_model_family,
                                                         metrics=results.get("metrics"), feature_names=_feats,
                                                         sample_size=_n_test, task_type=_task, **_bg_roc)
                            render_interpretation_with_llm_button(ctx_roc, key=f"llm_roc_{name}", result_session_key=f"llm_result_roc_{name}", plot_type="roc_curve")
                        else:
                            # Multiclass: per-class ROC curves
                            from sklearn.preprocessing import label_binarize
                            y_bin = label_binarize(y_true, classes=unique_classes)
                            fig_roc = go.Figure()
                            for i, cls in enumerate(unique_classes):
                                fpr_i, tpr_i, _ = roc_curve(y_bin[:, i], y_proba[:, i])
                                auc_i = auc(fpr_i, tpr_i)
                                fig_roc.add_trace(go.Scatter(x=fpr_i, y=tpr_i, mode='lines', name=f"Class {cls} (AUC={auc_i:.3f})"))
                            fig_roc.add_shape(type="line", x0=0, x1=1, y0=0, y1=1, line=dict(dash="dash", color="gray"))
                            fig_roc.update_layout(title="ROC Curves (One-vs-Rest)", xaxis_title="FPR", yaxis_title="TPR", template="plotly_white")
                            st.plotly_chart(fig_roc, key=f"diag_roc_{name}")
                    elif not model.supports_proba():
                        st.caption("This model does not support probability predictions — ROC/PR curves unavailable.")

                    # Confusion Matrix
                    cm = sk_confusion_matrix(results["y_test"], results["y_test_pred"])
                    fig_cm = px.imshow(cm, text_auto=True, aspect="auto", title="Confusion Matrix", labels=dict(x="Predicted", y="Actual"), color_continuous_scale="Blues")
                    st.plotly_chart(fig_cm, key=f"diag_cm_{name}")
                    cm_stats = analyze_confusion_matrix(results["y_test"], results["y_test_pred"])
                    nar = narrative_confusion_matrix(cm_stats, model_name=name)
                    if nar:
                        st.markdown(f"**Summary:** {nar}")
                    per = cm_stats.get("per_class", [])[:3]
                    stats_summary = "; ".join(f"{p.get('label','?')}: P={p.get('precision',0):.2f} R={p.get('recall',0):.2f}" for p in per) if per else ""
                    _bg_cm = {k: v for k, v in _bg.items() if k not in ("feature_names", "sample_size", "task_type")}
                    ctx = build_llm_context("confusion_matrix", stats_summary, model_name=name, model_family=_model_family, existing=nar or "", metrics=results.get("metrics"), feature_names=_feats, sample_size=_n_test, task_type=_task, **_bg_cm)
                    render_interpretation_with_llm_button(ctx, key=f"llm_cm_{name}", result_session_key=f"llm_result_cm_{name}", plot_type="confusion_matrix")
