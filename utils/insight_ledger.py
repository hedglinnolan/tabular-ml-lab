"""
Unified Insight Ledger — single source of truth for the analysis lifecycle.

One system, four views:
  1. Page coaching:         filtered entries relevant to current page
  2. Progress summary:      counts of detected/resolved/open
  3. Methodology audit:     chronological record of all decisions
  4. Publication narrative:  manuscript-ready prose grouped by workflow phase

Lifecycle: Detect → Recommend → Act → Narrate

Replaces:
  - eda_insights[] (storyline.add_insight)
  - feature_engineering_hints{} (session state dict)
  - coach_output (model_coach standalone object)
  - methodology_log (append-only list)
  - TRIPODTracker (manual checklist; now ml/tripod_ai.py)
  - eda_decision_hub{}

Usage:
    ledger = get_ledger()
    ledger.add(Insight(
        id="eda_skew_BMI",
        source_page="02_EDA",
        category="distribution",
        severity="warning",
        finding="BMI is heavily right-skewed (skewness=3.2)",
        implication="Linear models assume normality; skew may degrade performance",
        recommended_action="Apply log or Box-Cox transform",
        relevant_pages=["03_Feature_Engineering", "05_Preprocess"],
        affected_features=["BMI"],
    ))
    ledger.resolve(
        "eda_skew_BMI",
        resolved_by="Applied log1p transform",
        resolved_on_page="05_Preprocess",
        resolution_details={"method": "log1p", "columns": ["BMI"]},
    )
    narrative = ledger.to_manuscript_narrative()
"""
from dataclasses import dataclass, field
from typing import List, Optional, Literal, Dict, Any, Tuple
from datetime import datetime
import re


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SEVERITY_ORDER = {"blocker": 0, "warning": 1, "info": 2, "opportunity": 3}

# ---------------------------------------------------------------------------
# Model families — used for model_scope on insights
# ---------------------------------------------------------------------------

MODEL_FAMILY_LINEAR = "linear"       # ridge, lasso, elasticnet, logreg, glm, huber
MODEL_FAMILY_TREE = "tree"           # rf, extratrees, histgb, xgb, lgbm
MODEL_FAMILY_NEURAL = "neural"       # nn (PyTorch MLP)
MODEL_FAMILY_DISTANCE = "distance"   # knn_reg, knn_clf
MODEL_FAMILY_MARGIN = "margin"       # svm (SVR/SVC)
MODEL_FAMILY_PROBABILISTIC = "prob"  # naive_bayes, lda

MODEL_FAMILIES = (
    MODEL_FAMILY_LINEAR, MODEL_FAMILY_TREE, MODEL_FAMILY_NEURAL,
    MODEL_FAMILY_DISTANCE, MODEL_FAMILY_MARGIN, MODEL_FAMILY_PROBABILISTIC,
)

# Producers have historically used display-group vocabulary ('Trees',
# 'Boosting', 'Neural Net'); normalize everything to the canonical family
# names above so scoped rendering/filtering can never silently drop insights.
FAMILY_ALIASES = {
    "trees": MODEL_FAMILY_TREE,
    "boosting": MODEL_FAMILY_TREE,
    "neural net": MODEL_FAMILY_NEURAL,
    "neural_net": MODEL_FAMILY_NEURAL,
    "probabilistic": MODEL_FAMILY_PROBABILISTIC,
    "distance-based": MODEL_FAMILY_DISTANCE,
}

# Map individual model keys → family
MODEL_TO_FAMILY = {
    "ridge": MODEL_FAMILY_LINEAR, "lasso": MODEL_FAMILY_LINEAR,
    "elasticnet": MODEL_FAMILY_LINEAR, "logreg": MODEL_FAMILY_LINEAR,
    "glm": MODEL_FAMILY_LINEAR, "huber": MODEL_FAMILY_LINEAR,
    "rf": MODEL_FAMILY_TREE, "extratrees_reg": MODEL_FAMILY_TREE,
    "extratrees_clf": MODEL_FAMILY_TREE, "histgb_reg": MODEL_FAMILY_TREE,
    "histgb_clf": MODEL_FAMILY_TREE,
    "nn": MODEL_FAMILY_NEURAL,
    "knn_reg": MODEL_FAMILY_DISTANCE, "knn_clf": MODEL_FAMILY_DISTANCE,
    "svr": MODEL_FAMILY_MARGIN, "svc": MODEL_FAMILY_MARGIN,
    "naive_bayes": MODEL_FAMILY_PROBABILISTIC, "lda": MODEL_FAMILY_PROBABILISTIC,
    "gaussian_nb": MODEL_FAMILY_PROBABILISTIC,
    "xgb_reg": MODEL_FAMILY_TREE, "xgb_clf": MODEL_FAMILY_TREE,
    "lgbm_reg": MODEL_FAMILY_TREE, "lgbm_clf": MODEL_FAMILY_TREE,
}

# Human-readable model names for reports and narrative.
#
# **DERIVED FROM `ml.model_registry`, not maintained beside it (`GUIDED-124`).**
# These were two hand-written tables and they had drifted on TWELVE models:
# `histgb_clf` was "Histogram Gradient Boosting (Classifier)" here and
# "(Classification)" in the registry, `svr` was "Support Vector Regressor" and
# "Support Vector Regression", `lasso` was "LASSO" and "Lasso Regression".
#
# It surfaced as a manuscript defect. `ml/manuscript_validator.py` checks that
# the model named in the Model Development section is the model named in Model
# Evaluation, and it resolves names through this table while Guided's shelf
# used the registry's — so a check built to catch one section asserting what
# another does not support failed for a reason that was about neither.
#
# `ROADMAP.md` "One core, no forks": neither door may hold a private copy of a
# rule, a default, or a NAME. The registry is what the user picks from, so the
# registry is the source; this reads it and adds only the aliases it does not
# have.
def _display_names() -> dict:
    """The registry's names, plus aliases for keys it does not carry.

    Falls back to the previous hand-written table if the registry cannot be
    imported — this module is loaded by Streamlit pages at import time, and a
    display-name lookup is not worth taking a page down for.
    """
    aliases = {
        # Not model keys in the registry; kept because callers pass them.
        "naive_bayes": "Naïve Bayes",
        "logistic": "Logistic Regression",
        "xgb": "XGBoost (Gradient Boosting)",
        "lgbm": "LightGBM",
        "svm": "Support Vector Machine",
        "knn": "K-Nearest Neighbors",
        "dt": "Decision Tree",
    }
    try:
        from ml.model_registry import get_registry
        names = {key: spec.name for key, spec in get_registry().items()}
    except Exception:                                       # pragma: no cover
        names = {}
    return {**aliases, **names}


MODEL_DISPLAY_NAMES = _display_names()


def model_display_name(key: str) -> str:
    """Human-readable name for a model key. Falls back to UPPER if unknown."""
    return MODEL_DISPLAY_NAMES.get(key.lower(), key.upper())


# ONE NAMING RULE FOR SELECTION METHODS (`DRIVE-075` / D9-10). `lasso` is both a
# model key and a feature-selection method, so a list written from raw keys —
# "Selected 6 features using lasso, rfe" — came out of the manuscript cleaner as
# *"Lasso Regression, rfe"*: one member renamed to a MODEL's display name, the
# other left as an internal key, in one sentence. Producers name selection
# methods from here, and `_clean_for_manuscript` leaves these labels alone.
FEATURE_SELECTION_METHOD_LABELS = {
    "lasso": "LASSO",
    "rfe": "RFE-CV",
    "rfe-cv": "RFE-CV",
    "rfecv": "RFE-CV",
    "univariate": "univariate screening",
    "f_regression": "univariate screening",
    "mutual_info": "mutual information screening",
    "stability": "stability selection",
    "stability_selection": "stability selection",
}


def feature_selection_method_label(method: str) -> str:
    """Render a feature-selection method with its manuscript-friendly name."""
    key = str(method or "").strip().lower()
    return FEATURE_SELECTION_METHOD_LABELS.get(key, str(method or "").strip())


# Human-readable family names for coaching UI
FAMILY_DISPLAY_NAMES = {
    MODEL_FAMILY_LINEAR: "Linear Models",
    MODEL_FAMILY_TREE: "Tree-Based Models",
    MODEL_FAMILY_NEURAL: "Neural Networks",
    MODEL_FAMILY_DISTANCE: "Distance-Based Models",
    MODEL_FAMILY_MARGIN: "Margin-Based Models",
    MODEL_FAMILY_PROBABILISTIC: "Probabilistic Models",
}

# Which families are affected by common data issues?
# Empty list = applies to all families
ISSUE_MODEL_RELEVANCE = {
    "skewness": [MODEL_FAMILY_LINEAR, MODEL_FAMILY_NEURAL, MODEL_FAMILY_DISTANCE],
    "outliers": [MODEL_FAMILY_LINEAR, MODEL_FAMILY_NEURAL, MODEL_FAMILY_DISTANCE],
    "collinearity": [MODEL_FAMILY_LINEAR],
    "missing_data": [],       # all models affected
    "class_imbalance": [],    # all models affected
    "high_dimensionality": [MODEL_FAMILY_LINEAR, MODEL_FAMILY_DISTANCE, MODEL_FAMILY_MARGIN],
    "low_sample_size": [MODEL_FAMILY_NEURAL],  # most affected
    "non_normality": [MODEL_FAMILY_LINEAR, MODEL_FAMILY_PROBABILISTIC],
    "feature_scale": [MODEL_FAMILY_LINEAR, MODEL_FAMILY_NEURAL, MODEL_FAMILY_DISTANCE, MODEL_FAMILY_MARGIN],
}


# ---------------------------------------------------------------------------
# Resolution Details Schema — structured provenance for report generation
# ---------------------------------------------------------------------------
# Every resolution_details dict should include these standard fields when
# applicable. The narrative renderer uses these to produce publication prose.
# Freeform keys are still allowed for backward compat.

RESOLUTION_SCHEMA_FIELDS = {
    # What action was taken
    "action_type": "str — e.g., imputation, scaling, outlier_treatment, transform, feature_selection, encoding, training",
    "method": "str — specific technique: median, log1p, yeo_johnson, percentile_clip, standard, robust, onehot, etc.",
    "params": "dict — method-specific parameters: {lower: 4, upper: 96}, {alpha: 0.01}, {n_components: 5}",
    # What it was applied to
    "scope": "str — pipeline scope: 'all models', 'Ridge pipeline', 'Ridge, MLP pipelines'",
    "columns_affected": "list[str] — which columns/features were affected",
    "n_columns_affected": "int — count when listing all columns is unwieldy",
    # What happened as a result
    "result": "dict — outcome metrics: {rows_clipped: 47, pct_affected: '6.1%'}, {n_features_selected: 12}",
    # Context
    "models_trained": "list[str] — which models this applies to (for per-model pipeline provenance)",
    "triggered_by": "str — insight ID that prompted this action",
}


def format_resolution_detail(detail: Dict[str, Any], model_scope: Optional[List[str]] = None) -> str:
    """Render a resolution_details dict into publication-quality prose.

    Handles both structured (schema-conformant) and legacy (freeform) dicts.

    Examples:
        {"action_type": "outlier_treatment", "method": "percentile_clip",
         "params": {"lower": 4, "upper": 96}, "scope": "Ridge pipeline",
         "columns_affected": ["BMI", "Insulin"], "result": {"rows_clipped": 47}}
        → "Outliers were treated via percentile clipping (4th–96th percentile)
           on BMI and Insulin in the Ridge pipeline (47 rows clipped)."
    """
    if not detail:
        return ""

    action_type = detail.get("action_type", "")
    method = detail.get("method", "")
    params = detail.get("params", {})
    scope = detail.get("scope", "")
    columns = detail.get("columns_affected", [])
    n_cols = detail.get("n_columns_affected", len(columns) if columns else 0)
    result = detail.get("result", {})

    # --- Structured rendering by action_type ---
    if action_type:
        parts = []

        # Method description with params (pass full detail for templates that need top-level keys)
        method_str = _format_method(action_type, method, params, full_detail=detail)
        if method_str:
            parts.append(method_str)

        # Columns
        if columns and len(columns) <= 5:
            parts.append(f"on {_join_list(columns)}")
        elif n_cols:
            parts.append(f"on {n_cols} features")

        # Scope
        if scope and scope != "all models":
            parts.append(f"in the {scope}")

        # Result
        result_str = _format_result(result)
        if result_str:
            parts.append(f"({result_str})")

        # Per-model detail (from model-scoped resolution tracking)
        per_model = detail.get("per_model", {})
        if per_model and len(per_model) > 1:
            unique_vals = set(str(v) for v in per_model.values())
            if len(unique_vals) == 1:
                # All models got the same treatment — no need to list each
                pass
            else:
                # Different models got different treatment — list each
                per_model_parts = [f"{mk.upper()}: {v}" for mk, v in per_model.items()]
                parts.append(f"({'; '.join(per_model_parts)})")

        # Model scope
        if model_scope:
            scope_names = [FAMILY_DISPLAY_NAMES.get(f, f) for f in model_scope]
            parts.append(f"[applicable to {_join_list(scope_names)}]")

        return " ".join(parts)

    # --- Legacy fallback: format freeform dict as key=value ---
    legacy_parts = []
    for k, v in detail.items():
        if k in ("finding", "category", "handled_by"):
            continue  # skip meta fields
        if isinstance(v, list) and v:
            legacy_parts.append(f"{k}: {', '.join(str(x) for x in v[:8])}")
        elif isinstance(v, dict) and v:
            inner = ", ".join(f"{ik}={iv}" for ik, iv in list(v.items())[:5])
            legacy_parts.append(f"{k}: {inner}")
        elif v is not None and v != "":
            legacy_parts.append(f"{k}: {v}")
    return "; ".join(legacy_parts) if legacy_parts else ""


def _format_method(action_type: str, method: str, params: Dict, full_detail: Optional[Dict] = None) -> str:
    """Format a method + params into readable prose.

    Args:
        action_type: The type of action (e.g., "outlier_treatment")
        method: The specific method (e.g., "percentile_clip")
        params: The params sub-dict (method-specific parameters)
        full_detail: The complete resolution_details dict — used by templates
            that need top-level keys like models_trained, result, etc.
    """
    # Merge params with full_detail for template access — params takes precedence
    merged = dict(full_detail or {})
    merged.update(params)

    # Specific formatting by action type
    templates = {
        ("outlier_treatment", "percentile_clip"): lambda p: (
            f"Outliers were treated via percentile clipping "
            f"({p.get('lower', '?')}th–{p.get('upper', '?')}th percentile)"
        ),
        ("outlier_treatment", "iqr"): lambda p: (
            f"Outliers were capped using the IQR method "
            f"(multiplier: {p.get('multiplier', p.get('iqr_multiplier', 1.5))})"
        ),
        ("outlier_treatment", "zscore"): lambda p: (
            f"Outliers were removed using z-score threshold "
            f"(|z| > {p.get('threshold', 3)})"
        ),
        ("imputation", "median"): lambda _: "Missing values were imputed with column medians",
        ("imputation", "mean"): lambda _: "Missing values were imputed with column means",
        ("imputation", "knn"): lambda p: (
            f"Missing values were imputed using k-nearest neighbors "
            f"(k={p.get('n_neighbors', p.get('k', 5))})"
        ),
        ("imputation", "most_frequent"): lambda _: "Missing categorical values were imputed with mode",
        ("scaling", "standard"): lambda _: "Features were standardized (zero mean, unit variance)",
        ("scaling", "robust"): lambda _: "Features were scaled using robust scaling (median/IQR)",
        ("transform", "log1p"): lambda _: "Log(1+x) transform was applied",
        ("transform", "yeo_johnson"): lambda _: "Yeo-Johnson power transform was applied",
        ("transform", "box_cox"): lambda _: "Box-Cox power transform was applied",
        ("encoding", "onehot"): lambda _: "Categorical features were one-hot encoded",
        ("encoding", "ordinal"): lambda _: "Categorical features were ordinal encoded",
        ("feature_selection", "consensus"): lambda p: (
            f"Features were selected by consensus across methods "
            f"(threshold: {p.get('threshold', '?')})"
        ),
        ("feature_selection", "manual"): lambda _: "Features were manually selected",
        ("dimensionality_reduction", "pca"): lambda p: (
            f"PCA was applied (n_components={p.get('n_components', '?')})"
        ),
        # One pipeline for every model is the no-models-selected path, and
        # calling it "per-model" contradicted the sibling clause rendered beside
        # it in the same exported Methods paragraph.
        ("preprocessing", "per_model_pipeline"): lambda p: (
            f"Per-model preprocessing pipelines were configured for "
            f"{len(p.get('models_trained', []))} model(s)"
            if len(p.get("models_trained") or []) > 1
            else "One shared preprocessing pipeline was configured"
        ),
        ("training", "model_comparison"): lambda p: (
            f"{len(p.get('models_trained', []))} models were trained and compared"
            + (f"; best: {p['result']['best_model'].upper()}" if p.get("result", {}).get("best_model") else "")
            if p.get("models_trained") else "Models were trained"
        ),
        ("acknowledgment", "accepted_risk"): lambda _: (
            "Acknowledged and accepted as a study limitation"
        ),
        ("data_setup", None): lambda _: "Dataset configured for analysis",
        ("data_cleaning", None): lambda _: "Data cleaning operations applied",
        ("test_lockbox", None): lambda p: (
            f"The held-out test fraction ({p.get('fraction', 0):.0%}, n={p.get('n_test', '?')}) "
            f"was frozen at data upload, before any feature engineering or selection "
            f"(seed {p.get('seed', '?')})"
        ),
        ("target_transform", None): lambda p: (
            f"The target variable was transformed ({p.get('method', 'power transform')}) "
            f"before model fitting"
        ),
    }

    key = (action_type, method)
    if key in templates:
        return templates[key](merged)

    # Try action_type with None method (for data_setup, data_cleaning, etc.)
    key_none = (action_type, None)
    if key_none in templates:
        return templates[key_none](merged)

    # Generic fallback
    if method and method != "none":
        param_str = ""
        if params:
            param_str = " (" + ", ".join(f"{k}={v}" for k, v in params.items()) + ")"
        action_label = action_type.replace("_", " ") if action_type else "Processing"
        return f"{action_label.capitalize()} via {method}{param_str}"

    if action_type:
        return action_type.replace("_", " ").capitalize()

    return ""


def _format_result(result: Dict) -> str:
    """Format result dict into a parenthetical summary."""
    if not result:
        return ""
    parts = []
    for k, v in result.items():
        label = k.replace("_", " ")
        if isinstance(v, float):
            parts.append(f"{label}: {v:.1%}" if v < 1 else f"{label}: {v:.2f}")
        else:
            parts.append(f"{label}: {v}")
    return "; ".join(parts)


def _join_list(items: list, conjunction: str = "and") -> str:
    """Join list items with Oxford comma."""
    if len(items) == 0:
        return ""
    if len(items) == 1:
        return str(items[0])
    if len(items) == 2:
        return f"{items[0]} {conjunction} {items[1]}"
    return ", ".join(str(i) for i in items[:-1]) + f", {conjunction} {items[-1]}"


def _clean_for_manuscript(text: str) -> str:
    """Clean coaching annotations and model keys from text for manuscript.
    
    Removes:
    - Parenthetical coaching annotations like "(optional for tree models)"
    - Bracket annotations like "[warning]"
    - Internal model keys (replaced with human names)
    
    Returns cleaned text suitable for publication.
    """
    import re
    
    # Strip parenthetical coaching annotations
    # Match parentheses that contain coaching keywords
    coaching_patterns = [
        r'\s*\(optional[^)]*\)',
        r'\s*\(recommended[^)]*\)',
        r'\s*\(suggested[^)]*\)',
        r'\s*\(warning[^)]*\)',
        r'\s*\(note[^)]*\)',
    ]
    for pattern in coaching_patterns:
        text = re.sub(pattern, '', text, flags=re.IGNORECASE)
    
    # Strip bracket annotations like "[warning]", "[info]"
    text = re.sub(r'\s*\[[a-z]+\]', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\s*\[applicable to [^\]]+\]', '', text, flags=re.IGNORECASE)

    # Remove coaching/diagnostic stock phrases that do not belong in manuscript prose.
    text = re.sub(r'(?i)\bpositive signal\b\s*[-:]*\s*', '', text)
    text = re.sub(r'(?i)\bno action needed\b\.?', '', text)
    text = re.sub(r'(?i)\bdataset characteristics favorable to the analysis\b\s*[:\-]*\s*', '', text)
    text = re.sub(r'(?i)\bfavorable (?:for|to) analysis\b\.?', '', text)
    
    # A SELECTION-METHOD LABEL IS ALREADY MANUSCRIPT REGISTER (`DRIVE-075`).
    # `lasso` is a model key too, so the pass below rewrote the method "LASSO"
    # into the model name "Lasso Regression" and left "rfe" — which is not a
    # model key — raw beside it. The labels are held out of that pass and put
    # back afterwards, so a method list is named by one rule end to end.
    _protected = {}
    for _idx, _label in enumerate(sorted(set(FEATURE_SELECTION_METHOD_LABELS.values()),
                                         key=len, reverse=True)):
        _token = f"\x00fsm{_idx}\x00"
        _pattern = rf'(?<![\w-]){re.escape(_label)}(?![\w-])'
        if re.search(_pattern, text):
            text = re.sub(_pattern, _token, text)
            _protected[_token] = _label

    # Replace internal model keys with manuscript-friendly names regardless of case,
    # but do not duplicate text that is already part of the display name.
    for key in sorted(MODEL_DISPLAY_NAMES.keys(), key=len, reverse=True):
        display = model_display_name(key)
        display_remainder = display[len(key):] if display.lower().startswith(key.lower()) else ""

        def _replace_model_key(match: re.Match[str]) -> str:
            after = text[match.end():]
            if display_remainder and after.lower().startswith(display_remainder.lower()):
                return match.group(0)
            # Already qualified in the text's own words: "GLM (OLS)", the name
            # Train & Compare gives the regression GLM, must not become
            # "GLM (OLS/Logistic) (OLS)".
            if display_remainder.startswith(" (") and after.startswith(" ("):
                return match.group(0)
            return display

        text = re.sub(
            rf'\b{re.escape(key)}\b',
            _replace_model_key,
            text,
            flags=re.IGNORECASE,
        )
    
    for _token, _label in _protected.items():
        text = text.replace(_token, _label)

    # Clean up multiple spaces
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'\.\.+', '.', text)
    text = re.sub(r'\s+\.', '.', text)

    return text.strip()


def _strip_terminal_sentence_punctuation(text: str) -> str:
    """Normalize sentence fragments before reassembling narrative prose."""
    return re.sub(r'[\s\.\-–—:;]+$', '', (text or "").strip())


def name_empty_slots(text: str) -> str:
    """Mark the gap an empty interpolation slot leaves in a recorded action.

    `f"Ran {', '.join(analyses_run)} on {n} models"` with nothing to join
    renders as *"Ran  on 3 models"* — an action with no subject, which shipped
    as a coach card and as a TRIPOD annotation on a run where every analysis
    had failed. The name cannot be recovered at render time, so the gap is
    STATED rather than closed up: a reader must be able to see that something
    is missing instead of reading a complete sentence.
    """
    if not text:
        return ""
    # Only an interior run of spaces after a non-terminal character: a double
    # space following '.' or ',' is typography, not a missing argument.
    return re.sub(r'(?<=[^\s.!?;:,])[ \t]{2,}(?=\S)', ' (not recorded) ',
                  str(text).strip())


def resolution_text(insight: "Insight") -> str:
    """What to print after a finding's arrow, or "" when there is nothing.

    A "resolution" that restates the finding word for word is not a
    resolution. The bridge record `log_methodology` writes sets
    `resolved_by = finding` by construction, so every surface that renders
    `finding → resolved_by` printed the same sentence twice — on the drive,
    *"✅ ~~Ran  on 3 models~~ → Ran  on 3 models"*. The record keeps both
    fields (the audit trail is unchanged); only the rendering declines to
    echo.
    """
    finding = name_empty_slots(getattr(insight, "finding", "") or "")
    resolved_by = name_empty_slots(getattr(insight, "resolved_by", "") or "")
    if not resolved_by:
        return ""
    if _strip_terminal_sentence_punctuation(resolved_by).casefold() == \
            _strip_terminal_sentence_punctuation(finding).casefold():
        return ""
    return resolved_by


def models_to_families(model_keys: List[str]) -> List[str]:
    """Convert a list of model keys to unique family names."""
    return list(dict.fromkeys(
        MODEL_TO_FAMILY.get(k, MODEL_FAMILY_LINEAR) for k in model_keys
    ))


def families_display(families: List[str]) -> str:
    """Human-readable string of family names."""
    return ", ".join(FAMILY_DISPLAY_NAMES.get(f, f) for f in families)


CATEGORIES = (
    "data_quality",    # missing data, duplicates, implausible values
    "distribution",    # skewness, outliers, target shape
    "relationship",    # correlations, interactions, leakage
    "topology",        # PCA structure, UMAP clusters, persistence features
    "sufficiency",     # sample size, events per variable
    "methodology",     # split strategy, model assumptions, preprocessing choices
    "model_selection", # model recommendations, training observations
    "explainability",  # SHAP findings, feature importance, calibration
    "sensitivity",     # seed stability, feature dropout robustness
    "validation",      # statistical test results, hypothesis testing
)

SEVERITIES = ("blocker", "warning", "info", "opportunity")

#: The categories that are findings about the data itself, as opposed to the
#: study design, the method or the models' results.
DATA_FINDING_CATEGORIES = ("data_quality", "distribution", "relationship", "sufficiency")


def _join_finding(finding: str, implication: str) -> str:
    """A finding and its implication in one line, without a ".:" between them."""
    finding = str(finding or "").strip()
    implication = str(implication or "").strip()
    if not implication:
        return finding
    if finding.endswith((".", "!", "?")):
        return f"{finding} {implication}"
    return f"{finding}: {implication}"

# Page identifiers used throughout the app
PAGES = (
    "01_Upload_and_Audit",
    "02_EDA",
    "03_Feature_Engineering",
    "04_Feature_Selection",
    "05_Preprocess",
    "06_Train_and_Compare",
    "07_Explainability",
    "08_Sensitivity_Analysis",
    "09_Hypothesis_Testing",
    "10_Report_Export",
)

# Workflow phase grouping for narrative generation
WORKFLOW_PHASES = {
    "Data Preparation": ["01_Upload_and_Audit", "02_EDA"],
    "Feature Engineering & Selection": ["03_Feature_Engineering", "04_Feature_Selection"],
    "Preprocessing": ["05_Preprocess"],
    "Model Training & Evaluation": ["06_Train_and_Compare"],
    "Interpretation & Validation": ["07_Explainability", "08_Sensitivity_Analysis", "09_Hypothesis_Testing"],
}

# TRIPOD+AI declarations: category → checklist keys (`ml/tripod_ai.py`).
# A declaration is a hint carried on the entry (and in saved sessions); it
# certifies nothing on its own. See TRIPOD_EVIDENCE below.
TRIPOD_CATEGORY_MAP = {
    "data_quality": ["missing_data"],
    "explainability": ["full_model"],
}


# ---------------------------------------------------------------------------
# TRIPOD+AI evidence — a tick must come from the record it certifies
# ---------------------------------------------------------------------------
#
# `DRIVE-074` / D9-04. A CATEGORY IS A PAGE BUCKET, NOT EVIDENCE. Every
# `data_quality` entry claimed the missing-data item, so a target dtype recode,
# which left every blank exactly where it found it, certified a missing-data
# section it does not describe; and one `explainability` line ticked both the
# full-model item and the overall interpretation, neither of which a
# permutation-importance run performs.
#
# The move to TRIPOD+AI finished that repair. The checklist now reads each item
# from the record that holds its content (`ml.tripod_ai.EVIDENCE`), and the
# decision log certifies an item ONLY through a predicate over the entry's own
# record, in both directions: an entry whose category names the key still has
# to carry the evidence, and an entry that carries the evidence certifies the
# key whatever its category. The bucket rules this replaced were wrong:
# `methodology` (which every EDA and preprocessing log entry is) ticked model
# building and the performance measures; `validation` (a t-test between
# outcome groups) ticked the performance measures; `sensitivity` (seed
# stability) ticked confidence intervals; `relationship` (a dropped correlated
# column) ticked predictor handling; `sufficiency` ticked "explain how the
# study size was arrived at"; and any declared key (the test-set seal at
# upload declared the data-source item) ticked whatever it named.

_MISSING_DATA_DETAIL_KEYS = (
    "imputation", "numeric_imputation", "categorical_imputation",
    "missing_strategy", "missing_data_strategy",
)
_NOT_A_STRATEGY = {"", "none", "no", "false", "nan", "null"}
_MISSING_DATA_TEXT = re.compile(
    r"\bimput|\bcomplete[- ]case|\bmissing (?:data|values)\s+(?:were|was)\b"
    r"|\bdropped\b[^.]{0,40}\bmissing\b",
    re.IGNORECASE,
)
#: TRIPOD+AI 22 is the model itself — all coefficients and the intercept, enough
#: to score one individual. An importance ranking describes a fitted model; it does
#: not reproduce it. These are the keys a producer that really does present one
#: would write.
_FULL_MODEL_DETAIL_KEYS = (
    "coefficients", "model_equation", "full_model", "model_card",
    "model_specification",
)


def _names_a_strategy(value: Any) -> bool:
    return str(value or "").strip().lower() not in _NOT_A_STRATEGY


def _certifies_missing_data(insight: "Insight") -> bool:
    """TRIPOD+AI 11 — what happened to the MISSING VALUES, stated by this entry."""
    details = insight.resolution_details or {}
    if any(_names_a_strategy(details.get(key)) for key in _MISSING_DATA_DETAIL_KEYS):
        return True
    per_model = details.get("per_model_config")
    if isinstance(per_model, dict):
        for config in per_model.values():
            if isinstance(config, dict) and _names_a_strategy(config.get("imputation")):
                return True
    if details.get("rows_dropped_missing") or details.get("n_rows_dropped_missing"):
        return True
    return bool(_MISSING_DATA_TEXT.search(" ".join(
        str(part or "") for part in
        (insight.finding, insight.resolved_by, insight.recommended_action)
    )))


def _certifies_full_model(insight: "Insight") -> bool:
    """TRIPOD+AI 22 — the model presented completely enough to predict with."""
    details = insight.resolution_details or {}
    return any(details.get(key) for key in _FULL_MODEL_DETAIL_KEYS)


#: The overall interpretation (TRIPOD+AI 25) is not here: it is the
#: researcher's, and the checklist marks it so (`ml.tripod_ai`).
TRIPOD_EVIDENCE = {
    "missing_data": _certifies_missing_data,
    "full_model": _certifies_full_model,
}


def tripod_keys_certified(insight: "Insight") -> List[str]:
    """The TRIPOD+AI items this entry's own record can certify, in item order."""
    from ml.tripod_ai import TRIPOD_ITEMS

    return [item["auto_key"] for item in TRIPOD_ITEMS
            if item["auto_key"] in TRIPOD_EVIDENCE
            and TRIPOD_EVIDENCE[item["auto_key"]](insight)]


# ---------------------------------------------------------------------------
# Insight dataclass
# ---------------------------------------------------------------------------

@dataclass
class Insight:
    """A single lifecycle entry: observation → recommendation → resolution.

    Attributes:
        id: Deterministic unique key.
            Convention: {source_page_short}_{category_short}_{detail}
            e.g. "eda_skew_BMI", "preprocess_impute_age", "train_overfit_RF"
        source_page: Page that created this, e.g. "02_EDA"
        category: One of CATEGORIES
        severity: One of SEVERITIES
        finding: What was observed (the fact)
        implication: What it means for the analysis
        recommended_action: What to do about it
        relevant_pages: Pages where this should surface as coaching
        affected_features: Columns this concerns
        tripod_keys: TRIPOD+AI keys this entry declares (a hint; see TRIPOD_EVIDENCE)
        model_scope: Which model families this insight applies to.
            Empty list = applies to ALL families (e.g., missing data).
            Non-empty = only relevant to listed families.
            Values from MODEL_FAMILIES: "linear", "tree", "neural", etc.
        auto_generated: True if system-detected, False if user-created

        Resolution fields (populated when user acts):
        resolved: Whether addressed
        resolved_by: Description of action taken
        resolved_on_page: Where the user acted
        resolved_at: ISO timestamp
        resolution_details: Structured metadata for report generation
            e.g. {"method": "knn", "k": 5, "columns": ["BMI", "Age"]}

        Timestamps:
        created_at: ISO timestamp of creation

        Extensibility:
        metadata: Arbitrary extra data (skew value, correlation coef, etc.)
    """
    id: str
    source_page: str
    category: str
    severity: str
    finding: str
    implication: str
    recommended_action: str = ""
    # Manuscript-register phrasing of this insight for the Discussion
    # (limitations/strengths). Coaching voice ("consider...", "a reviewer
    # would question...") addresses the ANALYST; a manuscript addresses the
    # REVIEWER and states facts about the study. When empty, the cleaned
    # `finding` is used as a fallback.
    manuscript_text: str = ""
    relevant_pages: List[str] = field(default_factory=list)
    affected_features: List[str] = field(default_factory=list)
    tripod_keys: List[str] = field(default_factory=list)
    model_scope: List[str] = field(default_factory=list)  # empty = all families
    auto_generated: bool = True
    # Theory Reference anchor key (e.g., "skewness", "collinearity")
    # If set, coaching UI will show an inline theory explanation.
    # If not set, the coaching UI will attempt to infer one from the insight content.
    theory_anchor: str = ""
    # Legacy field — kept for backward compat, mapped to relevant_pages[0]
    action_page: str = ""

    # Resolution
    resolved: bool = False
    resolved_by: str = ""
    resolved_on_page: str = ""
    resolved_at: Optional[str] = None
    resolution_details: Dict[str, Any] = field(default_factory=dict)

    # Acknowledgment (user reviewed and accepted without action)
    acknowledged: bool = False
    acknowledged_by: str = ""
    acknowledged_at: Optional[str] = None

    # Timestamps
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())

    # Extensibility
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        # Migrate legacy action_page to relevant_pages
        if self.action_page and self.action_page not in self.relevant_pages:
            self.relevant_pages.append(self.action_page)
        # Auto-populate tripod_keys from category if not provided
        if not self.tripod_keys and self.category in TRIPOD_CATEGORY_MAP:
            self.tripod_keys = list(TRIPOD_CATEGORY_MAP[self.category])
        # Normalize model_scope to the canonical family vocabulary so that
        # scoped rendering/filtering can match ('Boosting' → 'tree', etc.).
        if self.model_scope:
            self.model_scope = [
                FAMILY_ALIASES.get(str(f).strip().lower(), str(f).strip().lower())
                for f in self.model_scope
            ]

    def to_dict(self) -> Dict[str, Any]:
        """Serialize for session state / JSON export.

        The field list is enumerated rather than derived so the mutable
        containers are copied on the way out. That hand-written list is also
        how `manuscript_text` went missing for a release: it is a declared
        field, `from_dict` would have restored it, and nothing wrote it — so
        every save/restore quietly returned the Discussion to coaching voice.
        `test_to_dict_covers_every_declared_field` now fails if the list and
        the dataclass ever diverge again.
        """
        return {
            "id": self.id,
            "source_page": self.source_page,
            "category": self.category,
            "severity": self.severity,
            "finding": self.finding,
            "implication": self.implication,
            "recommended_action": self.recommended_action,
            "manuscript_text": self.manuscript_text,
            "relevant_pages": list(self.relevant_pages),
            "affected_features": list(self.affected_features),
            "tripod_keys": list(self.tripod_keys),
            "model_scope": list(self.model_scope),
            "auto_generated": self.auto_generated,
            "theory_anchor": self.theory_anchor,
            "action_page": self.action_page,
            "resolved": self.resolved,
            "resolved_by": self.resolved_by,
            "resolved_on_page": self.resolved_on_page,
            "resolved_at": self.resolved_at,
            "resolution_details": dict(self.resolution_details),
            "acknowledged": self.acknowledged,
            "acknowledged_by": self.acknowledged_by,
            "acknowledged_at": self.acknowledged_at,
            "created_at": self.created_at,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Insight":
        """Deserialize from dict, ignoring unknown keys."""
        valid_keys = set(cls.__dataclass_fields__.keys())
        filtered = {k: v for k, v in d.items() if k in valid_keys}
        return cls(**filtered)


# ---------------------------------------------------------------------------
# InsightLedger
# ---------------------------------------------------------------------------

class InsightLedger:
    """Central registry for the full analysis lifecycle.

    Stored in st.session_state['insight_ledger'].
    All pages read/write through get_ledger() helper.
    """

    def __init__(self):
        self._insights: List[Insight] = []

    # == Core operations ====================================================

    def add(self, insight: Insight) -> bool:
        """Add insight if not duplicate (by id). Returns True if added."""
        if any(i.id == insight.id for i in self._insights):
            return False
        self._insights.append(insight)
        return True

    def upsert(self, insight: Insight) -> bool:
        """Add or update insight by id. Returns True if newly added.

        Preserves existing non-default content fields when the new insight
        doesn't specify them (e.g., affected_features, model_scope, metadata).
        Always preserves resolution state if already resolved.
        """
        for idx, existing in enumerate(self._insights):
            if existing.id == insight.id:
                # Preserve resolution state if already resolved
                if existing.resolved and not insight.resolved:
                    insight.resolved = existing.resolved
                    insight.resolved_by = existing.resolved_by
                    insight.resolved_on_page = existing.resolved_on_page
                    insight.resolved_at = existing.resolved_at
                    insight.resolution_details = existing.resolution_details
                # Preserve non-empty content fields when new value is default/empty
                if not insight.affected_features and existing.affected_features:
                    insight.affected_features = existing.affected_features
                if not insight.model_scope and existing.model_scope:
                    insight.model_scope = existing.model_scope
                if not insight.metadata and existing.metadata:
                    insight.metadata = existing.metadata
                if not insight.tripod_keys and existing.tripod_keys:
                    insight.tripod_keys = existing.tripod_keys
                if not insight.relevant_pages and existing.relevant_pages:
                    insight.relevant_pages = existing.relevant_pages
                self._insights[idx] = insight
                return False
        self._insights.append(insight)
        return True

    def resolve(
        self,
        insight_id: str,
        resolved_by: str,
        resolved_on_page: str,
        resolution_details: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """Mark an insight as resolved with structured details.

        Args:
            insight_id: The insight to resolve
            resolved_by: Human-readable description of what was done
            resolved_on_page: Page where the action was taken
            resolution_details: Structured metadata for report generation
                e.g. {"method": "knn", "k": 5, "columns": ["BMI"]}

        Returns True if found and resolved.
        """
        for i in self._insights:
            if i.id == insight_id:
                i.resolved = True
                i.resolved_by = resolved_by
                i.resolved_on_page = resolved_on_page
                i.resolved_at = datetime.now().isoformat()
                if resolution_details:
                    i.resolution_details = resolution_details
                return True
        import logging
        logging.getLogger(__name__).warning(
            f"InsightLedger.resolve: insight_id='{insight_id}' not found. "
            f"Check for typos in the resolution wiring."
        )
        return False

    def acknowledge(
        self,
        insight_id: str,
        acknowledged_by: str,
    ) -> bool:
        """Mark an insight as acknowledged (reviewed and accepted without action).

        Acknowledged insights represent deliberate choices: the user saw the
        observation, considered it, and proceeded without modification. This is
        distinct from unresolved (never seen) and resolved (action taken).

        Returns True if found and acknowledged.
        """
        for i in self._insights:
            if i.id == insight_id:
                if not i.resolved:  # Don't downgrade a resolution to acknowledgment
                    i.acknowledged = True
                    i.acknowledged_by = acknowledged_by
                    i.acknowledged_at = datetime.now().isoformat()
                return True
        return False

    def auto_acknowledge_gate(
        self,
        gate_name: str,
        source_pages: Optional[List[str]] = None,
    ) -> int:
        """Auto-acknowledge unresolved insights at a workflow gate.

        Called when the user proceeds past a major workflow stage (e.g.,
        building preprocessing pipelines, starting training). Insights that
        were created but neither resolved nor acknowledged are marked as
        acknowledged — the user implicitly accepted them by proceeding.

        Args:
            gate_name: Human-readable gate description (e.g., "Proceeded to preprocessing")
            source_pages: If provided, only acknowledge insights from these source pages.
                         If None, acknowledges all unresolved insights.

        Returns:
            Number of insights acknowledged.
        """
        count = 0
        for i in self._insights:
            if i.resolved or i.acknowledged:
                continue
            if i.severity == "blocker":
                # Blockers are conditions a reviewer would reject outright.
                # Passing a workflow gate is not evidence the user reviewed
                # and accepted them — bulk-acknowledging would fabricate
                # "accepted risk" provenance for the worst findings.
                continue
            if source_pages and i.source_page not in source_pages:
                continue
            i.acknowledged = True
            i.acknowledged_by = gate_name
            i.acknowledged_at = datetime.now().isoformat()
            count += 1
        return count

    def rollback_resolutions(self, resolved_on_pages: set) -> int:
        """Un-resolve auto-generated insights whose resolving action was just
        invalidated (its page's results were cleared by a downstream reset).

        Keeps the finding itself — the observation may still hold — but drops
        the resolution claim, because the manuscript would otherwise assert
        actions (target transform, imputation config, training) that no longer
        exist for the current analysis.
        """
        count = 0
        for i in self._insights:
            if i.resolved and i.auto_generated and i.resolved_on_page in resolved_on_pages:
                i.resolved = False
                i.resolved_by = ""
                i.resolved_on_page = ""
                i.resolved_at = None
                i.resolution_details = {}
                count += 1
        return count

    def prune_auto_generated(self, source_pages: set) -> int:
        """Drop auto-generated insights from the given source pages entirely.

        Used when the analysis those insights describe has been invalidated
        (e.g. EDA findings after a target change) — the producer page re-detects
        fresh insights on its next visit. Absent is better than false.
        """
        before = len(self._insights)
        self._insights = [
            i for i in self._insights
            if not (i.auto_generated and i.source_page in source_pages)
        ]
        return before - len(self._insights)

    def entries_from_pages(self, source_pages: set) -> List[Insight]:
        """Every insight produced by one of `source_pages`, in insertion order.

        The live objects, not copies: a cohort branch snapshot holds these and
        the pages that own them go on resolving and annotating them in place
        while that branch is the active one. Round-tripping through
        `to_dict()`/`from_dict()` instead would re-run `__post_init__` and
        refill an emptied `tripod_keys` from the category map, so the restored
        insight would not equal the archived one.
        """
        return [i for i in self._insights if i.source_page in source_pages]

    def prune_pages(self, source_pages: set) -> int:
        """Drop EVERY insight from these pages — hand-written ones included.

        `prune_auto_generated` deliberately spares what the researcher wrote,
        because an invalidated *result* does not invalidate a human note about
        it. A cohort switch is the other case: the note was written about one
        group of people, and it must travel with that group rather than stay on
        screen under the next group's heading. Leaving it would also duplicate
        it the moment the branch it belongs to is restored.
        """
        before = len(self._insights)
        self._insights = [i for i in self._insights
                          if i.source_page not in source_pages]
        return before - len(self._insights)

    def get_acknowledged(self) -> List[Insight]:
        """Return acknowledged-but-not-resolved insights."""
        return [i for i in self._insights if i.acknowledged and not i.resolved]

    def remove(self, insight_id: str) -> bool:
        """Remove an insight entirely. Returns True if found."""
        before = len(self._insights)
        self._insights = [i for i in self._insights if i.id != insight_id]
        return len(self._insights) < before

    def clear(self):
        """Remove all insights."""
        self._insights.clear()

    # == Queries ============================================================

    @property
    def insights(self) -> List[Insight]:
        """All insights, sorted by severity (blockers first)."""
        return sorted(
            self._insights,
            key=lambda i: SEVERITY_ORDER.get(i.severity, 99),
        )

    def get(self, insight_id: str) -> Optional[Insight]:
        """Get a specific insight by id."""
        for i in self._insights:
            if i.id == insight_id:
                return i
        return None

    def get_unresolved(
        self,
        severity: Optional[str] = None,
        category: Optional[str] = None,
        page: Optional[str] = None,
        source_page: Optional[str] = None,
        model_families: Optional[List[str]] = None,
    ) -> List[Insight]:
        """Get unresolved insights, optionally filtered.

        Args:
            page: Filter by relevant_pages (entries that should surface on this page)
            source_page: Filter by where the insight was created
            model_families: Filter to insights relevant to these model families.
                An insight matches if its model_scope is empty (applies to all)
                or intersects with the provided families.
        """
        results = [i for i in self._insights if not i.resolved]
        if severity:
            results = [i for i in results if i.severity == severity]
        if category:
            results = [i for i in results if i.category == category]
        if page:
            results = [
                i for i in results
                if page in i.relevant_pages or page == i.source_page
            ]
        if source_page:
            results = [i for i in results if i.source_page == source_page]
        if model_families:
            results = [
                i for i in results
                if not i.model_scope  # empty = all families
                or set(i.model_scope) & set(model_families)
            ]
        return sorted(results, key=lambda i: SEVERITY_ORDER.get(i.severity, 99))

    def get_resolved(
        self,
        page: Optional[str] = None,
        category: Optional[str] = None,
    ) -> List[Insight]:
        """Get resolved insights, optionally filtered."""
        resolved = [i for i in self._insights if i.resolved]
        if page:
            resolved = [
                i for i in resolved
                if i.resolved_on_page == page or page in i.relevant_pages
            ]
        if category:
            resolved = [i for i in resolved if i.category == category]
        return sorted(resolved, key=lambda i: i.resolved_at or "")

    def get_for_page(self, page: str) -> List[Insight]:
        """Get ALL insights relevant to a page (resolved and unresolved).

        An insight is relevant to a page if:
        - page is in relevant_pages, OR
        - page is the source_page, OR
        - page is the resolved_on_page
        """
        return [
            i for i in self._insights
            if page in i.relevant_pages
            or i.source_page == page
            or i.resolved_on_page == page
        ]

    def get_for_models(
        self,
        model_keys: List[str],
        page: Optional[str] = None,
        unresolved_only: bool = True,
    ) -> Dict[str, List[Insight]]:
        """Get insights grouped by model family for coaching display.

        Args:
            model_keys: The user's selected model keys (e.g., ["ridge", "rf", "nn"])
            page: Optional page filter
            unresolved_only: If True, only return unresolved insights

        Returns:
            Dict mapping family display name → list of relevant insights.
            Also includes "_universal" key for insights with empty model_scope.
        """
        families = models_to_families(model_keys)
        all_insights = (
            self.get_unresolved(page=page) if unresolved_only
            else self.get_for_page(page) if page
            else self._insights
        )

        result: Dict[str, List[Insight]] = {}
        universal = []

        for insight in all_insights:
            if not insight.model_scope:
                # Applies to all models
                universal.append(insight)
            else:
                # Only add to families the user has selected
                for family in families:
                    if family in insight.model_scope:
                        display = FAMILY_DISPLAY_NAMES.get(family, family)
                        result.setdefault(display, []).append(insight)

        if universal:
            result["All Models"] = universal

        return result

    def coaching_summary_for_models(
        self,
        model_keys: List[str],
        page: Optional[str] = None,
    ) -> str:
        """Generate a one-line coaching summary for the selected models.

        e.g., "3 items for Linear Models, 1 for all models. Tree-Based Models: no issues."
        """
        grouped = self.get_for_models(model_keys, page=page, unresolved_only=True)
        if not grouped:
            return "No coaching notes for your selected models."

        families = models_to_families(model_keys)
        parts = []
        for family in families:
            display = FAMILY_DISPLAY_NAMES.get(family, family)
            items = grouped.get(display, [])
            if items:
                parts.append(f"{len(items)} for {display}")

        universal = grouped.get("All Models", [])
        if universal:
            parts.append(f"{len(universal)} for all models")

        # Note families with no issues
        clean_families = [
            FAMILY_DISPLAY_NAMES.get(f, f)
            for f in families
            if FAMILY_DISPLAY_NAMES.get(f, f) not in grouped
        ]
        clean_str = ""
        if clean_families:
            clean_str = f" {', '.join(clean_families)}: no issues."

        return f"{', '.join(parts)}.{clean_str}" if parts else "No coaching notes."

    def get_for_features(self, features: List[str]) -> List[Insight]:
        """Get insights affecting any of the specified features."""
        feature_set = set(features)
        return [
            i for i in self._insights
            if feature_set.intersection(i.affected_features)
        ]

    def get_by_category(self, category: str) -> List[Insight]:
        """Get all insights in a category (resolved and unresolved)."""
        return [i for i in self._insights if i.category == category]

    # == Summary ============================================================

    def summary(self) -> Dict[str, int]:
        """Summary counts for display."""
        unresolved = [i for i in self._insights if not i.resolved]
        return {
            "total": len(self._insights),
            "unresolved": len(unresolved),
            "blockers": sum(1 for i in unresolved if i.severity == "blocker"),
            "warnings": sum(1 for i in unresolved if i.severity == "warning"),
            "info": sum(1 for i in unresolved if i.severity == "info"),
            "opportunities": sum(
                1 for i in unresolved if i.severity == "opportunity"
            ),
            "resolved": sum(1 for i in self._insights if i.resolved),
        }

    def page_summary(self, page: str) -> Dict[str, int]:
        """Summary counts for a specific page."""
        relevant = self.get_for_page(page)
        unresolved = [i for i in relevant if not i.resolved]
        return {
            "total": len(relevant),
            "unresolved": len(unresolved),
            "blockers": sum(1 for i in unresolved if i.severity == "blocker"),
            "warnings": sum(1 for i in unresolved if i.severity == "warning"),
            "resolved": sum(1 for i in relevant if i.resolved),
        }

    def has_blockers(self) -> bool:
        """Quick check: any unresolved blockers?"""
        return any(
            i.severity == "blocker" and not i.resolved for i in self._insights
        )

    # == TRIPOD+AI evidence from the decision log ===========================

    def get_tripod_evidence(self) -> Dict[str, "Insight"]:
        """The resolved entry that certifies each TRIPOD+AI item it can certify.

        `DRIVE-074`. The checklist prints a note beside every tick, and page 10
        used to find it by scanning for the FIRST resolved entry holding the key
        — not the one that certified it. An item names the record it rests on or
        it is not ticked.
        """
        evidence: Dict[str, "Insight"] = {}
        for i in self._insights:
            if not i.resolved:
                continue
            for key in tripod_keys_certified(i):
                evidence.setdefault(key, i)
        return evidence

    def get_tripod_status(self) -> Dict[str, bool]:
        """Which TRIPOD+AI items the decision log ALONE certifies.

        Returns dict of {auto_key: certified}. Only the items in
        `TRIPOD_EVIDENCE` can be True here; the checklist itself reads every
        other item from its own record (`ml.tripod_ai.TRIPODTracker`).
        """
        completed = set(self.get_tripod_evidence())
        from ml.tripod_ai import TRIPOD_ITEMS
        return {
            item["auto_key"]: item["auto_key"] in completed
            for item in TRIPOD_ITEMS
        }

    def get_tripod_progress(self) -> Tuple[int, int]:
        """(certified by the decision log, all TRIPOD+AI items)."""
        status = self.get_tripod_status()
        return sum(status.values()), len(status)

    # == Methodology log (replaces standalone methodology_log) ==============

    def get_methodology_log(self) -> List[Dict[str, Any]]:
        """Generate methodology log from resolved insights.

        Returns a list compatible with the old methodology_log format,
        so Report Export works without changes during migration.
        """
        log = []
        for i in self.get_resolved():
            log.append({
                "step": _page_to_step_name(i.resolved_on_page or i.source_page),
                "action": i.resolved_by,
                "details": {
                    "finding": i.finding,
                    "category": i.category,
                    **i.resolution_details,
                },
                "timestamp": i.resolved_at or i.created_at,
            })
        return log

    # == Report generation ==================================================

    def _is_narrative_worthy(self, insight: Insight) -> bool:
        """Check if an insight should appear in publication narratives.

        Excludes:
        - audit_only entries (EDA activity logs like "Generated Table 1")
        - bridge entries that are just activity records with no provenance value
          (identified by implication="Logged methodology decision" AND no
          meaningful resolution_details beyond action_type)
        """
        # Explicit audit-only flag
        if insight.metadata.get("audit_only"):
            return False
        # Bridge entries that just record "I clicked a button" without
        # meaningful structured provenance (no columns_affected, no params, etc.)
        if (insight.implication == "Logged methodology decision"
                and insight.auto_generated):
            details = insight.resolution_details
            # Keep if it has substantive structured details
            has_substance = any(
                details.get(k) for k in (
                    "columns_affected", "params", "per_model_config",
                    "result", "models_trained", "scope",
                )
            )
            if not has_substance:
                return False
        return True

    def narrative_summary(self) -> Dict[str, int]:
        """Counts over the insights a publication narrative may speak about.

        `AUDIT-042`: `summary()` counts the LEDGER — every pre-resolved bridge
        entry `log_methodology` writes on each button press included — and that
        is the right answer for a ledger view. It is the wrong answer for any
        sentence that claims observations were *addressed*, and page 10 was
        asking it for exactly that: measured, six button presses produced
        "Systematic data quality audit: 6 observation(s) identified and
        addressed" in the same report.md as a narrative saying 0 were
        identified. Every producer of an addressed-count reads this instead, so
        the count and the list beneath it cannot come from two filters again.
        """
        worthy = [i for i in self._insights if self._is_narrative_worthy(i)]
        return {
            "total": len(worthy),
            "resolved": sum(1 for i in worthy if i.resolved),
            "unresolved": sum(1 for i in worthy if not i.resolved),
        }

    def data_findings_acted_on(self) -> int:
        """How many findings ABOUT THE DATA were acted on.

        `narrative_summary()["resolved"]` counts every resolved entry a
        narrative may name, which includes workflow steps recorded as resolved
        — the test-set seal at upload, the preprocessing build. A sentence
        claiming data-quality observations were "identified and addressed"
        counted those two as findings. This counts only the data categories.
        """
        return sum(1 for i in self._insights
                   if i.resolved and self._is_narrative_worthy(i)
                   and i.category in DATA_FINDING_CATEGORIES)

    def narrative_for_report(self) -> str:
        """Generate a concise methods-section narrative.

        `AUDIT-042`: the counts and the lists beneath them must come from ONE
        filter. They used to come from two — summary(), which counts every
        insight including the pre-resolved bridge entry that log_methodology
        writes on each button press, and _is_narrative_worthy, which excludes
        exactly those. So the sentence could report observations "addressed
        during the modeling workflow" above an empty Addressed list, with both
        numbers inflated by page visits.
        """
        worthy = [i for i in self._insights if self._is_narrative_worthy(i)]
        resolved = [i for i in self.get_resolved() if self._is_narrative_worthy(i)]
        unresolved = [i for i in self.get_unresolved()
                      if self._is_narrative_worthy(i)]

        # Not "Exploratory analysis identified N data observations": the
        # entries come from every page — the test-set seal, the preprocessing
        # build, overfitting and cross-validation notes from training, interval
        # notes from the test set — and the counts are each their own noun.
        def _were(n: int) -> str:
            return "was" if n == 1 else "were"
        lines = []
        lines.append(
            f"The analysis ledger records "
            f"{len(worthy)} observation{'' if len(worthy) == 1 else 's'} made "
            f"across the workflow (data checks, preprocessing, training and "
            f"test-set results). {len(resolved)} {_were(len(resolved))} acted on "
            f"during the workflow; {len(unresolved)} {_were(len(unresolved))} "
            f"recorded and accepted."
        )

        if resolved:
            lines.append("")
            lines.append("Acted on during the workflow:")
            for i in resolved:
                if i.resolution_details.get("action_type"):
                    detail_prose = format_resolution_detail(
                        i.resolution_details, model_scope=i.model_scope
                    )
                    lines.append(f"  - {name_empty_slots(i.finding)} → {detail_prose}")
                else:
                    _finding = name_empty_slots(i.finding)
                    _res = resolution_text(i)
                    _arrow = f" → {_res}" if _res else ""
                    lines.append(f"  - {_finding}{_arrow} ({i.resolved_on_page})")

        if unresolved:
            lines.append("")
            lines.append("Recorded and accepted:")
            for i in unresolved:
                lines.append(
                    f"  - [{i.severity.upper()}] {_join_finding(i.finding, i.implication)}"
                )

        return "\n".join(lines)

    def discussion_points_for_manuscript(self) -> Dict[str, List[str]]:
        """Return strengths and limitations for the Discussion section."""
        strengths: List[str] = []
        limitations: List[str] = []
        seen_strengths = set()
        seen_limitations = set()

        for i in self._insights:
            # Manuscript-register text wins when the producer supplied one;
            # the cleaned finding is a fallback, not the preferred source —
            # coaching voice must never reach the manuscript verbatim.
            text = (i.manuscript_text or "").strip() or _clean_for_manuscript(i.finding)
            if not text:
                continue

            # Only genuine positives (eda_opportunity_*) are strengths. They are
            # typically created already-resolved ("no action needed"), so they
            # must be collected BEFORE the resolved-skip. Severity alone must
            # never promote an insight: an unresolved info-level concern
            # ("N features are heavily skewed") is not a study strength.
            if i.id.startswith("eda_opportunity_"):
                if text not in seen_strengths:
                    strengths.append(text)
                    seen_strengths.add(text)
                continue

            if i.resolved:
                continue

            # COACH-007: an audit-only insight (a reassurance or neutral fact)
            # must never surface as a study limitation, even after the training
            # gate auto-acknowledges it — acknowledgement records that the user
            # saw it, not that it became a finding about the study.
            if i.metadata.get("audit_only"):
                continue

            if i.acknowledged or self._is_narrative_worthy(i):
                if text not in seen_limitations:
                    limitations.append(text)
                    seen_limitations.add(text)

        return {
            "strengths": strengths,
            "limitations": limitations,
        }

    def _manuscript_topic_bucket(self, insight: Insight) -> str:
        """Map resolved insights to publication-friendly topic buckets."""
        finding = (insight.finding or "").lower()
        action_type = (insight.resolution_details.get("action_type") or "").lower()
        category = insight.category

        if "missing" in finding or action_type == "imputation" or category == "data_quality":
            return "Missing Data"
        if action_type in {
            "transform", "power_transform", "outlier_treatment", "encoding",
            "scaling", "feature_selection"
        } or category in {"distribution", "relationship", "topology", "methodology"}:
            return "Preprocessing Rationale"
        if category == "model_selection":
            return "Model Development"
        if category == "explainability":
            return "Explainability"
        if category == "sensitivity":
            return "Sensitivity Analysis"
        if category == "validation":
            return "Statistical Validation"
        return "Workflow Observations"

    def to_manuscript_narrative(self) -> Dict[str, str]:
        """Generate manuscript-ready narrative grouped by workflow phase.

        Returns dict of {phase_name: narrative_text} for direct insertion
        into the LaTeX methods section.

        Includes resolved workflow actions only. Strengths and limitations are
        routed separately to the Discussion section via
        `discussion_points_for_manuscript()`.
        """
        narratives = {}

        seen_ids = set()  # Prevent duplicate entries across phases
        for phase_name, phase_pages in WORKFLOW_PHASES.items():
            resolved_in_phase = []

            for i in self.get_resolved():
                if i.id in seen_ids:
                    continue
                if not self._is_narrative_worthy(i):
                    seen_ids.add(i.id)
                    continue
                primary_page = i.resolved_on_page or i.source_page
                if primary_page in phase_pages:
                    resolved_in_phase.append(i)
                    seen_ids.add(i.id)

            if not resolved_in_phase:
                continue

            grouped_sentences: Dict[str, List[str]] = {}

            for i in resolved_in_phase:
                finding = _clean_for_manuscript(i.finding)
                resolved_by = _clean_for_manuscript(i.resolved_by)

                if i.resolution_details.get("action_type"):
                    detail_prose = format_resolution_detail(
                        i.resolution_details, model_scope=i.model_scope
                    )
                    detail_prose = _clean_for_manuscript(detail_prose)
                    finding_clean = _strip_terminal_sentence_punctuation(finding)
                    detail_clean = _strip_terminal_sentence_punctuation(detail_prose)
                    sentence = f"{finding_clean}."
                    if detail_clean:
                        sentence += f" {detail_clean}."
                else:
                    detail_str = ""
                    if i.resolution_details:
                        parts = []
                        for k, v in i.resolution_details.items():
                            if k in ("method", "strategy", "approach", "finding", "category"):
                                continue
                            if isinstance(v, list):
                                cleaned_v = [_clean_for_manuscript(str(x)) for x in v]
                                parts.append(f"{k}: {', '.join(cleaned_v)}")
                            else:
                                parts.append(f"{k}={_clean_for_manuscript(str(v))}")
                        if parts:
                            detail_str = f" ({', '.join(parts)})"

                    finding_clean = _strip_terminal_sentence_punctuation(finding)
                    resolved_clean = _strip_terminal_sentence_punctuation(resolved_by)
                    sentence = f"{finding_clean}."
                    if resolved_clean or detail_str:
                        sentence += f" {resolved_clean}{detail_str}."

                topic = self._manuscript_topic_bucket(i)
                grouped_sentences.setdefault(topic, []).append(sentence)

            topic_blocks = []
            for topic, sentences in grouped_sentences.items():
                topic_blocks.append(f"{topic}: {' '.join(sentences)}")

            narratives[phase_name] = " ".join(topic_blocks)

        return narratives

    def provenance_timeline(self) -> List[Dict[str, Any]]:
        """Ordered timeline of insight creation and resolution for audit."""
        events = []
        for i in self._insights:
            events.append({
                "timestamp": i.created_at,
                "type": "created",
                "insight_id": i.id,
                "severity": i.severity,
                "finding": i.finding,
                "page": i.source_page,
            })
            if i.resolved and i.resolved_at:
                events.append({
                    "timestamp": i.resolved_at,
                    "type": "resolved",
                    "insight_id": i.id,
                    "resolved_by": i.resolved_by,
                    "resolution_details": i.resolution_details,
                    "page": i.resolved_on_page,
                })
        return sorted(events, key=lambda e: e["timestamp"])

    # == Serialization =====================================================

    def to_list(self) -> List[Dict[str, Any]]:
        """Serialize all insights."""
        return [i.to_dict() for i in self._insights]

    @classmethod
    def from_list(cls, items: List[Dict[str, Any]]) -> "InsightLedger":
        """Deserialize from list of dicts.

        `upsert`, not `add`: a save file is a record of what happened, read in
        order, so the later entry for an id is the current one. `add` skips
        duplicates, which silently kept the first and dropped the second.
        """
        ledger = cls()
        for item in items:
            try:
                ledger.upsert(Insight.from_dict(item))
            except (TypeError, KeyError):
                continue  # skip malformed entries
        return ledger

    def __len__(self) -> int:
        return len(self._insights)

    def __repr__(self) -> str:
        s = self.summary()
        return (
            f"InsightLedger({s['total']} total, {s['unresolved']} unresolved, "
            f"{s['blockers']} blockers)"
        )


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def _page_to_step_name(page_id: str) -> str:
    """Convert page identifier to human-readable step name."""
    names = {
        "01_Upload_and_Audit": "Upload & Audit",
        "02_EDA": "Exploratory Data Analysis",
        "03_Feature_Engineering": "Feature Engineering",
        "04_Feature_Selection": "Feature Selection",
        "05_Preprocess": "Preprocessing",
        "06_Train_and_Compare": "Model Training",
        "07_Explainability": "Explainability",
        "08_Sensitivity_Analysis": "Sensitivity Analysis",
        "09_Hypothesis_Testing": "Statistical Validation",
        "10_Report_Export": "Report Export",
    }
    return names.get(page_id, page_id)


# ---------------------------------------------------------------------------
# Session-state accessor
# ---------------------------------------------------------------------------

def get_ledger() -> InsightLedger:
    """Get or create the InsightLedger from session state.

    This is the single entry point. All pages call this.

    The Streamlit import is deliberately inside the function. Everything above
    it in this file is 1,400 lines of pure domain logic, and a module-level
    import made all of it unreachable without the host — including
    ml.narrative_engine and ml.manuscript_validator, which import this module
    and were tainted by association. `utils.workflow_provenance.get_provenance`
    already does it this way; this is the same shape.
    """
    import streamlit as st

    if "insight_ledger" not in st.session_state:
        st.session_state.insight_ledger = InsightLedger()
    ledger = st.session_state.insight_ledger
    if not isinstance(ledger, InsightLedger):
        # Recover from serialization edge cases
        st.session_state.insight_ledger = InsightLedger()
        ledger = st.session_state.insight_ledger
    return ledger
