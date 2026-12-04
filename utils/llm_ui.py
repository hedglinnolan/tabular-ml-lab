"""
Reusable UI for LLM-powered interpretation of analysis results.

Supports: Ollama (default), OpenAI API (or any OpenAI-compatible endpoint such
as vLLM), Anthropic API. Sends rich context with a system prompt that demands
actionable, specific interpretation.

Configuration has two layers. The ENVIRONMENT sets the defaults for a
deployment — `LLM_BACKEND`, `OLLAMA_BASE_URL`, `VLLM_BASE_URL`,
`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, the variables docker-compose.yml and
.env.example have always set — and the SIDEBAR overrides them per session.
Until Sep 2026 nothing read the environment: the compose file pointed the app
at an Ollama sidecar (`http://ollama:11434`) while this module dialed a
hard-coded `localhost:11434`, so inside the container the sidecar was
unreachable and the feature failed with a message about running `ollama serve`.
Server-side API keys are resolved at call time and never copied into session
state, so they cannot reach a saved session (utils/session_manager.py scrubs
the sidebar keys for the same reason).
"""
from __future__ import annotations

from typing import Optional, Dict, Any, List
import logging
import os

logger = logging.getLogger(__name__)

_MAX_TABLE_ROWS = 20
_MAX_TABLE_CHARS = 2000

# ============================================================================
# Default model configuration — single source of truth
# ============================================================================

DEFAULT_OLLAMA_MODEL = "qwen3.5:9b"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
# The undated alias tracks the current Sonnet generation. The previous default,
# `claude-sonnet-4-20250514`, is a deprecated dated snapshot that will stop
# resolving; a default that expires is a feature that breaks on a date nobody
# in this repository chose.
DEFAULT_ANTHROPIC_MODEL = "claude-sonnet-5"
DEFAULT_OLLAMA_URL = "http://localhost:11434"

#: Backends the sidebar offers. "disabled" is a deployment setting, not a
#: choice a user makes, so it is deliberately not in this tuple.
LLM_BACKENDS = ("ollama", "openai", "anthropic")

# ============================================================================
# Deployment configuration — the environment sets defaults, the sidebar
# overrides them. tests/test_the_llm_reads_the_environment_it_documents.py
# holds this list and docker-compose.yml's together.
# ============================================================================


def env_llm_backend() -> str:
    """The backend the deployment asks for: a value of `LLM_BACKENDS`, or
    "disabled". An unrecognized value falls back to ollama rather than to a
    backend nobody named."""
    raw = (os.environ.get("LLM_BACKEND") or "ollama").strip().lower()
    return raw if raw in LLM_BACKENDS or raw == "disabled" else "ollama"


def llm_disabled() -> bool:
    """True when the deployment switched the feature off (`LLM_BACKEND=disabled`)."""
    return env_llm_backend() == "disabled"


def env_ollama_url() -> str:
    """Where Ollama answers. `OLLAMA_BASE_URL` in the environment (the compose
    stack sets it to the sidecar), else this machine."""
    return (os.environ.get("OLLAMA_BASE_URL") or DEFAULT_OLLAMA_URL).strip().rstrip("/")


def env_openai_base_url() -> Optional[str]:
    """An OpenAI-compatible endpoint to use instead of api.openai.com — vLLM,
    an institutional gateway. None means the real OpenAI API."""
    return (os.environ.get("VLLM_BASE_URL") or "").strip().rstrip("/") or None


def env_api_key(backend: str) -> str:
    """The server-side key for a cloud backend, or "" when none is configured."""
    var = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}.get(backend)
    return (os.environ.get(var) or "").strip() if var else ""

# When True, first try a thinking-enabled call before falling back to no-think.
# Empirically (qwen3.5:9b on Pascal-class GPUs) the thinking attempt either
# burns the token budget on internal deliberation without producing a final
# answer, or times out — making it net-negative versus going straight to the
# no-think path. Flip to True to A/B test on better hardware or a different
# model. The thinking branch is preserved below so this flag is the only
# change required to re-enable it.
_USE_THINKING_FIRST = False

# ============================================================================
# Domain detection
# ============================================================================

_DOMAIN_KEYWORDS = {
    "clinical": {"glucose", "bmi", "age", "weight", "height", "bp", "hdl", "ldl",
                  "hb", "waist", "hip", "cholesterol", "hba1c", "insulin",
                  "creatinine", "hemoglobin", "albumin", "triglycerides",
                  "systolic", "diastolic", "egfr", "sbp", "dbp"},
    "nutrition": {"calories", "carbs", "protein", "fat", "fiber", "sodium",
                  "potassium", "calcium", "iron", "vitamin", "nutrient",
                  "dietary", "intake", "servings", "kcal", "macronutrient"},
    "epidemiology": {"incidence", "prevalence", "odds_ratio", "hazard",
                     "exposure", "cohort", "case_control", "risk_factor",
                     "mortality", "morbidity", "survival"},
}


def _infer_domain_hint(feature_names: Optional[List[str]] = None) -> str:
    """Infer domain from feature/column names."""
    if not feature_names:
        return ""
    names_lower = " ".join(str(x).lower() for x in feature_names)
    scores = {}
    for domain, keywords in _DOMAIN_KEYWORDS.items():
        scores[domain] = sum(1 for k in keywords if k in names_lower)
    best = max(scores, key=scores.get)
    return best if scores[best] >= 2 else ""


# ============================================================================
# System prompt for interpretation
# ============================================================================

INTERPRETATION_SYSTEM_PROMPT = """You interpret statistical analysis results in a tabular ML research workbench (Streamlit app). The researcher sees a specific plot or table and clicks "Interpret with AI" for expert analysis.

# ANALYTICAL CHECKLIST — address each section in order

## VALIDITY
- Are assumptions of this method met given the data context?
- Do known issues (collinearity, missingness, skew, small n) affect THIS result?
- Is the sample size adequate for this analysis?

## INTERPRETATION
- What does this specific result mean for this dataset?
- Distinguish statistical significance from practical significance
- Reference actual values from the results — add insight the numbers alone don't show

## CONCERNS
- What would a peer reviewer flag?
- Connect to unresolved issues from prior analysis steps if relevant

## NEXT STEP
- One concrete action the researcher can take in this tool

# DOMAIN CONSTRAINTS — follow these as hard rules
- VIF > 5 between features means SHAP and permutation importance rankings are unreliable for those features
- R² > 0.95 on tabular data is suspicious — flag possible data leakage
- Effect sizes matter more than p-values for clinical/practical relevance
- n < 30 per group weakens parametric test assumptions
- 48%+ missing data in a feature means imputed values dominate — flag reduced reliability
- Residual patterns in linear models suggest assumption violations; in tree models they indicate systematic prediction gaps (different diagnosis)

# OUTPUT RULES
- Maximum 5 points total across all sections
- If the researcher asked a question, answer it first
- Do NOT define methods (no "SHAP values measure the marginal contribution...")
- Do NOT explain formulas or general model properties
- Do NOT summarize the background context
- Do NOT restate numbers the researcher can already see
- Do NOT start with "Great question" or "Certainly" or "Based on the analysis"
- Do NOT use LaTeX notation ($R^2$, $\alpha$, etc.) — use plain text (R², α, β, μ, σ, χ², p) or Unicode symbols
"""

# Analysis-type-specific hints injected into the system prompt
# These add targeted sub-questions to the VALIDITY section
ANALYSIS_TYPE_HINTS: Dict[str, str] = {
    "learning_curves": (
        "- Is there evidence of overfitting (train loss much lower than val loss) or underfitting (both high)?\n"
        "- Has the model converged, or would more epochs help?"
    ),
    "pred_vs_actual": (
        "- Are errors evenly distributed, or concentrated in specific prediction ranges?\n"
        "- Does the scatter suggest heteroscedasticity?"
    ),
    "residuals": (
        "- Do residual patterns suggest violated assumptions for this model family?\n"
        "- Is there systematic under/over-prediction in specific ranges?"
    ),
    "confusion_matrix": (
        "- Does class imbalance or threshold choice affect this result?\n"
        "- Which misclassification type is more costly in this domain?"
    ),
    "permutation_importance": (
        "- Does collinearity between features affect the reliability of these importance rankings?\n"
        "- Are the top features consistent with domain expectations, or do they suggest data leakage?"
    ),
    "SHAP": (
        "- Does collinearity between features affect the reliability of these SHAP rankings?\n"
        "- Do SHAP interaction effects suggest feature dependencies the model is exploiting?"
    ),
    "bland_altman": (
        "- Is the performance difference practically meaningful or within noise?\n"
        "- Does the limits of agreement width suggest clinical/practical interchangeability?"
    ),
    "roc_curve": (
        "- Is this AUC sufficient for the clinical/practical context?\n"
        "- Does the curve shape suggest the model performs differently at different thresholds?"
    ),
    "pr_curve": (
        "- Does the PR curve reveal class imbalance issues that ROC masks?\n"
        "- Is precision maintained at practically useful recall levels?"
    ),
    "correlation": (
        "- Is the correlation coefficient practically meaningful, not just statistically significant?\n"
        "- Could confounders or non-linear relationships affect this result?"
    ),
    "two_group_comparison": (
        "- Is the effect size meaningful regardless of p-value?\n"
        "- Were assumptions (normality, equal variance) checked before this test?"
    ),
    "multi_group_comparison": (
        "- If significant, which specific group differences drive the result?\n"
        "- Is the effect size (eta-squared, omega-squared) practically meaningful?"
    ),
    "chi_squared": (
        "- Are expected cell counts adequate (>5) for chi-squared validity?\n"
        "- Does Cramér's V indicate a practically meaningful association?"
    ),
    "seed_sensitivity": (
        "- How much variance is attributable to random initialization vs genuine model instability?\n"
        "- Is the coefficient of variation acceptable for the intended application?"
    ),
    "bootstrap_ci": (
        "- Is the confidence interval width acceptable for practical decision-making?\n"
        "- Does the interval cross any clinically or practically meaningful thresholds?"
    ),
    "feature_dropout": (
        "- Which features cause the largest performance drops when removed?\n"
        "- Does removing a feature improve performance (suggesting noise or collinearity)?"
    ),
    "feature_selection": (
        "- Why did selection methods agree or disagree on specific features?\n"
        "- Are there domain-relevant features that were excluded that shouldn't have been?"
    ),
}


def _build_system_prompt(plot_type: str) -> str:
    """Compose the full system prompt with analysis-type-specific hints.

    The base analytical framework is static. Type-specific hints are injected
    into the VALIDITY section to guide the model's reasoning for this
    particular kind of analysis.
    """
    base = INTERPRETATION_SYSTEM_PROMPT
    hints = ANALYSIS_TYPE_HINTS.get(plot_type, "")
    if hints:
        base += f"\n# ANALYSIS-SPECIFIC CHECKS for {plot_type}\n{hints}\n"
    return base


# ============================================================================
# Session context gatherer
# ============================================================================

def session_cohort_phrase() -> str:
    """The analysis cohort and its partition for this session, or "".

    Through `ml.sample_size_claim`, as every stated sample size. A recorded
    split is the cohort, as the report and the manuscript count it. Before the
    split, the cohort is the rows with a recorded outcome and the partition is
    the sealed test rows against the rest, as the EDA page states it.
    """
    import streamlit as st
    import pandas as pd
    from ml.sample_size_claim import cohort_partition_phrase, split_cohort_phrase

    try:
        from utils.workflow_provenance import get_provenance
        split = get_provenance().split
    except Exception:
        split = None
    if split is not None:
        phrase = split_cohort_phrase(getattr(split, "train_n", None),
                                     getattr(split, "val_n", None),
                                     getattr(split, "test_n", None))
        if phrase:
            return phrase

    try:
        from utils.session_state import get_data
        df = get_data()
    except Exception:
        df = None
    if df is None or not hasattr(df, "index") or len(df) == 0:
        return ""
    data_config = st.session_state.get("data_config")
    target = getattr(data_config, "target_col", None)
    if target and target in df.columns:
        cohort_mask = df[target].notna()
    else:
        cohort_mask = pd.Series(True, index=df.index)
    cohort_n = int(cohort_mask.sum())
    if cohort_n == 0:
        return ""
    try:
        from utils.test_lockbox import train_row_mask
        test_n = int((cohort_mask & ~train_row_mask(df.index)).sum())
    except Exception:
        test_n = 0
    return cohort_partition_phrase(cohort_n, test_n=test_n,
                                   with_outcome=cohort_n < len(df))


def gather_session_context() -> Dict[str, Any]:
    """Pull all available analysis context from Streamlit session state.

    Returns a dict of kwargs suitable for passing to build_llm_context().
    This is background context — the broad project state that helps the LLM
    give specific interpretations of focal results.
    """
    import streamlit as st

    ctx: Dict[str, Any] = {}

    # Dataset profile
    profile = st.session_state.get("dataset_profile")
    if profile and isinstance(profile, dict):
        ctx["dataset_profile"] = profile

    # Task type and sample info from data_config
    data_config = st.session_state.get("data_config")
    if data_config:
        if hasattr(data_config, "task_type") and data_config.task_type:
            ctx["task_type"] = data_config.task_type
        if hasattr(data_config, "feature_cols") and data_config.feature_cols:
            ctx["feature_names"] = list(data_config.feature_cols)

    # The study's sample size: the analysis cohort and its partition (owner
    # decision, Dec 2026). This sent `len(working_df)` as "n", so an
    # interpretation could quote the uploaded row count as the sample size.
    cohort = session_cohort_phrase()
    if cohort:
        ctx["cohort_phrase"] = cohort

    # Accumulated EDA findings
    eda_results = st.session_state.get("eda_results", {})
    findings: List[str] = []
    if isinstance(eda_results, dict):
        for _action_id, result in eda_results.items():
            if isinstance(result, dict):
                for f in result.get("findings", [])[:3]:
                    if isinstance(f, str) and f not in findings:
                        findings.append(f)
    if findings:
        ctx["eda_insights"] = findings[:12]

    # Insight ledger — unresolved and resolved items
    ledger = st.session_state.get("insight_ledger")
    if ledger and hasattr(ledger, "get_unresolved"):
        unresolved = ledger.get_unresolved()
        if unresolved:
            unresolved_strs = []
            for ins in unresolved[:6]:
                desc = getattr(ins, "finding", "") or getattr(ins, "description", "")
                sev = getattr(ins, "severity", "")
                if desc:
                    prefix = f"[{sev.upper()}] " if sev else ""
                    unresolved_strs.append(f"{prefix}{desc}")
            if unresolved_strs:
                existing = ctx.get("eda_insights", [])
                ctx["eda_insights"] = existing + [f"[OPEN ISSUE] {s}" for s in unresolved_strs]

        resolved = ledger.get_resolved()
        if resolved:
            resolved_strs = []
            for ins in resolved[:6]:
                finding = getattr(ins, "finding", "")
                action = getattr(ins, "resolved_by", "")
                if finding and action:
                    resolved_strs.append(f"{finding} → {action}")
            if resolved_strs:
                existing = ctx.get("eda_insights", [])
                ctx["eda_insights"] = existing + [f"[RESOLVED] {s}" for s in resolved_strs]

    # Preprocessing config — extract from first model's pipeline as representative
    pipelines = st.session_state.get("preprocessing_pipelines_by_model", {})
    if isinstance(pipelines, dict) and pipelines:
        first_key = next(iter(pipelines))
        pipeline_data = pipelines[first_key]
        if isinstance(pipeline_data, dict):
            config = pipeline_data.get("config", pipeline_data)
            if isinstance(config, dict):
                ctx["preprocessing_config"] = config

    return ctx


# ============================================================================
# Rich context builder
# ============================================================================

def build_eda_full_results_context(result: Dict[str, Any], action_id: str) -> str:
    """Build full EDA-results context: all findings, stats, per-figure/table data."""
    import pandas as pd

    parts: List[str] = []
    findings = result.get("findings", [])
    if findings:
        parts.append("Findings: " + "; ".join(findings))

    stats = result.get("stats", {})
    if stats:
        lines: List[str] = []
        if "correlation_tests" in stats:
            for t in stats["correlation_tests"]:
                if len(t) >= 4:
                    feat, r, p, name = t[0], t[1], t[2], t[3]
                    pv = f", p={p:.4f}" if p is not None and p == p else ""
                    lines.append(f"  {feat}: r={r:.3f}{pv} ({name})")
                elif len(t) >= 2:
                    lines.append(f"  {t[0]}: {t[1]}")
        elif "feature_correlations" in stats:
            for t in stats["feature_correlations"]:
                if len(t) >= 2:
                    lines.append(f"  {t[0]}: |r|={t[1]:.3f}")
        if "vif" in stats:
            vifs = stats["vif"]
            if isinstance(vifs, list):
                bits = []
                for c, v in vifs[:15]:
                    if isinstance(v, (int, float)) and v == v:
                        bits.append(f"{c}={v:.1f}")
                if bits:
                    lines.append("  VIF: " + "; ".join(bits))
        # leverage_threshold is 2k/n with k = features + 1 (intercept
        # included); n_high_leverage counts h above it, n_high_cooks D > 1.
        for k in ("shapiro_p", "shapiro_stat", "max_leverage", "max_cooks",
                   "leverage_threshold", "n_high_leverage", "n_high_cooks"):
            if k in stats and stats[k] is not None:
                v = stats[k]
                if isinstance(v, (int, float)):
                    lines.append(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
        if "residual_vs_predicted_corr" in stats and stats["residual_vs_predicted_corr"] is not None:
            lines.append(f"  residual_vs_predicted_corr: {stats['residual_vs_predicted_corr']:.4f}")
        if lines:
            parts.append("Stats: " + " | ".join(lines))

    figures = result.get("figures", [])
    corr_tests = stats.get("correlation_tests", []) if isinstance(stats, dict) else []
    corr_feats = [x[0] for x in corr_tests] if corr_tests else []

    for idx, (fig_type, fig_data) in enumerate(figures):
        n = idx + 1
        if fig_type == "table":
            if hasattr(fig_data, "head") and hasattr(fig_data, "to_csv"):
                df = fig_data
                try:
                    head = df.head(_MAX_TABLE_ROWS)
                    raw = head.to_markdown(index=False)
                except Exception:
                    try:
                        raw = head.to_csv(index=False)
                    except Exception:
                        raw = head.to_string()
                if len(raw) > _MAX_TABLE_CHARS:
                    raw = raw[:_MAX_TABLE_CHARS] + "\n..."
                parts.append(f"Table {n}:\n{raw}")
            else:
                parts.append(f"Table {n}: [tabular data]")
        else:
            desc = ""
            if fig_type == "plotly" and hasattr(fig_data, "layout") and hasattr(fig_data.layout, "title"):
                t = getattr(fig_data.layout.title, "text", None)
                if t:
                    desc = t
            if not desc and idx < len(corr_feats):
                feat = corr_feats[idx]
                for t in (corr_tests or []):
                    if len(t) >= 4 and t[0] == feat:
                        desc = f"{feat}: r={t[1]:.3f}, p={t[2]:.4f} ({t[3]})"
                        break
            if not desc:
                # Substring matching on "linearity" also matched
                # "multicollinearity_vif", so a VIF table would have been
                # described to the model as a scatter plot.
                _aid = str(action_id).lower()
                desc = "scatter" if "scatter" in _aid or _aid.startswith("linearity") else "plot"
            parts.append(f"Figure {n}: {desc}.")

    return "\n\n".join(parts) if parts else ""


def build_llm_context(
    plot_type: str,
    stats_summary: str,
    model_name: Optional[str] = None,
    where: Optional[str] = None,
    existing: Optional[str] = None,
    metrics: Optional[Dict[str, Any]] = None,
    feature_names: Optional[List[str]] = None,
    sample_size: Optional[int] = None,
    task_type: Optional[str] = None,
    data_domain_hint: Optional[str] = None,
    dataset_profile: Optional[Dict[str, Any]] = None,
    eda_insights: Optional[List[str]] = None,
    preprocessing_config: Optional[Dict[str, Any]] = None,
    model_family: Optional[str] = None,
    cohort_phrase: Optional[str] = None,
) -> str:
    """Build structured context for LLM interpretation.

    Separates FOCAL context (the specific result to interpret) from BACKGROUND
    context (project state that helps the LLM be specific). The LLM should
    interpret the focal result, using background to ground its advice.

    `cohort_phrase` is the study's sample size: the analysis cohort and its
    partition (`session_cohort_phrase`). `sample_size` is only the number of
    rows behind this one result, and is labelled as such.
    """
    parts = []

    # ── FOCAL ANALYSIS (what the user is looking at right now) ──
    parts.append("# FOCAL ANALYSIS — interpret THIS result")
    parts.append(f"Analysis type: {plot_type}")
    if where:
        parts.append(f"Location: {where}")
    parts.append(f"Results:\n{stats_summary}")

    if model_name:
        model_desc = model_name
        if model_family:
            model_desc += f" ({model_family} family)"
        parts.append(f"Model: {model_desc}")

    if metrics:
        kv = "; ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                       for k, v in list(metrics.items())[:8])
        parts.append(f"Performance metrics: {kv}")

    if existing:
        parts.append(f"Automated summary (do NOT repeat — add what it misses): {existing}")

    # ── BACKGROUND (project state for grounding — do not summarize) ──
    bg_parts = []

    # Dataset basics
    context_bits = []
    if task_type:
        context_bits.append(f"Task: {task_type}")
    if sample_size is not None:
        context_bits.append(f"Rows behind this result: {sample_size:,}")
    domain = data_domain_hint or (_infer_domain_hint(feature_names) if feature_names else "")
    if domain:
        context_bits.append(f"Domain: {domain}")
    if context_bits:
        bg_parts.append(" | ".join(context_bits))
    if cohort_phrase:
        # The one sample size the study has. A bare "n=" here was the row
        # count of the working table, and an interpretation would repeat it.
        bg_parts.append(
            f"Study sample size: {cohort_phrase}. If you state the study's "
            f"sample size, quote this exactly, with its partition; the rows "
            f"behind this result are not the sample size.")

    # Dataset profile
    if dataset_profile:
        profile_parts = []
        for key in ("n_rows", "n_features", "n_numeric", "n_categorical",
                     "data_sufficiency", "p_n_ratio", "n_features_with_missing"):
            val = dataset_profile.get(key)
            if val is not None:
                profile_parts.append(f"{key}={val}")
        if profile_parts:
            bg_parts.append("Dataset: " + ", ".join(profile_parts))

    # Features
    if feature_names:
        if len(feature_names) <= 12:
            bg_parts.append(f"Features ({len(feature_names)}): {', '.join(str(x) for x in feature_names)}")
        else:
            feats = ", ".join(str(x) for x in feature_names[:10])
            bg_parts.append(f"Features ({len(feature_names)}): {feats}, … (+{len(feature_names)-10} more)")

    # Preprocessing
    if preprocessing_config:
        prep_parts = []
        for key in ("numeric_scaling", "numeric_imputation", "numeric_outlier_treatment",
                     "categorical_encoding", "use_pca", "use_kmeans_features"):
            val = preprocessing_config.get(key)
            if val is not None and val != "none" and val is not False:
                prep_parts.append(f"{key}={val}")
        if prep_parts:
            bg_parts.append("Preprocessing: " + ", ".join(prep_parts))

    # Prior findings + insight ledger state
    if eda_insights:
        bg_parts.append("Prior findings & decisions:\n" + "\n".join(f"  - {i}" for i in eda_insights[:15]))

    if bg_parts:
        parts.append("\n# BACKGROUND — use to ground your interpretation, do NOT summarize")
        parts.extend(bg_parts)

    return "\n".join(parts)


# ============================================================================
# LLM Backend abstraction
# ============================================================================

def _get_llm_backend(session_state: Optional[Dict] = None) -> str:
    """Get configured LLM backend from session state or default."""
    if session_state:
        return session_state.get("llm_backend", "ollama")
    return "ollama"


def _call_llm(
    context: str,
    system_prompt: str = INTERPRETATION_SYSTEM_PROMPT,
    backend: str = "ollama",
    model: str = "",
    api_key: str = "",
    ollama_url: str = DEFAULT_OLLAMA_URL,
    openai_base_url: Optional[str] = None,
) -> Optional[str]:
    """Call LLM backend with context and system prompt.

    Supports: ollama, openai (optionally against an OpenAI-compatible
    `openai_base_url`), anthropic. Returns the response text or None on error.
    """
    if backend == "ollama":
        return _call_ollama(context, system_prompt, model or DEFAULT_OLLAMA_MODEL, ollama_url)
    elif backend == "openai":
        return _call_openai(context, system_prompt, model or DEFAULT_OPENAI_MODEL, api_key,
                            base_url=openai_base_url)
    elif backend == "anthropic":
        return _call_anthropic(context, system_prompt, model or DEFAULT_ANTHROPIC_MODEL, api_key)
    elif backend == "disabled":
        return None
    else:
        logger.warning(f"Unknown LLM backend: {backend}")
        return None


def _call_ollama(context: str, system_prompt: str, model: str, url: str) -> Optional[str]:
    """Call Ollama API using the chat endpoint.

    Default path (best quality + speed on Pascal-class GPUs per benchmarks):
    Single call with `think: false`, num_predict=2048, 120s timeout, and
    keep_alive=30m to avoid repeated cold-loads within a session. The
    structured system prompt does the reasoning work; explicit thinking
    tokens just delay the answer or exhaust the budget.

    Optional thinking-first path: set `_USE_THINKING_FIRST = True` near the
    top of this file. The original two-attempt strategy (thinking, 75s →
    no-think fallback, 30s) is preserved below the guard for easy A/B
    testing on different hardware / different models.
    """
    import requests
    try:
        # Ensure ollama is reachable; if locally installed but stopped, try to
        # start it and poll briefly (bounded) instead of a blind sleep.
        tags_resp = None
        try:
            tags_resp = requests.get(f"{url}/api/tags", timeout=2)
        except Exception:
            try:
                import subprocess
                import time
                subprocess.Popen(["ollama", "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                for _ in range(8):
                    time.sleep(0.5)
                    try:
                        tags_resp = requests.get(f"{url}/api/tags", timeout=2)
                        break
                    except Exception:
                        continue
            except FileNotFoundError:
                return "__unavailable__"
        if tags_resp is None:
            return "__unavailable__"

        # Fail fast (with guidance) when the requested model isn't installed,
        # instead of a long wait ending in a generic error.
        try:
            installed = [m.get("name", "") for m in tags_resp.json().get("models", [])]
            if installed and model not in installed and not any(
                n == model or n.startswith(f"{model}:") for n in installed
            ):
                return "__model_missing__:" + ", ".join(installed[:8])
        except Exception:
            pass

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": context},
        ]

        # Optional thinking-first attempt (gated by flag — see top of file)
        if _USE_THINKING_FIRST:
            try:
                resp = requests.post(
                    f"{url}/api/chat",
                    json={
                        "model": model,
                        "messages": messages,
                        "stream": False,
                        "keep_alive": "30m",
                        "options": {"temperature": 0.3, "num_predict": 3000},
                    },
                    timeout=120,
                )
                if resp.ok:
                    data = resp.json()
                    message = data.get("message", {})
                    content = (message.get("content") or "").strip()
                    if content:
                        return content
                    thinking = (message.get("thinking") or "").strip()
                    if thinking:
                        logger.info(f"Ollama thinking-only response ({len(thinking)} chars) — extracting")
                        fallback = thinking[-1000:].strip()
                        last_break = fallback.rfind("\n\n")
                        if last_break > 100:
                            fallback = fallback[last_break:].strip()
                        if fallback:
                            return fallback
            except requests.exceptions.Timeout:
                logger.info("Ollama thinking attempt timed out at 120s — falling back to no-think mode")

        # Default path: thinking disabled, single call.
        # 120s covers cold-load (~36s for qwen3.5:9b on this server) plus
        # long-output generation. keep_alive="30m" pins the model in memory
        # so subsequent Deep Analysis clicks in a session avoid reload.
        resp = requests.post(
            f"{url}/api/chat",
            json={
                "model": model,
                "messages": messages,
                "stream": False,
                "think": False,
                "keep_alive": "30m",
                "options": {"temperature": 0.3, "num_predict": 2048},
            },
            timeout=120,
        )
        if resp.ok:
            data = resp.json()
            content = (data.get("message", {}).get("content") or "").strip()
            return content or None
        else:
            logger.warning(f"Ollama error: {resp.status_code}")
            return None
    except Exception as e:
        logger.warning(f"Ollama call failed: {e}")
        return None


def _call_openai(context: str, system_prompt: str, model: str, api_key: str,
                 base_url: Optional[str] = None) -> Optional[str]:
    """Call the OpenAI API, or an OpenAI-compatible endpoint when `base_url`
    is given (vLLM and similar servers accept any non-empty key)."""
    try:
        import openai
        client = openai.OpenAI(api_key=api_key or "not-needed", base_url=base_url)
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": context},
            ],
            temperature=0.3,
            max_tokens=800,
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        logger.warning(f"OpenAI call failed: {e}")
        return None


def _call_anthropic(context: str, system_prompt: str, model: str, api_key: str) -> Optional[str]:
    """Call the Anthropic Messages API.

    No sampling parameters: current Claude models reject `temperature` with a
    400. No `thinking` parameter either, so the call is valid on every model a
    user might type into the sidebar; the models that think adaptively return
    a `thinking` block ahead of the text, which is why the text is gathered
    from the typed blocks rather than read off `content[0]`.
    """
    try:
        import anthropic
        client = anthropic.Anthropic(api_key=api_key)
        resp = client.messages.create(
            model=model,
            system=system_prompt,
            messages=[{"role": "user", "content": context}],
            max_tokens=4000,
        )
        text = "".join(
            getattr(block, "text", "") for block in resp.content
            if getattr(block, "type", "") == "text"
        ).strip()
        return text or None
    except Exception as e:
        logger.warning(f"Anthropic call failed: {e}")
        return None


# ============================================================================
# Streamlit UI components
# ============================================================================

def _apply_pending_llm_widget_restore():
    """Apply deferred LLM widget state before sidebar widgets are instantiated."""
    import streamlit as st

    pending = st.session_state.pop("_pending_widget_state_restore", None)
    if not pending:
        return

    llm_keys = {
        "llm_backend",
        "ollama_model",
        "ollama_url",
        "openai_api_key",
        "openai_model",
        "anthropic_api_key",
        "anthropic_model",
    }
    for key, value in pending.items():
        if key in llm_keys:
            st.session_state[key] = value
        else:
            # Preserve any unrelated deferred widget state for the next owner.
            remaining = st.session_state.get("_pending_widget_state_restore", {})
            remaining[key] = value
            st.session_state["_pending_widget_state_restore"] = remaining


def render_llm_settings_sidebar():
    """Render LLM configuration in sidebar."""
    import streamlit as st

    _apply_pending_llm_widget_restore()

    with st.sidebar.expander("🤖 LLM Settings", expanded=False):
        if llm_disabled():
            st.caption(
                "AI interpretation is switched off on this server "
                "(`LLM_BACKEND=disabled`). Everything else works without it."
            )
            return

        # The deployment's default is only a default: a user who picks another
        # backend here keeps it for the session.
        default_backend = st.session_state.get("llm_backend", env_llm_backend())
        if default_backend not in LLM_BACKENDS:
            default_backend = "ollama"
        backend = st.selectbox(
            "LLM Backend",
            list(LLM_BACKENDS),
            index=LLM_BACKENDS.index(default_backend),
            key="llm_backend",
            help="Choose which LLM to use for interpretation. Ollama runs locally (free), OpenAI and Anthropic require API keys.",
        )

        if backend == "ollama":
            st.text_input(
                "Ollama model",
                value=st.session_state.get("ollama_model", DEFAULT_OLLAMA_MODEL),
                key="ollama_model",
                help="Model name (e.g., qwen3.5:9b, llama3.1:8b, gemma2)",
            )
            st.text_input(
                "Ollama URL",
                value=st.session_state.get("ollama_url", env_ollama_url()),
                key="ollama_url",
                help="Where Ollama answers. On a shared server this is set by the "
                     "administrator (OLLAMA_BASE_URL); on your own machine it is "
                     "http://localhost:11434.",
            )
            st.caption("No API key needed — Ollama runs at the address above.")
        elif backend == "openai":
            st.text_input(
                "OpenAI API Key",
                value=st.session_state.get("openai_api_key", ""),
                key="openai_api_key",
                type="password",
            )
            if env_api_key("openai"):
                st.caption("A key is configured on this server; leave the field blank to use it.")
            if env_openai_base_url():
                st.caption(f"Requests go to `{env_openai_base_url()}` (an OpenAI-compatible "
                           f"endpoint set by your administrator).")
            st.text_input(
                "Model",
                value=st.session_state.get("openai_model", DEFAULT_OPENAI_MODEL),
                key="openai_model",
            )
        elif backend == "anthropic":
            st.text_input(
                "Anthropic API Key",
                value=st.session_state.get("anthropic_api_key", ""),
                key="anthropic_api_key",
                type="password",
            )
            if env_api_key("anthropic"):
                st.caption("A key is configured on this server; leave the field blank to use it.")
            st.text_input(
                "Model",
                value=st.session_state.get("anthropic_model", DEFAULT_ANTHROPIC_MODEL),
                key="anthropic_model",
            )


def _run_llm_call(context: str, plot_type: str, sk: str) -> None:
    """Execute LLM call and store result in session state."""
    import streamlit as st

    if llm_disabled():
        return

    backend = st.session_state.get("llm_backend", env_llm_backend())
    if backend not in LLM_BACKENDS:
        backend = "ollama"
    model = ""
    api_key = ""
    # The sidebar wins when it has a value; the environment is the default.
    ollama_url = (st.session_state.get("ollama_url") or env_ollama_url()).rstrip("/")
    openai_base_url = env_openai_base_url()

    if backend == "ollama":
        model = st.session_state.get("ollama_model", DEFAULT_OLLAMA_MODEL)
    elif backend == "openai":
        model = st.session_state.get("openai_model", DEFAULT_OPENAI_MODEL)
        api_key = st.session_state.get("openai_api_key", "") or env_api_key("openai")
        # An OpenAI-compatible endpoint (vLLM) needs no real key.
        if not api_key and not openai_base_url:
            st.session_state[sk] = "__no_key__"
            return
    elif backend == "anthropic":
        model = st.session_state.get("anthropic_model", DEFAULT_ANTHROPIC_MODEL)
        api_key = st.session_state.get("anthropic_api_key", "") or env_api_key("anthropic")
        if not api_key:
            st.session_state[sk] = "__no_key__"
            return

    with st.spinner(f"🧠 Analyzing... ({model}, up to ~2 min on a cold model load)"):
        sys_prompt = _build_system_prompt(plot_type) if plot_type else INTERPRETATION_SYSTEM_PROMPT
        result = _call_llm(
            context, sys_prompt,
            backend=backend, model=model, api_key=api_key, ollama_url=ollama_url,
            openai_base_url=openai_base_url,
        )

    if result:
        st.session_state[sk] = result
    else:
        st.session_state[sk] = "__error__"
        logger.error(f"LLM call returned None: backend={backend}, model={model}")


def render_interpretation_with_llm_button(
    context: str,
    key: str,
    result_session_key: Optional[str] = None,
    plot_type: str = "",
) -> None:
    """Render LLM deep analysis button and styled result callout.

    UX flow:
    1. Button: "🧠 Deep Analysis" — clean, no pre-click clutter
    2. On click: LLM call, result appears in styled callout box
    3. Inside callout: follow-up text area + re-analyze button
       (only shown after first result, not before)
    """
    import streamlit as st

    # A deployment that switched the feature off shows nothing at all — not a
    # button that explains itself away when clicked.
    if llm_disabled():
        return

    sk = result_session_key or f"llm_result_{key}"
    user_ctx_key = f"{key}_user_context"
    reanalyze_key = f"{key}_reanalyze"

    # Show button only if no result yet
    res = st.session_state.get(sk)
    if not res:
        if st.button("🧠 Deep Analysis", key=key, help="Get expert-level AI interpretation of these results"):
            _run_llm_call(context, plot_type, sk)
            res = st.session_state.get(sk)

    # Display result in styled callout
    if res == "__no_key__":
        backend = st.session_state.get("llm_backend", "ollama")
        st.warning(f"Please configure your {backend.title()} API key in the sidebar (🤖 LLM Settings).")
    elif res == "__unavailable__":
        st.caption(
            "To use this feature: (1) Install Ollama from [ollama.ai](https://ollama.ai). "
            "(2) Run `ollama serve` in a terminal. "
            "(3) Pull a model: `ollama pull qwen3.5:9b`."
        )
    elif isinstance(res, str) and res.startswith("__model_missing__"):
        _installed = res.split(":", 1)[1].strip() if ":" in res else ""
        st.warning(
            f"Ollama is running, but model `{st.session_state.get('ollama_model', DEFAULT_OLLAMA_MODEL)}` "
            f"is not installed."
            + (f" Installed models: {_installed}." if _installed else "")
            + " Pull it with `ollama pull <model>` or enter an installed model in the sidebar (🤖 LLM Settings)."
        )
    elif res == "__error__":
        # Name the backend that actually failed. This used to tell every user
        # to check whether Ollama was running, including users of the two
        # cloud backends — whose real failure was a missing SDK or a bad key.
        _backend = st.session_state.get("llm_backend", env_llm_backend())
        if _backend == "ollama":
            _url = (st.session_state.get("ollama_url") or env_ollama_url()).rstrip("/")
            st.warning(
                f"Could not get interpretation from Ollama at `{_url}` "
                f"(model `{st.session_state.get('ollama_model', DEFAULT_OLLAMA_MODEL)}`). "
                f"Check the address and model in the sidebar (🤖 LLM Settings), and "
                f"verify Ollama is running: `curl {_url}/api/tags`"
            )
        else:
            _model_key = f"{_backend}_model"
            st.warning(
                f"Could not get interpretation from {_backend.title()} "
                f"(model `{st.session_state.get(_model_key, '')}`). Check the API key "
                f"and model name in the sidebar (🤖 LLM Settings); the provider's "
                f"error is in the app log."
            )
        # Allow retry
        if st.button("🔄 Retry", key=f"{key}_retry"):
            st.session_state.pop(sk, None)
            _run_llm_call(context, plot_type, sk)
            res = st.session_state.get(sk)
    elif res:
        # Styled callout — convert markdown to HTML so it renders inside the styled div
        import re

        def _md_to_html(text: str) -> str:
            """Minimal markdown to HTML for LLM output."""
            # Bold
            text = re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', text)
            # Italic
            text = re.sub(r'\*(.+?)\*', r'<em>\1</em>', text)
            # Horizontal rule
            text = text.replace('\n---\n', '<hr style="margin: 12px 0; border-color: #e2e8f0;">')
            # Numbered items on new lines
            text = re.sub(r'\n(\d+\.)', r'<br><br>\1', text)
            # Bullet points
            text = re.sub(r'\n- ', r'<br>• ', text)
            # Double newlines to paragraph breaks
            text = text.replace('\n\n', '<br><br>')
            # Single newlines to line breaks
            text = text.replace('\n', '<br>')
            return text

        html_res = _md_to_html(res)
        st.markdown(
            f'<div style="border-left: 3px solid #6366f1; padding: 12px 16px; '
            f'background: rgba(99, 102, 241, 0.04); border-radius: 4px; '
            f'margin: 8px 0 12px 0;">'
            f'<strong style="color: #6366f1;">🧠 AI Analysis</strong>'
            f'<div style="margin-top: 8px; line-height: 1.6;">{html_res}</div></div>',
            unsafe_allow_html=True,
        )

        # Follow-up area (inside the result context, not before it)
        with st.expander("💬 Ask a follow-up", expanded=False):
            st.text_area(
                "Follow-up question",
                key=user_ctx_key,
                placeholder="E.g., 'Is this good enough for a JAMA submission?' or 'What about the outliers in BMI?'",
                label_visibility="collapsed",
            )
            if st.button("🔄 Ask", key=reanalyze_key):
                user_txt = (st.session_state.get(user_ctx_key) or "").strip()
                if user_txt:
                    # Build follow-up context that includes the previous analysis
                    followup_ctx = (
                        f"# PREVIOUS AI ANALYSIS (already provided to the researcher)\n"
                        f"{res}\n\n"
                        f"# RESEARCHER'S FOLLOW-UP QUESTION\n"
                        f"{user_txt}\n\n"
                        f"Answer the follow-up question directly. Do NOT repeat your previous analysis. "
                        f"Build on it — add new insight, correct if needed, or go deeper on the specific question asked."
                    )
                    followup_sk = f"{sk}_followup"
                    _run_llm_call(followup_ctx, plot_type, followup_sk)
                    followup_res = st.session_state.get(followup_sk)
                    if followup_res and followup_res not in ("__error__", "__no_key__"):
                        st.session_state[sk] = res + f"\n\n---\n\n**Follow-up — {user_txt}**\n\n{followup_res}"
                    st.rerun()
