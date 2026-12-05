"""
Theory Anchor System — bridges coaching insights to interactive Theory Reference demos.

Each anchor maps a concept key to:
- A plain-language "why this matters" summary (shown inline on coaching cards)
- A misconception to surface (the most common mistake)
- A "what to look for" prompt (trains the user's eye on their own results)
- The chapter and section in the Theory Reference for the full interactive demo

Usage in coaching_ui.py:
    from utils.theory_anchors import render_theory_link
    render_theory_link("skewness")  # renders expandable theory card inline

Usage in insight_ledger.py:
    Insight(..., theory_anchor="skewness")
"""
from typing import Optional, Dict, Any, List

from ml import name_registry as _name_registry
import streamlit as st


# ---------------------------------------------------------------------------
# Anchor definitions
# ---------------------------------------------------------------------------
# Each anchor contains the educational content that surfaces inline on
# coaching cards. The full interactive demo lives on the Theory Reference page.

THEORY_ANCHORS: Dict[str, Dict[str, str]] = {
    # ── Chapter 1: Data Quality & Assumptions ──────────────────────────────
    "skewness": {
        "chapter": "Data Quality & Assumptions",
        "section": "Skewness",
        "why_it_matters": (
            "Skewed features stretch one tail of the distribution, pulling the mean "
            "away from the center. For linear, neural, and distance-based models this "
            "distorts optimization — a few extreme values dominate squared-error loss "
            "and inflate distances. Tree-based models are unaffected because they "
            "split on rank order, not magnitude."
        ),
        "misconception": (
            "A skewed feature is not automatically a problem for every model. "
            "Check which models you're training before deciding to transform."
        ),
        "what_to_look_for": (
            "In your EDA histograms, look for whether one tail stretches much "
            "farther than the other. If the mean and median are far apart, skew "
            "is affecting the feature's center of gravity."
        ),
    },
    "outliers": {
        "chapter": "Data Quality & Assumptions",
        "section": "Outliers",
        "why_it_matters": (
            "Outliers with high leverage can reshape a regression line by themselves. "
            "The danger is not just that a value is extreme — it's that an extreme "
            "value far from the data center pulls the model toward itself. "
            "Linear and neural models are most vulnerable."
        ),
        "misconception": (
            "High leverage alone is not dangerous. An outlier needs both unusual "
            "feature values AND a large residual to actually distort the model."
        ),
        "what_to_look_for": (
            "In your EDA outlier flags, check whether flagged observations are "
            "extreme in the feature space (high leverage) AND poorly predicted "
            "(large residual). If only one is true, the outlier may be harmless."
        ),
    },
    "collinearity": {
        "chapter": "Data Quality & Assumptions",
        "section": "Collinearity",
        "why_it_matters": (
            "When features are highly correlated, the model can't tell which one "
            "deserves credit. Coefficient estimates become unstable — they can flip "
            "sign between samples — even though predictions remain fine. "
            "This is purely an interpretation problem, not a prediction problem."
        ),
        "misconception": (
            "Collinearity does not hurt prediction accuracy. It hurts your ability "
            "to interpret individual coefficients. If you only care about ŷ, it's fine."
        ),
        "what_to_look_for": (
            "Look at the VIF values in your EDA output. VIF = 10 means the other "
            "features explain 90% of this one's variance, so its coefficient's "
            "variance is 10 times what it would be without that overlap (its "
            "standard error about 3.2 times). The coefficient is unstable, not noise."
        ),
    },
    "class_imbalance": {
        "chapter": "Data Quality & Assumptions",
        "section": "Class Imbalance",
        "why_it_matters": (
            "When one class dominates, a model can achieve high accuracy by ignoring "
            "the minority class entirely. Accuracy becomes a trap — it rewards doing "
            "nothing useful. Class-aware metrics (recall, F1, AUPRC) and weighted "
            "training correct for this."
        ),
        "misconception": (
            "Class imbalance does not mean the dataset is unusable. It means your "
            "training objective, threshold, and evaluation metrics need to reflect "
            "the asymmetry."
        ),
        "what_to_look_for": (
            "If accuracy is high but recall is low, the model is probably ignoring "
            "the minority class. Compare accuracy to the majority-class baseline — "
            "if they're close, accuracy is lying to you."
        ),
    },
    # `AUDIT-021`, the same claim one surface over from `ml/model_coach.py`.
    # This entry taught the rule of 10–20 as "the classic rule" with nothing
    # saying it has been superseded, and told the reader to count per VARIABLE.
    # `CLINICAL_SURVEY_PACK.md` §A5.4 is [SETTLED] on both halves. The Theory
    # Reference is where a researcher goes to learn the concept, so it is the
    # worst of the three surfaces to leave stating the retired version.
    "sample_size": {
        "chapter": "Data Quality & Assumptions",
        "section": "Events Per Candidate Parameter (EPV)",
        "why_it_matters": (
            "With too few outcome events per parameter the model fits noise "
            "instead of signal. Count PARAMETERS, not columns: a 4-knot spline "
            "is 3 parameters and a 5-level factor is 4, and candidates count "
            "even if you later drop them. The familiar rule of 10–20 events "
            "per variable is a legacy heuristic — it both under- and "
            "over-estimates what a model needs depending on prevalence and "
            "expected model strength, and the field's criterion is now Riley "
            "et al.'s criteria-based minimum (Stat Med 2019; pmsampsize), "
            "which needs an anticipated model R² this app does not hold and "
            "therefore does not compute."
        ),
        "misconception": (
            "A small dataset doesn't mean you can't do ML — it means you need simpler "
            "models and stronger regularization. Choosing a neural network on n=80 "
            "is almost always a mistake."
        ),
        "what_to_look_for": (
            "The EPV on the Upload page is events divided by candidate "
            "parameters. It is a description of how much information the fit "
            "has per parameter, not a pass mark: a low value is a reason to "
            "prefer penalized linear models and to report confidence "
            "intervals, and no value of it certifies that the sample is "
            "adequate. Only the criteria-based calculation does that, and it "
            "needs a number about your study that this app never asked you for."
        ),
    },
    "high_dimensionality": {
        "chapter": "Data Quality & Assumptions",
        "section": "The Curse of Dimensionality",
        "why_it_matters": (
            "As features grow relative to samples, 'local' neighborhoods cover "
            "nearly the entire dataset. Distance-based methods like KNN degrade "
            "because all points become approximately equidistant. Feature selection "
            "or dimensionality reduction becomes necessary."
        ),
        "misconception": (
            "More features is not always better. Beyond a point, each additional "
            "feature adds more noise than signal, and the model needs exponentially "
            "more data to fill the space."
        ),
        "what_to_look_for": (
            "If p/n > 0.5, be cautious with distance-based and unregularized linear "
            "models. If p > n, you must use regularization or dimensionality reduction."
        ),
    },
    "missing_data": {
        "chapter": "Data Quality & Assumptions",
        "section": "The Three Missing Data Mechanisms",
        "why_it_matters": (
            "How you handle missing data depends on WHY it's missing. If missingness "
            "is related to the missing value itself (MNAR), simple imputation introduces "
            "bias. The mechanism determines the method."
        ),
        "misconception": (
            "Mean imputation is not 'safe.' It shrinks variance, distorts correlations, "
            "and can introduce bias. Iterative imputation preserves more structure, but "
            "the app's is a single imputation, so standard errors computed from the "
            "completed data are too small."
        ),
        "what_to_look_for": (
            "Check the missingness pattern: is it random across features, or concentrated "
            "in certain variables? If one feature is 40%+ missing, imputed values dominate "
            "that column — the model is partly predicting from guesses."
        ),
    },

    # ── Chapter 2: Feature Engineering & Selection ─────────────────────────
    "leakage": {
        "chapter": "Feature Engineering & Selection",
        "section": "Information Leakage",
        "why_it_matters": (
            "If any preprocessing step — feature selection, scaling, imputation — uses "
            "test data, the model has seen information it shouldn't have. Performance "
            "estimates become optimistically biased. This is the most common silent "
            "methodological error in published ML work."
        ),
        "misconception": (
            "Leakage doesn't just mean 'the target leaked into features.' It includes "
            "any step where test-set information influences training decisions, including "
            "feature selection and hyperparameter tuning."
        ),
        "what_to_look_for": (
            "A small gap between training and test performance is not by itself a sign "
            "of leakage. The signs are a test score better than the problem allows, one "
            "feature that predicts almost perfectly, or a feature recorded after the "
            "outcome. Check how each step was fitted: on the training rows only."
        ),
    },

    # ── Chapter 4: Preprocessing Theory ────────────────────────────────────
    "scaling": {
        "chapter": "Preprocessing Theory",
        "section": "When Scaling Helps vs. Hurts",
        "why_it_matters": (
            "Features on different scales cause distance-based and gradient-based "
            "models to weight them unevenly — a feature ranging 0–1000 dominates "
            "one ranging 0–1, regardless of actual importance."
        ),
        "misconception": (
            "Tree-based models do not need scaling: rescaling a column cannot move a "
            "split, so Smart Defaults leave them unscaled."
        ),
        "what_to_look_for": (
            "Penalized linear models, neural networks, KNN and SVM need scaling, and "
            "Smart Defaults apply it. Trees and the unpenalized GLM predict the same "
            "either way; for the GLM, scaling sets the units of its coefficients."
        ),
    },
    "transforms": {
        "chapter": "Feature Engineering & Selection",
        "section": "Mathematical Transforms",
        "why_it_matters": (
            "Log and Yeo-Johnson transforms compress long tails, making skewed "
            "distributions more symmetric (Preprocess offers both for features; Box-Cox "
            "is offered for the outcome on Train & Compare). This can help linear models, "
            "whose squared-error loss gives extreme values a large say."
        ),
        "misconception": (
            "Not every skewed feature needs a transform. If you're only training trees, "
            "the skew doesn't matter. Transforms change coefficient interpretation in "
            "linear models — be prepared to back-transform."
        ),
        "what_to_look_for": (
            "Compare the feature's distribution in EDA with what the transform does to it: "
            "it should compress the long tail without over-correcting into the opposite skew."
        ),
    },

    # ── Chapter 5: Evaluation & Validation ─────────────────────────────────
    "calibration": {
        "chapter": "Evaluation & Validation",
        "section": "Calibration",
        "why_it_matters": (
            "A model can rank cases correctly (high AUROC) while still reporting "
            "probabilities that are systematically wrong. If predicted 80% means "
            "actual 60%, the probabilities can't be used for risk communication "
            "or threshold-based decisions."
        ),
        "misconception": (
            "High AUROC does not guarantee calibrated probabilities. Discrimination "
            "and calibration are independent properties."
        ),
        "what_to_look_for": (
            "On the calibration plot, check whether the curve follows the diagonal. "
            "Above it, the predicted risks are too low; below it, too high. A curve "
            "flatter than the diagonal (calibration slope below 1) means the "
            "predictions are too extreme, which is what overconfident means. There is "
            "no universal cut-off for ECE; read it with the plot."
        ),
    },
    "cross_validation": {
        "chapter": "Evaluation & Validation",
        "section": "k-Fold Cross-Validation",
        "why_it_matters": (
            "A single train/test split gives one estimate that depends on which "
            "observations happened to land where. Cross-validation gives k estimates, "
            "revealing both expected performance and its uncertainty."
        ),
        "misconception": (
            "Cross-validation does not give k independent proofs. It gives repeated "
            "estimates of how the same procedure behaves under different partitions."
        ),
        "what_to_look_for": (
            "Look at the spread across folds, not just the mean. A model with mean "
            "AUROC 0.84 ± 0.09 is much less trustworthy than one with 0.82 ± 0.02."
        ),
    },
    "threshold_choice": {
        "chapter": "Evaluation & Validation",
        "section": "Classification Metrics",
        "why_it_matters": (
            "The default threshold of 0.5 is arbitrary. Lowering it catches more "
            "true positives (higher recall) but also more false positives (lower "
            "precision). The right threshold is a domain decision, not a statistical one."
        ),
        "misconception": (
            "There is no 'correct' threshold. A cancer screening model and a spam "
            "filter need completely different thresholds even if they use the same algorithm."
        ),
        "what_to_look_for": (
            "If recall is low but precision is high, consider lowering the threshold. "
            "If false positives are costly, raise it. Look at the precision-recall tradeoff."
        ),
    },

    # ── Chapter 5: Explainability ──────────────────────────────────────────
    "shap": {
        "chapter": "Evaluation & Validation",
        "section": "SHAP Values",
        "why_it_matters": (
            "SHAP values decompose each prediction into per-feature contributions "
            "that sum to the difference from the baseline. They explain how the "
            "model uses features, not whether those features cause the outcome."
        ),
        "misconception": (
            "SHAP importance is not causality. A feature can have high SHAP values "
            "because it's a proxy or correlate, not because it drives the outcome."
        ),
        "what_to_look_for": (
            "On the SHAP beeswarm, look for features with wide horizontal spread — "
            "they matter most. Then check the color pattern: consistent color on one "
            "side means a clear directional relationship."
        ),
    },
    "pdp_ice": {
        "chapter": "Evaluation & Validation",
        "section": "Partial Dependence Plots (PDP)",
        "why_it_matters": (
            "A PDP shows the average effect of a feature. Individual effects can "
            "differ, and when they pull in opposite directions the average can hide "
            "them: the feature interacts with something else."
        ),
        "misconception": (
            "A flat PDP does not prove a feature is unimportant. Its effect may depend "
            "on other variables."
        ),
        "what_to_look_for": (
            "The app does not draw ICE curves. If the PDP is flat but SHAP says the "
            "feature matters, look at that feature's SHAP spread on the beeswarm: a "
            "wide spread with mixed colors points to an interaction the average hides. "
            "scikit-learn's PartialDependenceDisplay with kind='both' draws ICE curves."
        ),
    },

    # ── Chapter 7: Sensitivity & Robustness ────────────────────────────────
    "seed_sensitivity": {
        "chapter": "Sensitivity & Robustness",
        "section": "Seed Sensitivity",
        "why_it_matters": (
            "If your results change substantially with a different random seed, "
            "the finding is fragile — it depends on the particular data split, "
            "not a real pattern."
        ),
        "misconception": (
            "A single good seed is not evidence of a reliable model. If other seeds "
            "tell a different story, the uncertainty belongs in the paper."
        ),
        "what_to_look_for": (
            "Look at the CV% across seeds. Below 2% is robust. Above 10% means "
            "the single-seed result you'd report is not representative."
        ),
    },
    "bootstrap": {
        "chapter": "Sensitivity & Robustness",
        "section": "Bootstrap Stability",
        "why_it_matters": (
            "Bootstrap confidence intervals quantify how much a metric would move "
            "if you had drawn a slightly different sample. Overlap between two "
            "models' CIs is not a test of their difference."
        ),
        "misconception": (
            "A 95% CI does not mean 95% probability the true value is inside. "
            "It means this procedure captures the true value about 95% of the time "
            "across repeated samples."
        ),
        "what_to_look_for": (
            "If two models' bootstrap CIs overlap, that alone shows neither that "
            "they are equal nor which is better: models scored on the same test "
            "rows can differ reliably even when their intervals overlap."
        ),
    },

    # ── Model-family-specific ──────────────────────────────────────────────
    "regularization": {
        "chapter": "Data Quality & Assumptions",
        "section": "Collinearity",
        "why_it_matters": (
            "Regularization (Ridge/LASSO) stabilizes coefficient estimates when "
            "features are correlated. Ridge shrinks correlated coefficients toward "
            "each other; LASSO sets some to zero. Neither discovers which variable "
            "is 'truly important.'"
        ),
        "misconception": (
            "Regularization is not feature selection in the causal sense. LASSO "
            "picks variables for pragmatic prediction, not because they're "
            "biologically fundamental."
        ),
        "what_to_look_for": (
            "If using Ridge and coefficients look stable, regularization is working. "
            "If using LASSO and it zeros out a feature you expected to matter, it may "
            "be correlated with another feature that LASSO kept instead."
        ),
    },
    "bias_variance": {
        "chapter": "Model Families",
        "section": "Distance-Based",
        "why_it_matters": (
            "Every model has a flexibility knob: too flexible and it memorizes noise "
            "(overfitting); too rigid and it misses the real pattern (underfitting). "
            "The sweet spot depends on your data's complexity and sample size."
        ),
        "misconception": (
            "A model with perfect training performance is not a good model — it's "
            "almost certainly overfit. The goal is good test performance, which requires "
            "controlled complexity."
        ),
        "what_to_look_for": (
            "Compare train vs test metrics. A large gap (e.g., train R² = 0.95, "
            "test R² = 0.60) signals overfitting. Consider simpler models or stronger "
            "regularization."
        ),
    },
}

# ---------------------------------------------------------------------------
# Mapping: insight category × model_scope → theory anchor key
# ---------------------------------------------------------------------------
# Used to auto-assign theory_anchor when insights are created.
# Key: (category, issue_subtype) → anchor key
# issue_subtype comes from the insight ID pattern or metadata.

# ─────────────────────────────────────────────────────────────────────────────
# Which insight earns which theory anchor
#
# **Exact key or declared alias; an unknown insight yields silence.** This is
# `ml/name_registry.py`'s remedy, and this registry is the FIFTH member of the
# class it exists for — after `clinical_units`, `physiology_reference`,
# `_KNOWN_UNITS` (`IMPORT-267`) and `ml/triage.py`'s three local lists
# (`COACH-034`).
#
# It was matched three ways, and the third was the dangerous one:
#
#   1. an explicit `theory_anchor` field — exact, and correct;
#   2. `keyword in insight.id.lower() or keyword in insight.category.lower()` —
#      substring against a structured identifier;
#   3. **a substring scan of `insight.finding`, which is PROSE.** Twenty
#      keywords against a sentence, so `"missing"` matched *"no missing values"*
#      and linked a clean column to the missing-data theory, `"seed"` matched
#      *"seeds were not varied"* and *"seed"* inside any word containing it, and
#      a reworded finding silently lost its link entirely.
#
# `FEATURE_PARITY.md` calls this pair *the most fragile intelligent feature in
# the app*. The prose scan is gone: an insight whose category is not declared
# here gets **no theory link**, which is the governing rule's *may be silent*
# branch taken deliberately. A missing link is a gap the user can see; a wrong
# link teaches the wrong concept beside the right number.
#
# Every keyword the prose scan carried that names a real concept is declared
# below as an alias, so nothing that was reliably reachable became unreachable.
_INSIGHT_ANCHORS: Dict[str, List[str]] = {
    "skewness": ["skew", "non_normality", "non_normal", "log_transform"],
    "outliers": ["outlier", "extreme_values", "winsorize"],
    "collinearity": ["collinear", "vif", "multicollinearity", "correlated_features"],
    "class_imbalance": ["imbalance", "imbalanced", "class_balance", "minority_class"],
    "missing_data": ["missing", "missingness", "imputation", "imput", "nan"],
    "high_dimensionality": ["dimension", "dimensionality", "p_over_n", "wide_data"],
    "sample_size": ["low_sample_size", "small_sample", "epv",
                    "events_per_variable"],
    "scaling": ["feature_scale", "feature_scaling", "standardization"],
    "leakage": ["target_leakage", "data_leakage"],
    "calibration": ["calibrat", "ece", "brier"],
    "seed_sensitivity": ["seed", "seed_variance", "random_state"],
    "bootstrap": ["confidence_interval", "resampling"],
    "shap": ["shapley", "feature_attribution"],
    "regularization": ["regulariz", "ridge", "lasso", "elasticnet", "penalty"],
}

# Kept as a name so anything importing it still resolves. Derived from the
# registry rather than maintained beside it — two lists of the same fact is the
# drift this whole class is about.
INSIGHT_CATEGORY_TO_ANCHOR = {
    alias: anchor
    for anchor, aliases in _INSIGHT_ANCHORS.items()
    for alias in [anchor, *aliases]
}

_INSIGHT_LOOKUP = _name_registry.build(_INSIGHT_ANCHORS)


def get_theory_anchor(anchor_key: str) -> Optional[Dict[str, str]]:
    """Look up a theory anchor by key. Returns None if not found."""
    return THEORY_ANCHORS.get(anchor_key)


def infer_theory_anchor(insight: "Insight") -> Optional[str]:
    """The theory anchor for this insight, or `None`.

    Two sources, both exact:

    1. an explicit `theory_anchor` field, which is the insight saying so;
    2. the declared registry, matched against `category` and `id` — structured
       identifiers, by exact key or declared alias.

    **The prose scan is gone**, and its absence is the fix rather than a
    regression. Twenty keywords against `insight.finding` meant `"missing"`
    matched *"no missing values"*, and a reworded finding lost its link with
    nothing saying so. `None` is an answer: this insight has no theory link, and
    a gap the user can see beats a wrong concept beside a right number.
    """
    anchor = getattr(insight, "theory_anchor", None)
    if anchor and anchor in THEORY_ANCHORS:
        return anchor

    for field in (getattr(insight, "category", None), getattr(insight, "id", None)):
        found = _name_registry.match(field, _INSIGHT_LOOKUP)
        if found and found in THEORY_ANCHORS:
            return found
    return None


def render_theory_link(
    anchor_key: str,
    context_hint: str = "",
    compact: bool = False,
    show_demo: bool = True,
    page_context: str = "coaching",
) -> bool:
    """Render an inline theory expansion for a coaching card.

    Args:
        anchor_key: Key into THEORY_ANCHORS
        context_hint: Optional text to prepend (e.g., "BMI has skewness = 3.2")
        compact: If True, render minimal (just the link, no expansion)
        show_demo: If True, embed the interactive demo inline when available
        page_context: Unique prefix for widget keys (avoids collisions across pages)

    Returns:
        True if rendered, False if anchor not found.
    """
    anchor = THEORY_ANCHORS.get(anchor_key)
    if not anchor:
        return False

    label = f"📖 Understand why: {anchor['section']}"

    if compact:
        st.caption(f"{label} → Theory Reference: {anchor['chapter']}")
        return True

    with st.expander(label, expanded=False):
        # Why it matters (the core educational content)
        st.markdown(f"**Why this matters for your analysis:**")
        st.markdown(anchor["why_it_matters"])

        # What to look for in YOUR results
        if anchor.get("what_to_look_for"):
            st.markdown(f"**What to look for in your results:**")
            st.markdown(anchor["what_to_look_for"])

        # Common mistake
        if anchor.get("misconception"):
            st.markdown(
                f'<div style="background:#fef2f2; border-left:3px solid #dc2626; '
                f'border-radius:0 6px 6px 0; padding:0.7rem 1rem; margin:0.5rem 0; '
                f'font-size:0.85rem; color:#7f1d1d; line-height:1.5;">'
                f'⚠️ <strong>Common mistake:</strong> {anchor["misconception"]}</div>',
                unsafe_allow_html=True,
            )

        # Inline interactive demo if available — rendered directly, no sub-expander
        if show_demo:
            from utils.theory_demos import render_inline_demo
            render_inline_demo(anchor_key, page_context=page_context, expanded=True, wrapped=False)

        # Deep link into the full Theory Reference, preselecting the chapter —
        # the previous plain-text breadcrumb left users to hunt for it by hand.
        try:
            st.session_state["theory_target_chapter"] = anchor["chapter"]
            st.page_link(
                "pages/11_Theory_Reference.py",
                label=f"📚 Dive deeper → Theory Reference · {anchor['chapter']} · {anchor['section']}",
            )
        except Exception:
            st.caption(f"📚 Dive deeper → Theory Reference · {anchor['chapter']} · {anchor['section']}")

    return True
