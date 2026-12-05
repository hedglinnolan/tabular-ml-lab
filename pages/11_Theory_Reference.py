"""
📖 Theory Reference — Statistical foundations behind every page of Tabular ML Lab.

Structured as a browsable reference: selectbox picks the chapter, tabs organize
parallel content (e.g., model families), and expanders offer optional deep dives.
"""

import streamlit as st
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from utils.theme import inject_custom_css, render_sidebar_workflow
from ml.stats_tests import K_SAMPLE_ANOVA, TWO_SAMPLE_T_TEST

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Theory Reference | Tabular ML Lab",
    page_icon="📖",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_custom_css()
render_sidebar_workflow(current_page="11_Theory")

# ── Local styles ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* Chapter intro card — gradient card, white text on purple/blue */
.theory-intro {
    background: linear-gradient(135deg, rgba(102, 126, 234, 0.9) 0%, rgba(118, 75, 162, 0.9) 100%);
    border-radius: 10px;
    padding: 1.3rem 1.5rem;
    margin-bottom: 1.5rem;
    color: #fff;
    font-size: 0.95rem;
    line-height: 1.65;
    box-shadow: 0 4px 16px rgba(102, 126, 234, 0.2);
}
.theory-intro strong { color: #fff; font-weight: 700; }
.theory-intro em { color: rgba(255,255,255,0.9); }

/* Section heading inside chapters */
.theory-section-head {
    font-size: 1.1rem;
    font-weight: 700;
    color: #1e293b;
    margin: 1.6rem 0 0.6rem 0;
    letter-spacing: -0.01em;
}

/* Citation badge */
.cite {
    display: inline-block;
    background: #ede9fe;
    color: #5b21b6;
    font-size: 0.78rem;
    padding: 0.15rem 0.55rem;
    border-radius: 4px;
    margin-left: 0.3rem;
    vertical-align: middle;
    font-weight: 600;
    border: 1px solid #ddd6fe;
}

/* App connection callout — green accent on light bg */
.app-callout {
    background: #f0fdf4;
    border-left: 3px solid #16a34a;
    border-radius: 0 8px 8px 0;
    padding: 0.9rem 1.2rem;
    margin: 1rem 0;
    font-size: 0.9rem;
    color: #14532d;
    line-height: 1.55;
}
.app-callout strong { color: #052e16; }

/* Key takeaway box — amber accent on light bg */
.key-takeaway {
    background: #fffbeb;
    border-left: 3px solid #d97706;
    border-radius: 0 8px 8px 0;
    padding: 0.9rem 1.2rem;
    margin: 1rem 0;
    font-size: 0.9rem;
    color: #713f12;
    line-height: 1.55;
}
.key-takeaway strong { color: #451a03; }

/* Worked example card */
.worked-example {
    background: #eff6ff;
    border-left: 3px solid #2563eb;
    border-radius: 0 8px 8px 0;
    padding: 0.95rem 1.2rem;
    margin: 1rem 0;
    font-size: 0.9rem;
    color: #1e3a8a;
    line-height: 1.6;
}
.worked-example strong { color: #1e40af; }

/* Visual guidance card */
.visual-guide {
    background: #ecfeff;
    border-left: 3px solid #0891b2;
    border-radius: 0 8px 8px 0;
    padding: 0.95rem 1.2rem;
    margin: 1rem 0;
    font-size: 0.9rem;
    color: #164e63;
    line-height: 1.6;
}
.visual-guide strong { color: #155e75; }

/* Misconception / reviewer trap */
.misconception-box {
    background: #fef2f2;
    border-left: 3px solid #dc2626;
    border-radius: 0 8px 8px 0;
    padding: 0.95rem 1.2rem;
    margin: 1rem 0;
    font-size: 0.9rem;
    color: #7f1d1d;
    line-height: 1.6;
}
.misconception-box strong { color: #991b1b; }

/* Self-check prompt */
.self-check {
    background: #f5f3ff;
    border-left: 3px solid #7c3aed;
    border-radius: 0 8px 8px 0;
    padding: 0.95rem 1.2rem;
    margin: 1rem 0;
    font-size: 0.9rem;
    color: #4c1d95;
    line-height: 1.6;
}
.self-check strong { color: #5b21b6; }

/* Guidance card */
.guidance-card {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 0.95rem 1.2rem;
    margin: 0.5rem 0 1.2rem 0;
    font-size: 0.88rem;
    color: #334155;
    line-height: 1.6;
}
.guidance-card strong { color: #1e293b; }

/* Page hero */
.theory-hero {
    text-align: center;
    padding: 1.5rem 0 1rem 0;
}
.theory-hero h1 {
    font-size: 1.8rem;
    font-weight: 800;
    background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.3rem;
}
.theory-hero .subtitle {
    color: #475569;
    font-size: 0.95rem;
    max-width: 640px;
    margin: 0 auto;
    line-height: 1.5;
}
</style>
""", unsafe_allow_html=True)


# ── Hero ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="theory-hero">
    <h1>📖 Theory Reference</h1>
    <p class="subtitle">
        The statistical reasoning behind every recommendation, coaching prompt, and
        model assumption in Tabular ML Lab — written for researchers who want to
        understand <em>why</em>, not just <em>what</em>.
    </p>
</div>
""", unsafe_allow_html=True)

st.markdown("---")

st.markdown(
    """
<div class="guidance-card">
<strong>How the numbers are computed:</strong> the <a href="#technical-faq">Technical FAQ</a>
after the last chapter documents the numbers the app reports, each with a worked example you
can check step by step and in R, and names the few it does not cover yet.
</div>
""",
    unsafe_allow_html=True,
)

st.markdown(
    """
<div class="guidance-card">
<strong>How to use this page as a learner:</strong> move in this order — first read <em>why the concept matters</em>, then study the equation, then use the worked example and visual prompt to build intuition, and finally check yourself with the misconception and self-check boxes. The goal is not to memorize formulas, but to understand what the app is doing and why it matters for your study.
</div>
""",
    unsafe_allow_html=True,
)

# ── Chapter selector ─────────────────────────────────────────────────────────
CHAPTERS = [
    "Data Quality & Assumptions",
    "Feature Engineering & Selection",
    "Model Families",
    "Preprocessing Theory",
    "Evaluation & Validation",
    "Statistical Testing",
    "Sensitivity & Robustness",
    "Reporting Standards (TRIPOD)",
]

# Coaching cards deep-link here with a target chapter; honor it (one-shot)
_target_chapter = st.session_state.pop("theory_target_chapter", None)
if _target_chapter in CHAPTERS:
    st.session_state["theory_chapter_select"] = _target_chapter

chapter = st.selectbox(
    "Choose a chapter",
    CHAPTERS,
    index=0,
    key="theory_chapter_select",
    help="Each chapter covers the theory behind one or more pages of the app.",
)

st.markdown("<div style='margin-top: 0.5rem'></div>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# Helper functions for consistent rendering
# ══════════════════════════════════════════════════════════════════════════════

def intro(text: str):
    """Render a chapter introduction card."""
    st.markdown(f'<div class="theory-intro">{text}</div>', unsafe_allow_html=True)


def section(title: str):
    """Render a section heading within a chapter."""
    st.markdown(f'<div class="theory-section-head">{title}</div>', unsafe_allow_html=True)


def app_connection(text: str):
    """Render a callout linking theory to the app."""
    st.markdown(f'<div class="app-callout">🔬 <strong>In the app:</strong> {text}</div>', unsafe_allow_html=True)


def cite(text: str):
    """Return a citation badge HTML string for inline use."""
    return f'<span class="cite">{text}</span>'


def takeaway(text: str):
    """Render a key takeaway box."""
    st.markdown(f'<div class="key-takeaway">💡 <strong>Key takeaway:</strong> {text}</div>', unsafe_allow_html=True)


def worked_example(text: str):
    """Render a worked example box."""
    st.markdown(f'<div class="worked-example">🧮 <strong>Worked example:</strong> {text}</div>', unsafe_allow_html=True)


def visual_guide(text: str):
    """Render a visual attention prompt."""
    st.markdown(f'<div class="visual-guide">👀 <strong>What to look for:</strong> {text}</div>', unsafe_allow_html=True)


def misconception(text: str):
    """Render a misconception / reviewer trap box."""
    st.markdown(f'<div class="misconception-box">⚠️ <strong>Common misconception:</strong> {text}</div>', unsafe_allow_html=True)


def self_check(text: str):
    """Render a short self-explanation prompt."""
    st.markdown(f'<div class="self-check">🧠 <strong>Self-check:</strong> {text}</div>', unsafe_allow_html=True)


def references(refs: list[str]):
    """Render a references section at the bottom of a chapter or tab."""
    st.markdown("---")
    st.markdown(f'<div class="theory-section-head">References</div>', unsafe_allow_html=True)
    for ref in refs:
        st.markdown(f"- {ref}")


# ══════════════════════════════════════════════════════════════════════════════
# Chapter 1: Data Quality & Assumptions
# ══════════════════════════════════════════════════════════════════════════════

def render_data_quality():
    intro(
        "Before any model is trained, the quality and structure of your data "
        "determines what methods are appropriate and what conclusions are defensible. "
        "This chapter covers the diagnostic checks the app performs during "
        "<strong>Upload & Audit</strong> and <strong>EDA</strong>, and the theory behind them."
    )

    tabs = st.tabs([
        "Missing Data",
        "Distributional Shape",
        "Outliers",
        "Collinearity",
        "Sample Size",
    ])

    # ── Missing Data ─────────────────────────────────────────────────────────
    with tabs[0]:
        st.markdown("""
Missing data is rarely random. The *mechanism* that produced the missingness determines
which statistical remedies are valid and which will silently bias your results. Rubin (1976)
formalized three categories that remain the foundation of modern missing data analysis.
""")
        section("The Three Missing Data Mechanisms")
        st.markdown("""
**Missing Completely at Random (MCAR)** means the probability of a value being missing
is unrelated to both the observed and unobserved data. For example, a lab instrument
fails at random intervals, losing samples regardless of their values. Under MCAR,
the observed data is a simple random subsample of the complete data, so any analysis
on the complete cases is unbiased — though less powerful due to the reduced sample size.
""")
        st.markdown("""
**Missing at Random (MAR)** means the probability of missingness depends on *observed*
variables but not on the missing value itself, after conditioning on those observed
variables. For instance, younger patients may be less likely to have a cholesterol
measurement recorded — the missingness depends on age (observed) but not on the
cholesterol value itself. Under MAR, methods that properly condition on the observed
data — such as multiple imputation or likelihood-based approaches — can produce
unbiased estimates.
""")
        st.markdown("""
**Missing Not at Random (MNAR)** means the probability of missingness depends on
the missing value itself, even after conditioning on all observed data. A patient
with dangerously high blood pressure may be too ill to attend a follow-up visit,
so the missing blood pressure values are systematically higher than the observed
ones. MNAR is the most challenging scenario: no purely statistical remedy exists
without modeling the missingness mechanism directly.
""")
        st.markdown("""
These three mechanisms can be expressed formally. Let **R** denote a missingness
indicator (0 = missing, 1 = observed), **Y_obs** denote the values we *can* see,
and **Y_mis** denote the values we *cannot*. The question is: what does the
probability of being missing depend on?
""")
        st.latex(r"""
        \begin{aligned}
        \text{MCAR:} \quad & P(R = 0 \mid Y_{\text{obs}}, Y_{\text{mis}}) = P(R = 0) \\
        \text{MAR:} \quad & P(R = 0 \mid Y_{\text{obs}}, Y_{\text{mis}}) = P(R = 0 \mid Y_{\text{obs}}) \\
        \text{MNAR:} \quad & P(R = 0 \mid Y_{\text{obs}}, Y_{\text{mis}}) \text{ depends on } Y_{\text{mis}}
        \end{aligned}
        """)
        st.markdown("""
Reading these from top to bottom: under MCAR, the left-hand side simplifies to a
constant — nothing predicts missingness. Under MAR, the probability of being missing
can depend on the data you *did* observe (Y_obs), but not on the value that's
actually missing (Y_mis). Under MNAR, the missing value itself influences whether
it's missing — and that's the scenario no imputation method can fully correct without
explicitly modeling *why* data is missing.
""")

        section("Why the Mechanism Matters for Imputation")
        st.markdown(f"""
The choice of imputation strategy is not a free parameter — it carries assumptions
about the missingness mechanism. {cite("Rubin, 1976")} {cite("van Buuren, 2018")}

**Mean/median imputation** replaces missing values with the column's central tendency.
This is simple and fast, but it *always* underestimates variance and can attenuate
correlations between variables. Under MCAR, the imputed mean is unbiased but the
standard errors are too small. Under MAR or MNAR, the imputed mean is biased.

**K-nearest neighbors (KNN) imputation** finds the *k* most similar observations that
have the value (judged on the features they share) and averages their values. This is
implicitly a MAR method: it conditions on observed features to predict the missing value.
It preserves local structure better than mean imputation, but it is sensitive to the
distance metric and struggles when many features are missing at once. This app does
not offer KNN imputation.

**Iterative imputation (MICE)** — Multiple Imputation by Chained Equations — models
each feature with missing values as a function of the other features, cycling through
the features several times. {cite("van Buuren & Groothuis-Oudshoorn, 2011")}
Run as *multiple* imputation, it is a standard method under MAR: it creates several
completed datasets, analyzes each one and pools the results, so the uncertainty about
the missing values reaches the final estimates. Run once, as a single fill, it keeps the
relationships between variables better than a mean or median fill, but it still treats
the filled values as if they had been observed.
""", unsafe_allow_html=True)

        app_connection(
            "The <strong>EDA</strong> page reports the share of missing values in each feature, "
            "on the training rows. It flags features with 5–30% missing, and more strongly those "
            "with more than 30%. The <strong>Preprocess</strong> page offers median, mean, "
            "iterative (MICE) and constant imputation, set per model, and every fill is learned "
            "from the training rows. Smart Defaults use median imputation with missing-value "
            "indicators. Iterative imputation is under Advanced, and the page's help text "
            "recommends it when more than 5% of values are missing. It fills each value once: "
            "it is a single imputation, not multiple imputation."
        )

        with st.expander("Deep Dive: Testing for MCAR — Little's Test"):
            st.markdown(f"""
Little's MCAR test (1988) is a chi-squared test of whether the means of observed
values differ across missing data patterns. Under the null hypothesis of MCAR,
the observed means should be approximately equal across all patterns of missingness.

The test statistic follows a χ² distribution. Its degrees of freedom grow with the
number of missing-data patterns and the number of variables observed in each.
A significant result (p < 0.05) rejects MCAR, suggesting the data is MAR or MNAR —
but it cannot distinguish between these two.
{cite("Little, 1988")}

**Limitation:** Little's test has low power with small samples or many missing data
patterns. A non-significant result does not confirm MCAR — it may simply reflect
insufficient power to detect departures. This app does not run Little's test.
""", unsafe_allow_html=True)

        references([
            "Rubin, D.B. (1976). Inference and missing data. *Biometrika*, 63(3), 581–592.",
            "van Buuren, S. (2018). *Flexible Imputation of Missing Data* (2nd ed.). CRC Press.",
            "van Buuren, S. & Groothuis-Oudshoorn, K. (2011). mice: Multivariate Imputation by Chained Equations in R. *Journal of Statistical Software*, 45(3), 1–67.",
            "Little, R.J.A. (1988). A test of missing completely at random for multivariate data with missing values. *Journal of the American Statistical Association*, 83(404), 1198–1202.",
        ])

    # ── Distributional Shape ─────────────────────────────────────────────────
    with tabs[1]:
        st.markdown("""
The distributional shape of your features — their symmetry, tail behavior, and
concentration — is not just a descriptive curiosity. It directly determines which
models will perform well and which preprocessing steps are necessary.
""")
        section("Skewness")
        st.markdown(f"""
Skewness measures the asymmetry of a distribution around its mean. A distribution
with a long right tail (e.g., income, medical costs) has positive skew; a long left
tail gives negative skew. The sample skewness the app reports is:
""")
        st.latex(r"""
        G_1 = \frac{n}{(n-1)(n-2)} \sum_{i=1}^{n} \left( \frac{x_i - \bar{x}}{s} \right)^3
        """)
        st.markdown(f"""
Each observation is first standardized — centered by the mean x̄ and scaled by the
sample standard deviation s — so the result is unitless and comparable across features.
The cubing is what makes this measure sensitive to *asymmetry*: positive deviations
cubed remain positive, negative deviations cubed remain negative. If the distribution
is symmetric, these cancel out and G₁ ≈ 0. If the right tail is longer, the large
positive cubed terms dominate, giving G₁ > 0. The factor n/((n − 1)(n − 2)) corrects a
small-sample bias; for large n, G₁ is close to the average cubed z-score. This is the
version pandas computes, and the one SAS, SPSS and Excel's SKEW report. {cite("Joanes & Gill, 1998")}
As a rough guide: |G₁| < 0.5 is approximately symmetric, |G₁| between 0.5 and 1 is
moderately skewed, and |G₁| > 1 is heavily skewed.
""", unsafe_allow_html=True)
        with st.expander("🧮 Interactive: See how skewness changes a distribution"):
            skew_alpha = st.slider(
                "Skewness intensity",
                min_value=1.0, max_value=20.0, value=2.0, step=0.5,
                key="theory_skew_alpha",
                help="Slide right to increase right-skew. At low values the distribution is nearly symmetric.",
            )
            rng = np.random.default_rng(42)
            # Higher slider value → smaller gamma shape → more skewed
            skew_data = rng.gamma(shape=max(0.1, 5.0 / skew_alpha), scale=1.0, size=800)

            from scipy.stats import skew as calc_skew
            computed_skew = calc_skew(skew_data)

            mean_val = np.mean(skew_data)
            median_val = np.median(skew_data)

            fig_skew = go.Figure()
            fig_skew.add_trace(go.Histogram(
                x=skew_data, nbinsx=40,
                marker_color="rgba(99, 102, 241, 0.7)",
                marker_line=dict(color="rgba(99, 102, 241, 1)", width=1),
            ))
            fig_skew.add_vline(x=mean_val, line_dash="dash", line_color="#dc2626",
                               annotation_text=f"Mean: {mean_val:.2f}", annotation_position="top right")
            fig_skew.add_vline(x=median_val, line_dash="dot", line_color="#16a34a",
                               annotation_text=f"Median: {median_val:.2f}", annotation_position="top left")
            label = "approximately symmetric" if abs(computed_skew) < 0.5 else "moderately skewed" if abs(computed_skew) < 1 else "heavily skewed"
            fig_skew.update_layout(
                title=f"γ₁ = {computed_skew:.2f} — {label}",
                xaxis_title="Value", yaxis_title="Count",
                height=320, margin=dict(t=50, b=40, l=50, r=30),
                template="plotly_white",
            )
            st.plotly_chart(fig_skew)
            st.markdown(
                "**Train your eye:** Watch two things as you slide. "
                "First, the **gap between the red mean and green median** — in a symmetric distribution they overlap; "
                "as skew grows, the mean chases the tail while the median stays put. "
                "Second, notice how a handful of extreme observations in the right tail **stretch the x-axis** — "
                "these are the values that dominate squared-error loss in linear models and inflate distances in KNN."
            )

        misconception(
            "A skewed feature is not automatically a problem for every model. For tree-based models, skewness often matters very little; for linear, neural, and distance-based models, it can materially affect optimization, coefficients, and distance calculations."
        )

        self_check(
            "If you log-transform a heavily right-skewed feature, what phenomenon are you trying to reduce: the number of observations, the asymmetry of the tail, or the correlation with the target?"
        )

        st.markdown(f"""
**Why skewness matters — and for which models.** Skewness affects models
differently depending on their mathematical assumptions: {cite("ISLR, §3.3")}

- **Linear models** (Ridge, LASSO, Elastic Net, the GLM) minimize squared error, which
  gives outsized influence to observations in the long tail. A single extreme value
  in a skewed feature can shift the fitted coefficient substantially. A skewed
  *predictor* does not break the model's normality assumption, though: that assumption
  is about the residuals, not the predictors. {cite("Gelman & Hill, 2007, §3.6")}

- **Neural networks** learn by small gradient steps. A long tail gives a few very
  large inputs, and their gradients can dominate the updates and make training
  unstable. Sigmoid and tanh activations make this worse, because they flatten out
  at both ends. The app's network uses ReLU by default.

- **Distance-based methods** (KNN, SVM) compute distances in feature space. A skewed
  feature with a long tail has an inflated range, causing it to dominate the distance
  calculation over other features — even after standard scaling, which centers on the
  mean but does not correct the asymmetry.

- **Tree-based methods** (Random Forest, Gradient Boosting) are invariant to monotone
  transformations of features. Since trees make decisions based on *rank order* (split
  points), it does not matter whether a feature is skewed — the splits are the same.
  This is one of the key practical advantages of tree methods. {cite("Hastie et al., ESL §9.2")}
""", unsafe_allow_html=True)

        section("Kurtosis")
        st.markdown(f"""
Kurtosis measures the heaviness of the tails relative to a normal distribution. The
"excess kurtosis" (subtracting 3, the value for a normal distribution) tells you
whether extreme values are more or less likely than a Gaussian would predict.
""")
        st.latex(r"""
        \kappa = \frac{1}{n} \sum_{i=1}^{n} \left( \frac{x_i - \bar{x}}{s} \right)^4 - 3
        """)
        st.markdown("""
The structure is similar to skewness, but the standardized deviations are raised to
the *fourth* power instead of the third. This amplifies extreme values even more
aggressively — an observation 3 standard deviations from the mean contributes
81 times as much as one at 1 standard deviation (3⁴ = 81). The subtraction of 3
re-centers the measure so that a normal distribution has excess kurtosis of zero;
values above zero indicate **heavier tails than normal** (more extreme outliers than
a bell curve would produce), and values below zero indicate **lighter tails**
(observations are more tightly clustered, with fewer extremes). Software usually
applies a small-sample correction to this formula, as it does for skewness.

High kurtosis is a warning sign for linear models and any method that uses
squared error: a few extreme observations contribute disproportionately to the
loss. Heavy tails in a linear model's *residuals* also matter for inference: the
normal-theory confidence intervals and p-values for its coefficients can then be off.
""")

        app_connection(
            "The <strong>EDA</strong> page computes the skewness of every numeric feature on the "
            "training rows and flags features with |skewness| > 2. On the <strong>Preprocess</strong> "
            "page, Smart Defaults add a Yeo-Johnson transform for linear, neural and distance-based "
            "models when any feature has |skewness| > 1. Kurtosis is not flagged for features. "
            "Train &amp; Compare's Residual Q–Q check reads it instead, on the residuals of the "
            "unpenalized linear model, and warns when the excess kurtosis is above 3. The coaching "
            "layer raises skewness for linear, neural and distance-based models; tree-based models "
            "get no warning."
        )

        with st.expander("Deep Dive: Transforms for Skewness"):
            st.markdown(f"""
When skewness is a problem for your chosen models, the standard remedy is a
variance-stabilizing transform. The goal is to compress the long tail, making
the distribution more symmetric.

**Log transform** (log(x) or log(1+x) for data with zeros): The most common
choice for right-skewed positive data. It compresses large values aggressively
and has a natural interpretation: differences on the log scale are ratios on the
original scale. A difference of 0.1 in ln(x) is about a 10% difference in x.
However, log(x) needs strictly positive values, and the transform can over-correct
moderate skew.

**Box-Cox transform:** A parametric family that includes the log as a special case. {cite("Box & Cox, 1964")}
""", unsafe_allow_html=True)
            st.latex(r"""
            y^{(\lambda)} = \begin{cases}
            \dfrac{x^{\lambda} - 1}{\lambda} & \text{if } \lambda \neq 0 \\[8pt]
            \log(x) & \text{if } \lambda = 0
            \end{cases}
            """)
            st.markdown(f"""
The parameter λ controls *how aggressively* the transform compresses the upper tail.
The key insight is that different values of λ recover familiar transforms: λ = 1 is
no transform at all (just a shift), λ = 0.5 gives the square root, λ = 0 gives the
natural log, and λ = −1 gives the reciprocal. The optimal λ is chosen by maximum
likelihood — the value that makes the transformed data most closely resemble a normal
distribution.
""", unsafe_allow_html=True)
            st.markdown("---")
            st.markdown("**🧮 Interactive: Before / after transform**")
            transform_lambda = st.slider(
                "Box-Cox λ",
                min_value=-1.0, max_value=1.0, value=0.0, step=0.1,
                key="theory_transform_lambda",
                help="λ = 1: no change. λ = 0.5: square root. λ = 0: log. λ < 0: reciprocal family.",
            )
            rng_t = np.random.default_rng(7)
            raw_data = rng_t.exponential(scale=10.0, size=500) + 1  # right-skewed, strictly positive
            if abs(transform_lambda) < 0.05:
                transformed = np.log(raw_data)
            else:
                transformed = (np.power(raw_data, transform_lambda) - 1) / transform_lambda

            from scipy.stats import skew as calc_skew_t
            raw_skew = calc_skew_t(raw_data)
            trans_skew = calc_skew_t(transformed)

            fig_tf = make_subplots(rows=1, cols=2, subplot_titles=[
                f"Raw (γ₁ = {raw_skew:.2f})",
                f"Transformed, λ = {transform_lambda:.1f} (γ₁ = {trans_skew:.2f})",
            ])
            fig_tf.add_trace(go.Histogram(x=raw_data, nbinsx=35,
                marker_color="rgba(220, 38, 38, 0.6)", marker_line=dict(color="rgba(220, 38, 38, 1)", width=1),
                showlegend=False), row=1, col=1)
            fig_tf.add_trace(go.Histogram(x=transformed, nbinsx=35,
                marker_color="rgba(22, 163, 74, 0.6)", marker_line=dict(color="rgba(22, 163, 74, 1)", width=1),
                showlegend=False), row=1, col=2)
            fig_tf.update_layout(height=280, margin=dict(t=40, b=30, l=40, r=20), template="plotly_white")
            st.plotly_chart(fig_tf)
            st.markdown(
                "**Train your eye:** Compare the two histograms as you move λ. "
                "At λ = 1 they're identical (no transform). As λ drops toward 0, watch the right tail in the green plot **compress** "
                "while the bulk of the data **fans out** — you're trading tail dominance for better resolution in the middle. "
                "Go past 0 into negative λ: the distribution over-corrects into left skew. "
                "The γ₁ values in each title track the change numerically."
            )

            st.markdown(f"""
**Yeo-Johnson transform:** Extends Box-Cox to handle zero and negative values by
using a modified formula for non-positive inputs. {cite("Yeo & Johnson, 2000")}
It works whatever the feature's range. On the **Preprocess** page the power-transform
choices are log(1 + x) and Yeo-Johnson; Box-Cox is offered for the outcome, on
**Train & Compare**.

**When NOT to transform:** If your only models are tree-based, skewness correction
is unnecessary and may even hurt interpretability. Transformations change the scale
of coefficients in linear models — be prepared to back-transform for interpretation.
""", unsafe_allow_html=True)

        references([
            "James, G., Witten, D., Hastie, T., & Tibshirani, R. (2021). *An Introduction to Statistical Learning* (2nd ed.), §3.3. Springer.",
            "Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning* (2nd ed.), §9.2. Springer.",
            "Box, G.E.P. & Cox, D.R. (1964). An analysis of transformations. *Journal of the Royal Statistical Society, Series B*, 26(2), 211–252.",
            "Yeo, I.-K. & Johnson, R.A. (2000). A new family of power transformations to improve normality or symmetry. *Biometrika*, 87(4), 954–959.",
            "Joanes, D.N. & Gill, C.A. (1998). Comparing measures of sample skewness and kurtosis. *The Statistician*, 47(1), 183–189.",
            "Gelman, A. & Hill, J. (2007). *Data Analysis Using Regression and Multilevel/Hierarchical Models*, §3.6. Cambridge University Press.",
        ])

    # ── Outliers ─────────────────────────────────────────────────────────────
    with tabs[2]:
        st.markdown("""
An outlier is an observation that lies far from the bulk of the data. But "far"
is a loaded word — it depends on what model of the data you're assuming, and
whether the extreme value reflects genuine variation, measurement error, or a
fundamentally different process.
""")
        section("Statistical Outliers vs. Domain Outliers")
        st.markdown(f"""
**Statistical outliers** are identified purely by their distance from the center
of the distribution — typically defined as falling beyond a threshold number of
standard deviations, or outside the interquartile range fences.

**Domain outliers** are identified by subject-matter knowledge: an adult height of
300 cm is impossible whatever its statistical rarity (the tallest person on record
measured 272 cm); a fasting glucose of 500 mg/dL is extreme but clinically real
(uncontrolled diabetes).

The distinction matters because the correct action differs:
- **Measurement error** → remove or impute (the value is wrong)
- **Rare but real** → keep, but consider robust methods that down-weight extreme values
- **Different population** → investigate whether the observation belongs to your study population

There is no statistical test that can distinguish these cases. This is where
**domain expertise** — yours — is irreplaceable. {cite("Barnett & Lewis, 1994")}
""", unsafe_allow_html=True)

        section("How Outliers Affect Different Models")
        st.markdown("""
**Linear models** are the most sensitive. OLS minimizes the sum of *squared*
residuals, which means a single outlier with a large residual contributes
quadratically to the loss. This can shift the entire fitted line toward the
outlier — a phenomenon called *leverage* when the outlier is extreme in the
feature space, and *influence* when it substantially changes the fitted values.
""")
        st.markdown("""
Two complementary diagnostics formalize this:

- **Leverage** asks: *how unusual is this observation's combination of feature values?*
  An observation sitting far from the center of the data has high leverage — it
  has a long arm to pull the regression line toward itself.
- **Cook's distance** asks: *if I remove this one observation and refit the model,
  how much do the predictions change?* It combines leverage with residual size.
""")
        st.latex(r"""
        h_{ii} = \mathbf{x}_i^\top (\mathbf{X}^\top \mathbf{X})^{-1} \mathbf{x}_i
        """)
        st.markdown("""
**In plain language:** the leverage formula measures how far observation *i* sits
from the center of all the data, accounting for correlations between features.
Think of it as: "if I drew a target at the center of the data cloud, how far
from the bullseye is this observation?" The further out, the more influence it
*can* have on the fitted line. Leverage values range from 1/n to 1 and average k/n,
where k is the number of fitted coefficients: the features plus the intercept.
A common rule of thumb flags observations where hᵢᵢ > 2k/n, twice the average,
as high-leverage points. The EDA page's influence diagnostics use this cut-off,
with k = features + 1.

High leverage alone does not mean an observation is problematic — it may lie far
from the center but still fall along the regression surface. The concern is when
high leverage *combines* with a large residual:
""")
        st.latex(r"""
        D_i = \frac{(\hat{\mathbf{y}} - \hat{\mathbf{y}}_{(i)})^\top (\hat{\mathbf{y}} - \hat{\mathbf{y}}_{(i)})}{k \cdot \text{MSE}}
        """)
        st.markdown("""
**In plain language:** Cook's distance answers "if I delete this one observation
and refit the model, how much do *all* the predictions move?" It compares two
sets of predictions — the ones from the full model and the ones from a model fit
without observation *i*. A large Dᵢ means removing that single observation
materially changes the fitted surface, and so the predictions for everyone else.
Here k is the same count of fitted coefficients (features
plus intercept), and MSE is the residual sum of squares divided by n − k. This
matches R's `cooks.distance()`. Common thresholds: Dᵢ > 1 for clear concern, or
Dᵢ > 4/n as a more sensitive screening criterion. The EDA page counts Dᵢ > 1.
Train & Compare's Influential rows check, for the unpenalized linear model, uses
Cook's own cut-off: the median of the F distribution with k and n − k degrees of
freedom, which is a little below 1 when the sample is much larger than k (0.79 for
k = 3 and n = 100).
""")

        with st.expander("🧮 Interactive: See how one outlier pulls a regression line"):
            out_x = st.slider(
                "Outlier x-position",
                min_value=-1.0, max_value=8.0, value=5.0, step=0.5,
                key="theory_outlier_x",
                help="Move the outlier further from the data center to increase its leverage.",
            )
            out_y = st.slider(
                "Outlier y-position",
                min_value=-10.0, max_value=20.0, value=15.0, step=1.0,
                key="theory_outlier_y",
                help="Move the outlier away from the trend to increase its residual.",
            )
            rng_out = np.random.default_rng(77)
            x_clean = rng_out.uniform(0, 3, 40)
            y_clean = 1.5 * x_clean + rng_out.normal(0, 0.8, 40)

            # Fit without outlier
            X_no = np.column_stack([np.ones(len(x_clean)), x_clean])
            beta_no = np.linalg.lstsq(X_no, y_clean, rcond=None)[0]

            # Fit with outlier
            x_with = np.append(x_clean, out_x)
            y_with = np.append(y_clean, out_y)
            X_wi = np.column_stack([np.ones(len(x_with)), x_with])
            beta_wi = np.linalg.lstsq(X_wi, y_with, rcond=None)[0]

            xline = np.linspace(-1, 8, 100)

            fig_out = go.Figure()
            fig_out.add_trace(go.Scatter(x=x_clean, y=y_clean, mode="markers",
                marker=dict(size=6, color="rgba(99, 102, 241, 0.6)"),
                name="Clean data", showlegend=True))
            fig_out.add_trace(go.Scatter(x=[out_x], y=[out_y], mode="markers",
                marker=dict(size=12, color="#dc2626", symbol="x"),
                name="Outlier", showlegend=True))
            fig_out.add_trace(go.Scatter(x=xline, y=beta_no[0] + beta_no[1] * xline,
                mode="lines", line=dict(color="#16a34a", width=2, dash="dash"),
                name=f"Without outlier (slope={beta_no[1]:.2f})"))
            fig_out.add_trace(go.Scatter(x=xline, y=beta_wi[0] + beta_wi[1] * xline,
                mode="lines", line=dict(color="#dc2626", width=2),
                name=f"With outlier (slope={beta_wi[1]:.2f})"))
            fig_out.update_layout(
                title="One observation can reshape the entire regression line",
                xaxis_title="x", yaxis_title="y", height=340,
                margin=dict(t=50, b=40, l=50, r=20), template="plotly_white",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_out)
            st.markdown(
                "**Train your eye:** The green dashed line is the fit without the outlier — it follows the data. "
                "The red solid line includes the outlier. Move the outlier far right (high leverage) **and** far up (high residual): "
                "watch the red line tilt dramatically. Now move the outlier far right but **on the trend** (y ≈ 7): "
                "the red line barely moves, because high leverage alone is not dangerous — it takes leverage **plus** a large residual. "
                "**In your own results:** if the EDA page flags outliers, check whether they have both high leverage and large residuals before deciding to clip."
            )

        st.markdown(f"""
**Neural networks** are also affected, though through a different mechanism: extreme
values create large gradients that can destabilize training, especially early in
optimization when the network is most sensitive to initialization.

**Distance-based methods** (KNN) suffer because outliers distort the distance
metric — a few extreme values in one feature inflate distances in that dimension.

**Tree-based methods** are naturally robust to outliers. Since splits are based on
rank order, an observation at x = 1000 is treated identically to x = 100 if
no split falls between them. This does not mean trees are immune — an outlier
can still appear in a leaf and affect the leaf's mean prediction — but the
effect is contained. {cite("Hastie et al., ESL §9.2")}
""", unsafe_allow_html=True)

        app_connection(
            "The <strong>EDA</strong> page flags statistical outliers on the training rows with "
            "IQR fences (Q1 − 1.5·IQR, Q3 + 1.5·IQR) by default, and shows their count per "
            "feature; its settings also offer MAD, z-score and percentile rules. Values that cannot "
            "be real are a separate check. <strong>Upload &amp; Audit</strong>'s hard-limits card "
            "lists every value outside the limits no person or instrument could produce, and the "
            "Technical FAQ at the foot of this page cites each limit. The EDA page's plausibility "
            "check compares recognized columns with survey-weighted NHANES 2001–2018 1st–99th "
            "percentile bands. About 2% of a reference population falls outside such a band by "
            "design, so a column is flagged only when more than 3%, 5% or 10% of its values do "
            "(the Sensitive, Standard and Lenient presets; Standard is the default). A value "
            "outside the band is unusual, not impossible. The <strong>Preprocess</strong> page "
            "offers percentile clipping and MAD-based capping per model, and plausibility "
            "filtering, which sets values outside the hard limits to missing or removes their "
            "rows. The coaching layer raises outliers only for linear, neural and distance-based "
            "models, and suggests Huber regression or tree-based models when the outcome has "
            "many outliers."
        )

        with st.expander("Deep Dive: Robust Regression"):
            st.markdown(f"""
When outliers are present but represent genuine data (not errors), robust regression
methods provide a middle ground between discarding observations and letting them
dominate the fit.

**Huber regression** uses a loss function that is quadratic for small residuals and
linear for large ones, controlled by a threshold parameter ε:
""")
            st.latex(r"""
            L_\varepsilon(r) = \begin{cases}
            \dfrac{r^2}{2} & \text{if } |r| \leq \varepsilon \\[8pt]
            \varepsilon \, |r| - \dfrac{\varepsilon^2}{2} & \text{if } |r| > \varepsilon
            \end{cases}
            """)
            st.markdown(f"""
The residual **r** is the difference between the observed and predicted value. When
|r| is small (the observation is well-predicted), the loss is the familiar squared
error r²/2 — the same as OLS. But when |r| exceeds the threshold ε, the loss
switches to *linear* growth (ε·|r|) instead of quadratic (r²). This means an
outlier with a residual of 10 contributes roughly 10× to the loss rather than 100×
— dramatically reducing its pull on the fit.

The threshold ε controls where the transition happens: smaller ε means more
observations are treated as "outliers" and down-weighted, making the fit more robust
but less statistically efficient on clean data. The standard default of ε = 1.345,
applied to residuals divided by their estimated scale, keeps 95% of the efficiency
of OLS when the errors really are normal. The app's Huber model (listed as
GLM (Huber)) uses scikit-learn's ε = 1.35.
{cite("Huber, 1964")} {cite("Huber & Ronchetti, 2009")}

**What Huber does not fix:** its loss limits the pull of a large *residual*. It
does not protect against a high-leverage point, an unusual combination of predictor
values, which can pull the fitted line toward itself and so leave only a small
residual. Check leverage and Cook's distance for those. {cite("Rousseeuw & Leroy, 1987")}
""", unsafe_allow_html=True)

        with st.expander("Deep Dive: Clipping vs Trimming — Two Different Responses to Outliers"):
            section("The Core Distinction")
            st.markdown(f"""
**Clipping** (Winsorization) and **trimming** look similar — both cap the influence of
extreme values — but they operate on different things, affect different quantities, and
belong at different stages of the pipeline. Conflating them leads to data leakage or
population-definition errors. {cite("Wilcox, 2012")}

| | **Clipping (Winsorization)** | **Trimming** |
|---|---|---|
| **Operation** | Caps values at a quantile threshold | Removes entire rows |
| **Effect on N** | Preserved | Reduced |
| **Changes** | Distribution shape (compresses tails) | Population definition |
| **Applied to** | Features (X) | Target (y) |
| **When** | After train/test split | Before train/test split |
""", unsafe_allow_html=True)

            section("Clipping in Detail")
            st.markdown("""
**Clipping** replaces every value outside a percentile band with the boundary value:
""")
            st.latex(r"x_{\text{clip}} = \min\!\bigl(\max(x,\; q_p),\; q_{1-p}\bigr)")
            st.markdown(f"""
where $q_p$ is the *p*-th sample quantile. No rows are removed — the sample size is
preserved — but the tails are *compressed*. A value of 1,200 clipped at the 99th
percentile (say, 800) becomes 800; the row stays in the dataset.

Because the clipping thresholds must be estimated from data, they must come from the
**training set only** and then applied identically to validation and test sets. Computing
thresholds from the whole dataset — or recomputing them on the test set — is a form
of data leakage that makes test-set evaluation optimistic. {cite("Kaufman et al., 2012")}

**When to clip:** when a feature's genuine but extreme values destabilize a linear
or neural model. Do not clip a value that is *wrong* (an entry or measurement error):
clipping replaces one wrong value with another, the boundary. Correct it, or set it to
missing and impute it.
""", unsafe_allow_html=True)

            section("Trimming in Detail")
            st.markdown(f"""
**Trimming** removes entire rows where the target falls outside a quantile range:
""")
            st.latex(r"\text{keep row } i \iff q_p \;\leq\; y_i \;\leq\; q_{1-p}")
            st.markdown(f"""
Sample size shrinks. More importantly, trimming *redefines the population*: the
model you train and evaluate no longer represents all observations, only those
within the chosen range. This is correct when the extreme rows come from a genuinely
different process — readings from a faulty instrument, or people outside the population
the model is meant for — that your model is not intended to predict.

Because trimming changes which rows enter the split, it must happen **before** the
train/test split. Trimming after splitting can give train and test sets different
effective populations, making test-set metrics misleading. Choose the range before
you look at any model results, as you would an eligibility criterion.

**When to trim:** target outliers from a different generating process; or when you
have a clearly bounded prediction task and want to make that boundary explicit.
""", unsafe_allow_html=True)

            section("When to Use Which")
            st.markdown(f"""
The right tool depends on *why* the extreme values exist:

- **Measurement error on a feature** — the value in that column is wrong, but the
  row may otherwise be valid. → **Set the value to missing** and impute it, keep the
  row. Preprocess's plausibility filtering does this for values outside the hard limits.
- **Target outlier from a different population** — the observation itself may not
  belong to your prediction task. → **Trim** the row before splitting.
- **Real but extreme feature value** (e.g., a billionaire in an income study) —
  the observation is legitimate but distorts linear/neural models.
  → **Clip** the feature, or switch to a robust model (Huber, tree-based).
- **Moderate target skew, same population** — consider a target *transformation*
  (log, Box-Cox) before reaching for trimming; transformations preserve all rows
  and improve residual normality. {cite("Box & Cox, 1964")}
""", unsafe_allow_html=True)

            app_connection(
                "The <strong>Preprocess</strong> page applies percentile clipping or MAD-based "
                "capping <strong>to features (X)</strong> after the split — the cut points are "
                "estimated on the training set only, preventing leakage. "
                "The <strong>Train &amp; Compare</strong> page offers optional "
                "<strong>target trimming before the split</strong> for regression tasks, "
                "removing rows where the target falls outside a chosen quantile range."
            )

            section("Interactive Demo: Effect on a Skewed Distribution")
            trim_q = st.slider(
                "Quantile threshold (symmetric, e.g. 0.05 trims bottom 5% and top 5%)",
                min_value=0.01, max_value=0.25, value=0.05, step=0.01,
                key="theory_clip_trim_q",
                help="Both clipping and trimming use this as the lower quantile; upper = 1 − lower.",
            )
            rng_ct = np.random.default_rng(42)
            # Skewed distribution: lognormal + a few extreme values
            base = rng_ct.lognormal(mean=1.5, sigma=0.8, size=400)
            extra = rng_ct.uniform(20, 40, size=20)
            raw = np.concatenate([base, extra])

            q_lo = np.quantile(raw, trim_q)
            q_hi = np.quantile(raw, 1 - trim_q)

            # Clipped: cap at thresholds (same N)
            clipped = np.clip(raw, q_lo, q_hi)

            # Trimmed: remove rows outside thresholds (fewer N)
            trimmed = raw[(raw >= q_lo) & (raw <= q_hi)]

            n_raw = len(raw)
            n_clipped = len(clipped)
            n_trimmed = len(trimmed)
            n_removed = n_raw - n_trimmed

            fig_ct = make_subplots(
                rows=1, cols=2,
                subplot_titles=[
                    f"Clipping — N stays {n_raw}",
                    f"Trimming — N drops {n_raw} → {n_trimmed} (−{n_removed} rows)",
                ],
            )
            bins = np.linspace(raw.min(), raw.max(), 50)

            # Left: original vs clipped
            raw_hist, edges = np.histogram(raw, bins=bins)
            clipped_hist, _ = np.histogram(clipped, bins=bins)
            bin_centers = (edges[:-1] + edges[1:]) / 2

            fig_ct.add_trace(go.Bar(
                x=bin_centers, y=raw_hist,
                name="Original", marker_color="rgba(99,102,241,0.4)",
                showlegend=True,
            ), row=1, col=1)
            fig_ct.add_trace(go.Bar(
                x=bin_centers, y=clipped_hist,
                name="Clipped", marker_color="rgba(234,88,12,0.7)",
                showlegend=True,
            ), row=1, col=1)

            # Vertical lines at thresholds
            for col_idx in (1, 2):
                fig_ct.add_vline(x=q_lo, line_dash="dash", line_color="#16a34a",
                                 annotation_text=f"q={trim_q:.2f}", row=1, col=col_idx)
                fig_ct.add_vline(x=q_hi, line_dash="dash", line_color="#16a34a",
                                 annotation_text=f"q={1-trim_q:.2f}", row=1, col=col_idx)

            # Right: original vs trimmed
            trimmed_hist, _ = np.histogram(trimmed, bins=bins)
            fig_ct.add_trace(go.Bar(
                x=bin_centers, y=raw_hist,
                name="Original", marker_color="rgba(99,102,241,0.4)",
                showlegend=False,
            ), row=1, col=2)
            fig_ct.add_trace(go.Bar(
                x=bin_centers, y=trimmed_hist,
                name="Trimmed", marker_color="rgba(220,38,38,0.7)",
                showlegend=True,
            ), row=1, col=2)

            fig_ct.update_layout(
                height=360,
                barmode="overlay",
                template="plotly_white",
                margin=dict(t=60, b=40, l=50, r=20),
                legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="right", x=1),
            )
            fig_ct.update_xaxes(title_text="Value")
            fig_ct.update_yaxes(title_text="Count")
            st.plotly_chart(fig_ct)
            st.markdown(
                f"**What to notice:** With clipping (left), the bars at the tails don't disappear — "
                f"their mass *piles up* at the threshold values (orange bars spike at the green lines). "
                f"The distribution shape changes but N stays {n_raw}. "
                f"With trimming (right), the bars outside the green lines simply vanish and N drops to {n_trimmed}. "
                f"The interior of the distribution is unchanged, but you have {n_removed} fewer observations. "
                f"**Move the slider** to a very small value (0.01) to see minimal effect, or toward 0.25 to see aggressive truncation."
            )

        references([
            "Barnett, V. & Lewis, T. (1994). *Outliers in Statistical Data* (3rd ed.). Wiley.",
            "Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning* (2nd ed.), §9.2. Springer.",
            "Huber, P.J. (1964). Robust estimation of a location parameter. *The Annals of Mathematical Statistics*, 35(1), 73–101.",
            "Huber, P.J. & Ronchetti, E.M. (2009). *Robust Statistics* (2nd ed.). Wiley.",
            "Rousseeuw, P.J. & Leroy, A.M. (1987). *Robust Regression and Outlier Detection*. Wiley.",
            "Wilcox, R.R. (2012). *Introduction to Robust Estimation and Hypothesis Testing* (3rd ed.). Academic Press.",
            "Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining: Formulation, detection, and avoidance. *ACM Transactions on Knowledge Discovery from Data*, 6(4), 1–21.",
        ])

    # ── Collinearity ─────────────────────────────────────────────────────────
    with tabs[3]:
        st.markdown(f"""
Collinearity (or multicollinearity) occurs when two or more predictor variables are
highly correlated, meaning one can be approximately predicted from the others. It is
one of the most common issues in applied regression and one of the most
misunderstood. {cite("ISLR, §3.3.3")}
""", unsafe_allow_html=True)

        section("Why Collinearity Is a Problem — and for Whom")
        st.markdown("""
Consider a simple case: predicting house price from both square footage and number
of rooms, which are highly correlated. The model cannot determine how much of the
effect belongs to each variable — a dollar of price increase attributed to an extra
100 sq ft could equally be attributed to an extra room.

The mathematical consequence is that the matrix **XᵀX** becomes nearly singular.
The OLS estimator **β̂ = (XᵀX)⁻¹Xᵀy** involves inverting this matrix, and
inverting a nearly singular matrix amplifies small perturbations in the data into
large changes in the estimated coefficients.
""")
        st.latex(r"""
        \text{Var}(\hat{\beta}_j) = \frac{\sigma^2}{\sum_{i=1}^{n}(x_{ij} - \bar{x}_j)^2 \;\cdot\; (1 - R_j^2)}
        """)
        st.markdown("""
Let's unpack this. The variance of the *j*-th coefficient estimate depends on three things:

- **σ²** (numerator): the noise variance in the response. More noise → less precise estimates. You cannot control this.
- **Σᵢ(xᵢⱼ − x̄ⱼ)²** (denominator): the total variation in feature *j*. More spread in the feature → more information → tighter estimates.
- **(1 − Rⱼ²)** (denominator): this is the critical term. Rⱼ² is the R² you get from regressing feature *j* on *all the other features*. If feature *j* can be perfectly predicted from other features, Rⱼ² = 1, the denominator goes to zero, and the variance explodes to infinity. Even Rⱼ² = 0.9 inflates the variance by a factor of 10.

This inflated variance means:""")
        st.markdown("""
- **Coefficients become unstable:** Small changes in the data produce wildly different estimates.
- **Confidence intervals widen:** You lose the ability to determine which variables matter.
- **Sign flips:** A coefficient may be positive in one sample and negative in another.

**Critically, collinearity does not affect prediction accuracy.** If you only care
about ŷ, a collinear model predicts just as well as a non-collinear one (assuming
future data has the same collinearity structure). The problem is entirely about
*interpretation* and *inference* on individual coefficients.
""")

        with st.expander("🧮 Interactive: Watch coefficients destabilize as correlation increases"):
            corr_val = st.slider(
                "Correlation between x₁ and x₂",
                min_value=0.0, max_value=0.99, value=0.0, step=0.05,
                key="theory_collinearity_corr",
            )
            rng_c = np.random.default_rng(12)
            n_c = 80
            # Generate correlated predictors
            mean_c = [0, 0]
            cov_c = [[1, corr_val], [corr_val, 1]]
            X_c = rng_c.multivariate_normal(mean_c, cov_c, n_c)
            # True coefficients: both contribute equally
            y_c = 2.0 * X_c[:, 0] + 2.0 * X_c[:, 1] + rng_c.normal(0, 1, n_c)

            # Fit OLS multiple times with slight data perturbations to show instability
            coefs_x1, coefs_x2 = [], []
            for seed in range(30):
                rng_boot = np.random.default_rng(seed + 100)
                idx = rng_boot.choice(n_c, size=n_c, replace=True)
                Xb = X_c[idx]
                yb = y_c[idx]
                # OLS: beta = (X'X)^-1 X'y
                Xb_aug = np.column_stack([np.ones(n_c), Xb])
                try:
                    beta = np.linalg.lstsq(Xb_aug, yb, rcond=None)[0]
                    coefs_x1.append(beta[1])
                    coefs_x2.append(beta[2])
                except Exception:
                    pass

            fig_coll = go.Figure()
            fig_coll.add_trace(go.Box(y=coefs_x1, name="β₁ (x₁)", marker_color="rgba(99, 102, 241, 0.7)",
                                       boxpoints="all", jitter=0.3, pointpos=-1.5))
            fig_coll.add_trace(go.Box(y=coefs_x2, name="β₂ (x₂)", marker_color="rgba(234, 88, 12, 0.7)",
                                       boxpoints="all", jitter=0.3, pointpos=-1.5))
            fig_coll.add_hline(y=2.0, line_dash="dash", line_color="#16a34a",
                               annotation_text="True value (2.0)")
            fig_coll.update_layout(
                title=f"Coefficient estimates across 30 bootstrap samples (r = {corr_val:.2f}, VIF = {1/(1-corr_val**2):.1f})",
                yaxis_title="Estimated coefficient", height=340,
                margin=dict(t=50, b=30, l=50, r=20), template="plotly_white",
            )
            st.plotly_chart(fig_coll)
            st.markdown(
                "**Train your eye:** Start at r = 0 and look at the box plots — tight, centered on the green dashed truth line. "
                "Now slide slowly toward r = 0.9. Watch the boxes **stretch vertically** and individual dots scatter far from 2.0. "
                "Look for the telltale pattern: when β₁ is unusually high, β₂ tends to be unusually low (and vice versa). "
                "The model is robbing Peter to pay Paul because it can't tell the two variables apart. "
                "The VIF in the title tracks the variance inflation factor — at r = 0.95 it exceeds 10, the conventional red line."
            )

        misconception(
            "Collinearity is not mainly a prediction problem. A model can predict well and still have coefficient estimates that are too unstable to interpret scientifically."
        )

        self_check(
            "If removing one of two highly correlated predictors barely changes predictions but radically changes the coefficient table, what does that tell you about the real problem collinearity causes?"
        )

        section("Detecting Collinearity: VIF")
        st.markdown("""
The Variance Inflation Factor (VIF) answers a simple question: *can the other
features in the model predict this feature?* For each feature *j*, VIF runs a
regression of feature *j* against all other features and measures how well they
explain it:
""")
        st.latex(r"""
        \text{VIF}(\hat{\beta}_j) = \frac{1}{1 - R_j^2}
        """)
        st.markdown("""
**In plain language:** Rⱼ² is just the R² from predicting feature *j* using all
the other features. If the other features can almost perfectly predict feature *j*
(Rⱼ² close to 1), then feature *j* is redundant — and any coefficient the model
assigns to it is unreliable because it can't tell *j*'s contribution apart from
the others.

**Reading the number:** VIF = 1 means feature *j* is uncorrelated with the others.
VIF = 5 means 80% of its variation is shared with other features: the *variance* of its
coefficient is 5 times what it would be without that overlap, so the standard error is
√5 ≈ 2.2 times larger. VIF = 10 (Rⱼ² = 0.90) is the conventional red line. VIF = 100
means a standard error 10 times larger.

A pairwise correlation matrix catches the simplest cases (two features with r > 0.9),
but it misses **multicollinearity** — where a feature is predictable from a *combination*
of other features without being highly correlated with any single one. VIF catches
both cases because it regresses each feature on all others simultaneously.
""")

        section("Which Models Are Affected?")
        st.markdown(f"""
**Linear models** are the primary victim. Collinearity inflates coefficient variance
and makes interpretation unreliable. Regularization (Ridge, LASSO) is the standard
remedy: Ridge shrinks correlated coefficients toward each other; LASSO selects one
and zeros the rest. {cite("ISLR, §6.2")}

**Tree-based models** are essentially immune. At each split, the algorithm picks whichever
feature produces the best partition — if two features are collinear, it picks one,
and the other simply isn't used at that split. The predictions are unaffected. Feature
importance scores may be split across collinear features, but the model itself is
not destabilized.

**Neural networks** can absorb collinearity through the hidden layers, but training
may be slower or less stable because the loss surface has flat directions corresponding
to the collinear subspace.
""", unsafe_allow_html=True)

        with st.expander("🧮 Interactive: Ridge shrinks, LASSO selects — see the difference"):
            reg_corr = st.slider(
                "Correlation between x₁ and x₂",
                min_value=0.0, max_value=0.99, value=0.90, step=0.05,
                key="theory_reg_corr",
            )
            reg_alpha = st.slider(
                "Regularization strength (λ)",
                min_value=0.01, max_value=10.0, value=1.0, step=0.2,
                key="theory_reg_alpha",
            )
            rng_r = np.random.default_rng(42)
            n_r = 100
            cov_r = [[1, reg_corr], [reg_corr, 1]]
            X_r = rng_r.multivariate_normal([0, 0], cov_r, n_r)
            y_r = 2.0 * X_r[:, 0] + 2.0 * X_r[:, 1] + rng_r.normal(0, 1, n_r)

            # Ridge: closed-form β = (X'X + λI)^-1 X'y
            XtX = X_r.T @ X_r
            Xty = X_r.T @ y_r
            beta_ridge = np.linalg.solve(XtX + reg_alpha * np.eye(2), Xty)

            # LASSO: coordinate descent (simple implementation for 2 features)
            beta_lasso = np.array([0.0, 0.0])
            for _ in range(200):
                for j in range(2):
                    r_j = y_r - X_r @ beta_lasso + X_r[:, j] * beta_lasso[j]
                    rho = X_r[:, j] @ r_j
                    z = np.sum(X_r[:, j] ** 2)
                    beta_lasso[j] = np.sign(rho) * max(abs(rho) - reg_alpha * n_r, 0) / z

            fig_reg = go.Figure()
            methods = ["Ridge", "LASSO"]
            for idx, (betas, color, name) in enumerate([
                (beta_ridge, "rgba(99, 102, 241, 0.8)", "Ridge"),
                (beta_lasso, "rgba(234, 88, 12, 0.8)", "LASSO"),
            ]):
                fig_reg.add_trace(go.Bar(
                    x=["β₁", "β₂"], y=betas, name=name,
                    marker_color=color,
                    text=[f"{b:.3f}" for b in betas], textposition="outside",
                ))
            fig_reg.add_hline(y=2.0, line_dash="dash", line_color="#16a34a",
                              annotation_text="True value (2.0)")
            fig_reg.update_layout(
                barmode="group",
                title=f"Estimated coefficients (r = {reg_corr:.2f}, λ = {reg_alpha:.2f})",
                yaxis_title="Coefficient estimate", height=300,
                margin=dict(t=50, b=30, l=50, r=30), template="plotly_white",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_reg)
            st.markdown(
                "**Train your eye:** Start at high correlation (r = 0.90). Ridge (purple) pulls both coefficients toward each other — "
                "neither gets the full credit, but neither is zeroed out. LASSO (orange) makes a harsher choice: it tends to keep one and drop the other entirely. "
                "Now increase λ: both methods shrink harder, but Ridge shrinks smoothly while LASSO snaps coefficients to zero. "
                "**The lesson:** neither method discovers which variable is 'truly important' — that's your scientific judgment, not a statistical output."
            )

        misconception(
            "Regularization does not 'discover the truth' about which correlated variable is biologically fundamental. It stabilizes estimation or performs pragmatic selection; domain interpretation still requires caution."
        )

        self_check(
            "If two features are nearly interchangeable, why might Ridge keep both while LASSO drops one? What educational lesson does that teach about shrinkage versus selection?"
        )

        app_connection(
            "The <strong>EDA</strong> page computes pairwise correlations and flags highly "
            "correlated pairs (|r| > 0.85). The coaching layer raises collinearity only for "
            "linear models, because it mainly affects how their coefficients are read. VIF "
            "itself lives on the <strong>EDA</strong> page as a read-only diagnostic: it reports "
            "the variance inflation factor of each numeric feature and flags those above "
            "10 × (n − 1)/(n − p), which is about 10 when the sample is much larger than the "
            "number of predictors. It is not computed when there are more than n/2 predictors, "
            "where VIF is inflated by sample size alone, and it drops nothing. No page in this app filters features by "
            "VIF — the <strong>Feature Selection</strong> page's four methods are LASSO path, "
            "RFE-CV, univariate screening and stability selection, and the other route to "
            "collinearity is shrinkage at training time (Ridge or ElasticNet on the "
            "<strong>Train &amp; Compare</strong> page)."
        )

        with st.expander("Deep Dive: Condition Number"):
            st.markdown(f"""
While VIF examines one feature at a time, the **condition number** of the design
matrix gives a single global measure of how collinear the entire system is.
""")
            st.latex(r"""
            \kappa(\mathbf{X}) = \frac{\sigma_{\max}(\mathbf{X})}{\sigma_{\min}(\mathbf{X})}
            """)
            st.markdown(f"""
The singular values σ of the design matrix X describe how "stretched" the data is
in each direction of the feature space. The largest singular value σ_max captures
the direction of maximum spread; the smallest σ_min captures the direction of
minimum spread. Their ratio — the condition number κ — tells you how elongated the
data cloud is: a sphere has κ = 1; a pancake has κ >> 1.

Why this matters: when κ is large, the matrix inversion in β̂ = (XᵀX)⁻¹Xᵀy
amplifies small errors. With a condition number of 1,000, a 0.1% change in the data
can, in the worst case, change the coefficients by up to 100%. Belsley et al. read the
condition index of the design matrix with each column scaled to unit length: values
of 30 or more point to moderate-to-strong collinearity, and values above 100 to strong
collinearity. {cite("Belsley et al., 1980")} This app does not compute the condition number.
""", unsafe_allow_html=True)

        references([
            "James, G., Witten, D., Hastie, T., & Tibshirani, R. (2021). *An Introduction to Statistical Learning* (2nd ed.), §3.3.3, §6.2. Springer.",
            "Belsley, D.A., Kuh, E., & Welsch, R.E. (1980). *Regression Diagnostics: Identifying Influential Data and Sources of Collinearity*. Wiley.",
        ])

    # ── Sample Size ──────────────────────────────────────────────────────────
    with tabs[4]:
        st.markdown("""
Sample size determines the ceiling on what your analysis can reliably detect.
No amount of methodological sophistication can compensate for fundamentally
insufficient data — and different methods have very different data appetites.
""")

        section("Events Per Candidate Parameter (EPV)")
        st.markdown(f"""
For a binary outcome, the information a model can learn from is limited by the number
of **events**: the cases in the rarer class. **Events per candidate parameter** (EPV)
divides them by the number of parameters the model could use:
""", unsafe_allow_html=True)
        st.latex(r"""
        \text{EPV} = \frac{n_{\text{events}}}{p}
        """)
        st.markdown(f"""
Here **n_events** is the count of the rarer class, and **p** counts parameters, not
columns: 1 for each numeric predictor and k − 1 for a categorical predictor with k
levels. Candidates count even if you later drop them: screening 40 variables and keeping
8 still spends 40, because the selection itself uses the data. So 200 events and 15
candidate parameters give EPV = 200/15 ≈ 13. For a continuous outcome there are no
events; the sample size itself is the information.

The old rule of thumb asked for at least 10 events per variable. {cite("Peduzzi et al., 1996")}
Later work showed that no single number fits every study: what a model needs depends on
the outcome's prevalence and on how strong the model is expected to be.
{cite("van Smeden et al., 2019")} The current approach is a criteria-based minimum
sample size. {cite("Riley et al., 2019; 2020")} It needs an anticipated model R², which
this app does not hold, so the app does not compute it.

The app reports EPV as a description of how much information the fit has per
parameter, not as a pass mark. Below 10 it treats the sample as small: the coach keeps
the model list short and prefers penalized fits, and Train & Compare's Events per
parameter check warns. No value of EPV shows that a sample is large enough.
""", unsafe_allow_html=True)

        section("The Curse of Dimensionality")
        st.markdown(f"""
As the number of features *p* grows relative to the sample size *n*, the data
becomes increasingly sparse in the feature space. This is the **curse of
dimensionality**, and it affects distance-based methods most
severely. {cite("Hastie et al., ESL §2.5")}

Consider KNN with k = 1: in one dimension, the nearest neighbor to a test point
is typically close. In 100 dimensions, even with a million training points, the
"nearest" neighbor may be very far away — because the volume of the feature space
grows exponentially while the data points remain fixed.
""", unsafe_allow_html=True)
        st.markdown("""
A concrete way to see this: suppose your data is uniformly distributed in a
unit hypercube, and you want to find the "local neighborhood" that captures
10% of the data. How wide does that neighborhood need to be along each dimension?
""")
        st.latex(r"""
        \ell = r^{1/p}
        """)
        st.markdown("""
Here *ℓ* is the edge length of the hypercube neighborhood, *r* is the fraction
of data you want to capture, and *p* is the number of dimensions.

In 1 dimension, to capture 10% of the data you need an interval of width 0.10 —
genuinely local. In 10 dimensions, you need each edge to span 0.10^(1/10) ≈ **0.79**
of the full range. In 100 dimensions, each edge must span 0.10^(1/100) ≈ **0.977**
of the full range. Your "local" neighborhood now covers almost the entire dataset
in every direction — "local" has lost its meaning.

The practical implications:""")
        st.markdown("""
- **KNN** degrades rapidly as p grows, because all points become approximately equidistant.
- **SVM** with RBF kernels faces the same problem in the implicit feature space.
- **Linear models** can handle high p if regularized (LASSO, Ridge), but need strong regularization.
- **Tree-based models** handle high p relatively well because each split only considers one feature at a time, but random forests may waste splits on noise features.
- **Neural networks** are highly susceptible in the small-n regime: they have the capacity to memorize the training set, and without sufficient data, they will.
""")

        with st.expander("🧮 Interactive: Watch 'local' neighborhoods become global"):
            dim_p = st.slider(
                "Number of dimensions (p)",
                min_value=1, max_value=100, value=2, step=1,
                key="theory_curse_dim",
                help="The number of features in the space. Watch how quickly locality breaks down.",
            )
            fractions = [0.01, 0.05, 0.10, 0.25]
            edge_lengths = [f ** (1.0 / dim_p) for f in fractions]

            fig_curse = go.Figure()
            colors_curse = ["#dc2626", "#f59e0b", "#16a34a", "#2563eb"]
            for frac, edge, color in zip(fractions, edge_lengths, colors_curse):
                fig_curse.add_trace(go.Scatter(
                    x=[f"{frac*100:.0f}%"], y=[edge * 100],
                    mode="markers+text",
                    marker=dict(size=16, color=color),
                    text=[f"{edge*100:.1f}%"], textposition="top center",
                    name=f"Capture {frac*100:.0f}% of data",
                    showlegend=True,
                ))

            # Also show the curve across dimensions for 10% capture
            dims_range = np.arange(1, 101)
            edge_10pct = 0.10 ** (1.0 / dims_range) * 100

            fig_curse2 = go.Figure()
            fig_curse2.add_trace(go.Scatter(
                x=dims_range, y=edge_10pct, mode="lines",
                line=dict(color="#dc2626", width=2.5),
                name="Edge length to capture 10% of data",
            ))
            fig_curse2.add_hline(y=90, line_dash="dot", line_color="#94a3b8",
                                annotation_text="90% of range — 'local' is meaningless")
            fig_curse2.add_vline(x=dim_p, line_dash="dash", line_color="#2563eb",
                                annotation_text=f"p = {dim_p}")
            fig_curse2.update_layout(
                title=f"At p = {dim_p}: you need {0.10 ** (1.0/dim_p) * 100:.1f}% of each axis to capture 10% of the data",
                xaxis_title="Number of dimensions (p)",
                yaxis_title="Neighborhood edge length (% of range)",
                yaxis_range=[0, 105], height=320,
                margin=dict(t=50, b=40, l=60, r=20), template="plotly_white",
            )
            st.plotly_chart(fig_curse2)
            st.markdown(
                "**Train your eye:** At p = 1 or 2, the neighborhood edge is small — you're genuinely looking at local data. "
                "Slide p to 20: the edge length jumps above 89%, meaning your 'local' neighborhood covers almost the entire dataset along every axis. "
                "By p = 50 it's over 95%. The blue dashed line tracks your current dimension. "
                "**The lesson:** in high dimensions, KNN's 'nearest neighbors' are not meaningfully close. "
                "This is why the coach warns about high dimensionality for distance-based models, and why feature selection "
                "or PCA can help them when p is large."
            )

        section("Class Imbalance")
        st.markdown("""
Class imbalance occurs when one class is much more prevalent than the other. A
dataset with 95% negative cases and 5% positive cases is severely imbalanced —
and this creates problems beyond just needing more data.

**Why imbalance is a problem:** Accuracy rewards predicting the majority class.
A model that predicts "healthy" for everyone in a 95/5 dataset achieves 95% accuracy
while being completely useless for its intended purpose (detecting disease). And with
few positive cases, the model has little to learn the rare class from.

**How imbalance affects different models:**
- **Linear models** (logistic regression) are relatively robust to imbalance because
  they optimize the likelihood, not accuracy. But the default threshold of 0.5
  may need adjustment.
- **Tree-based models** can be biased toward the majority class when using Gini
  impurity, since splits that keep the majority class pure are "rewarded."
- **KNN** is heavily affected: the neighborhood of a minority-class point is
  often dominated by majority-class neighbors.
- **Neural networks**, like logistic regression, learn probabilities. With rare
  positives most predicted probabilities are low, so few cases cross a 0.5 threshold.

**Metrics under imbalance:** As the Evaluation & Validation chapter explains, accuracy
misleads here. Train & Compare ranks classifiers by AUC (the area under the ROC curve)
and shows calibration, F1 and accuracy beside it; each model's details add the
precision–recall curve and its average precision. The EDA page flags an outcome whose
minority-to-majority class ratio is below 0.35.
""")

        with st.expander("🧮 Interactive: Why accuracy lies under class imbalance"):
            imb_pct = st.slider(
                "Positive class prevalence (%)",
                min_value=1, max_value=50, value=5, step=1,
                key="theory_imbalance_pct",
            )
            n_total = 200
            n_pos = max(1, int(n_total * imb_pct / 100))
            n_neg = n_total - n_pos

            # "Always predict majority" baseline
            acc_majority = n_neg / n_total * 100
            recall_majority = 0.0
            f1_majority = 0.0

            # A mediocre model that catches ~60% of positives
            tp = int(n_pos * 0.6)
            fp = int(n_neg * 0.08)
            fn = n_pos - tp
            tn = n_neg - fp
            acc_model = (tp + tn) / n_total * 100
            prec_model = tp / max(tp + fp, 1) * 100
            recall_model = tp / max(tp + fn, 1) * 100
            f1_model = 2 * (prec_model * recall_model) / max(prec_model + recall_model, 0.01)

            fig_imb = go.Figure()
            metrics = ["Accuracy", "Recall", "Precision", "F1"]
            fig_imb.add_trace(go.Bar(
                name="Always predict negative",
                x=metrics, y=[acc_majority, recall_majority, 0, f1_majority],
                marker_color="rgba(220, 38, 38, 0.7)",
            ))
            fig_imb.add_trace(go.Bar(
                name="Mediocre model (60% recall)",
                x=metrics, y=[acc_model, recall_model, prec_model, f1_model],
                marker_color="rgba(22, 163, 74, 0.7)",
            ))
            fig_imb.update_layout(
                barmode="group", height=300,
                yaxis_title="Metric value (%)", yaxis_range=[0, 105],
                title=f"n = {n_total}, positive class = {imb_pct}% ({n_pos} cases)",
                margin=dict(t=50, b=30, l=50, r=20), template="plotly_white",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_imb)
            st.markdown(
                "**Train your eye:** Start at 5% prevalence and compare the two bars on Accuracy — they're almost the same height. "
                "That's the trap: a model that does *nothing* useful scores nearly as well as one that actually finds cases. "
                "Now look at Recall: the red bar is zero (it catches no one), while the green bar shows real detection. "
                "Slide toward 50% and watch accuracy become a fair metric again as the classes balance. "
                "**The lesson:** in your own results, if accuracy is high but prevalence is low, don't trust accuracy alone."
            )

        misconception(
            "Class imbalance does not mean the dataset is unusable. It means your training objective, threshold choice, and evaluation metrics need to reflect the asymmetry of the problem."
        )

        self_check(
            "If your model has 96% accuracy on a 95/5 dataset, what question should you ask next before trusting it?"
        )

        section("Data Quality Basics: Duplicates, Constants, and Cardinality")
        st.markdown("""
Before any statistical analysis, several basic data quality checks are essential:

**Duplicate rows** are exact copies of other observations. They inflate sample
size artificially, reduce the effective diversity of the dataset, and can bias
any model that sees the same observation twice. If copies of one record land in both
the training and the test set, the test score is optimistic. Common causes: data entry
errors, merging datasets without deduplication, or row-level replication in relational joins.

**Constant features** (zero variance) have the same value for every observation.
They carry no information and should be removed — they cannot predict anything,
and some calculations (a correlation, a VIF) are undefined for them.

**Near-constant features** have almost zero variance (e.g., 99.5% of values are
the same). They carry minimal information and can destabilize some algorithms.

**Cardinality analysis** examines how many unique values each feature has. This
helps identify:
- **ID columns** (cardinality = n) that should never be used as features.
- **Binary features** (cardinality = 2) that may need special encoding.
- **High-cardinality categoricals** (many unique values) that will explode the
  feature space under one-hot encoding.
""")

        app_connection(
            "The <strong>Upload & Audit</strong> page automatically checks for duplicate "
            "rows, constant features, and cardinality. The <strong>EDA</strong> page "
            "detects class imbalance and adjusts the coaching recommendations based on "
            "the imbalance ratio. Duplicate counts and cardinality tables are shown "
            "in the audit summary."
        )

        section("When You Don't Have Enough Data")
        st.markdown("""
If your sample size is genuinely small (n < 100, or EPV < 10), the honest options are:

1. **Use simpler models.** Ridge or LASSO regression with aggressive regularization.
   Random Forest with shallow trees or larger leaves (adding trees does not make a
   forest overfit, so there is no need to use few of them). Avoid neural networks entirely.
2. **Reduce dimensionality first.** Feature selection or PCA before modeling —
   but be careful to do this properly (within cross-validation, not before splitting).
3. **Report uncertainty honestly.** Wide confidence intervals are not a failure —
   they are the truth about what your data can tell you.
4. **Consider whether prediction is the right goal.** With very small samples,
   descriptive analysis or hypothesis testing may be more appropriate than
   building a predictive model.
""")

        app_connection(
            "The <strong>Upload & Audit</strong> page reports sample size and the number of features. "
            "The <strong>EDA</strong> page uses a regime detection system that adapts the recommended "
            "workflow to your dataset's shape — small datasets trigger recommendations for simpler "
            "models and stronger regularization. The coaching layer warns when EPV is low for the "
            "selected model complexity."
        )

        with st.expander("Deep Dive: Power Analysis"):
            st.markdown(f"""
Statistical power is the probability of detecting a true effect when it exists.
The standard target is 80% power (β = 0.20), meaning a 1-in-5 chance of missing
a real effect.

Power depends on four quantities — fix any three and the fourth is determined.
For a two-sample t-test at 80% power and two-sided α = 0.05, a quick approximation
for the number needed **in each group** is: {cite("Lehr, 1992")}
""", unsafe_allow_html=True)
            st.latex(r"""
            n_{\text{per group}} \approx \frac{16 \, \sigma^2}{\delta^2}
            """)
            st.markdown(f"""
Here **σ** is the common standard deviation of both groups and **δ** is the true
difference in means you want to detect. The ratio δ/σ is the *effect size* — the
signal relative to the noise. Notice that n scales with the *square* of the noise-to-signal
ratio: to detect an effect half as large, you need four times as many observations.
This is why underpowered studies are so common — small effects require surprisingly
large samples.

For a prediction model, the old EPV rule is sometimes rewritten as a sample size:
""")
            st.latex(r"""
            n \approx \frac{10 \, p}{\pi_{\min}}
            """)
            st.markdown(f"""
where **p** is the number of candidate parameters and **π_min** is the proportion in
the rarer class. This is not a power calculation, and the rule behind it has been
superseded (see Events Per Candidate Parameter above): the criteria-based minimum
sample size is the current method. {cite("Riley et al., 2020")}

The key insight: **power analysis should be done before data collection, not after.**
A post-hoc power analysis on a non-significant result is circular: "observed power"
is a direct function of the p-value, so a non-significant result always comes with
low observed power. {cite("Hoenig & Heisey, 2001")}

If you're analyzing an existing dataset and suspect low power, the appropriate
response is to report confidence intervals (which convey the uncertainty directly)
rather than relying on a binary significant/non-significant decision.
""", unsafe_allow_html=True)

        references([
            "Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning* (2nd ed.), §2.5. Springer.",
            "Peduzzi, P., Concato, J., Kemper, E., Holford, T.R., & Feinstein, A.R. (1996). A simulation study of the number of events per variable in logistic regression analysis. *Journal of Clinical Epidemiology*, 49(12), 1373–1379.",
            "van Smeden, M., Moons, K.G.M., de Groot, J.A.H., et al. (2019). Sample size for binary logistic prediction models: Beyond events per variable criteria. *Statistical Methods in Medical Research*, 28(8), 2455–2474.",
            "Riley, R.D., Snell, K.I.E., Ensor, J., et al. (2019). Minimum sample size for developing a multivariable prediction model: Part II — binary and time-to-event outcomes. *Statistics in Medicine*, 38(7), 1276–1296.",
            "Riley, R.D., Ensor, J., Snell, K.I.E., et al. (2020). Calculating the sample size required for developing a clinical prediction model. *BMJ*, 368, m441.",
            "Lehr, R. (1992). Sixteen S-squared over D-squared: A relation for crude sample size estimates. *Statistics in Medicine*, 11(8), 1099–1102.",
            "Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32.",
            "Hoenig, J.M. & Heisey, D.M. (2001). The abuse of power: The pervasive fallacy of power calculations for data analysis. *The American Statistician*, 55(1), 19–24.",
        ])


# ══════════════════════════════════════════════════════════════════════════════
# Chapter 2: Feature Engineering & Selection
# ══════════════════════════════════════════════════════════════════════════════

def render_feature_engineering():
    intro(
        "Feature engineering transforms raw variables into representations that "
        "better expose the underlying signal to your models. Feature selection then "
        "prunes the input space to reduce noise, improve interpretability, and avoid "
        "overfitting. This chapter covers the theory behind the "
        "<strong>Feature Engineering</strong> and <strong>Feature Selection</strong> pages."
    )

    tabs = st.tabs([
        "Transformations",
        "Encoding Categoricals",
        "Selection Methods",
        "Information Leakage",
    ])

    # ── Transformations ──────────────────────────────────────────────────────
    with tabs[0]:
        st.markdown("""
Feature transformations reshape individual variables to better match the
assumptions of downstream models. The goal is not to change the data's meaning
but to present the same information in a form that specific algorithms can
exploit more effectively.
""")
        section("Polynomial and Interaction Features")
        st.markdown(f"""
Linear models assume that the relationship between each feature and the response
is a straight line. When the true relationship is curved — for example, the effect
of age on medical costs accelerates after 50 — a linear model will systematically
under-predict at the extremes and over-predict in the middle.

Polynomial features address this by explicitly creating new columns that represent
powers and products of the original features. For a feature *x*, a degree-2 expansion
creates *x²*; for two features *x₁* and *x₂*, it also creates the interaction
*x₁ · x₂*. The model can then learn curved and interactive effects while remaining
linear *in the expanded feature space*. {cite("ISLR, §7.1")}
""", unsafe_allow_html=True)
        st.latex(r"""
        \text{Degree-2 expansion of } (x_1, x_2): \quad x_1, \; x_2, \; x_1^2, \; x_2^2, \; x_1 x_2
        """)
        st.markdown("""
The tradeoff is dimensionality: a degree-*d* expansion of *p* features creates
on the order of *p^d* new features. With 20 original features, a degree-3 expansion
produces over 1,500 columns — many of which are noise. This is why polynomial
features should be used judiciously and paired with feature selection or regularization.

**Tree-based models rarely benefit from polynomial features.** Trees can already
capture nonlinear effects and interactions through recursive partitioning, so
polynomial terms mostly add columns a Random Forest does not need.
""")
        section("Mathematical Transforms")
        st.markdown("""
When the EDA page reveals that a feature is heavily skewed, a mathematical transform
can compress the long tail and make the distribution more symmetric. The most common
options and when each is appropriate:

**Log transform** — log(x) or log(1 + x) for data with zeros. Best for right-skewed
positive data where the spread increases with the level (e.g., income, medical costs,
gene expression counts). A unit increase in log(x) corresponds to a *multiplicative*
change in x, which is often more natural for this type of data.

**Square root** — √x. A gentler compression than log, appropriate for count data
(Poisson-distributed variables) where the variance is proportional to the mean.

**Reciprocal** — 1/x. An aggressive compression that reverses the ordering. Rarely
useful as a standalone transform but arises naturally in some domains (e.g., speed = 1/time).

As discussed in the Data Quality chapter, tree-based models are invariant to monotone
transforms, so these only benefit linear, neural, and distance-based models.
""")
        section("Ratio Features")
        st.markdown(f"""
Ratio features divide one variable by another to create a normalized quantity that
can carry more predictive signal than either variable alone. Classic examples include
BMI (weight/height²), the waist-to-hip ratio, and a nutrient's intake per 1,000 kcal.

The intuition: a ratio can say what you mean more directly than its parts. Intake per
1,000 kcal describes the make-up of a diet apart from how much a person eats. But a
ratio does not adjust for its denominator the way a regression does. It assumes the
outcome scales in proportion to the denominator, and a ratio can be associated with an
outcome only because its denominator is. Keeping the denominator as a predictor of its
own guards against that. {cite("Kronmal, 1993")}

**Caution:** Ratios can create extreme values when the denominator is near zero. The
Feature Engineering page skips a ratio whose denominator contains a zero. It does not
check for values near zero, so look at the new column's range.
""", unsafe_allow_html=True)
        section("Binning")
        st.markdown(f"""
Binning (discretization) converts a continuous feature into categorical bins. This
is useful when the relationship between the feature and response is step-like rather
than smooth, or when a cut-off defines the groups you need to report, such as normal,
prediabetes and diabetes by HbA1c. Biological risk usually changes smoothly across
such cut-offs, though, so binning a continuous predictor usually loses information
and power. {cite("Royston et al., 2006")}

Three strategies are available:

- **Equal-width binning** divides the range into bins of equal size. Simple but sensitive
  to outliers (one extreme value can make most bins empty).
- **Quantile binning** creates bins with approximately equal numbers of observations.
  More robust, but boundaries may split natural clusters.
- **K-means binning** uses 1-D clustering to find natural break points in the data.
  Often the best choice when the distribution has multiple modes.

**When NOT to bin:** Binning always destroys information — within each bin, all
variation is lost. If the true relationship is smooth and monotone, binning will hurt
model performance compared to using the raw (or transformed) continuous feature.
""", unsafe_allow_html=True)
        section("Dimensionality Reduction")
        st.markdown(f"""
When the feature space is very high-dimensional — either from raw data or after
polynomial expansion — dimensionality reduction creates a smaller set of new
features that capture most of the variance in the original space.

**PCA (Principal Component Analysis)** finds orthogonal directions of maximum variance
and projects the data onto the top *k* of them. {cite("ISLR, §12.2")}
""", unsafe_allow_html=True)
        st.latex(r"""
        \mathbf{Z} = \mathbf{X} \mathbf{W}_k \quad \text{where } \mathbf{W}_k = [w_1, \ldots, w_k]
        \text{ are the top } k \text{ eigenvectors of } \mathbf{X}^\top \mathbf{X}
        """)
        st.markdown("""
Here **X** is centered (each column has its mean subtracted), and usually
standardized, so that no feature dominates just because of its units.
Each principal component *z_j* is a linear combination of the original features,
weighted by the corresponding eigenvector *w_j*. The first component captures the
most variance, the second captures the most remaining variance orthogonal to the
first, and so on. The key decision is how many components *k* to retain — typically
chosen to explain 90–95% of total variance.

**PCA limitations:** The components are linear combinations and may not be interpretable
in domain terms. PCA is also purely unsupervised — it finds directions of maximum
*variance*, not maximum *predictive power*. A direction with high variance might be
noise, and a direction with low variance might contain the signal.

**UMAP** is a nonlinear alternative that preserves local neighborhood structure rather
than global variance. It excels at visualization and can capture manifold structure
that PCA misses, but its components are even less interpretable than PCA's.
""")
        section("Topological Data Analysis (TDA)")
        st.markdown(f"""
TDA describes the *shape* and *structure* of a point cloud using concepts from
algebraic topology — specifically, **persistent homology**. {cite("Carlsson, 2009")}

The intuition: imagine your data points as stars in the sky. Now imagine drawing
a growing circle around each point. As the circles expand:
- First, individual points are isolated (0-dimensional features).
- At some radius, circles begin to overlap, forming *connected components* — clusters.
- At larger radii, circles enclose empty regions, forming *loops* (1-dimensional holes).
- Eventually, everything merges into a single blob.

Persistent homology tracks when these topological features (components, loops, voids)
*appear* and *disappear* as the radius grows. Features that persist over a wide
range of radii represent genuine structure; features that appear and vanish quickly
are noise. This birth-death information is summarized in a **persistence diagram**.

**When TDA adds value:** Datasets where the spatial *arrangement* of points carries
signal beyond what individual feature values capture. Examples include protein
structure data, sensor networks, and datasets with complex nonlinear manifold
structure. {cite("Otter et al., 2017")}

**Why the app does not offer TDA features:** a persistence diagram is computed from
a whole point cloud. The Feature Engineering page used to treat all the training rows
as *one* point cloud, so each TDA "feature" was a single number about the whole
dataset, copied onto every row. A column with the same value on every row cannot help
a model tell one person from another, so the option was removed. The Exploratory Data
Analysis page still draws a persistence diagram as a picture of the data's shape;
it adds nothing to the models.
""", unsafe_allow_html=True)
        app_connection(
            "The <strong>Feature Engineering</strong> page offers all of these transforms: "
            "polynomial features (degree 2–3), mathematical transforms (log, log(x+1), sqrt, "
            "square, cube, reciprocal), ratio features, binning (equal-width, quantile, K-means), "
            "PCA and UMAP. New columns are added beside the originals, and anything fitted to "
            "data (PCA, binning, UMAP) is fitted on the training rows. Each technique has an explainability impact rating to help you "
            "weigh the predictive benefit against interpretability cost."
        )

        with st.expander("Deep Dive: The Explainability-Performance Tradeoff"):
            st.markdown(f"""
Every feature engineering step sits on a spectrum from highly interpretable to
highly opaque. The Feature Engineering page rates each technique:

- 🟢 **Low impact** — Ratio features, which are often clearer than their parts
  ("BMI" rather than weight and height), and binning ("high BMI category").
- 🟡 **Medium impact** — Mathematical transforms and PCA/UMAP. "log(glucose)" is
  still one column with a clear meaning, just on another scale; "PC1" is abstract,
  but your original features stay in the model beside it.
- 🔴 **High impact** — Polynomial features. "Age × BMI interaction" is harder to
  explain than either feature alone.

For publication, this tradeoff matters. Readers can follow "we log-transformed
skewed features" easily. "We used the first 5 principal components" needs more
justification. {cite("ISLR, §2.1.3")}

The right choice depends on your audience and goals. If interpretability is paramount
(clinical prediction models), stay in the green zone. If raw prediction accuracy
matters most (screening), the yellow and red techniques may be worthwhile.
""", unsafe_allow_html=True)

        references([
            "James, G., Witten, D., Hastie, T., & Tibshirani, R. (2021). *An Introduction to Statistical Learning* (2nd ed.), §7.1, §12.2. Springer.",
            "Carlsson, G. (2009). Topology and data. *Bulletin of the American Mathematical Society*, 46(2), 255–308.",
            "Otter, N., Porter, M.A., Tillmann, U., Grindrod, P., & Harrington, H.A. (2017). A roadmap for the computation of persistent homology. *EPJ Data Science*, 6(1), 17.",
            "Kronmal, R.A. (1993). Spurious correlation and the fallacy of the ratio standard revisited. *J. R. Stat. Soc. A*, 156(3), 379–392.",
            "Royston, P., Altman, D.G., & Sauerbrei, W. (2006). Dichotomizing continuous predictors in multiple regression: A bad idea. *Statistics in Medicine*, 25(1), 127–141.",
        ])

    # ── Encoding Categoricals ────────────────────────────────────────────────
    with tabs[1]:
        st.markdown("""
Most machine learning algorithms require numeric inputs. When your data contains
categorical variables (sex, treatment group, hospital site), you must encode them
as numbers — and how you do this is not a neutral choice. Different encoding
strategies carry different assumptions and work better with different model families.
""")
        section("One-Hot Encoding")
        st.markdown("""
One-hot encoding creates a new binary column for each category level. A "color"
feature with values {red, green, blue} becomes three columns: *is_red*, *is_green*,
*is_blue*, each containing 0 or 1.

**Advantages:** Makes no assumption about ordering or magnitude. Each category gets
its own coefficient in a linear model, allowing the model to assign completely
different effects to each level.

**Disadvantages:** Creates *k* new columns for a feature with *k* levels. High-cardinality
features (hospital ID with 200 levels) can explode the feature space, causing
curse-of-dimensionality problems. Also introduces perfect multicollinearity — the
dummy columns sum to 1 — which is why one level is typically dropped as the
reference category.
""")
        section("Ordinal Encoding")
        st.markdown("""
Ordinal encoding assigns integers (0, 1, 2, ...) to categories. This is appropriate
*only* when the categories have a natural order: education level (high school < bachelor's
< master's < PhD), pain severity (none < mild < moderate < severe).

The encoding implies that the distance between adjacent levels is equal (the
difference between mild and moderate is the same as between moderate and severe),
which may or may not be true. For linear models, this matters because the coefficient
represents the effect of a one-unit increase in the encoded variable. For tree-based
models, the exact distances don't matter — only the rank order is used for splits.

**Never use ordinal encoding for nominal categories** (color, country, blood type).
Assigning red = 0, green = 1, blue = 2 implies that green is "between" red and blue,
which is meaningless.
""")
        section("Target Encoding")
        st.markdown("""
Target encoding replaces each category level with the mean of the target variable
for that level. For a classification task, "Hospital A" might be encoded as 0.34
(the proportion of positive outcomes at Hospital A).

This is useful for high-cardinality features where one-hot encoding would create
too many columns. But it carries a serious risk: **data leakage**. The encoding uses
the target variable, which means information about *y* is baked into the feature *x*.
Without careful regularization, the model can overfit to the noise in the target
means — especially for rare categories where the mean is estimated from very few
observations.

The standard mitigations are **smoothing**, which pulls a rare category's mean toward
the overall mean, and **cross-fitting**: each row's code is computed from data folds
that do not contain that row. scikit-learn's TargetEncoder, which this app uses, does
both. The encoder must also be fit without the test set; in this app it is part of
each model's pipeline, so it is refit inside every cross-validation fold.
""")
        app_connection(
            "The <strong>Preprocess</strong> page offers one-hot, target and ordinal encoding, "
            "set per model; Smart Defaults use one-hot. Under Advanced, it suggests target "
            "encoding when a categorical feature has more than 10 levels. For the unpenalized "
            "GLM and the Huber GLM, one-hot drops one reference level per feature: the first "
            "level in sorted order, as R's treatment contrasts do, so each level's coefficient "
            "is a contrast against it and the exported coefficient table names it "
            "(\"vs ...\"). Penalized models keep one column per level, dropping one only for a "
            "two-level feature; the penalty makes their coefficients unique."
        )

        with st.expander("Deep Dive: The Dummy Variable Trap"):
            st.markdown("""
If a categorical feature with *k* levels is one-hot encoded into *k* dummy columns,
those columns are perfectly collinear — they always sum to 1. Including all *k* in a
linear model makes **XᵀX** singular (non-invertible), because any one column can be
exactly predicted from the others.

The standard solution: drop one level as the **reference category**. The remaining
*k − 1* coefficients then represent the *difference* from the reference level. For
example, if "treatment group" has levels {placebo, drug A, drug B} and placebo is the
reference, the coefficients for drug A and drug B represent the *effect relative to
placebo*.

For an unpenalized model, the choice of reference category doesn't affect predictions —
only the interpretation of individual coefficients changes. With a penalty (Ridge, LASSO)
the choice can change the fit slightly, because the penalty treats the coefficients of
the remaining levels differently. Tree-based models are not affected by this issue,
since they don't invert XᵀX.
""")

        references([
            "James, G., Witten, D., Hastie, T., & Tibshirani, R. (2021). *An Introduction to Statistical Learning* (2nd ed.), §3.3.1. Springer.",
            "Micci-Barreca, D. (2001). A preprocessing scheme for high-cardinality categorical attributes in classification and prediction problems. *ACM SIGKDD Explorations*, 3(1), 27–32.",
        ])

    # ── Selection Methods ────────────────────────────────────────────────────
    with tabs[2]:
        st.markdown(f"""
Feature selection removes irrelevant or redundant features before model training.
The goal is to reduce noise, improve interpretability, and avoid overfitting —
especially important when the number of features is large relative to sample
size. {cite("ISLR, §6.1")}

Three families of selection methods exist, each with different assumptions and
computational costs.
""", unsafe_allow_html=True)

        section("LASSO Path (Embedded Method)")
        st.markdown(f"""
LASSO (Least Absolute Shrinkage and Selection Operator) performs feature selection
as a byproduct of model fitting. It adds an L1 penalty to the regression loss:
{cite("Tibshirani, 1996")}
""", unsafe_allow_html=True)
        st.latex(r"""
        \hat{\beta}^{\text{lasso}} = \underset{\beta}{\arg\min} \left\{
        \frac{1}{2n} \| \mathbf{y} - \mathbf{X}\beta \|_2^2 + \lambda \| \beta \|_1
        \right\}
        """)
        st.markdown("""
The key to LASSO's selection behavior is the geometry of the L1 penalty. The
constraint region ‖β‖₁ ≤ t forms a *diamond* in coefficient space (a square in 2D,
a cross-polytope in higher dimensions). The corners of this diamond lie on the
coordinate axes — meaning they correspond to solutions where some coefficients are
exactly zero. As the penalty strength λ increases, the constraint region shrinks,
and the optimal solution is pushed toward these corners, zeroing out features one
by one.

The **LASSO path** traces this process: starting from λ = 0 (the full OLS solution)
and increasing λ until all coefficients are zero. Features that survive to higher
values of λ are the most important. The app standardizes the features first, so the
penalty does not depend on the units a variable is recorded in. It then chooses λ by
cross-validation: the value with the lowest prediction error on held-out folds for a
continuous outcome, and the highest accuracy for a categorical one.

**Limitation:** When features are correlated, LASSO tends to select one arbitrarily
and zero the others. Elastic Net (L1 + L2 penalty) is more stable in this case,
as the L2 component encourages correlated features to share the coefficient.
""")
        section("RFE-CV (Wrapper Method)")
        st.markdown("""
Recursive Feature Elimination with Cross-Validation (RFE-CV) is a greedy backward
selection algorithm:

1. Train a model on all features.
2. Rank features by importance (for a linear model, the absolute size of each
   coefficient).
3. Remove the least important feature.
4. Repeat steps 1–3, recording cross-validated performance at each step.
5. Select the feature set that produced the best CV score.

The ranking comes from whatever model RFE is given. In this app that is a ridge
regression for a continuous outcome and an L2-penalized logistic regression for a
categorical one, fitted on standardized features. The selected set therefore suits
linear models; it is not tailored to the model you train later. RFE-CV is also
computationally expensive: each elimination step requires retraining the model,
and with cross-validation at each step, the total cost is O(p · k) model fits
(p features × k CV folds).

**Limitation:** Greedy elimination can miss feature interactions — removing feature A
might look fine at step 3, but feature A might be critical in combination with feature
B that's removed at step 7. Once A is removed, it never comes back.
""")
        section("Univariate Screening (Filter Method)")
        st.markdown(f"""
Univariate screening is the simplest and fastest approach: test each feature
*individually* against the target variable and keep those with statistically
significant associations.

For a continuous outcome, the app tests the **Pearson correlation** between each
feature and the outcome. For a two-class outcome it uses **Spearman's correlation**
with the 0/1 outcome, which ranks features the same way the Mann-Whitney test would.
With three or more classes it uses the **Kruskal-Wallis test**. Each test produces a
p-value measuring the strength of evidence against the null hypothesis that
there is no association.

The critical challenge with univariate screening is the **multiple testing problem**.
When you test 100 features at α = 0.05, you expect about 5 false positives even
when no features are truly associated. The app applies the **Benjamini-Hochberg
(BH) procedure** to control the False Discovery Rate (FDR): {cite("Benjamini & Hochberg, 1995")}
""", unsafe_allow_html=True)
        st.latex(r"""
        \text{FDR} = \mathbb{E}\left[\frac{\text{false positives}}{\text{total positives}}\right] \leq \alpha
        """)
        st.markdown("""
The BH procedure works by ranking the p-values from smallest to largest, then
finding the largest rank *k* where *p_(k) ≤ (k/m) · α* (with *m* being the total
number of tests). All features with rank ≤ *k* are selected. This is less
conservative than the Bonferroni correction (which divides α by the number of
tests) but still controls the expected proportion of false discoveries.

**Limitation:** Univariate screening tests each feature in isolation. It will miss
features that are only predictive *in combination* (e.g., an interaction between
age and sex where neither alone predicts the outcome). It can also retain redundant
features that carry the same signal.

**Where it is contraindicated:** for a clinical prediction or association model,
univariable pre-screening of predictors by p-value is one of PROBAST's explicit
high-risk-of-bias signals — the isolation problem above, plus the fact that it
invalidates the p-values of the model you fit on the survivors, because those
p-values take no account of the screen that produced the candidate list. The same
objection applies to stepwise selection, which produces unstable variable sets,
biased coefficients and confidence intervals with wrong coverage. Pre-specify
predictors on clinical grounds, or use a penalized fit that shrinks rather than
testing and dropping. The filter remains the right tool for high-dimensional
discovery, where what survives is a set of hypotheses rather than a final predictor
set — which is why the **Feature Selection** page still offers it, but no longer
ticks it for you. (PROBAST: Wolff et al., *Ann Intern Med* 2019; Harrell,
*Regression Modeling Strategies*, 2nd ed.)
""")
        section("Stability Selection")
        st.markdown(f"""
Stability selection asks: *would the lasso pick this feature again in a different
sample?* It also limits how many of the features it keeps are expected to be
unrelated to the outcome. {cite("Meinshausen & Bühlmann, 2010")}

The app follows Meinshausen and Bühlmann, with the settings of the R package stabs:

1. Draw a random half of the rows, 100 times.
2. In each half, standardize the features and follow the lasso path: start with a
   penalty so large that no feature is in the model, and lower it until **q**
   features have entered. For a categorical outcome the lasso is an L1-penalized
   logistic regression (multinomial for three or more classes, where a feature has
   entered once any class uses it).
3. For each feature, count the share of halves in which it was among the first q.
4. Keep the features at or above the **cutoff** (75% by default). These are the
   stable features.
""", unsafe_allow_html=True)
        st.latex(r"""
        \hat{\Pi}_j = \frac{1}{B} \sum_{b=1}^{B} \mathbf{1}\left[\, j \in \hat{S}_q^{(b)} \right],
        \qquad
        \mathbb{E}(V) \le \frac{q^2}{(2\pi_{\mathrm{thr}} - 1)\, p}
        """)
        st.markdown("""
Here *Π̂_j* is the share for feature *j*, *B* = 100 is the number of halves, and
*Ŝ_q^(b)* is the set of the first q features to enter in half *b*. *V* is the number
of stable features unrelated to the outcome, *π_thr* is the cutoff and *p* is the
number of candidate features.

**The error bound.** You choose the cutoff and the bound: the expected number of
stable features that are unrelated to the outcome (1 by default). The app then
sets q as large as the bound allows: q = floor(√(bound × (2 × cutoff − 1) × p)).
With 20 features, a cutoff of 0.75 and a bound of 1, q is 3, and the bound the run
actually achieves is 3² / (0.5 × 20) = 0.9. You can set q yourself instead; the
bound then follows from q and the cutoff.

**What the bound assumes.** Two things: the features unrelated to the outcome are
equally likely to be picked by the lasso, and the lasso does no worse than random
guessing. It assumes nothing about the distribution of the data or the number of
features, and it does not depend on the units of the outcome.

**Two details.** Features that enter the path at the same point enter together;
if together they would take a half past q features, none of them counts for that
half. A feature that enters and later leaves the path still counts toward q. Both
rules follow stabs' default lasso fit, which keeps the number of selected features
per half at or below q, so the bound holds.

**Tradeoff.** The bound makes stability selection cautious. With few rows or weak
effects it may keep no feature at all, which is a statement about what the data
can support.

**In simulation.** We ran the app's stability selection at its defaults on 40
simulated data sets per setting: 100 or 400 rows, 10 or 50 features, a numeric,
two-class or three-class outcome, and either no feature related to the outcome or
three. In every setting the average number of kept features unrelated to the
outcome was at most 0.25, below the bound of 0.8 or 1 the runs stated. With three
related features, it found 18% to 99% of them: few with 100 rows and weak effects,
nearly all with 400 rows.
""")
        section("Consensus Approach")
        st.markdown("""
Because each selection method has different blind spots, the app can run several
methods and report the **consensus**: the features chosen by at least two of the
methods that ran. Agreement is reassuring, but it is not independent confirmation.
Every method sees the same rows, and LASSO, stability selection and (in this app)
RFE-CV all rank features with penalized linear models. A feature can be chosen by
every method and still be a chance finding in this sample.

Features chosen by only one method may warrant a closer look — they might be real
signal that the other methods missed, or noise that one method kept.
""")
        app_connection(
            "The <strong>Feature Selection</strong> page runs up to four methods: LASSO path, "
            "RFE-CV, univariate screening (FDR-corrected), and stability selection. LASSO and "
            "RFE-CV are ticked by default. It shows each method's results and the consensus, "
            "with a manual override, and warns when no feature was chosen by at least two "
            "methods. Every method sees only the rows outside the held-out test set."
        )

        references([
            "James, G., Witten, D., Hastie, T., & Tibshirani, R. (2021). *An Introduction to Statistical Learning* (2nd ed.), §6.1, §6.2. Springer.",
            "Tibshirani, R. (1996). Regression shrinkage and selection via the lasso. *Journal of the Royal Statistical Society, Series B*, 58(1), 267–288.",
            "Benjamini, Y. & Hochberg, Y. (1995). Controlling the false discovery rate: A practical and powerful approach to multiple testing. *Journal of the Royal Statistical Society, Series B*, 57(1), 289–300.",
            "Meinshausen, N. & Bühlmann, P. (2010). Stability selection. *Journal of the Royal Statistical Society, Series B*, 72(4), 417–473.",
            "Guyon, I. & Elisseeff, A. (2003). An introduction to variable and feature selection. *Journal of Machine Learning Research*, 3, 1157–1182.",
        ])

    # ── Information Leakage ──────────────────────────────────────────────────
    with tabs[3]:
        st.markdown("""
Information leakage occurs when information from the test set (or future data)
contaminates the training process, producing performance estimates that are
optimistically biased — sometimes drastically so. Feature selection is one of
the most common sources of leakage in applied ML.
""")
        section("The Feature Selection Leakage Problem")
        st.markdown("""
Consider the following workflow, which is **wrong but extremely common**:

1. Run feature selection on the entire dataset.
2. Split into train and test sets.
3. Train a model on the selected features.
4. Evaluate on the test set.

The problem: step 1 uses the test set. The feature selection algorithm "saw" the
test observations when deciding which features to keep. Features were selected partly
because they happened to correlate with the test set's target values, so the test
performance is optimistically biased.

The correct workflow keeps the test rows out of selection:

1. Split into train and test sets.
2. Run feature selection on the training set *only*.
3. Train a model on the selected features.
4. Evaluate on the test set using the same features selected in step 2.

The same logic applies inside the training set. For a cross-validated score to be
honest, the selection has to be repeated inside every fold, using only that fold's
training part. The feature set may then differ across folds — and that's correct. It
reflects the reality that different samples from the same population might lead
to different feature selections, which is itself useful information about the
stability of your features.
""")
        section("Other Sources of Leakage")
        st.markdown("""
Feature selection is just one entry point. Leakage can creep in through:

- **Target encoding before splitting.** If category means are computed on the full
  dataset, the encoding contains information about test-set targets.
- **Imputation before splitting.** Computing the median for imputation on the full
  dataset means the test set's values influence the imputed training values.
- **Scaling before splitting.** Computing mean and standard deviation on the full
  dataset means the scaler "knows" about the test distribution.

The general principle: **any operation that is estimated from data must be fit on
the training set and then applied (without re-fitting) to the test set.** This is
why the Preprocess page builds a *pipeline* — a sequence of fit-then-transform
steps that respects the train/test boundary.
""")
        with st.expander("🧮 Interactive: See what leakage does to your performance estimate"):
            leak_n = 200
            leak_p = st.slider(
                "Number of noise features (no real signal)",
                min_value=5, max_value=100, value=20, step=5,
                key="theory_leak_features",
                help="More features = more chances for spurious correlations to leak through.",
            )
            rng_leak = np.random.default_rng(44)
            X_leak = rng_leak.standard_normal((leak_n, leak_p))
            y_leak = rng_leak.choice([0, 1], size=leak_n)  # pure noise target

            # WRONG: select features on full data, then split
            from scipy.stats import pearsonr
            corrs = [abs(pearsonr(X_leak[:, j], y_leak)[0]) for j in range(leak_p)]
            top_k = min(5, leak_p)
            top_features = np.argsort(corrs)[-top_k:]

            split_idx = int(leak_n * 0.7)
            X_tr_leak = X_leak[:split_idx, :][:, top_features]
            y_tr_leak = y_leak[:split_idx]
            X_te_leak = X_leak[split_idx:, :][:, top_features]
            y_te_leak = y_leak[split_idx:]

            # Simple logistic-ish: use sign of weighted sum
            X_tr_aug_l = np.column_stack([np.ones(X_tr_leak.shape[0]), X_tr_leak])
            X_te_aug_l = np.column_stack([np.ones(X_te_leak.shape[0]), X_te_leak])
            beta_leak = np.linalg.lstsq(X_tr_aug_l, y_tr_leak, rcond=None)[0]
            pred_leak = (X_te_aug_l @ beta_leak > 0.5).astype(int)
            leaked_acc = np.mean(pred_leak == y_te_leak) * 100

            # RIGHT: select features on training data only
            corrs_honest = [abs(pearsonr(X_leak[:split_idx, j], y_leak[:split_idx])[0]) for j in range(leak_p)]
            top_features_honest = np.argsort(corrs_honest)[-top_k:]
            X_tr_h = X_leak[:split_idx, :][:, top_features_honest]
            X_te_h = X_leak[split_idx:, :][:, top_features_honest]
            X_tr_aug_h = np.column_stack([np.ones(X_tr_h.shape[0]), X_tr_h])
            X_te_aug_h = np.column_stack([np.ones(X_te_h.shape[0]), X_te_h])
            beta_h = np.linalg.lstsq(X_tr_aug_h, y_tr_leak, rcond=None)[0]
            pred_h = (X_te_aug_h @ beta_h > 0.5).astype(int)
            honest_acc = np.mean(pred_h == y_te_leak) * 100

            fig_leak = go.Figure()
            fig_leak.add_trace(go.Bar(
                x=["Leaked (select on all data)", "Honest (select on train only)", "Chance (50%)"],
                y=[leaked_acc, honest_acc, 50],
                marker_color=["#dc2626", "#16a34a", "#94a3b8"],
                text=[f"{leaked_acc:.1f}%", f"{honest_acc:.1f}%", "50.0%"],
                textposition="outside",
            ))
            fig_leak.update_layout(
                title=f"Test accuracy on PURE NOISE data ({leak_p} features, top {top_k} selected)",
                yaxis_title="Accuracy (%)", yaxis_range=[0, 85], height=300,
                margin=dict(t=50, b=30, l=50, r=20), template="plotly_white",
            )
            st.plotly_chart(fig_leak)
            st.markdown(
                "**Train your eye:** The target is pure random noise — no real signal exists. Yet the red bar (leaked selection) "
                f"shows {leaked_acc:.0f}% accuracy, well above the 50% chance level. Why? Because feature selection on the full dataset "
                "found features that correlate with the test set by chance, then the model exploited those spurious correlations. "
                "The green bar (honest selection) should hover near 50% — which is the truth. "
                "Increase the number of noise features: more features = more chances for spurious correlations = worse leakage. "
                "**In your own results:** if test accuracy seems too good to be true, check whether any step used test data."
            )

        takeaway(
            "If performance on unseen rows is better than anything in your field gives you "
            "reason to expect, or one feature predicts the outcome almost perfectly, look for "
            "leakage first: a feature recorded after the outcome, a record duplicated across "
            "the split, or a step fitted on all the rows. A small gap between training and "
            "unseen performance is not itself a sign of leakage; a well-regularized model on "
            "a large sample often has one."
        )

        app_connection(
            "The app's pipelines are built to prevent leakage: imputation, scaling and "
            "encoding are fit on the training rows, and refit inside every cross-validation "
            "fold. The test set is sealed at upload, so EDA, feature engineering and feature "
            "selection see only the other rows. Feature selection is not repeated inside each "
            "cross-validation fold, though, so cross-validated scores after a data-driven "
            "selection can lean optimistic. The test set, scored once for the models you mark, "
            "is not affected."
        )

        references([
            "Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning* (2nd ed.), §7.10.2. Springer.",
            "Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining: Formulation, detection, and avoidance. *ACM Transactions on Knowledge Discovery from Data*, 6(4), 1–21.",
        ])


# ══════════════════════════════════════════════════════════════════════════════
# Chapter 3: Model Families
# ══════════════════════════════════════════════════════════════════════════════

def render_model_families():
    intro(
        "Train &amp; Compare lists its models in seven groups: Linear, Trees, Boosting, "
        "Distance, Margin, Probabilistic and Neural Net. This chapter covers trees and "
        "boosting together, so it has six tabs, one for each family of mathematical "
        "assumptions. Understanding these families is the key to "
        "understanding <em>why</em> the app recommends different preprocessing "
        "for different models — and why a choice that helps one model can hurt another."
    )

    with st.expander("🧮 Interactive: See how different model families fit the same data"):
        model_noise = st.slider(
            "Noise level",
            min_value=0.3, max_value=2.5, value=1.0, step=0.2,
            key="theory_family_noise",
            help="Higher noise makes the classification harder — watch how each model responds.",
        )
        model_choice = st.selectbox(
            "Model family",
            ["Linear (Logistic Regression)", "Tree (Decision Stump)", "KNN (k=3)", "KNN (k=15)"],
            key="theory_family_model",
        )

        rng_fam = np.random.default_rng(19)
        n_fam = 120
        # Two-class data with a slightly nonlinear boundary
        x1 = rng_fam.uniform(-3, 3, n_fam)
        x2 = rng_fam.uniform(-3, 3, n_fam)
        # True boundary: x2 > 0.5*sin(x1)
        true_label = (x2 > 0.5 * np.sin(x1 * 1.5)).astype(int)
        # Add noise by flipping some labels
        flip_mask = rng_fam.random(n_fam) < (model_noise * 0.15)
        labels_fam = np.where(flip_mask, 1 - true_label, true_label)

        # Create prediction grid
        gx = np.linspace(-3, 3, 60)
        gy = np.linspace(-3, 3, 60)
        gxx, gyy = np.meshgrid(gx, gy)
        grid_pts = np.column_stack([gxx.ravel(), gyy.ravel()])

        X_fam = np.column_stack([x1, x2])

        if model_choice.startswith("Linear"):
            # Logistic regression via simple OLS on labels (good enough for demo)
            X_aug_fam = np.column_stack([np.ones(n_fam), X_fam])
            beta_fam = np.linalg.lstsq(X_aug_fam, labels_fam, rcond=None)[0]
            grid_pred = (np.column_stack([np.ones(len(grid_pts)), grid_pts]) @ beta_fam > 0.5).astype(int)
        elif model_choice.startswith("Tree"):
            # Simple decision stump: best single-axis split
            best_score, best_feat, best_thr = -1, 0, 0
            for feat in [0, 1]:
                for thr in np.linspace(-3, 3, 50):
                    pred_tmp = (X_fam[:, feat] > thr).astype(int)
                    score_tmp = np.mean(pred_tmp == labels_fam)
                    if score_tmp > best_score:
                        best_score, best_feat, best_thr = score_tmp, feat, thr
                    score_flip = np.mean((1 - pred_tmp) == labels_fam)
                    if score_flip > best_score:
                        best_score, best_feat, best_thr = score_flip, feat, thr
            pred_train = (X_fam[:, best_feat] > best_thr).astype(int)
            if np.mean(pred_train == labels_fam) < np.mean((1-pred_train) == labels_fam):
                grid_pred = (grid_pts[:, best_feat] <= best_thr).astype(int)
            else:
                grid_pred = (grid_pts[:, best_feat] > best_thr).astype(int)
        else:
            # KNN
            knn_k = 3 if "k=3" in model_choice else 15
            from scipy.spatial.distance import cdist
            dists_grid = cdist(grid_pts, X_fam)
            nn_indices = np.argsort(dists_grid, axis=1)[:, :knn_k]
            grid_pred = np.array([np.round(np.mean(labels_fam[nn_indices[i]])) for i in range(len(grid_pts))]).astype(int)

        grid_pred_2d = grid_pred.reshape(gxx.shape)

        fig_fam = go.Figure()
        fig_fam.add_trace(go.Heatmap(
            x=gx, y=gy, z=grid_pred_2d,
            colorscale=[[0, "rgba(37, 99, 235, 0.15)"], [1, "rgba(220, 38, 38, 0.15)"]],
            showscale=False,
        ))
        # Data points
        for cls, color, name in [(0, "#2563eb", "Class 0"), (1, "#dc2626", "Class 1")]:
            mask = labels_fam == cls
            fig_fam.add_trace(go.Scatter(
                x=x1[mask], y=x2[mask], mode="markers",
                marker=dict(size=5, color=color, line=dict(width=0.5, color="white")),
                name=name,
            ))
        fig_fam.update_layout(
            title=f"{model_choice} — decision regions",
            xaxis_title="Feature 1", yaxis_title="Feature 2",
            height=380, margin=dict(t=50, b=40, l=50, r=20), template="plotly_white",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_fam)
        st.markdown(
            "**Train your eye:** The true boundary is a gentle curve. "
            "**Linear** draws a straight line — it can't capture the curve, but it's stable and interpretable. "
            "**Tree (stump)** cuts the space with one axis-aligned split — simple but rigid. "
            "**KNN (k=3)** follows the data closely, including the noise — watch how the boundary becomes jagged. "
            "**KNN (k=15)** smooths out, approaching a more stable (but less flexible) boundary. "
            "Increase the noise: linear and KNN(k=15) degrade gracefully; KNN(k=3) degrades fastest because it fits noise. "
            "**The lesson:** model choice is about matching the family's flexibility to the complexity of the real pattern in your data."
        )

    tabs = st.tabs([
        "Linear",
        "Tree-Based",
        "Neural Network",
        "Distance-Based",
        "Margin-Based",
        "Probabilistic",
    ])

    # ── Linear ───────────────────────────────────────────────────────────────
    with tabs[0]:
        st.markdown(f"""
The linear family assumes that the response is a weighted sum of the features
plus noise. This seemingly simple assumption is the foundation of the most
interpretable and theoretically well-understood models in
statistics. {cite("ISLR, §3")}
""", unsafe_allow_html=True)

        section("The Linear Model")
        st.latex(r"""
        \hat{y} = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + \cdots + \beta_p x_p = \mathbf{x}^\top \boldsymbol{\beta}
        """)
        st.markdown("""
Each coefficient β_j represents the expected change in the response for a one-unit
increase in feature x_j, *holding all other features constant*. The intercept β₀
is the predicted response when all features are zero. This additive structure is
both the model's greatest strength (every coefficient has a direct interpretation)
and its greatest limitation (it cannot capture interactions or nonlinear effects
without explicit feature engineering).

The coefficients are estimated by minimizing the sum of squared residuals — the
Ordinary Least Squares (OLS) criterion:
""")
        st.latex(r"""
        \hat{\boldsymbol{\beta}}^{\text{OLS}} = \underset{\boldsymbol{\beta}}{\arg\min}
        \sum_{i=1}^{n} (y_i - \mathbf{x}_i^\top \boldsymbol{\beta})^2
        = (\mathbf{X}^\top \mathbf{X})^{-1} \mathbf{X}^\top \mathbf{y}
        """)
        st.markdown("""
The closed-form solution on the right exists when **XᵀX** is invertible — which
requires that no feature is a perfect linear combination of others (no perfect
collinearity) and that there are at least as many observations as coefficients
(n ≥ p + 1 with an intercept).
""")

        section("Regularization: Ridge, LASSO, Elastic Net")
        st.markdown(f"""
When features are correlated, the sample is small, or there are many features,
OLS coefficients become unstable — small changes in the data produce large changes
in β̂. Regularization adds a penalty to the loss function that shrinks coefficients
toward zero, trading a small amount of bias for a large reduction in
variance. {cite("ISLR, §6.2")}
""", unsafe_allow_html=True)
        st.latex(r"""
        \hat{\boldsymbol{\beta}}^{\text{ridge}} = \underset{\boldsymbol{\beta}}{\arg\min}
        \left\{ \|\mathbf{y} - \mathbf{X}\boldsymbol{\beta}\|_2^2 + \lambda \|\boldsymbol{\beta}\|_2^2 \right\}
        """)
        st.markdown("""
**Ridge regression** adds the squared L2 norm of the coefficients. Geometrically,
the constraint region is a sphere: it shrinks all coefficients toward zero but
never exactly to zero. This stabilizes correlated coefficients by pulling them
toward each other. The penalty parameter λ controls the strength: λ = 0 recovers
OLS; as λ → ∞, all coefficients approach zero.
""")
        st.latex(r"""
        \hat{\boldsymbol{\beta}}^{\text{lasso}} = \underset{\boldsymbol{\beta}}{\arg\min}
        \left\{ \|\mathbf{y} - \mathbf{X}\boldsymbol{\beta}\|_2^2 + \lambda \|\boldsymbol{\beta}\|_1 \right\}
        """)
        st.markdown("""
**LASSO** uses the L1 norm (the sum of absolute values ‖β‖₁ = Σ|β_j|) instead of
the L2 norm. The constraint region is now a diamond in coefficient space, and the
corners of a diamond lie on the coordinate axes — where some coefficients are
exactly zero. As the penalty λ increases, the solution moves toward these corners,
zeroing out coefficients one by one. This makes LASSO a simultaneous estimator and
feature selector: it automatically identifies which features to keep and which to
discard.

**Elastic Net** combines both penalties: λ·[r·‖β‖₁ + (1 − r)·‖β‖₂²], where r
controls the mix between L1 (sparsity) and L2 (stability). When r = 1, it reduces to
LASSO; when r = 0, to Ridge. Elastic Net is a common default for real-world data
because it handles correlated features better than pure LASSO — instead of
arbitrarily selecting one from a group of correlated features, it tends to keep
the group together and shrink their coefficients jointly.

**Names in the app:** as in scikit-learn, the penalty strength λ is called *alpha*
for Ridge, Lasso and ElasticNet, and the mix r is *l1_ratio*. For Logistic Regression
the setting is *C*, the inverse of the strength (larger C, weaker penalty).
""")

        section("Logistic Regression")
        st.markdown("""
For binary classification, the linear model is adapted by passing the linear
predictor through the **logistic (sigmoid) function**, which maps any real number
to the interval (0, 1):
""")
        st.latex(r"""
        P(Y = 1 \mid \mathbf{x}) = \sigma(\mathbf{x}^\top \boldsymbol{\beta})
        = \frac{1}{1 + e^{-\mathbf{x}^\top \boldsymbol{\beta}}}
        """)
        st.markdown("""
The sigmoid function σ(z) = 1/(1 + e^(−z)) takes the linear combination
**x**ᵀ**β** (which can range from −∞ to +∞) and squashes it into the interval (0, 1),
producing a valid probability. When **x**ᵀ**β** is large and positive, σ is close to 1;
when large and negative, σ is close to 0; when zero, σ = 0.5.

Coefficients are estimated by maximum likelihood rather than least squares. Each
coefficient β_j represents the change in the *log-odds* of the positive class for
a one-unit increase in x_j. The log-odds (or logit) is:
""")
        st.latex(r"""
        \log \frac{P(Y=1 \mid \mathbf{x})}{1 - P(Y=1 \mid \mathbf{x})} = \mathbf{x}^\top \boldsymbol{\beta}
        """)
        st.markdown(f"""
This shows why logistic regression is "linear" — the log-odds is a linear function
of the features, even though the probability itself is nonlinear. The exponentiated
coefficient exp(β_j) gives the **odds ratio**: the factor by which the odds multiply
for a one-unit increase in x_j. An odds ratio of 1.5 means the odds of the positive
class are 50% higher for each additional unit of x_j. Odds ratios are widely reported
in clinical and epidemiological work, with two cautions. An odds ratio is close to a
risk ratio only when the outcome is rare. And odds ratios from models with different
covariates are not directly comparable: adding a covariate that predicts the outcome
changes the odds ratio even when it is not a confounder (non-collapsibility).
{cite("Greenland et al., 1999")}

**In this app**, the model named **Logistic Regression** is penalized: it uses an L2
penalty with C = 1 by default, so its coefficients are shrunk toward zero and its odds
ratios toward 1. **GLM (logistic)** is the unpenalized maximum-likelihood fit, as R's
`glm` gives. It warns when the predictors separate the classes perfectly, because the
maximum-likelihood coefficients then do not exist.
""", unsafe_allow_html=True)

        section("Generalized Linear Models (GLM) and Huber Regression")
        st.markdown("""
**GLMs** extend linear regression to non-normal response distributions (Poisson for
counts, Gamma for positive continuous data, Binomial for proportions) through a
link function that connects the linear predictor to the expected response. Logistic
regression is a special case (binomial GLM with logit link). The app's **GLM** model
offers two of these families, both unpenalized: ordinary least squares (Gaussian) for
a continuous outcome and logistic (binomial) for a categorical one. It has no Poisson
or Gamma family.

**Huber regression** (listed as **GLM (Huber)**) replaces the squared loss with a
hybrid loss that is quadratic for small residuals and linear for large ones, providing
robustness to outlying outcome values while retaining the interpretability of linear
coefficients (see the Outliers tab of the Data Quality chapter for the loss function).
""")

        section("Assumptions and When Linear Models Fail")
        st.markdown("""
Linear models assume:
1. **Linearity** — the mean of the response is a linear function of the features: each feature's effect is a straight line, and the effects add up.
2. **Independence** — observations are independent of each other.
3. **Homoscedasticity** — the variance of residuals is constant across the range of predictions.
4. **No perfect collinearity** — no feature is a perfect linear combination of others.

For inference (confidence intervals, p-values), an additional assumption is needed:
5. **Normality** — residuals are normally distributed (required for exact finite-sample inference; relaxed asymptotically by the Central Limit Theorem).

When these assumptions are violated, the model may still predict well but
coefficient interpretations and p-values become unreliable.
""")
        app_connection(
            "The linear group on <strong>Train &amp; Compare</strong> holds Ridge Regression, "
            "Lasso Regression and ElasticNet Regression (continuous outcomes), Logistic "
            "Regression (penalized, categorical outcomes), GLM (OLS/Logistic, unpenalized) "
            "and GLM (Huber). The coaching layer recommends regularization when collinearity "
            "or high dimensionality is detected, and suggests Huber when the outcome has "
            "many outliers."
        )

        references([
            "James, G., Witten, D., Hastie, T., & Tibshirani, R. (2021). *An Introduction to Statistical Learning* (2nd ed.), §3, §6.2. Springer.",
            "Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning* (2nd ed.), §3, §4.4. Springer.",
            "Greenland, S., Robins, J.M., & Pearl, J. (1999). Confounding and collapsibility in causal inference. *Statistical Science*, 14(1), 29–46.",
        ])

    # ── Tree-Based ───────────────────────────────────────────────────────────
    with tabs[1]:
        st.markdown(f"""
Tree-based methods partition the feature space into rectangular regions using a
sequence of binary splits, then make predictions within each region. They are
among the most practically useful methods for tabular data: they handle nonlinearity,
interactions, and mixed feature types naturally, with minimal
preprocessing. {cite("ISLR, §8")}
""", unsafe_allow_html=True)

        section("Decision Trees: Recursive Partitioning")
        st.markdown("""
A decision tree grows by repeatedly finding the feature and split point that best
separates the data. At each internal node, the algorithm asks "is feature x_j ≤ t?"
and sends observations left or right based on the answer. The process continues
until a stopping criterion is met (maximum depth, minimum leaf size, etc.).

For regression, "best separates" means minimizing the sum of squared residuals within
each resulting region. For classification, it means maximizing the purity of each
node, typically measured by the **Gini impurity**:
""")
        st.latex(r"""
        G = \sum_{k=1}^{K} \hat{p}_k (1 - \hat{p}_k)
        """)
        st.markdown("""
Here *p̂_k* is the proportion of observations in the node that belong to class *k*.
Gini impurity is zero when a node is perfectly pure (all one class) and maximized
when classes are evenly split. The split that produces the largest decrease in
impurity is chosen. An alternative is **entropy** (also called information gain),
which uses −Σ p̂_k log(p̂_k) instead — the two rarely disagree in practice.
""")

        section("Why Trees Don't Need Preprocessing")
        st.markdown("""
Trees have a remarkable property: they are **invariant to monotone transformations**
of the features. Whether a feature is measured in inches or centimeters, raw or
log-transformed, the splits will occur at equivalent points. This is because splits
are determined by rank order, not magnitude.

This means:
- **Scaling is irrelevant** — trees don't use distances between feature values.
- **Skewness doesn't matter** — the split is the same whether the feature is normal or heavily skewed.
- **Outliers in a feature have minimal effect** — an extreme value just ends up in its own leaf or a small group. (An extreme *outcome* value still pulls the mean of its leaf.)
- **Mixed feature types** — in principle a tree can split a categorical feature by group membership. In this app every model, trees included, receives the encoded columns from Preprocess (one-hot by default).
""")

        section("Random Forest: Bagging + Feature Randomization")
        st.markdown(f"""
A single decision tree is a high-variance estimator: small changes in the data
can produce very different trees. **Random Forest** reduces this variance through
two mechanisms: {cite("Breiman, 2001")}

1. **Bagging (bootstrap aggregating):** Train many trees, each on a different
   bootstrap sample (random sample with replacement) of the data. Average their
   predictions. Averaging many noisy trees lowers the variance; how much depends on
   how correlated the trees are.

2. **Feature randomization:** At each split, only a random subset of features is
   considered. This *decorrelates* the trees — without it, every tree would make the
   same first split on the strongest feature, and the trees would be too similar for
   averaging to help. The classic defaults, used by R's randomForest, are √p features
   for classification and p/3 for regression. scikit-learn, which this app uses,
   takes √p for classification but all p for regression by default, so for a
   continuous outcome the app's Random Forest differs from tree to tree only through
   the bootstrap samples.
""", unsafe_allow_html=True)

        section("Gradient Boosting: Sequential Error Correction")
        st.markdown(f"""
While Random Forest builds trees *in parallel* and averages them, gradient boosting
builds trees *sequentially*, each correcting the errors of the ensemble so far.
{cite("Friedman, 2001")}

At each step, the algorithm:
1. Computes the **residuals** (errors) of the current ensemble.
2. Fits a new (typically shallow) tree to these residuals.
3. Adds the new tree to the ensemble, scaled by a learning rate η.
""", unsafe_allow_html=True)
        st.latex(r"""
        F_m(\mathbf{x}) = F_{m-1}(\mathbf{x}) + \eta \cdot h_m(\mathbf{x})
        """)
        st.markdown("""
Reading this equation: *F_{m-1}*(**x**) is the current prediction from the ensemble
of the first *m − 1* trees. The new tree *h_m*(**x**) is fit to the *residuals*
(errors) of *F_{m-1}* — it specifically targets what the ensemble is getting wrong.
Adding η · *h_m*(**x**) corrects a fraction of the remaining error. The learning
rate *η* (typically 0.01–0.3) controls the fraction: smaller η means the correction
is more cautious, which requires more trees but generally produces better results
because the ensemble avoids over-correcting to any single tree's biases.

**Histogram Gradient Boosting** discretizes continuous features into 256 bins
before training, dramatically speeding up split finding while producing virtually
identical results. Scikit-learn's HistGradientBoosting, XGBoost (with
`tree_method='hist'`), and LightGBM all use this approach.

**XGBoost** extends the standard gradient boosting objective with explicit L1
(*reg_alpha*) and L2 (*reg_lambda*) penalties on leaf weights, column subsampling
(*colsample_bytree*), and row subsampling (*subsample*). These regularization
knobs make it less prone to overfitting on noisy tabular data and are a large
part of why it dominated Kaggle competitions through the late 2010s.

**LightGBM** replaces the conventional *level-wise* (breadth-first) tree growth
strategy with *leaf-wise* (best-first) growth: at each step it splits the leaf
with the largest loss reduction, regardless of depth. This produces deeper,
more asymmetric trees that often converge faster than XGBoost on the same number
of iterations. LightGBM also introduces:

- **GOSS (Gradient-based One-Side Sampling):** retains instances with large
  gradients (where the model is most wrong) and randomly samples instances with
  small gradients, reducing data volume without discarding the most informative
  examples.
- **EFB (Exclusive Feature Bundling):** bundles mutually exclusive sparse
  features (features that rarely take non-zero values simultaneously) into a
  single feature, cutting the effective feature count and speeding up split
  finding.

Both XGBoost and LightGBM handle missing values natively (learning which
branch to send NaN observations down) and support early stopping when a
validation set is provided.
""")

        section("Feature Importance in Trees")
        st.markdown("""
Trees provide two kinds of feature importance:

**Impurity-based importance** (also called Gini importance) sums the total reduction
in impurity across all splits that use a given feature. It is fast to compute but
biased toward high-cardinality features and features with many possible split points.

**Permutation importance** randomly shuffles a feature's values across observations
and measures how much the model's performance degrades. It is slower, and it measures
importance for prediction rather than for node purity. It has its own weakness:
correlated features share importance (see the SHAP & Feature Importance tab of the
Evaluation chapter).
""")

        app_connection(
            "The app offers Random Forest, Extra Trees, Histogram Gradient Boosting, "
            "XGBoost, and LightGBM in both regression and classification variants. "
            "None of these models needs feature scaling, and scaling does not change their "
            "predictions, so Smart Defaults on the Preprocess page leave them unscaled. "
            "Categorical features are still one-hot encoded for every model. TreeSHAP is used for explainability "
            "(fast exact Shapley values for tree models), and permutation importance is shown "
            "rather than Gini importance."
        )

        references([
            "James, G., Witten, D., Hastie, T., & Tibshirani, R. (2021). *An Introduction to Statistical Learning* (2nd ed.), §8. Springer.",
            "Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32.",
            "Friedman, J.H. (2001). Greedy function approximation: A gradient boosting machine. *The Annals of Statistics*, 29(5), 1189–1232.",
        ])

    # ── Neural Network ───────────────────────────────────────────────────────
    with tabs[2]:
        st.markdown(f"""
The app includes a multi-layer perceptron (MLP) — a feedforward neural network with
one or more hidden layers. Neural networks are the most flexible model family
in the app, capable of learning arbitrary nonlinear functions — but this flexibility
comes at the cost of interpretability and data requirements. {cite("ISLR, §10")}
""", unsafe_allow_html=True)

        section("Architecture: Layers, Neurons, Activations")
        st.markdown("""
An MLP consists of an input layer (one neuron per feature), one or more hidden
layers, and an output layer. Each neuron in a hidden layer computes a weighted
sum of its inputs, adds a bias term, and passes the result through a nonlinear
**activation function**:
""")
        st.latex(r"""
        h_j = \sigma\!\left(\sum_{i=1}^{p} w_{ij} \, x_i + b_j\right)
        """)
        st.markdown("""
Here *w_ij* are the weights connecting input *i* to hidden neuron *j*, *b_j* is the
bias, and *σ* is the activation function. The activation introduces nonlinearity —
without it, stacking multiple layers would still produce a linear model (a
composition of linear functions is linear). Common activations include:

- **ReLU** (Rectified Linear Unit): max(0, z). Simple, fast, and avoids the vanishing
  gradient problem. The default in most modern networks.
- **Sigmoid**: 1/(1 + e^(−z)). Maps to (0, 1); used in the output layer for
  binary classification. Can cause vanishing gradients in deep networks.
- **Tanh**: (e^z − e^(−z))/(e^z + e^(−z)). Maps to (−1, 1); centered at zero,
  which can help training dynamics.
""")

        section("The Universal Approximation Theorem")
        st.markdown(f"""
A neural network with a single hidden layer containing enough neurons can approximate
any continuous function on a compact set to arbitrary accuracy. This is the
**universal approximation theorem**. {cite("Hornik et al., 1989")}

This sounds powerful, but the theorem says nothing about *how many* neurons are
needed, *how much data* is required to learn the approximation, or whether gradient
descent will find the right weights. In practice, the binding constraint for
tabular data is almost always sample size: with n = 500, the network has enough
capacity to memorize the training set, but not enough data to learn the true
underlying function.
""", unsafe_allow_html=True)

        section("Training: Backpropagation and Gradient Descent")
        st.markdown("""
The weights are learned by minimizing a loss function (squared error for regression,
cross-entropy for classification) using **gradient descent**: compute the gradient
of the loss with respect to each weight, then update the weights in the direction
that decreases the loss.

**Backpropagation** is the algorithm that efficiently computes these gradients by
applying the chain rule layer by layer, from the output back to the input. Each
training iteration:

1. **Forward pass:** compute predictions by passing inputs through all layers.
2. **Loss computation:** compare predictions to true labels.
3. **Backward pass:** compute gradients of the loss with respect to every weight.
4. **Weight update:** adjust weights by −η · gradient (where η is the learning rate).

**Why scaling matters for neural networks:** If features have very different scales,
the loss landscape becomes elongated — gradient descent oscillates in the steep
(large-scale) direction while making slow progress in the flat (small-scale)
direction. Standardizing features to zero mean and unit variance makes the landscape
more spherical and training much faster.
""")

        section("Overfitting and Regularization")
        st.markdown("""
Neural networks have many more parameters than linear models, making overfitting a
serious concern — especially on the small-to-medium datasets typical in research.
The app applies several regularization techniques:

- **Dropout:** During training, randomly zero out a fraction of neurons in each layer.
  This prevents co-adaptation (neurons that rely on each other rather than
  individually contributing signal).
- **Weight decay (L2 regularization):** Add ‖w‖² to the loss, penalizing large weights.
- **Early stopping:** Monitor validation loss during training and stop when it begins
  to increase, indicating the model is starting to memorize training noise.
""")
        takeaway(
            "On typical tabular data, well-tuned tree ensembles such as gradient boosting "
            "usually match or beat neural networks, even with around 10,000 rows "
            "(Grinsztajn et al., 2022). With a few hundred rows, a network is rarely the "
            "right first choice."
        )

        app_connection(
            "The app trains a PyTorch MLP with configurable hidden layers, layer width, "
            "activation (ReLU by default), dropout, learning rate, weight decay and epochs. "
            "It shows training curves (loss over epochs) and stops early when the validation "
            "loss has not improved for 30 epochs (the default patience). It is not "
            "cross-validated: it runs its own validation loop, so when cross-validation is on, "
            "its validity checks on Train &amp; Compare read 'not computed'. SHAP values are computed using the kernel "
            "method, which is model-agnostic but slower than the linear or tree-specific SHAP methods."
        )

        references([
            "James, G., Witten, D., Hastie, T., & Tibshirani, R. (2021). *An Introduction to Statistical Learning* (2nd ed.), §10. Springer.",
            "Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). Why do tree-based models still outperform deep learning on typical tabular data? *Advances in Neural Information Processing Systems*, 35 (Datasets and Benchmarks Track).",
            "Hornik, K., Stinchcombe, M., & White, H. (1989). Multilayer feedforward networks are universal approximators. *Neural Networks*, 2(5), 359–366.",
            "Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*, Ch. 6–8. MIT Press.",
        ])

    # ── Distance-Based ───────────────────────────────────────────────────────
    with tabs[3]:
        st.markdown(f"""
Distance-based methods make predictions based on the *similarity* between a new
observation and the training data. The core assumption is that similar inputs
produce similar outputs — a form of the smoothness
assumption. {cite("ISLR, §2.2.3")}
""", unsafe_allow_html=True)

        section("k-Nearest Neighbors (KNN)")
        st.markdown("""
KNN is the simplest non-parametric method. To predict for a new observation **x**:

1. Compute the distance from **x** to every training observation.
2. Find the *k* nearest neighbors.
3. For regression: average their responses. For classification: take a majority vote.

There is no training phase — the algorithm stores the entire training set and does
all its work at prediction time (a "lazy learner"). The main hyperparameter is *k*
(the app also lets you weight neighbors by their distance), and *k* controls the
bias-variance tradeoff:
""")
        st.latex(r"""
        \hat{y}(\mathbf{x}) = \frac{1}{k} \sum_{i \in \mathcal{N}_k(\mathbf{x})} y_i
        """)
        st.markdown("""
Here 𝒩_k(**x**) is the set of *k* indices of training observations closest to **x**.

- **Small k (e.g., k = 1):** The decision boundary is highly flexible, conforming
  to every local variation in the data. Low bias, high variance. Prone to overfitting.
- **Large k (e.g., k = n):** The prediction is the global average — a horizontal line.
  High bias, very low variance. Underfits completely.
""")

        with st.expander("🧮 Interactive: The bias-variance tradeoff — watch underfitting become overfitting"):
            bv_k = st.slider(
                "Number of neighbors (k)",
                min_value=1, max_value=50, value=5, step=1,
                key="theory_bv_k",
                help="k = 1 memorizes noise; k = n predicts the global mean. Find the sweet spot.",
            )
            rng_bv = np.random.default_rng(31)
            n_bv = 80
            x_bv = rng_bv.uniform(0, 6, n_bv)
            # True function: a smooth curve
            y_true_bv = np.sin(x_bv) * 2 + 0.3 * x_bv
            y_bv = y_true_bv + rng_bv.normal(0, 0.8, n_bv)

            # KNN predictions on a grid
            x_grid = np.linspace(0, 6, 200)
            y_knn = np.zeros_like(x_grid)
            for gi, xg in enumerate(x_grid):
                dists = np.abs(x_bv - xg)
                nn_idx = np.argsort(dists)[:bv_k]
                y_knn[gi] = np.mean(y_bv[nn_idx])

            # True function on grid
            y_true_grid = np.sin(x_grid) * 2 + 0.3 * x_grid

            # Compute train error and a rough proxy for test error
            y_train_pred = np.zeros(n_bv)
            for ti in range(n_bv):
                dists_t = np.abs(x_bv - x_bv[ti])
                nn_idx_t = np.argsort(dists_t)[:bv_k]
                y_train_pred[ti] = np.mean(y_bv[nn_idx_t])
            train_mse = np.mean((y_bv - y_train_pred) ** 2)
            truth_mse = np.mean((y_knn - y_true_grid) ** 2)

            fig_bv = go.Figure()
            fig_bv.add_trace(go.Scatter(x=x_bv, y=y_bv, mode="markers",
                marker=dict(size=5, color="rgba(99, 102, 241, 0.5)"),
                name="Training data"))
            fig_bv.add_trace(go.Scatter(x=x_grid, y=y_true_grid, mode="lines",
                line=dict(color="#16a34a", width=2, dash="dash"),
                name="True function"))
            fig_bv.add_trace(go.Scatter(x=x_grid, y=y_knn, mode="lines",
                line=dict(color="#dc2626", width=2),
                name=f"KNN fit (k={bv_k})"))
            fig_bv.update_layout(
                title=f"k = {bv_k} — Train MSE: {train_mse:.3f}, Deviation from truth: {truth_mse:.3f}",
                xaxis_title="x", yaxis_title="y", height=340,
                margin=dict(t=50, b=40, l=50, r=20), template="plotly_white",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_bv)
            st.markdown(
                "**Train your eye:** At k = 1, the red line jumps through every data point — it memorizes the noise (overfitting). "
                "The train MSE is nearly zero, but the line deviates wildly from the green truth. "
                "At k = 50, the red line flattens — it misses the curve entirely (underfitting). "
                "Somewhere around k = 5–15, the red line tracks the green curve without chasing noise. "
                "**This is the bias-variance tradeoff:** too flexible and you fit noise; too rigid and you miss signal. "
                "Every model in this app has an equivalent knob — tree depth, regularization strength, number of hidden neurons."
            )

        section("Why Distance Metrics Matter")
        st.markdown("""
KNN uses Euclidean distance by default:
""")
        st.latex(r"""
        d(\mathbf{x}, \mathbf{x}') = \sqrt{\sum_{j=1}^{p} (x_j - x_j')^2}
        """)
        st.markdown("""
This formula treats all features equally: a difference of 1 unit in feature A
contributes the same as a difference of 1 unit in feature B. If feature A ranges
from 0 to 1 and feature B ranges from 0 to 10,000, feature B will completely
dominate the distance calculation and feature A will be effectively ignored.

This is why **feature scaling is critical** for KNN. Standardizing all features to
zero mean and unit variance puts them on an equal footing in the distance
calculation. In an unpenalized linear model, scaling changes the coefficients' units
but not the predictions. In KNN it changes which neighbors are selected — and
therefore the predictions themselves. (It also changes the predictions of penalized
linear models, which is why Ridge and LASSO are fitted on standardized features.)
""")

        section("The Curse of Dimensionality (Revisited)")
        st.markdown("""
KNN suffers badly from the curse of dimensionality (see the Sample Size tab of the
Data Quality chapter). In high dimensions, all points become approximately
equidistant, so the concept of "nearest neighbor" loses meaning. The practical limit
depends on the data: KNN struggles more as p grows, unless the data lie close to a
low-dimensional surface.
""")

        app_connection(
            "The app offers KNN for both regression and classification. Smart Defaults give "
            "KNN standard scaling, and the coaching layer warns when the feature space is "
            "high-dimensional. SHAP values use the kernel method."
        )

        references([
            "James, G., Witten, D., Hastie, T., & Tibshirani, R. (2021). *An Introduction to Statistical Learning* (2nd ed.), §2.2.3. Springer.",
            "Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning* (2nd ed.), §13.3. Springer.",
        ])

    # ── Margin-Based ─────────────────────────────────────────────────────────
    with tabs[4]:
        st.markdown(f"""
Support Vector Machines (SVMs) find the decision boundary that maximizes the
*margin* — the distance between the boundary and the closest data points from
each class. A wide margin acts as a form of regularization, which often helps SVMs
generalize, including when there are many features. {cite("ISLR, §9")}
""", unsafe_allow_html=True)

        section("The Maximum Margin Classifier")
        st.markdown("""
For a binary classification problem where the classes are linearly separable,
infinitely many hyperplanes could separate them. The SVM chooses the one with the
largest margin:
""")
        st.latex(r"""
        \underset{\mathbf{w}, b}{\max} \; \frac{2}{\|\mathbf{w}\|} \quad
        \text{subject to} \quad y_i(\mathbf{w}^\top \mathbf{x}_i + b) \geq 1 \;\; \forall \, i
        """)
        st.markdown("""
The vector **w** defines the direction perpendicular to the separating hyperplane,
and *b* is the offset. The constraint y_i(**w**ᵀ**x**_i + b) ≥ 1 ensures that
every observation is on the correct side of the margin — *y_i* is +1 or −1
(the class label), so the product is positive when the prediction and label agree.
The margin width is 2/‖**w**‖ — maximizing it means finding the **w** with the
smallest norm that still correctly classifies all points.

The observations that lie exactly on the margin boundaries (**w**ᵀ**x** + b = ±1)
are the **support vectors** — they alone determine the decision boundary. Every other
training point could be moved or removed without changing the model, as long as it
stays outside the margin.

For data that is *not* linearly separable, the **soft margin** formulation allows
some violations by introducing slack variables ξ_i and a penalty parameter *C*
that controls the tradeoff: large *C* penalizes violations harshly (narrow margin,
few misclassifications); small *C* tolerates more violations (wider margin,
more misclassifications).
""")

        section("The Kernel Trick")
        st.markdown("""
The real power of SVMs comes from the **kernel trick**: implicitly mapping the
data into a higher-dimensional space where a linear boundary may succeed, *without
ever computing the coordinates in that space*. This works because the SVM
optimization depends only on inner products ⟨**x**_i, **x**_j⟩ between data
points, and a kernel function K(**x**_i, **x**_j) computes the inner product
in the higher-dimensional space directly.
""")
        st.latex(r"""
        K(\mathbf{x}, \mathbf{x}') = \exp\!\left(-\gamma \|\mathbf{x} - \mathbf{x}'\|^2\right)
        \quad \text{(RBF kernel)}
        """)
        st.markdown("""
The RBF (Radial Basis Function) kernel computes a similarity score between two
observations **x** and **x'** based on the squared Euclidean distance between them
(‖**x** − **x'**‖²). When two points are close (small distance), the kernel value
is near 1 (high similarity); when far apart (large distance), it decays toward 0.
The parameter γ controls how quickly this decay happens: large γ means the kernel
is narrow and each training point has only local influence (low bias, high variance);
small γ means the kernel is wide and each point influences a broad region
(high bias, low variance).

**Why scaling matters for SVMs:** The kernel computes distances between data points.
Just like KNN, unscaled features with large ranges will dominate the distance
calculation, making the kernel effectively ignore small-range features.
""")

        section("SVMs for Regression (SVR)")
        st.markdown("""
Support Vector Regression adapts the margin idea to regression by defining an
ε-insensitive tube around the regression line. Points inside the tube contribute
zero loss; points outside contribute linearly proportional to their distance from
the tube boundary. This produces a model that ignores small residuals and focuses
on fitting the overall trend — a form of built-in robustness to noise.
""")

        app_connection(
            "The app offers SVM (SVC) for classification and SVR for regression. The "
            "coaching layer recommends standard scaling for SVM pipelines, since the "
            "RBF kernel is distance-based. SHAP uses the kernel method for SVMs."
        )

        references([
            "James, G., Witten, D., Hastie, T., & Tibshirani, R. (2021). *An Introduction to Statistical Learning* (2nd ed.), §9. Springer.",
            "Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning* (2nd ed.), §12. Springer.",
        ])

    # ── Probabilistic ────────────────────────────────────────────────────────
    with tabs[5]:
        st.markdown(f"""
Probabilistic models take a generative approach: they model the joint distribution
of features and class labels, then use Bayes' theorem to compute the posterior
probability of each class given the observed features. {cite("ISLR, §4.4")}
""", unsafe_allow_html=True)

        section("Naive Bayes")
        st.markdown("""
Naive Bayes applies Bayes' theorem with a strong simplifying assumption: all
features are **conditionally independent** given the class label.
""")
        st.latex(r"""
        P(Y = k \mid \mathbf{x}) \propto P(Y = k) \prod_{j=1}^{p} P(x_j \mid Y = k)
        """)
        st.markdown("""
The right-hand side has two components: the **prior** P(Y = k) (how common class *k*
is in the training data) and the **likelihood** — the product of individual feature
probabilities given the class. The "naive" assumption is that the features contribute
independently — knowing the value of x₁ tells you nothing about x₂, given the
class label.

This assumption is almost always violated in practice (features *are* correlated),
yet Naive Bayes often performs surprisingly well for classification. The reason:
classification only requires getting the *ranking* of posterior probabilities right
(which class has the highest probability), not the probabilities themselves. Even
when the probability estimates are poorly calibrated, the ranking can be correct.

**Gaussian Naive Bayes** (the variant in the app) assumes each feature follows a
normal distribution within each class, parameterized by the class-conditional
mean and variance. This is appropriate for continuous features but can struggle
when the true feature distributions are highly non-normal.
""")

        section("Linear Discriminant Analysis (LDA)")
        st.markdown("""
LDA also uses Bayes' theorem but makes a different assumption: the feature
distribution within each class is **multivariate normal** with a **shared
covariance matrix** across all classes.
""")
        st.latex(r"""
        P(\mathbf{x} \mid Y = k) = \frac{1}{(2\pi)^{p/2}|\boldsymbol{\Sigma}|^{1/2}}
        \exp\!\left(-\frac{1}{2}(\mathbf{x} - \boldsymbol{\mu}_k)^\top \boldsymbol{\Sigma}^{-1}
        (\mathbf{x} - \boldsymbol{\mu}_k)\right)
        """)
        st.markdown("""
This is the multivariate normal (Gaussian) density function. The term
(**x** − **μ_k**) measures how far observation **x** is from the center of class *k*.
The covariance matrix **Σ** describes the shape and spread of the class distribution —
it accounts for both the variance of each feature and the correlations between
features. The expression (**x** − **μ_k**)ᵀ**Σ**⁻¹(**x** − **μ_k**) is the
**Mahalanobis distance**: a distance metric that accounts for correlations and
scales, measuring how "unusual" **x** is relative to class *k*'s distribution.

The key consequence of assuming all classes share the *same* **Σ** is that the
decision boundaries between classes are *linear* (hyperplanes) — hence the name
"Linear" Discriminant Analysis. Each class has its own center (mean vector), but
the spread and orientation of the distribution around each center is the same.

LDA is closely related to logistic regression: both produce linear decision
boundaries for classification. The difference is philosophical — LDA is generative
(models the class distributions) while logistic regression is discriminative
(models the boundary directly). In practice, logistic regression is more robust
because it makes fewer distributional assumptions.
""")

        section("When to Use Probabilistic Models")
        st.markdown("""
Probabilistic models excel in specific situations:

- **Very small samples** — Naive Bayes has very few parameters to estimate
  (just means and variances per class), so it can work with remarkably little data.
- **Many classes** — Naive Bayes scales gracefully to multi-class problems.
- **Baseline comparison** — They provide a fast baseline against which to measure
  more complex models. Naive Bayes probabilities are often poorly calibrated, pushed
  toward 0 and 1, so check calibration before reading them as risks.
- **Text-like data** — Naive Bayes is the classical baseline for document classification.

They struggle when:
- Features are highly correlated (violates the Naive Bayes independence assumption).
- The Gaussian assumption is badly wrong (highly skewed or multimodal features).
- The shared covariance assumption fails (LDA produces poor boundaries when
  class distributions have different shapes).
""")

        app_connection(
            "The app offers Gaussian Naive Bayes and LDA. The coaching layer warns "
            "when features show strong non-normality (which violates both models' "
            "assumptions) and recommends these models primarily as baselines or for "
            "very small samples where more complex models would overfit. SHAP is not "
            "available for Gaussian Naive Bayes; LDA uses the linear SHAP method."
        )

        references([
            "James, G., Witten, D., Hastie, T., & Tibshirani, R. (2021). *An Introduction to Statistical Learning* (2nd ed.), §4.4, §4.5. Springer.",
            "Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning* (2nd ed.), §4.3. Springer.",
        ])


# ══════════════════════════════════════════════════════════════════════════════
# Chapter 4: Preprocessing Theory
# ══════════════════════════════════════════════════════════════════════════════

def render_preprocessing():
    intro(
        "Preprocessing is where theory meets practice. The choices you make here — "
        "how to scale, impute, and encode — are not neutral. Each decision carries "
        "assumptions that align with some models and conflict with others. This is why "
        "Tabular ML Lab builds <strong>per-model pipelines</strong>: the preprocessing "
        "that serves a Ridge regression well can actively harm a Random Forest."
    )

    tabs = st.tabs([
        "Per-Model Pipelines",
        "Scaling Methods",
        "Imputation Strategies",
        "Train-Test Splitting",
    ])

    # ── Per-Model Pipelines ──────────────────────────────────────────────────
    with tabs[0]:
        st.markdown("""
Many workflows apply one preprocessing pipeline to every model. That is a
compromise, because different model families have different mathematical
requirements. Consider a simple example: standardizing features to zero mean and
unit variance.
""")
        st.markdown("""
- For **Ridge regression**, scaling is essential. Without it, the penalty treats
  coefficients unequally — features measured in large units have small coefficients
  that receive less regularization, and vice versa. The model's performance depends
  on an arbitrary choice of units.
- For **Random Forest**, scaling is pointless. Trees split on thresholds, and
  the splits are the same whether a feature ranges from 0 to 1 or 0 to 10,000.
  Scaling adds computational cost without any benefit.
- For **KNN**, scaling is critical. Distances are computed in feature space, and
  features with large ranges dominate the distance calculation. Without scaling,
  KNN effectively ignores small-range features.

A single pipeline that scales everything penalizes trees (unnecessary computation)
or doesn't scale, penalizing linear and distance models (degraded performance). The
correct approach is per-model pipelines.
""")

        section("How the App Builds Pipelines")
        st.markdown("""
For each selected model, the app constructs an independent scikit-learn `Pipeline`.
Numeric columns go through these steps, in order:

1. **Unit harmonization and plausibility filtering** (optional) — convert recognized
   columns to the units their limits are written in, and blank values outside the
   hard limits.
2. **Imputation** — fill missing values, optionally adding missing-value indicators.
3. **Power transform** (optional) — log(1 + x) or Yeo-Johnson.
4. **Outlier capping** (optional) — percentile clipping or MAD capping.
5. **Scaling** — standard, robust, min-max or none.

Categorical columns have their own branch: imputation (the most frequent level, or a
"missing" level), then encoding (one-hot, target or ordinal). After both branches come
the optional cluster-distance features and PCA, and then the model itself.

Every step is **fit** on the training rows only — and refit inside every
cross-validation fold — then **applied** (without re-fitting) to the rows being scored.
This prevents data leakage: the test set never influences the imputation values,
scaling parameters, or encoding mappings.
""")

        app_connection(
            "The <strong>Preprocess</strong> page has two configuration modes: "
            "<strong>Smart Defaults</strong> (recommended), which sets each model's pipeline "
            "from the EDA findings, and <strong>Advanced</strong> (full control), which gives "
            "each model its own configuration tab. The transforms that replace a measured "
            "variable (power and log transforms, PCA, cluster features) are off unless you "
            "choose them, and each says at its control what it does to the model's "
            "explanation."
        )

    # ── Scaling Methods ──────────────────────────────────────────────────────
    with tabs[1]:
        st.markdown("""
Scaling transforms features to a common range or distribution. The choice of method
depends on the data's characteristics and the model's requirements.
""")

        section("Standard Scaling (Z-score)")
        st.latex(r"""
        z = \frac{x - \bar{x}}{s}
        """)
        st.markdown("""
Subtracts the mean and divides by the standard deviation, both computed on the
training rows, producing features with zero mean and unit variance. (scikit-learn
divides by n rather than n − 1 here, which makes no practical difference.) This is
the default for linear models and neural networks. It does not require the feature
to be normal, but heavy tails and extreme outliers pull the mean and standard
deviation, so the "standardized" values can still have an uneven spread.
""")

        section("Robust Scaling")
        st.latex(r"""
        z = \frac{x - \text{median}}{Q_3 - Q_1}
        """)
        st.markdown("""
Uses the median and interquartile range (IQR) instead of the mean and standard
deviation. Because the median and IQR are based on percentiles rather than moments,
they are barely influenced by outliers. If your data has outliers that you want to
keep (not clip), robust scaling prevents them from distorting the scale for all
other observations.
""")

        section("Min-Max Scaling")
        st.latex(r"""
        z = \frac{x - x_{\min}}{x_{\max} - x_{\min}}
        """)
        st.markdown("""
Maps features to the range [0, 1]. This is useful when you need bounded inputs
(e.g., for certain neural network architectures) or when the original range is
meaningful and you want to preserve it. The downside: a single outlier can compress
all other values into a tiny portion of the [0, 1] range.
""")

        section("When Scaling Helps vs. Hurts")
        st.markdown("""
| Model Family | Needs Scaling? | Why |
|:---|:---|:---|
| Linear, penalized (Ridge, Lasso, ElasticNet, Logistic Regression) | **Yes** | The penalty must treat coefficients equally |
| Linear, unpenalized (GLM; GLM (Huber) at its default alpha of 0) | **No** | Scaling changes the coefficients' units, not the predictions |
| Neural Network | **Yes** | Gradient descent converges much faster with scaled inputs |
| Distance-based (KNN) | **Yes** | Distances dominated by large-range features |
| Margin-based (SVM) | **Yes** | Kernel computation is distance-based |
| Tree-based | **No** | Splits based on rank order, not magnitude |
| Probabilistic | **No** | LDA and Gaussian NB adapt to each feature's spread, so rescaling a feature does not change their predictions |
""")

        section("Outlier Treatment in Preprocessing")
        st.markdown("""
Beyond scaling, the preprocessing pipeline can explicitly treat outliers through
clipping — capping extreme values at a threshold rather than removing observations.

**Percentile clipping** caps values at a specified percentile (e.g., the 1st and
99th percentiles). Values below the 1st percentile are set to the 1st percentile
value; values above the 99th are capped similarly. This preserves the observation
while limiting the outlier's magnitude.

**MAD capping** caps values more than k robust standard deviations from the median
(k = 3.5 by default; one robust standard deviation is 1.4826 × the median absolute
deviation, MAD). A column whose MAD is zero, such as a mostly-zero count, is left
uncapped. Both cut points are learned on the training rows.

Robust scaling and capping do different things. Robust scaling is a change of units:
it stops an outlier from distorting the scale used for every other value, which
matters for penalties and distances. In a linear model, though, the outlying point
keeps exactly the same leverage and influence after any rescaling. Only capping, a
robust loss (Huber) or a transform changes how hard one extreme value can pull the fit.
For neural networks, capping also limits the input range explicitly, preventing
extreme activations.
""")

        section("Transforms and What a Coefficient Means")
        st.markdown("""
A power or log transform, PCA, or cluster-based (K-means) features change what the
model's inputs are. After a log transform a coefficient describes the log of the
variable; after PCA, coefficients and importances describe components, not the
variables you measured; cluster features add distances to cluster centers beside
your predictors. The Preprocess page leaves all of these off unless you choose them,
and says this at each control when you turn one on.

Whether a transform helps accuracy is a separate question, and the data answer it:
compare the models with and without it on cross-validation. Earlier versions had an
"Interpretability preference" whose only effect was to switch these transforms off;
it was removed because choosing a transform already decides it.
""")

        app_connection(
            "Smart Defaults give standard scaling to every model that needs it: the penalized "
            "linear models, LDA, KNN, SVM and the neural network. Tree models get no scaling. "
            "The GLM, GLM (Huber) and Naive Bayes get robust scaling when the EDA found "
            "outliers and standard scaling otherwise; for these models scaling changes no "
            "predictions, but it sets the units of the GLM's coefficients: per standard "
            "deviation under standard scaling, per interquartile range under robust scaling. "
            "You can override any setting under Advanced."
        )

        references([
            "Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning* (2nd ed.), §3.4. Springer.",
        ])

    # ── Imputation Strategies ────────────────────────────────────────────────
    with tabs[2]:
        st.markdown("""
This tab complements the Missing Data tab of the Data Quality chapter (which covers the
*theory* of missing data mechanisms) with the practical details of each imputation
method available in the preprocessing pipeline: median, mean, iterative and constant.
""")

        section("Mean / Median Imputation")
        st.markdown("""
Replace each missing value with the mean (or median) of the observed values for that
feature, learned on the training rows. This is the fastest option and is appropriate
as a baseline or when missingness is rare (< 5%).

**Mean** imputation preserves the sample mean but underestimates the variance.
**Median** imputation is more robust to skewed features and outliers, since the
median is not pulled by extreme values. For heavily skewed features, median is
almost always preferable. Either way, one value fills every gap, so the column's
variance is understated and its associations with other variables are weakened.
""")

        section("Constant Fill")
        st.markdown("""
Fill every gap with one fixed value: 0 for a numeric feature, and a "missing" level
for a categorical one. This claims that a blank *means* that value. It is defensible
only when missingness is structural — a question skipped because it did not apply.
Otherwise it distorts the distribution more than the median does. (This app does not
offer KNN imputation.)
""")

        section("Iterative Imputation (MICE)")
        st.markdown("""
As described in the Missing Data tab of the Data Quality chapter, iterative imputation
models each feature with missing values as a function of the other features. This app
uses scikit-learn's IterativeImputer, with up to 10 rounds. It is fit on the training
rows, and the regression models it learns are then applied to fill gaps in the rows
being scored.

It keeps the relationships between variables better than a single-value fill, but it
produces one completed dataset, not several. The filled values are then treated as if
they had been measured, so standard errors computed afterwards are too small. It is
also the slowest option.
""")

        section("Missing Indicators")
        st.markdown(f"""
In addition to imputing the missing values, the pipeline can create binary
**missing indicator** columns — one per feature with missingness. These take value
1 when the original value was missing and 0 otherwise.

Why? If the *fact that a value is missing* carries information (e.g., a patient
didn't get a test because the doctor judged it unnecessary), the missing indicator
captures that signal. The model can then learn that "missingness in feature X is
predictive of outcome Y" — information that imputation alone would destroy. That
helps prediction. If you want to estimate associations instead, the indicator method
can bias the other coefficients, and multiple imputation is the safer choice.
{cite("Groenwold et al., 2012")}
""", unsafe_allow_html=True)

        app_connection(
            "The <strong>Preprocess</strong> page offers median, mean, iterative (MICE) and "
            "constant imputation, set per model. Missing indicators can be added alongside "
            "any of them. Smart Defaults use median imputation, with missing indicators when "
            "the EDA found missing values."
        )

        references([
            "van Buuren, S. (2018). *Flexible Imputation of Missing Data* (2nd ed.). CRC Press.",
            "Groenwold, R.H.H., White, I.R., Donders, A.R.T., Carpenter, J.R., Altman, D.G., & Moons, K.G.M. (2012). Missing covariate data in clinical research: When and when not to use the missing-indicator method for analysis. *CMAJ*, 184(11), 1265–1269.",
        ])

    # ── Train-Test Splitting ─────────────────────────────────────────────────
    with tabs[3]:
        st.markdown(f"""
Splitting the data into training and test sets is the most fundamental step in
model evaluation. It simulates the real-world scenario: the model learns from
one set of data and is evaluated on data it has never seen. {cite("ISLR, §5")}
""", unsafe_allow_html=True)

        section("Simple Holdout Split")
        st.markdown("""
The simplest approach: randomly assign a fraction (typically 70–80%) of observations
to the training set and the remainder to the test set. The training set is used
for all model fitting and tuning; the test set is used exactly once, at the end,
for final evaluation.

**Advantages:** Simple, fast, easy to understand.
**Disadvantages:** The performance estimate depends on which observations happen
to land in the test set. With a small dataset, a different random split might give
substantially different results.

This app splits three ways. A **test set** is sealed first; the remaining rows are
divided into a **training set**, which fits the models, and a **validation set**,
used for tuning (when you ask for it) and, when cross-validation is off, for
comparing models.
""")

        section("Stratified Splitting")
        st.markdown("""
For classification tasks — especially with class imbalance — a random split may
produce training and test sets with different class proportions. Stratified splitting
ensures that each set mirrors the overall class distribution.

This matters most when the minority class is small. If only 5% of observations
are positive and you do an 80/20 split, a random split might put 3% positive in the
test set and 7% in training, distorting both training dynamics and evaluation.
Stratification keeps the share at about 5% in both sets.
""")

        section("The Test Set Is Sacred")
        st.markdown("""
The test set must **never** be used for any decision during model development:
not for feature selection, not for hyperparameter tuning, not for choosing between
models. Any time the test set influences a decision, the final evaluation is
optimistically biased — you've adapted your model to the test set's idiosyncrasies.

This is why the app compares models with **cross-validation** on the training rows
(or on the validation set when cross-validation is off), and tunes them, when you ask,
on the validation set. The test set stays sealed. It opens only for the models you mark for
reporting, after the marks are logged, and nothing in the app picks a "best" model on it.
""")

        app_connection(
            "<strong>Upload &amp; Audit</strong> seals the test set before any other step: "
            "15% of the rows by default, drawn with the session's seed and stratified where it "
            "can be. <strong>Train &amp; Compare</strong> then divides the remaining rows into "
            "training and validation sets (stratified for classification), and for a continuous "
            "outcome can trim it before the split. The seed is saved with the session, and the "
            "<strong>Sensitivity Analysis</strong> page redraws the split with other seeds to "
            "test stability."
        )

        references([
            "James, G., Witten, D., Hastie, T., & Tibshirani, R. (2021). *An Introduction to Statistical Learning* (2nd ed.), §5. Springer.",
        ])


# ══════════════════════════════════════════════════════════════════════════════
# Chapter 5: Evaluation & Validation
# ══════════════════════════════════════════════════════════════════════════════

def render_evaluation():
    intro(
        "A model is only as good as the evidence you can marshal for its performance. "
        "Choosing the right metrics, validating properly, and explaining predictions "
        "are what separate a publishable result from a notebook experiment. This chapter "
        "covers the theory behind <strong>Train & Compare</strong> and "
        "<strong>Explainability</strong>."
    )

    tabs = st.tabs([
        "Classification Metrics",
        "Regression Metrics",
        "Cross-Validation",
        "Calibration",
        "SHAP & Feature Importance",
        "Partial Dependence",
        "Subgroup Analysis",
    ])

    # ── Classification Metrics ───────────────────────────────────────────────
    with tabs[0]:
        st.markdown("""
For classification tasks, a single metric rarely tells the full story. Different
metrics emphasize different aspects of performance, and the right choice depends on
the costs of different types of errors in your specific application.
""")

        section("The Confusion Matrix")
        st.markdown("""
All classification metrics derive from four counts:

- **True Positives (TP):** Correctly predicted positive cases.
- **True Negatives (TN):** Correctly predicted negative cases.
- **False Positives (FP):** Negative cases incorrectly predicted as positive (Type I error).
- **False Negatives (FN):** Positive cases incorrectly predicted as negative (Type II error).
""")

        section("Accuracy — and Why It Misleads")
        st.latex(r"""
        \text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}
        """)
        st.markdown("""
Accuracy is the proportion of correct predictions. It is intuitive but **dangerous
under class imbalance**. If 95% of patients are healthy and 5% have the disease,
a model that predicts "healthy" for everyone achieves 95% accuracy while being
completely useless for its intended purpose. This is why the app always includes
class-aware metrics alongside accuracy.
""")

        section("Precision and Recall")
        st.latex(r"""
        \text{Precision} = \frac{TP}{TP + FP} \qquad
        \text{Recall} = \frac{TP}{TP + FN}
        """)
        st.markdown("""
**Precision** answers: "Of the observations I predicted as positive, how many
actually are?" High precision means few false alarms.

**Recall** (sensitivity) answers: "Of the observations that actually are positive,
how many did I catch?" High recall means few missed cases.

These two metrics are in tension. Lowering the classification threshold catches more
true positives (higher recall) but also lets in more false positives (lower precision).
The right balance depends on the cost of each error type: a cancer screening test
prioritizes recall (don't miss a case); a spam filter prioritizes precision
(don't delete legitimate email).
""")

        section("F1 Score")
        st.latex(r"""
        F_1 = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}
        = \frac{2 \, TP}{2 \, TP + FP + FN}
        """)
        st.markdown("""
The F1 score is the harmonic mean of precision and recall. It is highest when both
are high and penalizes extreme imbalance between them. The harmonic mean (rather
than arithmetic mean) ensures that a model with 100% precision but 1% recall gets
an F1 near 2%, not 50%.

**How this app reports F1:** for a two-class outcome, it is the F1 of the positive
class, the label that sorts last (1 for a 0/1 outcome; for a text outcome, the label
later in the alphabet, which the column header names). For three or more classes it
is **macro F1**, the unweighted mean of the per-class F1 scores. Train & Compare reads
F1 and accuracy at a predicted probability of 0.5.
""")

        section("AUROC — Area Under the ROC Curve")
        st.markdown(f"""
The ROC curve plots **True Positive Rate** (recall) against **False Positive Rate**
(FP / (FP + TN)) at every possible classification threshold. The area under this
curve (AUROC, or AUC) summarizes discrimination ability across all
thresholds: {cite("Hanley & McNeil, 1982")}
""", unsafe_allow_html=True)
        st.latex(r"""
        \text{AUROC} = P(\hat{y}_{\text{positive}} > \hat{y}_{\text{negative}})
        """)
        st.markdown("""
The probabilistic interpretation is elegant: AUROC equals the probability that a
randomly chosen positive observation receives a higher predicted score than a
randomly chosen negative observation (ties count as one half). AUROC = 0.5 is random
guessing; AUROC = 1.0 is perfect discrimination. The app shows it as **AUC**
(ROC-AUC). For three or more classes it reports the **macro one-vs-rest** AUC: each
class's AUC against all the others, averaged with equal weight.

**Limitation:** AUROC does not depend on how common the outcome is. That makes it
comparable across settings, but it also means it says nothing about how many of the
people a model flags are true cases: with a rare outcome, a model with a high AUROC
can still have low precision. The precision–recall view below shows that side.
""")

        section("AUPRC — Area Under the Precision-Recall Curve")
        st.markdown("""
The precision-recall curve plots precision against recall at each threshold. Unlike
the ROC curve, it does not reward correctly classifying the abundant negative class,
making it more sensitive to performance on the minority class.

The app summarizes the curve as **average precision**, shown as "Average precision
(PR-AUC)": the precision at each threshold, weighted by how much recall rises there.
This is the step-wise area under the curve; the trapezoidal area, which joins the
points with straight lines, is a different and optimistic number. A model with no
skill scores the prevalence, not 0.5, so average precision depends on how common the
outcome is: compare it only between models scored on the same rows.

Average precision is most informative when the positive class is rare and what matters
is how trustworthy the model's positive calls are.
""")

        with st.expander("🧮 Interactive: See how the decision threshold trades precision for recall"):
            threshold = st.slider(
                "Classification threshold",
                min_value=0.05, max_value=0.95, value=0.50, step=0.05,
                key="theory_threshold",
                help="Predictions above this threshold are classified as positive.",
            )
            # Generate toy predictions: 200 obs, 30 positive
            rng_thr = np.random.default_rng(88)
            n_pos_t, n_neg_t = 30, 170
            scores_pos = rng_thr.beta(5, 2, n_pos_t)  # higher scores
            scores_neg = rng_thr.beta(2, 5, n_neg_t)  # lower scores
            scores_all = np.concatenate([scores_pos, scores_neg])
            labels_all = np.concatenate([np.ones(n_pos_t), np.zeros(n_neg_t)])

            preds = (scores_all >= threshold).astype(int)
            tp_t = int(np.sum((preds == 1) & (labels_all == 1)))
            fp_t = int(np.sum((preds == 1) & (labels_all == 0)))
            fn_t = int(np.sum((preds == 0) & (labels_all == 1)))
            tn_t = int(np.sum((preds == 0) & (labels_all == 0)))

            prec_t = tp_t / max(tp_t + fp_t, 1) * 100
            rec_t = tp_t / max(tp_t + fn_t, 1) * 100
            f1_t = 2 * (prec_t * rec_t) / max(prec_t + rec_t, 0.01)
            acc_t = (tp_t + tn_t) / (n_pos_t + n_neg_t) * 100

            fig_thr = go.Figure()
            fig_thr.add_trace(go.Bar(
                x=["Precision", "Recall", "F1", "Accuracy"],
                y=[prec_t, rec_t, f1_t, acc_t],
                marker_color=["#2563eb", "#dc2626", "#7c3aed", "#64748b"],
                text=[f"{v:.0f}%" for v in [prec_t, rec_t, f1_t, acc_t]],
                textposition="outside",
            ))
            fig_thr.update_layout(
                title=f"Threshold = {threshold:.2f} — TP={tp_t}, FP={fp_t}, FN={fn_t}, TN={tn_t}",
                yaxis_title="Metric (%)", yaxis_range=[0, 110], height=300,
                margin=dict(t=50, b=30, l=50, r=20), template="plotly_white",
            )
            st.plotly_chart(fig_thr)
            st.markdown(
                "**Train your eye:** Start at threshold = 0.50 and note the balance between precision and recall. "
                "Now slide left toward 0.10: recall (red) climbs toward 100% because you're catching almost everyone — "
                "but precision (blue) drops because you're also flagging many healthy people. "
                "Slide right toward 0.90: precision climbs (you only flag cases you're very sure about) "
                "but recall drops (you miss many true positives). "
                "**The lesson:** the threshold is a policy decision, not a statistical one. "
                "A cancer screening model wants low thresholds (catch everyone); a surgical decision model wants high thresholds (be sure)."
            )

        app_connection(
            "<strong>Train &amp; Compare</strong> scores every model on rows it did not train "
            "on: the out-of-fold rows of cross-validation, or the validation set when "
            "cross-validation is off. It ranks classifiers by AUC and also shows calibration "
            "slope, calibration-in-the-large, F1 and accuracy. Each model's details add its ROC "
            "and precision–recall curves, the latter with its average precision. 95% BCa "
            "bootstrap intervals (1,000 resamples) appear only on the test set, for the models "
            "you mark for reporting. The coach flags accuracy that is no better than always "
            "predicting the majority class (the no-information rate)."
        )

        references([
            "Hanley, J.A. & McNeil, B.J. (1982). The meaning and use of the area under a receiver operating characteristic (ROC) curve. *Radiology*, 143(1), 29–36.",
            "Saito, T. & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLoS ONE*, 10(3), e0118432.",
        ])

    # ── Regression Metrics ───────────────────────────────────────────────────
    with tabs[1]:
        st.markdown("""
Regression metrics quantify how far the model's predictions deviate from the
true values. Different metrics penalize errors differently, and the right choice
depends on whether you care more about large errors, average errors, or explained
variance.
""")

        section("Mean Squared Error (MSE) and Root MSE")
        st.latex(r"""
        \text{MSE} = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2 \qquad
        \text{RMSE} = \sqrt{\text{MSE}}
        """)
        st.markdown("""
MSE is the average squared difference between true and predicted values. The
squaring means large errors are penalized quadratically — an error of 10 contributes
100 times as much as an error of 1. RMSE (the square root of MSE) returns the
metric to the original units of *y*, making it interpretable: an RMSE of 3.2
is a typical error of about 3.2 units, with large errors weighted more heavily
(RMSE is never smaller than MAE).
""")

        section("Mean Absolute Error (MAE)")
        st.latex(r"""
        \text{MAE} = \frac{1}{n} \sum_{i=1}^{n} |y_i - \hat{y}_i|
        """)
        st.markdown("""
MAE is the average *absolute* difference. Unlike MSE, it penalizes all errors
linearly — an error of 10 contributes exactly 10 times as much as an error of 1.
MAE is more robust to outliers: a single observation with a huge residual won't
dominate the metric.

**When to prefer MAE over RMSE:** When large errors are not disproportionately
more costly than small ones, or when the data has outliers in the response variable.
""")

        section("R² — Coefficient of Determination")
        st.latex(r"""
        R^2 = 1 - \frac{\sum_{i=1}^{n}(y_i - \hat{y}_i)^2}{\sum_{i=1}^{n}(y_i - \bar{y})^2}
        = 1 - \frac{\text{SS}_{\text{res}}}{\text{SS}_{\text{tot}}}
        """)
        st.markdown("""
R² compares the model's residual sum of squares (SS_res) to the total sum of
squares (SS_tot, the total variation of *y* around its mean). On the rows a model
was fitted to, it is the fraction of the variance in the response that the model explains.

- R² = 1: perfect predictions (SS_res = 0).
- R² = 0: the model is no better than predicting the mean of *y*.
- R² < 0: the model is *worse* than predicting the mean — possible on unseen rows
  when the model overfits or when applied to a different distribution.

**On unseen rows, R² can be negative.** This is not a bug — it means the model's
predictions are less accurate than predicting the mean of those rows for every one of
them. The app computes R² as scikit-learn does, against the mean of the rows being
scored (in cross-validation, each fold's own rows), not the training mean. A negative
value typically signals overfitting or distribution shift.
""")

        app_connection(
            "<strong>Train &amp; Compare</strong> ranks regression models by RMSE on rows "
            "they did not train on (cross-validation, or the validation set) and shows MAE and "
            "R² beside it. 95% BCa bootstrap intervals (1,000 resamples) appear on the test set "
            "for the models you mark for reporting. The coach flags a negative R²: predictions "
            "worse than the mean of the rows scored."
        )

        references([
            "James, G., Witten, D., Hastie, T., & Tibshirani, R. (2021). *An Introduction to Statistical Learning* (2nd ed.), §3.1.3. Springer.",
        ])

    # ── Cross-Validation ─────────────────────────────────────────────────────
    with tabs[2]:
        st.markdown(f"""
A single train/test split gives one estimate of model performance. Cross-validation
gives *k* estimates from the same data, producing a steadier point estimate and a view
of how much the score moves from fold to fold. {cite("ISLR, §5.1")}
""", unsafe_allow_html=True)

        section("k-Fold Cross-Validation")
        st.markdown("""
The data is randomly divided into *k* equal-sized folds (typically k = 5 or 10).
The model is trained *k* times, each time using *k − 1* folds for training and the
held-out fold for evaluation. The final metric is the average across all *k* folds:
""")
        st.latex(r"""
        \text{CV}_{(k)} = \frac{1}{k} \sum_{i=1}^{k} \text{Metric}_i
        """)
        st.markdown(f"""
**How the app averages:** each fold's metric is computed on that fold's held-out rows,
then the k values are averaged. For RMSE that is the mean of the per-fold RMSEs, not
the square root of the pooled mean squared error; the two differ slightly.

**Why k = 5 or 10?** This is an empirical compromise:
- **k = n** (leave-one-out CV) has low bias (each training set is nearly the full
  data) but high variance (the training sets are almost identical, so the estimates
  are highly correlated).
- **k = 2** has high bias (each training set is only half the data) but low variance.
- **k = 5 or 10** strikes a balance, and empirical studies support it as a good
  tradeoff between bias and variance of the performance estimate. {cite("Kohavi, 1995")}
""", unsafe_allow_html=True)

        with st.expander("🧮 Interactive: See fold-to-fold variation in cross-validation"):
            cv_k = st.slider("Number of folds (k)", min_value=2, max_value=20, value=5, step=1, key="theory_cv_k",
                             help="k = 2 uses half the data for training; k = n is leave-one-out.")
            cv_noise = st.slider("Dataset noise level", min_value=0.5, max_value=5.0, value=1.5, step=0.5, key="theory_cv_noise",
                                 help="Higher noise → weaker signal → more fold-to-fold variability.")
            rng_cv = np.random.default_rng(21)
            n_cv = 120
            X_cv = rng_cv.standard_normal((n_cv, 3))
            y_cv = 1.5 * X_cv[:, 0] - 0.8 * X_cv[:, 1] + rng_cv.normal(0, cv_noise, n_cv)

            # Simulate k-fold CV with simple linear regression R²
            fold_ids = np.arange(n_cv) % cv_k
            rng_cv.shuffle(fold_ids)
            fold_scores = []
            for f in range(cv_k):
                mask = fold_ids == f
                X_tr, y_tr = X_cv[~mask], y_cv[~mask]
                X_te, y_te = X_cv[mask], y_cv[mask]
                # OLS fit
                X_tr_aug = np.column_stack([np.ones(X_tr.shape[0]), X_tr])
                X_te_aug = np.column_stack([np.ones(X_te.shape[0]), X_te])
                beta_cv = np.linalg.lstsq(X_tr_aug, y_tr, rcond=None)[0]
                y_pred = X_te_aug @ beta_cv
                ss_res = np.sum((y_te - y_pred) ** 2)
                ss_tot = np.sum((y_te - np.mean(y_te)) ** 2)
                r2 = 1 - ss_res / max(ss_tot, 1e-10)
                fold_scores.append(r2)

            fig_cv = go.Figure()
            colors = ["rgba(99, 102, 241, 0.7)"] * cv_k
            fig_cv.add_trace(go.Bar(x=[f"Fold {i+1}" for i in range(cv_k)], y=fold_scores, marker_color=colors))
            fig_cv.add_hline(y=np.mean(fold_scores), line_dash="dash", line_color="#dc2626",
                             annotation_text=f"Mean R² = {np.mean(fold_scores):.3f} ± {np.std(fold_scores, ddof=1):.3f}")
            fig_cv.update_layout(
                title=f"{cv_k}-fold CV: R² per fold",
                yaxis_title="R²", height=300,
                margin=dict(t=50, b=30, l=50, r=20), template="plotly_white",
            )
            st.plotly_chart(fig_cv)
            st.markdown(
                "**Train your eye:** At low noise, the bars are nearly uniform — the model works consistently regardless of which fold is held out. "
                "Now crank the noise to 4 or 5: some folds score well, others score poorly or even go negative. "
                "That spread shows how much the score depends on which rows are held out. "
                "It is not the standard error of the mean score: the folds share most of their training rows, so their "
                "scores are correlated, and no simple formula turns their SD into a confidence interval (Bengio & Grandvalet, 2004). "
                "Still, a mean R² of 0.40 with fold scores from 0.10 to 0.70 tells a very different story than 0.40 with scores from 0.37 to 0.43. "
                "**In your own results:** if the red dashed line (mean) looks good but individual bars scatter wildly, the result is fragile."
            )

        misconception(
            "Cross-validation does not give you five independent proofs that the model works. It gives repeated estimates of how the same modeling procedure behaves under different held-out partitions of the same dataset."
        )

        self_check(
            "If one model has mean AUROC 0.84 ± 0.09 and another has 0.82 ± 0.02, which one would you feel more comfortable writing up as stable — and why?"
        )

        section("Stratified k-Fold")
        st.markdown("""
For classification, standard k-fold may produce folds with different class
proportions, especially when the minority class is small. **Stratified k-fold**
ensures each fold preserves the overall class distribution. This reduces the
variance of the CV estimate and prevents folds where the minority class is
absent or overrepresented.
""")

        section("Comparing Models Across Folds")
        st.markdown(f"""
Two models scored on the same folds can be compared fold by fold. Train & Compare shows,
for each model, its difference from the leading model in every fold: the mean
difference, its range, and in how many folds the leader was better. It gives **no
p-value**. The folds share most of their training rows, so a paired test on fold
scores treats them as more independent than they are and gives p-values that are too
small. {cite("Nadeau & Bengio, 2003")} Read the spread of the differences beside their mean.
""", unsafe_allow_html=True)

        section("What Cross-Validation Estimates")
        st.markdown("""
An important subtlety: cross-validation estimates the performance of the
**modeling procedure** (the combination of preprocessing + model + hyperparameters),
not of the specific model fit on the full training set. The model the app scores on
the test set is fit on all the training rows, so its performance may be slightly
better than the CV estimate (because it sees more data).

Cross-validation is used for:
- **Model comparison:** Which algorithm performs best on this data?
- **Hyperparameter tuning:** Which settings of λ, k, or depth give the best performance?
- **Estimating generalization error:** How well will this approach work on new data?
""")

        section("Hyperparameter Tuning")
        st.markdown("""
Most models have **hyperparameters** — settings that are not learned from the data
but must be chosen before training. Examples include the regularization strength λ
in Ridge regression, the number of neighbors *k* in KNN, the learning rate and
number of hidden layers in a neural network, and the maximum tree depth in a
random forest.

**Why hyperparameters can't be tuned on training performance:** A model with more
flexibility (deeper trees, more neurons, weaker regularization) will always fit the
training data better. Tuning on training performance selects the most overfit model.
Cross-validation provides an honest estimate of out-of-sample performance for each
setting.

**Bayesian optimization (Optuna):** Rather than exhaustively trying all combinations
(grid search) or randomly sampling (random search), Bayesian optimization builds a
probabilistic model of the relationship between hyperparameter settings and
performance, then chooses the next settings to try based on where improvement is
most likely. It often finds good settings in fewer trials than grid or random search.
""")

        app_connection(
            "<strong>Train &amp; Compare</strong> runs k-fold cross-validation by default "
            "(5 folds; 3 to 10 can be chosen), stratified for classification, on the training "
            "rows only, with preprocessing refit inside every fold. It reports each model's "
            "primary metric (AUC for classifiers, RMSE for regression) as the mean ± sample SD "
            "across folds, with the range of fold scores. The neural network is not "
            "cross-validated. Hyperparameter tuning with Optuna (30 trials by default) is "
            "optional, and it scores each candidate setting on the validation set: RMSE for a "
            "continuous outcome, accuracy for a categorical one."
        )

        references([
            "James, G., Witten, D., Hastie, T., & Tibshirani, R. (2021). *An Introduction to Statistical Learning* (2nd ed.), §5.1. Springer.",
            "Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning* (2nd ed.), §7.10. Springer.",
            "Kohavi, R. (1995). A study of cross-validation and bootstrap for accuracy estimation and model selection. *Proceedings of the 14th International Joint Conference on Artificial Intelligence*, 1137–1143.",
            "Nadeau, C. & Bengio, Y. (2003). Inference for the generalization error. *Machine Learning*, 52(3), 239–281.",
            "Bengio, Y. & Grandvalet, Y. (2004). No unbiased estimator of the variance of k-fold cross-validation. *JMLR*, 5, 1089–1105.",
        ])

    # ── Calibration ──────────────────────────────────────────────────────────
    with tabs[3]:
        st.markdown("""
A model can *discriminate* well (rank positive cases above negative ones) while
being poorly *calibrated* (the predicted probabilities don't match the actual
frequencies). Calibration asks: when the model says "70% chance of positive,"
is it actually positive about 70% of the time?
""")

        section("Reliability Diagrams")
        st.markdown("""
A reliability diagram (calibration plot) bins predicted probabilities into groups
(e.g., 0–10%, 10–20%, ..., 90–100%) and plots the average predicted probability
against the actual positive rate in each bin. A perfectly calibrated model falls
on the diagonal (predicted 70% = observed 70%).

- **Above the diagonal:** the predicted risks are too low — the model underestimates
  risk in that range.
- **Below the diagonal:** the predicted risks are too high — it overestimates risk there.
- **Flatter than the diagonal** (predicted risks too high at the top and too low at
  the bottom): the predictions are too extreme. This is what "overconfident" means, and it is the usual
  sign of overfitting. A curve steeper than the diagonal means predictions too modest.
""")

        section("Brier Score")
        st.latex(r"""
        \text{Brier} = \frac{1}{n} \sum_{i=1}^{n} (\hat{p}_i - y_i)^2
        """)
        st.markdown("""
The Brier score is the mean squared error of probability predictions, where *p̂_i*
is the predicted probability and *y_i* is the binary outcome (0 or 1). Lower is
better. A Brier score of 0 means perfect probabilistic predictions; a useful reference
is the Brier score of a model that always predicts the base rate p, which is p(1 − p).

The Brier score captures both discrimination *and* calibration: a well-discriminating
but poorly calibrated model will still have a mediocre Brier score.
""")

        section("Expected Calibration Error (ECE)")
        st.latex(r"""
        \text{ECE} = \sum_{m=1}^{M} \frac{|B_m|}{n} \left| \bar{p}_m - \bar{y}_m \right|
        """)
        st.markdown("""
ECE divides predictions into *M* bins (e.g., 10 bins: 0–10%, 10–20%, ..., 90–100%).
Within each bin, it compares the average predicted probability (*p̄_m*) to the actual
positive rate (*ȳ_m*). For example, if observations in the "70–80%" bin have an
average prediction of 0.75 but only 0.60 are actually positive, the bin's calibration
error is |0.75 − 0.60| = 0.15. The weight |B_m|/n is the proportion of observations
in bin *m*, so bins with more observations contribute more. ECE = 0 means perfect
calibration. ECE depends on the number of bins and on the sample size, so there is
no universal cut-off; read it beside the reliability diagram. The app's ECE uses
10 equal-width bins.
""")

        with st.expander("🧮 Interactive: See what miscalibration looks like"):
            miscal = st.slider(
                "Miscalibration direction and strength",
                min_value=-0.3, max_value=0.3, value=0.15, step=0.05,
                key="theory_calibration_miscal",
                help="Positive = predicted risks too high (curve below the diagonal). Negative = too low. Zero = perfect.",
            )
            # Generate 10 bins of predicted probabilities
            bin_centers = np.linspace(0.05, 0.95, 10)
            # Actual rates: if miscal > 0, model is overconfident (predicted > actual)
            actual_rates = np.clip(bin_centers - miscal * np.sin(np.pi * bin_centers), 0.01, 0.99)

            fig_cal = go.Figure()
            # Perfect calibration diagonal
            fig_cal.add_trace(go.Scatter(
                x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="#94a3b8"),
                name="Perfect calibration", showlegend=True,
            ))
            # Model calibration curve
            fig_cal.add_trace(go.Scatter(
                x=bin_centers, y=actual_rates, mode="lines+markers",
                line=dict(color="#dc2626", width=2.5), marker=dict(size=8),
                name="Model calibration",
            ))
            # Shade the gap
            fig_cal.add_trace(go.Scatter(
                x=np.concatenate([bin_centers, bin_centers[::-1]]),
                y=np.concatenate([actual_rates, bin_centers[::-1]]),
                fill="toself", fillcolor="rgba(220, 38, 38, 0.1)",
                line=dict(color="rgba(0,0,0,0)"), showlegend=False,
            ))
            ece_val = np.mean(np.abs(bin_centers - actual_rates))
            fig_cal.update_layout(
                title=f"Reliability Diagram — ECE = {ece_val:.3f}",
                xaxis_title="Mean predicted probability",
                yaxis_title="Observed positive rate",
                xaxis_range=[0, 1], yaxis_range=[0, 1],
                height=340, margin=dict(t=50, b=40, l=50, r=20),
                template="plotly_white",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_cal)
            st.markdown(
                "**Train your eye:** The dashed diagonal is the honesty line — where every probability statement is exactly right. "
                "At positive miscalibration, the red curve bows **below** it: in the 70–80% bin the model says 75% risk, "
                "but only about 64% of those people have the outcome. "
                "In this demo the shaded gap is widest in the middle bins, by construction; a real model can miss anywhere, "
                "and an overfit one misses most at the extremes. "
                "Slide to 0 and watch the curve snap onto the diagonal. Slide negative to see the opposite failure: predicted risks that are too low. "
                "**In your own results:** if the calibration curve in Train & Compare bows away from the diagonal, the predicted probabilities need recalibration before clinical use."
            )

        misconception(
            "A high AUROC does not guarantee well-calibrated probabilities. A model can rank cases correctly while still reporting probabilities that are systematically too high or too low."
        )

        self_check(
            "If two models have similar AUROC but one has a much better calibration curve, which one would you trust more for risk communication or decision thresholds — and why?"
        )

        section("Calibration Slope and Calibration-in-the-Large")
        st.markdown(f"""
Two numbers summarize calibration. {cite("Van Calster et al., 2019")}

**For a two-class outcome**, both come from a logistic regression of the outcome on
the logit of the predicted risk. The **calibration slope** is the coefficient on
logit(p), as R's `glm(y ~ logit(p), binomial)` gives it: 1 is ideal, below 1 means the
predictions are too extreme (overfitting does this), above 1 too modest.
**Calibration-in-the-large** is the intercept when that slope is fixed at 1 (an
offset): 0 is ideal, above 0 means the predicted risks are too low on average. The
intercept of the slope model is not used, because it depends on the slope.

**For a continuous outcome**, the calibration slope is the slope of the observed values
regressed on the predictions (R's `lm(y ~ prediction)`), with the same reading: below 1
means the predictions are too spread out. Calibration-in-the-large is the mean of
observed minus predicted: above 0 means the model under-predicts on average.
""", unsafe_allow_html=True)

        app_connection(
            "On rows the models did not train on (cross-validation or the validation set), "
            "<strong>Train &amp; Compare</strong> shows calibration slope and "
            "calibration-in-the-large for two-class outcomes, in the performance table and the "
            "validity matrix, with a plot of the observed event rate in ten equal-sized groups "
            "of predicted risk. The "
            "validity checks warn when the slope is more than 0.2 from 1, or "
            "calibration-in-the-large more than 0.2 from 0, and its 95% confidence interval "
            "excludes the ideal value. On the test set, for the models you mark, it adds a "
            "reliability diagram with the Brier score and ECE for classifiers, and calibration "
            "slope and calibration-in-the-large for regression. With three or more classes the "
            "slope and calibration-in-the-large are not defined, so they are not shown."
        )

        references([
            "Niculescu-Mizil, A. & Caruana, R. (2005). Predicting good probabilities with supervised learning. *Proceedings of the 22nd International Conference on Machine Learning*, 625–632.",
            "Steyerberg, E.W. (2019). *Clinical Prediction Models* (2nd ed.), Ch. 15. Springer.",
            "Van Calster, B., McLernon, D.J., van Smeden, M., Wynants, L., & Steyerberg, E.W. (2019). Calibration: The Achilles heel of predictive analytics. *BMC Medicine*, 17, 230.",
        ])

    # ── SHAP & Feature Importance ────────────────────────────────────────────
    with tabs[4]:
        st.markdown(f"""
Understanding *which features drive predictions* is essential for scientific
credibility and clinical trust. Two complementary approaches are available:
permutation importance (model-agnostic) and SHAP values (based on cooperative
game theory). {cite("Lundberg & Lee, 2017")}
""", unsafe_allow_html=True)

        section("Permutation Importance")
        st.markdown(f"""
Permutation importance measures how much the model's performance degrades when
a single feature's values are randomly shuffled, breaking its relationship with
the target. {cite("Breiman, 2001")}
""", unsafe_allow_html=True)
        st.latex(r"""
        \text{PI}_j = \text{Metric}_{\text{original}} - \frac{1}{R}\sum_{r=1}^{R} \text{Metric}_{\text{permuted}}^{(r)}
        """)
        st.markdown("""
The metric should be computed on rows the model did not train on (computing it on
the training rows can inflate the importance of overfit features). This app uses the
validation rows, with accuracy for classifiers and R² for regression, and shuffles
each feature *R* = 10 times by default, averaging the drop. Without a validation set
it falls back to the training rows and says the result is optimistic. The test set is
used only for a model marked for reporting whose test set has been opened, and only
in addition to the validation rows. If shuffling feature *j*
barely changes performance, the model does not rely on it. If performance drops
substantially, the model relied heavily on that feature.

**Advantage:** Completely model-agnostic — works for any model. It measures importance
for this model's *predictions*, not association in the population.

**Limitation:** Correlated features share importance. If features A and B are
highly correlated, shuffling A leaves B intact, so the model can partially
compensate. Both features may appear less important than they truly are.
""")

        section("SHAP Values")
        st.markdown(f"""
SHAP (SHapley Additive exPlanations) assigns each feature a contribution to each
individual prediction, based on Shapley values from cooperative game
theory. {cite("Lundberg & Lee, 2017")}

The Shapley value for feature *j* in prediction *i* is the average marginal
contribution of that feature across all possible orderings of features:
""", unsafe_allow_html=True)
        st.latex(r"""
        \phi_j = \sum_{S \subseteq \{1,\ldots,p\} \setminus \{j\}}
        \frac{|S|! \; (p - |S| - 1)!}{p!}
        \left[ f(S \cup \{j\}) - f(S) \right]
        """)
        st.markdown("""
This formula considers every possible subset *S* of features that *doesn't* include
feature *j*. For each subset, it computes the **marginal contribution** — how much
the prediction changes when feature *j* is added: f(S ∪ {j}) − f(S). If the model
already has features A, B, C (set *S*) and predicts 0.7, and adding feature *j*
changes the prediction to 0.8, the marginal contribution is 0.1 for that subset.

The weighting factor |S|!(p − |S| − 1)!/p! ensures that each *ordering* of features
counts equally. There are p! total orderings; |S|!(p − |S| − 1)! of them place
exactly the features in *S* before feature *j*. The Shapley value is the average
marginal contribution across all orderings — ensuring that the result is fair
regardless of the order in which features are "added" to the model.

The key properties of SHAP values:
- **Local accuracy:** The SHAP values for a single prediction sum to the difference
  between the prediction and the average prediction.
- **Consistency:** If a feature's contribution increases in a modified model, its
  SHAP value cannot decrease.
- **No effect, no credit:** a feature that never changes the prediction gets a SHAP
  value of zero.

Different SHAP algorithms exploit model structure for speed:
- **TreeSHAP** computes exact Shapley values for tree models in polynomial time.
- **LinearSHAP** uses the closed-form solution for linear models.
- **KernelSHAP** is model-agnostic but slower (used for neural networks, SVMs, KNN).

**In this app**, SHAP explains a random sample of the validation rows (200 by
default) against a random background sample (100 rows), both drawn with the session's
seed. KernelSHAP is slow, so it uses 50 of each. The values describe the sampled rows,
not every person in the data. Gaussian Naive Bayes has no SHAP in this app.
""")

        with st.expander("🧮 Interactive: How SHAP values decompose a single prediction"):
            st.markdown("Adjust feature values to see how each one pushes the prediction up or down from the baseline.")
            shap_glucose = st.slider("Glucose level", 70, 200, 140, key="theory_shap_glucose")
            shap_bmi = st.slider("BMI", 18.0, 45.0, 28.0, step=0.5, key="theory_shap_bmi")
            shap_age = st.slider("Age", 20, 80, 50, key="theory_shap_age")

            # Toy linear attribution (simulates SHAP for educational purposes)
            baseline = 0.30
            contrib_glucose = (shap_glucose - 120) * 0.002
            contrib_bmi = (shap_bmi - 25) * 0.008
            contrib_age = (shap_age - 45) * 0.003
            prediction = baseline + contrib_glucose + contrib_bmi + contrib_age
            prediction = np.clip(prediction, 0.01, 0.99)

            features = ["Glucose", "BMI", "Age"]
            contributions = [contrib_glucose, contrib_bmi, contrib_age]
            colors_shap = ["#dc2626" if c > 0 else "#2563eb" for c in contributions]

            fig_shap = go.Figure()
            fig_shap.add_trace(go.Bar(
                y=features, x=contributions, orientation="h",
                marker_color=colors_shap,
                text=[f"{c:+.3f}" for c in contributions], textposition="outside",
            ))
            fig_shap.add_vline(x=0, line_color="#94a3b8")
            fig_shap.update_layout(
                title=f"Baseline: {baseline:.2f} → Prediction: {prediction:.3f}  (sum of contributions: {sum(contributions):+.3f})",
                xaxis_title="SHAP contribution to prediction",
                height=260, margin=dict(t=50, b=30, l=80, r=60), template="plotly_white",
            )
            st.plotly_chart(fig_shap)
            st.markdown(
                "**Train your eye:** Move the glucose slider to 180 and watch its red bar extend right — it's pushing the prediction up. "
                "Now drop BMI to 20 and watch its bar turn blue and extend left — it's pulling the prediction down. "
                "Check the title: the contributions always sum exactly to the gap between baseline and prediction. "
                "That's the SHAP guarantee. **In your own results:** if a feature's SHAP bar is consistently large and red across many patients, "
                "the model is relying heavily on it — but that tells you about the model's behavior, not about causation."
            )

        misconception(
            "SHAP explains how the model used a feature, not whether the feature causes the outcome. Strong SHAP importance can reflect correlation, proxy effects, or dataset artifacts."
        )

        self_check(
            "If glucose has the largest SHAP values in a diabetes model, what can you conclude confidently — and what causal claim must you still avoid making?"
        )

        app_connection(
            "The <strong>Explainability</strong> page computes permutation importance and SHAP "
            "values for the models you select (all of them by default), on the validation "
            "rows, and names the rows under every result. A model marked for reporting whose "
            "test set has been opened can also be explained on the test set. It draws a SHAP "
            "summary (beeswarm) plot and a bar chart of each feature's mean absolute SHAP "
            "value. The method (TreeSHAP, LinearSHAP, or KernelSHAP) is chosen "
            "from the model type, and the page quotes the time before a long KernelSHAP run."
        )

        references([
            "Lundberg, S.M. & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems*, 30, 4765–4774.",
            "Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32.",
            "Molnar, C. (2022). *Interpretable Machine Learning* (2nd ed.), Ch. 9. christophm.github.io/interpretable-ml-book.",
        ])

    # ── Partial Dependence ───────────────────────────────────────────────────
    with tabs[5]:
        st.markdown(f"""
Partial Dependence Plots (PDP) and Individual Conditional Expectation (ICE) plots
show *how* a feature affects predictions — not just *whether* it
matters. {cite("Friedman, 2001")}
""", unsafe_allow_html=True)

        section("Partial Dependence Plots (PDP)")
        st.markdown("""
A PDP shows the average prediction as a function of one (or two) features,
marginalizing over all other features:
""")
        st.latex(r"""
        \hat{f}_j(x_j) = \frac{1}{n} \sum_{i=1}^{n} \hat{f}(x_j, \mathbf{x}_{i,-j})
        """)
        st.markdown("""
For each value of feature *x_j*, the PDP computes predictions for every row of a
reference set (substituting *x_j* while keeping all other features at their observed
values) and averages them. This app uses the validation rows, up to 2,000 of them.
The resulting curve shows the *marginal effect* of feature *j* on the prediction.
When features are correlated, the substitution creates combinations that never occur
(a 20-year-old with a typical 70-year-old's blood pressure), so read the curve with care.

**Reading a PDP:** A flat line means the feature has no effect. A monotone increasing
line means higher values of the feature produce higher predictions. A U-shaped
curve means extreme values (high or low) both increase predictions. The *steepness*
of the curve indicates the *strength* of the effect.
""")

        section("Individual Conditional Expectation (ICE)")
        st.markdown("""
ICE plots show the same information as PDP, but for *each individual observation*
rather than the average. Each line traces how one observation's prediction changes
as the feature varies.

ICE plots reveal **interaction effects** that PDP hides. If the PDP is flat but
the ICE lines go in opposite directions, the feature has a strong effect — but
it works differently for different subgroups of the data. The average (PDP) washes
out the opposing effects, creating a false impression of unimportance.
""")

        with st.expander("🧮 Interactive: How PDP averaging hides interaction effects"):
            interaction_strength = st.slider(
                "Interaction strength (0 = no interaction, 1 = strong interaction)",
                min_value=0.0, max_value=1.0, value=0.7, step=0.1,
                key="theory_pdp_interaction",
            )
            rng_pdp = np.random.default_rng(55)
            n_pdp = 100
            # x1 is the feature of interest; x2 is a binary grouping variable
            x1 = np.linspace(-3, 3, 50)
            group = rng_pdp.choice([0, 1], size=n_pdp)

            # For group 0: x1 has positive effect; group 1: negative effect (interaction)
            ice_lines = []
            for i in range(n_pdp):
                if group[i] == 0:
                    effect = (1 - interaction_strength * 0.5) + interaction_strength * 1.0
                    ice = effect * x1 + rng_pdp.normal(0, 0.3)
                else:
                    effect = (1 - interaction_strength * 0.5) - interaction_strength * 1.0
                    ice = effect * x1 + rng_pdp.normal(0, 0.3)
                ice_lines.append(ice)

            ice_array = np.array(ice_lines)
            pdp_mean = np.mean(ice_array, axis=0)

            fig_pdp = go.Figure()
            # ICE lines (thin, semi-transparent)
            for i in range(min(n_pdp, 40)):
                color = "rgba(220, 38, 38, 0.15)" if group[i] == 0 else "rgba(37, 99, 235, 0.15)"
                fig_pdp.add_trace(go.Scatter(
                    x=x1, y=ice_lines[i], mode="lines", line=dict(width=1, color=color),
                    showlegend=False,
                ))
            # PDP (thick black)
            fig_pdp.add_trace(go.Scatter(
                x=x1, y=pdp_mean, mode="lines", line=dict(width=3, color="#111827"),
                name="PDP (average)",
            ))
            fig_pdp.update_layout(
                title="PDP (black) vs ICE lines (red = group A, blue = group B)",
                xaxis_title="Feature value (x₁)", yaxis_title="Predicted outcome",
                height=340, margin=dict(t=50, b=40, l=50, r=20), template="plotly_white",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_pdp)
            st.markdown(
                "**Train your eye:** At high interaction strength, the red and blue ICE lines slope in **opposite directions** — "
                "the feature matters a lot, but differently for the two groups. Now look at the thick black PDP: it's nearly flat. "
                "That flat line is a lie — the average of opposing effects cancels to zero. "
                "Slide interaction to 0: now all ICE lines agree and the PDP faithfully represents the real effect. "
                "**In your own results:** whenever a PDP looks flat for a feature you expected to matter, look at that feature's "
                "spread in the SHAP summary plot, or draw ICE curves outside the app, before concluding it's unimportant."
            )

        misconception(
            "A flat PDP does not prove a feature is irrelevant. It may indicate that the feature's effect depends on other variables — the average hides the interaction."
        )

        self_check(
            "If the PDP for a feature is flat but ICE lines diverge sharply, what does that tell you about the feature's relationship with the outcome — and what should you investigate next?"
        )

        app_connection(
            "The <strong>Explainability</strong> page draws PDPs for the four most important "
            "features by permutation importance, on the validation rows. It does not draw "
            "ICE curves; scikit-learn's PartialDependenceDisplay with kind='both' draws them. "
            "These plots complement SHAP values: SHAP tells you *how much* a feature matters; "
            "PDP tells you *how* it matters."
        )

        references([
            "Friedman, J.H. (2001). Greedy function approximation: A gradient boosting machine. *The Annals of Statistics*, 29(5), 1189–1232.",
            "Goldstein, A., Kapelner, A., Bleich, J., & Pitkin, E. (2015). Peeking inside the black box: Visualizing statistical learning with plots of individual conditional expectation. *Journal of Computational and Graphical Statistics*, 24(1), 44–65.",
        ])

    # ── Subgroup Analysis ────────────────────────────────────────────────────
    with tabs[6]:
        st.markdown("""
A model that performs well *on average* may perform poorly for specific subgroups
of the population. Subgroup analysis stratifies performance by a categorical
variable (e.g., sex, age group, site) to detect disparities that aggregate metrics
hide.
""")

        section("Why Subgroup Analysis Matters")
        st.markdown("""
Consider a model with overall AUROC of 0.88. This looks strong — but what if
AUROC = 0.92 for males and AUROC = 0.71 for females? The aggregate metric conceals
a serious performance disparity that has implications for both clinical utility
and fairness.

Subgroup analysis matters most for:
- **Clinical prediction models** — must demonstrate equitable performance across
  demographics (sex, race, age groups).
- **Multi-site studies** — performance may vary by site due to different patient
  populations, measurement protocols, or data quality.
- **Rare subgroups** — the model may have learned patterns for common groups
  while effectively ignoring rare ones.
""")

        section("Forest Plots for Subgroup Comparison")
        st.markdown("""
A **forest plot** displays the primary metric (with confidence intervals) for each
subgroup as horizontal bars, with a vertical reference line at the overall metric
value. This makes it immediately visible which subgroups fall below the overall
performance and whether the confidence intervals are wide (few observations in
that subgroup) or narrow.

Reading a forest plot:
- A subgroup whose interval lies entirely below the reference line *suggests* worse
  performance there. It is not a formal test: the subgroup is part of the overall
  estimate, the overall value has its own uncertainty, and with many subgroups some
  will fall below by chance.
- A subgroup whose interval crosses the line has not been shown to differ — which is
  not the same as being shown to perform equally.
- Wide intervals mean a small subgroup and an imprecise estimate.
""")

        section("Limitations")
        st.markdown("""
Subgroup analysis is exploratory, not confirmatory. With many subgroups, some will
show poor performance by chance alone (the multiple testing problem applies here
too). Findings from subgroup analysis should be treated as hypotheses to
investigate further, not as definitive conclusions.

Additionally, subgroup analysis requires sufficient observations per subgroup.
A subgroup with n = 10 will have such wide confidence intervals that the
performance estimate is nearly meaningless.
""")

        with st.expander("🧮 Interactive: See how aggregate metrics hide subgroup disparities"):
            disparity = st.slider(
                "Performance disparity between subgroups",
                min_value=0.0, max_value=0.25, value=0.12, step=0.02,
                key="theory_subgroup_disparity",
            )
            subgroups = ["Males (n=120)", "Females (n=110)", "Age < 50 (n=80)", "Age ≥ 50 (n=150)", "Site A (n=90)", "Site B (n=70)"]
            # Base performance with disparity applied to some subgroups
            base_perf = 0.85
            rng_sg = np.random.default_rng(33)
            offsets = np.array([disparity * 0.5, -disparity, disparity * 0.3, -disparity * 0.4, 0.0, -disparity * 0.7])
            perfs = base_perf + offsets
            ci_widths = np.array([0.04, 0.05, 0.06, 0.035, 0.05, 0.07])  # wider for smaller groups

            fig_sg = go.Figure()
            colors_sg = ["#16a34a" if p >= base_perf - 0.01 else "#dc2626" for p in perfs]
            for i, (sg, p, ci_w) in enumerate(zip(subgroups, perfs, ci_widths)):
                fig_sg.add_trace(go.Scatter(
                    x=[p], y=[sg], mode="markers",
                    marker=dict(size=10, color=colors_sg[i]),
                    error_x=dict(type="constant", value=ci_w, color=colors_sg[i]),
                    showlegend=False,
                ))
            fig_sg.add_vline(x=base_perf, line_dash="dash", line_color="#6366f1",
                             annotation_text=f"Overall: {base_perf:.2f}")
            fig_sg.update_layout(
                title=f"Subgroup performance (forest plot) — overall AUROC = {base_perf:.2f}",
                xaxis_title="AUROC", xaxis_range=[0.5, 1.0],
                height=320, margin=dict(t=50, b=40, l=140, r=20), template="plotly_white",
            )
            st.plotly_chart(fig_sg)
            st.markdown(
                "**Train your eye:** Look at the purple dashed line — that's the aggregate AUROC the paper would report. "
                "Now look at the red dots: some subgroups fall well below that line. Increase the disparity slider and watch 'Females' and 'Site B' "
                "drop further from the reference. Notice that Site B also has a **wide CI** — that's not reassurance, it's ignorance (small n). "
                "**In your own results:** if any subgroup's CI lies entirely below the overall line, you have a disparity worth disclosing. "
                "If the CI is wide, you have a subgroup you can't yet evaluate — which is also worth disclosing."
            )

        misconception(
            "Finding that one subgroup performs worse does not necessarily mean the model is biased. It may reflect genuinely different data quality, different signal structure, or insufficient representation in the training set."
        )

        self_check(
            "If a subgroup has only 15 observations and its CI is very wide, should you report that the model 'fails' for that group — or is the honest conclusion that you simply don't have enough evidence?"
        )

        app_connection(
            "The <strong>Explainability</strong> page runs subgroup analysis on the held-out "
            "test set, for the models you mark for reporting, by any text column or any variable "
            "with 20 or fewer distinct values. It shows RMSE (regression) or accuracy "
            "(classification) in each subgroup with a 95% BCa bootstrap interval (200 "
            "resamples), skips subgroups with fewer than 5 rows, and draws the forest plot."
        )


# ══════════════════════════════════════════════════════════════════════════════
# Chapter 6: Statistical Testing
# ══════════════════════════════════════════════════════════════════════════════

def render_statistical_testing():
    intro(
        "A statistical test puts a number on how surprising your data would be if there "
        "were no effect. A test is only meaningful when its assumptions are met and its "
        "results are correctly interpreted. "
        "This chapter covers the tests available in the <strong>Hypothesis Testing</strong> "
        "page and the theory that governs when each is appropriate."
    )

    tabs = st.tabs([
        "Hypothesis Testing Fundamentals",
        "Correlation Tests",
        "Group Comparisons",
        "Categorical Association",
        "Normality Testing",
        "Paired Comparisons",
        "Table 1",
    ])

    # ── Fundamentals ─────────────────────────────────────────────────────────
    with tabs[0]:
        st.markdown("""
A hypothesis test is a formal framework for making decisions about a population
based on sample data. The logic is indirect: rather than proving what *is* true,
you assume the opposite and check whether the data is consistent with that
assumption.
""")

        section("The Null and Alternative Hypotheses")
        st.markdown("""
- **Null hypothesis (H₀):** The default position — typically "no effect," "no
  difference," or "no association." For example: "the mean blood pressure is the
  same in the treatment and control groups."
- **Alternative hypothesis (H₁):** What you're trying to find evidence for —
  "there *is* a difference."

The test asks: *if H₀ were true, how surprising would this data be?*
""")

        section("P-Values: What They Mean (and Don't)")
        st.latex(r"""
        p = P(\text{data as extreme as observed} \mid H_0 \text{ is true})
        """)
        st.markdown("""
The p-value is the probability of obtaining results at least as extreme as the
observed data, *assuming the null hypothesis is true*. It is **not**:

- The probability that H₀ is true. (That would require Bayesian reasoning and a prior.)
- The probability that the result is due to chance. (The result is always what it is.)
- The probability of making a mistake. (That depends on the base rate of true effects.)

A small p-value (typically < 0.05) means the data would be very unlikely *if* H₀
were true, which is taken as evidence against H₀. But the threshold of 0.05 is a
convention, not a physical constant — and a p-value of 0.049 is not meaningfully
different from 0.051.
""")

        section("Type I and Type II Errors")
        st.markdown("""
- **Type I error (false positive):** Rejecting H₀ when it's actually true. The
  probability of this error is α (the significance level, typically 0.05).
- **Type II error (false negative):** Failing to reject H₀ when it's actually false.
  The probability of this is β. **Power** = 1 − β is the probability of correctly
  detecting a true effect.

These are in tension: reducing α (being more conservative) increases β (you miss
more real effects). The main way to reduce both at once is a larger sample (or less
noisy measurement).
""")

        section("Multiple Testing Correction")
        st.markdown(f"""
When you run many tests, the chance of at least one false positive increases rapidly.
With 20 independent tests at α = 0.05, the probability of at least one false positive
is 1 − (1 − 0.05)²⁰ ≈ 64%.

Two common corrections: {cite("Benjamini & Hochberg, 1995")}

**Bonferroni correction:** Divide α by the number of tests (α/m). Simple and
conservative — it controls the Family-Wise Error Rate (FWER, the probability of
*any* false positive). Often too conservative when m is large.

**Benjamini-Hochberg (FDR):** Controls the expected *proportion* of false positives
among rejected tests. Less conservative than Bonferroni and more appropriate when
running many tests (as in feature selection).
""", unsafe_allow_html=True)

        takeaway(
            "A statistically significant result is not necessarily clinically meaningful. "
            "Always report effect sizes (how big is the difference?) alongside p-values "
            "(how confident are we that it's not zero?)."
        )

        app_connection(
            "The <strong>Hypothesis Testing</strong> page reports a p-value with each test, "
            "and an effect measure where the test has one: r² for a correlation, Cramér's V "
            "(or Fisher's odds ratio) for a table, the difference in means for two groups or "
            "pairs, and the group means for several groups. Once you have run more than one "
            "comparison it shows the family-wise error rate and a Bonferroni-adjusted α. "
            "Univariate screening on the <strong>Feature Selection</strong> page and the "
            "p-values in Table 1 use the Benjamini-Hochberg correction."
        )

        references([
            "Wasserstein, R.L. & Lazar, N.A. (2016). The ASA statement on p-values: Context, process, and purpose. *The American Statistician*, 70(2), 129–133.",
            "Benjamini, Y. & Hochberg, Y. (1995). Controlling the false discovery rate. *Journal of the Royal Statistical Society, Series B*, 57(1), 289–300.",
        ])

    # ── Correlation Tests ────────────────────────────────────────────────────
    with tabs[1]:
        st.markdown("""
Correlation tests quantify the strength and direction of the association between
two continuous variables. Three methods are available, each with different
assumptions and appropriate use cases.
""")

        section("Pearson Correlation")
        st.latex(r"""
        r = \frac{\sum_{i=1}^{n}(x_i - \bar{x})(y_i - \bar{y})}
        {\sqrt{\sum_{i=1}^{n}(x_i - \bar{x})^2} \sqrt{\sum_{i=1}^{n}(y_i - \bar{y})^2}}
        """)
        st.markdown("""
The numerator is the **covariance** — the sum of products of deviations from each
variable's mean. When both variables tend to be above their means together (or
below together), the products are positive and *r* is positive. When one tends to
be above while the other is below, the products are negative and *r* is negative.
The denominator normalizes by the standard deviations of both variables, ensuring
*r* always falls between −1 and +1 regardless of the units of measurement.

Pearson's *r* captures only *linear* relationships. It ranges from −1 (perfect
negative linear relationship) through 0 (no linear relationship) to +1 (perfect
positive linear relationship).

**Assumptions:** Both variables are approximately normally distributed, the
relationship is linear, and there are no extreme outliers. If the relationship
is curved (e.g., U-shaped), Pearson's *r* may be near zero even though there is a
strong association.
""")

        section("Spearman Rank Correlation")
        st.markdown("""
Spearman's ρ is the Pearson correlation computed on the *ranks* of the data rather
than the raw values. It measures the strength of any *monotone* relationship (not
just linear). It is robust to outliers and does not require normality.

Use Spearman when:
- The relationship might be monotone but not linear.
- The data is ordinal (ranked) rather than interval.
- There are outliers or skewed distributions.
""")

        section("Kendall's Tau")
        st.markdown("""
Kendall's τ counts the number of *concordant* and *discordant* pairs of observations.
A pair (xᵢ, yᵢ) and (xⱼ, yⱼ) is concordant if xᵢ < xⱼ and yᵢ < yⱼ (or both
greater), and discordant if they disagree. Kendall's τ is often preferred for small
samples and data with many ties; for the same data its values tend to be smaller in
magnitude than Spearman's, so the two are not on the same scale.
""")

        app_connection(
            "The <strong>Hypothesis Testing</strong> page runs the selected correlation "
            "test and reports the coefficient, p-value, and effect size (r²). Results "
            "can be exported directly to Table 1."
        )

    # ── Group Comparisons ────────────────────────────────────────────────────
    with tabs[2]:
        st.markdown("""
Group comparison tests determine whether the distribution of a numeric variable
differs between groups. The choice between parametric and non-parametric tests
depends on whether the normality assumption holds. The Hypothesis Testing page
pre-sets the choice from a normality test in each group (Shapiro-Wilk, or
D'Agostino-Pearson above 5,000 values), and you can override it.
""")

        section("Two-Sample Comparisons")
        st.markdown(f"""
**{TWO_SAMPLE_T_TEST}** compares the means of two independent groups without
assuming that they share a variance:
""")
        st.latex(r"""
        t = \frac{\bar{x}_1 - \bar{x}_2}{\sqrt{\frac{s_1^2}{n_1} + \frac{s_2^2}{n_2}}}
        """)
        st.markdown("""
The numerator (x̄₁ − x̄₂) is the observed difference in group means — the "signal."
The denominator is the **standard error** of that difference, combining the variance
within each group (s₁² and s₂²) and the sample sizes (n₁ and n₂). The ratio
tells you how many standard errors the observed difference is from zero. A large
|t| means the difference is unlikely to have arisen by chance if the true means
were equal. Under H₀ (equal means), *t* follows a t-distribution with degrees of
freedom estimated by the Welch-Satterthwaite approximation. Student's t-test is
the special case that pools the two variances into one, which assumes they are
equal; this app runs the Welch form, as R's `t.test` does by default.

**Assumptions:** Independent observations, approximately normal distributions within
each group (relaxed for large n by the CLT), and continuous outcome. Equal variances
are not assumed.

**Mann-Whitney U test** (also called the Wilcoxon rank-sum test) is the
non-parametric alternative. Instead of comparing means, it tests whether one
group tends to have *larger values* than the other. It works on the ranks rather
than raw values and assumes nothing about the shape of the distributions (it does
assume independent observations). Use it when the data is skewed, ordinal, or has
outliers.

**How this app computes it** (as R 4.6.0's `wilcox.test`):
- The statistic is W: the sum of the first group's ranks minus n₁(n₁ + 1)/2.
  This is the Mann-Whitney U of the first group.
- When both groups have fewer than 50 values, the p-value is **exact**. It counts
  every way the ranks could have been split between the groups. With tied values
  it uses the tied ranks as they are, so the p-value is *exact conditional on the
  ties*.
- With 50 or more values in either group, it uses the normal approximation. The
  variance is corrected for ties, and a continuity correction of 0.5 is applied.
- The result names which of these was used.
""")

        section("Multi-Group Comparisons")
        st.markdown("""
**One-way ANOVA** extends the t-test to three or more groups by comparing the
between-group variance to the within-group variance:
""")
        st.latex(r"""
        F = \frac{\text{MS}_{\text{between}}}{\text{MS}_{\text{within}}}
        = \frac{\sum_{k} n_k (\bar{x}_k - \bar{x})^2 / (K - 1)}
        {\sum_{k}\sum_{i} (x_{ik} - \bar{x}_k)^2 / (n - K)}
        """)
        st.markdown("""
The numerator (MS_between) measures how much the group means (x̄_k) deviate from
the overall mean (x̄), weighted by group size n_k and divided by K − 1 (the number
of groups minus one). The denominator (MS_within) measures how much individual
observations deviate from their own group's mean, divided by n − K. The F-statistic
is their ratio: if the groups truly have the same mean, both numerator and
denominator estimate the same variance, and F ≈ 1. A large F means the group
means are more spread out than you'd expect from the within-group noise alone.

This classic form assumes the groups share one variance. The app runs
**Welch's ANOVA** instead, as R's `oneway.test` does with `var.equal = FALSE`: each
group mean is weighted by n_k / s_k², its own sample size over its own variance,
and the denominator degrees of freedom are adjusted, so unequal variances do not
inflate the false-positive rate.

A significant result tells you that *at least one* group differs — but not *which*
groups differ. That needs post-hoc comparisons; with unequal variances, the
Games-Howell procedure is the usual partner of Welch's ANOVA. The app does not run
post-hoc tests.

**Kruskal-Wallis test** is the non-parametric alternative to ANOVA, based on ranks.
Like Mann-Whitney, it assumes nothing about the shape of the distributions.
""")

        app_connection(
            f"The <strong>Hypothesis Testing</strong> page offers {TWO_SAMPLE_T_TEST} / Mann-Whitney "
            f"for two groups and {K_SAMPLE_ANOVA} / Kruskal-Wallis for multiple groups. The user "
            "selects the grouping variable and outcome, and can toggle between "
            "parametric and non-parametric tests. Results include the test statistic, the "
            "p-value and the group means (and their difference, for two groups)."
        )

    # ── Categorical Association ─────────────────────────────────────────────
    with tabs[3]:
        st.markdown("""
When both variables are categorical (e.g., treatment group vs. outcome category),
correlation and t-tests are inappropriate. Instead, we test whether the distribution
of one variable depends on the level of the other.
""")

        section("Chi-Squared Test of Independence")
        st.markdown("""
The chi-squared test compares the *observed* counts in a contingency table to the
counts you would *expect* if the two variables were independent:
""")
        st.latex(r"""
        \chi^2 = \sum_{i=1}^{r} \sum_{j=1}^{c} \frac{(O_{ij} - E_{ij})^2}{E_{ij}}
        \quad \text{where} \quad E_{ij} = \frac{(\text{row } i \text{ total}) \times (\text{col } j \text{ total})}{n}
        """)
        st.markdown("""
Each cell in the contingency table contributes to the statistic: the squared
difference between observed count *O_ij* and expected count *E_ij*, divided by the
expected count. If the variables are truly independent, observed and expected counts
should be close, and χ² will be small. Large χ² values (with a correspondingly
small p-value) indicate that the variables are associated.

On a 2×2 table the app applies **Yates' continuity correction**, which subtracts 0.5
from each |O − E| before squaring, as R's `chisq.test` does by default. Larger tables
get the uncorrected statistic.

**Assumptions:**
- Observations are independent.
- Expected counts should be ≥ 5 in each cell (a rough guideline). When this is
  violated, the χ² approximation becomes unreliable.
""")

        section("Fisher's Exact Test")
        st.markdown("""
For contingency tables with small expected counts (any expected count below 5),
**Fisher's exact test** computes the *exact* probability of observing the table
(or one less probable) under the null hypothesis of independence, using the
hypergeometric distribution. Unlike the chi-squared test, it makes no large-sample
approximation and is valid for any sample size.

The test is not limited to 2×2 tables. For a larger table it sums the probability
of every table with the same row and column totals that is no more probable than
the observed one. R's `fisher.test` does this with the network algorithm, and so
does this app. Table 1 uses Fisher's exact test for any table with an expected
count below 5. A table too costly to compute exactly (the algorithm has a fixed work
budget) gets R's simulated p-value instead, from 100,000 random tables, and its label
says so. On the Hypothesis Testing page, Fisher's test is a choice for 2×2 tables; it
reports R's estimate of the odds ratio (the conditional maximum-likelihood estimate)
with its exact 95% interval.
""")

        section("Effect Size: Cramér's V")
        st.latex(r"""
        V = \sqrt{\frac{\chi^2}{n \cdot (\min(r, c) - 1)}}
        """)
        st.markdown("""
Cramér's V normalizes the chi-squared statistic to a value between 0 and 1,
where 0 indicates no association and 1 indicates perfect association. The
normalization by min(r, c) − 1 (where r and c are the number of rows and columns)
accounts for the fact that larger tables can produce larger χ² values simply due
to having more cells. The app computes V from the chi-square statistic *without*
Yates' correction, as R's `DescTools::CramerV(correct = FALSE)` does, so on a 2×2
table V is not shrunk by the correction applied to the test.

Guidelines for interpreting V: Cohen's benchmarks of 0.1 (small), 0.3 (medium) and
0.5 (large) apply to a table with two rows or two columns. For larger tables the
benchmarks are smaller: divide them by √(min(r, c) − 1). Fields also differ in what
counts as a large association.
""")

        app_connection(
            "The <strong>Hypothesis Testing</strong> page offers the chi-squared test (with "
            "Yates' correction on a 2×2 table) and, for a 2×2 table, Fisher's exact test. It "
            "displays the contingency table, the test statistic (or Fisher's odds ratio), the "
            "p-value, and Cramér's V. Results can be exported to Table 1."
        )

    # ── Normality Testing ────────────────────────────────────────────────────
    with tabs[4]:
        st.markdown(f"""
Normality tests evaluate whether a variable's distribution is consistent with
a Gaussian distribution. They are often used to decide whether parametric tests
(which assume normality) are appropriate, and this app does that: Table 1 and the
Hypothesis Testing page pre-set their choice of test from one rule: Shapiro-Wilk up to
5,000 values, D'Agostino-Pearson above 5,000, on every value. The practice
has known costs. The pretest misses real departures in small samples and flags
trivial ones in large samples, and choosing the test from the same data changes the
error rates of the test that follows. {cite("Rochon et al., 2012")}
""", unsafe_allow_html=True)

        section("Shapiro-Wilk Test")
        st.markdown("""
The Shapiro-Wilk test is the most powerful normality test for small to moderate
sample sizes (n < 5,000). The null hypothesis is that the data *is* normally
distributed. A significant p-value (< 0.05) rejects normality.

**Important caveat:** With large samples (n > 500), the Shapiro-Wilk test becomes
very sensitive and will reject normality for trivial deviations that have no
practical impact on your analysis. At n = 5,000, even a tiny skew will produce
a significant result. In these cases, visual inspection (Q-Q plots, histograms)
is more informative than the formal test.
""")

        section("When Normality Matters — and When It Doesn't")
        st.markdown("""
Normality is required for:
- **Exact** inference in small-sample linear regression (confidence intervals, p-values).
- Parametric tests (t-test, ANOVA) with small samples.

Normality is *not* required for:
- **Large-sample** inference (the CLT ensures approximate normality of test statistics).
- Tree-based or neural network predictions.
- Descriptive statistics.

As a practical rule: if n > 30 per group, the Central Limit Theorem makes
parametric tests robust to moderate non-normality. If n < 30 or the data is
heavily skewed, use non-parametric alternatives.
""")

        app_connection(
            "The <strong>Hypothesis Testing</strong> page tests any numeric variable with "
            "Shapiro-Wilk up to 5,000 values and D'Agostino-Pearson above 5,000, on every "
            "value, the same rule Table 1 uses. Shapiro-Wilk's p-value approximation holds "
            "only up to 5,000 values (R's shapiro.test refuses more); D'Agostino-Pearson, "
            "built from skewness and kurtosis, is meant for large samples. "
            "The result includes the test statistic, p-value, and guidance on whether to use "
            "parametric or non-parametric tests downstream."
        )

        references([
            "Rochon, J., Gondan, M., & Kieser, M. (2012). To test or not to test: Preliminary assessment of normality when comparing two independent samples. *BMC Medical Research Methodology*, 12, 81.",
        ])

    # ── Paired Comparisons ───────────────────────────────────────────────────
    with tabs[5]:
        st.markdown("""
Paired comparisons are used when measurements come in natural pairs — before/after
treatment, left eye/right eye, or matched case-control designs.
""")

        section("Paired t-Test")
        st.markdown("""
The paired t-test works by computing the *difference* within each pair and then
testing whether the mean difference is zero:
""")
        st.latex(r"""
        t = \frac{\bar{d}}{s_d / \sqrt{n}} \quad \text{where} \quad d_i = x_{i,\text{after}} - x_{i,\text{before}}
        """)
        st.markdown("""
Each pair yields a difference d_i (after minus before). The test statistic is the
mean of these differences (d̄) divided by their standard error (s_d/√n, where s_d
is the standard deviation of the differences). Essentially, it reduces a two-sample
problem to a one-sample test on the differences.

By working with differences, the test removes the stable differences between subjects.
This makes it much more powerful than an unpaired test when the pairing structure
is real — a treatment effect of 2 points might be undetectable with an unpaired
test (because between-subject variability is large) but easily significant with
a paired test (because within-subject variability is small).

**Assumption:** The differences *d_i* are approximately normally distributed.
""")

        section("Wilcoxon Signed-Rank Test")
        st.markdown("""
The non-parametric alternative to the paired t-test. Instead of assuming normally
distributed differences, it ranks the absolute differences and compares the sum
of positive ranks to the sum of negative ranks. Use it when differences are
skewed or have outliers.

**How this app computes it** (as R 4.6.0's `wilcox.test`):
- The statistic is V: the sum of the ranks of the positive differences. With
  tied differences V can end in .5.
- With fewer than 50 pairs (zero differences included in the count), the p-value
  is **exact**. It counts every way the signs could fall on the ranks. Tied
  differences keep their shared (average) rank, and zero differences are ranked
  with the rest and then left out of the sign flips. So with ties or zeros the
  p-value is *exact conditional on the observed ranks*.
- With 50 or more pairs it uses the normal approximation. Zero differences are
  dropped, the variance is corrected for ties, and a continuity correction of 0.5
  is applied.
- The result names which of these was used.

Other software can give other numbers on the same tied data. R before 4.6 used
the normal approximation whenever there were ties or zeros. SciPy's defaults
drop zero differences before ranking, report the smaller of the two rank sums
instead of V, and use the normal approximation (without continuity correction)
for tied data above 13 differences. For small samples with ties, the exact
conditional p-value is the better answer: it uses the data's real ranks and
needs no large-sample approximation.
""")

        app_connection(
            "The <strong>Hypothesis Testing</strong> page offers paired t-test and "
            "Wilcoxon signed-rank test. Select two variables representing paired "
            "measurements (e.g., pre/post), and the app computes the test, reports "
            "results, and allows export to Table 1."
        )

    # ── Table 1 ──────────────────────────────────────────────────────────────
    with tabs[6]:
        st.markdown("""
Table 1 is the standard summary table in biomedical publications. It describes
the study population — typically stratified by group (treatment vs. control,
responders vs. non-responders) — with descriptive statistics for each variable, and
often with between-group p-values or standardized mean differences.
""")

        section("What Goes in Table 1")
        st.markdown(f"""
For each variable:
- **Continuous variables:** Mean ± SD (if approximately normal) or Median [IQR]
  (if skewed). The appropriate summary depends on the distribution.
- **Categorical variables:** Count (percentage) per level.

For each variable, a between-group test is applied:
- **Continuous, normal:** {TWO_SAMPLE_T_TEST} (or {K_SAMPLE_ANOVA} for >2 groups).
- **Continuous, non-normal:** Mann-Whitney U (or Kruskal-Wallis).
- **Categorical:** Chi-squared test, with Yates' correction on a 2×2 table; Fisher's
  exact test when any expected count is below 5, for a table of any size.

**How the app decides "normal":** a Shapiro-Wilk test at α = 0.05 (D'Agostino-Pearson
above 5,000 values); a variable with fewer than 8 values is treated as non-normal. The
summary (mean ± SD or median [IQR]) follows the test on the whole column, and the
parametric test is used only if every group passes.

By default the p-values are adjusted with the Benjamini-Hochberg procedure and shown
as q-values. For two groups you can add the **standardized mean difference** (SMD):
|m₁ − m₂| / √((s₁² + s₂²)/2) for a continuous variable, and the multivariate version
of Yang and Dalton (2012) for a categorical one.
""")

        section("Choosing the Right Test Per Variable")
        st.markdown("""
The test choice is driven by:
1. **Variable type:** Continuous vs. categorical.
2. **Distribution:** Normal vs. non-normal (for continuous variables).
3. **Number of groups:** Two vs. three or more.
4. **Sample size:** Small samples may require exact tests (Fisher's) or
   non-parametric alternatives.

A common mistake is applying the same test (usually the t-test) to every variable
regardless of type and distribution. This produces misleading p-values — for example,
with small groups and heavy skew, the t-test's error rates drift from their nominal
values, and the means it compares can be pulled by a few extreme values.
""")

        section("Table 1 Is Descriptive, Not Inferential")
        st.markdown(f"""
Despite the p-values, Table 1 is fundamentally *descriptive* — it characterizes
your study population. The p-values describe baseline balance, not treatment effects.
In a randomized trial, baseline differences are due to chance by design, so testing
them answers a question whose answer is already known; CONSORT advises against such
tests. {cite("Moher et al., 2010")}

In an observational study, do not choose confounders by their Table 1 p-values. A
p-value reflects the sample size as much as the size of the imbalance, and confounding
depends on how a variable relates to both the exposure and the outcome. Choose
adjustment variables on subject-matter grounds. To describe imbalance, the SMD is more
useful than a p-value; an SMD above 0.1 is a common flag.
{cite("Austin, 2009")} {cite("Vandenbroucke et al., 2007")}
""", unsafe_allow_html=True)

        app_connection(
            "Table 1 is generated on the <strong>EDA</strong> page, from the training rows. "
            "Tests added on the <strong>Hypothesis Testing</strong> page, which uses all rows, "
            "are attached to it for the export. The <strong>Report Export</strong> page rebuilds "
            "Table 1 from the analysis cohort (the rows the models were fitted and evaluated "
            "on) and the final predictor set, includes it in the LaTeX report, and offers it "
            "as CSV and LaTeX downloads."
        )

        references([
            "Moher, D., Hopewell, S., Schulz, K.F., et al. (2010). CONSORT 2010 explanation and elaboration: Updated guidelines for reporting parallel group randomised trials. *BMJ*, 340, c869.",
            "Vandenbroucke, J.P., von Elm, E., Altman, D.G., et al. (2007). Strengthening the Reporting of Observational Studies in Epidemiology (STROBE): Explanation and elaboration. *PLoS Medicine*, 4(10), e297.",
            "Austin, P.C. (2009). Balance diagnostics for comparing the distribution of baseline covariates between treatment groups in propensity-score matched samples. *Statistics in Medicine*, 28(25), 3083–3107.",
            "Yang, D. & Dalton, J.E. (2012). A unified approach to measuring the effect size between two groups using SAS. *SAS Global Forum 2012*, paper 335.",
        ])


# ══════════════════════════════════════════════════════════════════════════════
# Chapter 7: Sensitivity & Robustness
# ══════════════════════════════════════════════════════════════════════════════

def render_sensitivity():
    intro(
        "A result that changes a lot with a different random seed or a slightly "
        "different sample is fragile. Sensitivity analysis "
        "quantifies how stable your findings are and where fragility lurks. "
        "This covers the theory behind the <strong>Sensitivity Analysis</strong> page."
    )

    tabs = st.tabs([
        "Seed Sensitivity",
        "Feature Dropout",
        "Bootstrap Stability",
        "Interpreting Stability",
    ])

    # ── Seed Sensitivity ─────────────────────────────────────────────────────
    with tabs[0]:
        st.markdown("""
Many steps in the ML pipeline involve randomness: the train/test split, the
initialization of neural network weights, the bootstrap samples in bagging, the
feature subsets in random forests. The **random seed** controls all of these. A
different seed produces a different split, different initialization, and potentially
different results.
""")

        section("Why Seed Matters")
        st.markdown("""
If your model's performance changes substantially with a different seed, it means
the result is sensitive to the particular random partition of the data. This
instability can arise from:

- **Small sample size:** With few observations, the train/test split has a large
  effect on which patterns the model sees.
- **High variance models:** Neural networks and unpruned trees are more affected
  by random initialization and different training sets.
- **Noisy data:** When the signal-to-noise ratio is low, different samples of the
  noise produce different apparent patterns.
- **Class imbalance:** A different split may produce a held-out part with a different
  (and unrepresentative) class distribution.
""")

        section("How the App Tests Seed Sensitivity")
        st.markdown("""
The app retrains the selected model across several seeds (8 by default, from 3 to 20).
It pools the development rows (training and validation), and for each seed:

1. A new split of those rows is drawn, holding out as many rows as the validation set.
2. The model is retrained from scratch on the new training part.
3. Performance metrics are computed on the held-out part.

The sealed test rows are not in the pool, so they are never trained on or scored here.

The result is a distribution of metric values across seeds, from which the app
computes the mean, standard deviation, and **coefficient of variation** (shown as
"CV (%)" — not to be confused with cross-validation):
""")
        st.latex(r"""
        \text{CV} = \frac{\sigma_{\text{metric}}}{\mu_{\text{metric}}} \times 100\%
        """)
        st.markdown("""
The coefficient of variation expresses the standard deviation as a percentage of
the mean. The app labels it with its own rules of thumb, not cut-offs from the
literature:

- **CV < 2%:** Highly robust — results are stable across random splits.
- **CV 2–5%:** Moderately robust — some variation, acceptable for most applications.
- **CV 5–10%:** Some instability — consider ensemble methods, larger training sets, or
  simpler models.
- **CV > 10%:** Unstable — the result should not be reported as a single number
  without the variation range.

The coefficient of variation suits metrics that stay well away from zero, such as RMSE
or AUC. For R², which can be near zero or negative, it can be huge or meaningless; read
the standard deviation and the range instead.
""")

        with st.expander("🧮 Interactive: See how seed choice affects reported performance"):
            seed_noise = st.slider(
                "Signal-to-noise ratio (lower = noisier, more seed-sensitive)",
                min_value=0.5, max_value=5.0, value=1.5, step=0.5, key="theory_seed_snr",
            )
            seed_n = 60
            n_seeds = 10
            seed_scores = []
            for s in range(n_seeds):
                rng_s = np.random.default_rng(s * 7 + 3)
                X_s = rng_s.standard_normal((seed_n, 2))
                y_s = seed_noise * X_s[:, 0] + rng_s.normal(0, 1, seed_n)
                # Random 70/30 split
                idx_s = rng_s.permutation(seed_n)
                split = int(seed_n * 0.7)
                X_tr_s, y_tr_s = X_s[idx_s[:split]], y_s[idx_s[:split]]
                X_te_s, y_te_s = X_s[idx_s[split:]], y_s[idx_s[split:]]
                X_tr_aug_s = np.column_stack([np.ones(X_tr_s.shape[0]), X_tr_s])
                X_te_aug_s = np.column_stack([np.ones(X_te_s.shape[0]), X_te_s])
                beta_s = np.linalg.lstsq(X_tr_aug_s, y_tr_s, rcond=None)[0]
                y_pred_s = X_te_aug_s @ beta_s
                ss_res_s = np.sum((y_te_s - y_pred_s) ** 2)
                ss_tot_s = np.sum((y_te_s - np.mean(y_te_s)) ** 2)
                seed_scores.append(1 - ss_res_s / max(ss_tot_s, 1e-10))

            cv_pct = np.std(seed_scores, ddof=1) / max(abs(np.mean(seed_scores)), 1e-10) * 100
            stability = "Highly robust" if cv_pct < 2 else "Moderately robust" if cv_pct < 5 else "Some instability" if cv_pct < 10 else "Unstable"
            bar_colors = ["rgba(220, 38, 38, 0.7)" if s == min(seed_scores) or s == max(seed_scores) else "rgba(99, 102, 241, 0.7)" for s in seed_scores]

            fig_seed = go.Figure()
            fig_seed.add_trace(go.Bar(x=[f"Seed {i}" for i in range(n_seeds)], y=seed_scores, marker_color=bar_colors))
            fig_seed.add_hline(y=np.mean(seed_scores), line_dash="dash", line_color="#16a34a",
                               annotation_text=f"Mean = {np.mean(seed_scores):.3f}")
            fig_seed.update_layout(
                title=f"R² across {n_seeds} seeds — CV = {cv_pct:.1f}% ({stability})",
                yaxis_title="R²", height=300,
                margin=dict(t=50, b=30, l=50, r=20), template="plotly_white",
            )
            st.plotly_chart(fig_seed)
            st.markdown(
                "**Train your eye:** The red bars are the best and worst seeds — they define the range of results you might have reported. "
                "Slide the signal-to-noise ratio down: the bars spread apart, the CV% climbs, and the stability label shifts from 'Highly robust' toward 'Unstable.' "
                "(This demo scores R², so at low signal its CV% grows large partly because the mean R² nears zero.) "
                "**The key question:** would you feel comfortable putting the best red bar in a paper? "
                "If the worst red bar would tell a different story, you should report the mean ± SD across seeds, not a single run."
            )

        misconception(
            "A single lucky seed is not evidence of a reliable model. If results move substantially when the split changes, the uncertainty belongs in the scientific story."
        )

        self_check(
            "If a model looks excellent under one seed but mediocre under several others, what should you report: the best run, the average behavior, or both — and why?"
        )

        app_connection(
            "The <strong>Sensitivity Analysis</strong> page displays a bar chart of "
            "performance across seeds, the CV percentage with a color-coded stability "
            "rating, and a full results table. For publication, report the mean ± SD "
            "across seeds rather than a single-seed result."
        )

    # ── Feature Dropout ────────────────────────────────────────────────────
    with tabs[1]:
        st.markdown("""
Feature dropout analysis removes one feature at a time, retrains the model, and
measures the change in performance. It complements SHAP and permutation importance,
which describe one fitted model, by asking what a model refit without the feature can
do. None of the three is causal: they describe the model, not the biology.
""")

        section("How Feature Dropout Differs from Permutation Importance")
        st.markdown("""
Permutation importance shuffles a feature's values and measures the effect on
predictions *without retraining*. This is fast but has a limitation: the model
was trained with that feature present, so its internal structure still "expects"
it. Shuffling creates unrealistic data points (e.g., a 25-year-old with the
income of a 60-year-old) that the model was never trained to handle.

Feature dropout takes the other approach: it *removes* the feature's information and
*retrains from scratch*. This measures what the model would have learned *if the
feature had never been available*. It is slower (one full retraining per feature)
but answers a different question: "Does the model need this feature, or can it
reconstruct the same information from other features?" In this app, the feature is
replaced by a constant on every row (its training median, or its most frequent value),
the preprocessing and the model are refit on the training rows, and the validation rows
are scored.
""")

        section("Interpreting Dropout Results")
        st.markdown("""
Three outcomes are possible when feature *j* is removed:

- **Performance drops clearly:** Feature *j* carries signal that no other feature can
  substitute for. The model needs it.
- **Performance is unchanged:** Feature *j* is either redundant (its information is
  captured by other features) or irrelevant (it was never useful). Either way, the
  model does not need it to predict — though a covariate you need for interpretation
  or adjustment may still belong in the model.
- **Performance improves:** the feature may have been adding noise or helping the
  model overfit. A small improvement can also be chance: each refit and the single
  validation split have their own noise, so check it across seeds before acting on it.

Be careful with the last case. Dropping a feature *because* its validation score rose
is a modeling choice made on the validation rows, so confirm it across seeds. For a
model marked for reporting whose test set has been opened, the page can also show the
test-set scores. Never drop a feature because its test score rose: that makes the test
set part of model selection, and the test score is then no longer an honest estimate.
""")

        app_connection(
            "The <strong>Sensitivity Analysis</strong> page runs feature dropout for the "
            "selected model on the first features in column order: 15 by default, up to 30. "
            "It shows a bar chart of performance change per feature (the chosen metric on the "
            "validation rows), highlighting features whose removal improves performance. "
            "This complements the SHAP analysis from the Explainability page."
        )

    # ── Bootstrap Stability ──────────────────────────────────────────────────
    with tabs[2]:
        st.markdown(f"""
The bootstrap is a resampling method that estimates the sampling distribution of
a statistic by repeatedly sampling *with replacement* from the
data. {cite("Efron & Tibshirani, 1993")}
""", unsafe_allow_html=True)

        section("How the Bootstrap Works")
        st.markdown("""
Given a dataset of *n* observations:

1. Draw a sample of *n* observations *with replacement* (some observations appear
   multiple times, others not at all — on average, about 63.2% of unique observations
   appear in each bootstrap sample).
2. Compute the statistic of interest (e.g., AUROC, RMSE) on this bootstrap sample.
3. Repeat *B* times (typically B = 1,000).
4. The distribution of the *B* statistics approximates the sampling distribution.
""")

        section("Bootstrap Confidence Intervals")
        st.markdown("""
From the bootstrap distribution, confidence intervals can be constructed:

**Percentile method:** Use the 2.5th and 97.5th percentiles of the bootstrap
distribution as the 95% CI. Simple and intuitive, but can have poor coverage
when the bootstrap distribution is skewed.

**BCa (Bias-Corrected and accelerated):** Adjusts for both bias and skewness in
the bootstrap distribution. In theory it is more accurate than the percentile method
(it is "second-order accurate"), though with very small samples any bootstrap interval
can fall short of 95% coverage. This is the method the app uses. Its acceleration
term comes from a full jackknife: the statistic is recomputed with each row left out
in turn, for every row.
""")
        st.latex(r"""
        \text{CI}_{95\%}^{\text{BCa}} = \left[\hat{\theta}^*_{(\alpha_1)}, \;\hat{\theta}^*_{(\alpha_2)}\right]
        """)
        st.markdown(f"""
Here *θ̂*_(α₁)* and *θ̂*_(α₂)* are adjusted percentiles of the bootstrap distribution.
The adjustment accounts for the fact that the bootstrap distribution may not be
centered on the true parameter (bias correction), and that its spread can change with
the value of the statistic, which makes it lopsided (acceleration). {cite("DiCiccio & Efron, 1996")}
""", unsafe_allow_html=True)

        with st.expander("🧮 Interactive: Watch the bootstrap distribution build up"):
            boot_B = st.slider(
                "Number of bootstrap resamples (B)",
                min_value=20, max_value=1000, value=200, step=20, key="theory_boot_B",
            )
            rng_b = np.random.default_rng(99)
            # Toy dataset: skewed metric to show asymmetric CI
            sample_data = rng_b.exponential(scale=5.0, size=40)

            boot_means = []
            for b in range(boot_B):
                resample = rng_b.choice(sample_data, size=len(sample_data), replace=True)
                boot_means.append(np.mean(resample))

            ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
            obs_mean = np.mean(sample_data)

            fig_boot = go.Figure()
            fig_boot.add_trace(go.Histogram(
                x=boot_means, nbinsx=min(40, boot_B // 5),
                marker_color="rgba(99, 102, 241, 0.6)",
                marker_line=dict(color="rgba(99, 102, 241, 1)", width=1),
            ))
            fig_boot.add_vline(x=obs_mean, line_dash="dash", line_color="#dc2626",
                               annotation_text=f"Observed mean: {obs_mean:.2f}")
            fig_boot.add_vline(x=ci_lo, line_dash="dot", line_color="#16a34a",
                               annotation_text=f"2.5%: {ci_lo:.2f}")
            fig_boot.add_vline(x=ci_hi, line_dash="dot", line_color="#16a34a",
                               annotation_text=f"97.5%: {ci_hi:.2f}")
            fig_boot.update_layout(
                title=f"Bootstrap distribution of the mean (B = {boot_B})",
                xaxis_title="Bootstrap mean", yaxis_title="Count",
                height=300, margin=dict(t=50, b=30, l=50, r=20), template="plotly_white",
            )
            st.plotly_chart(fig_boot)
            st.markdown(
                f"**Train your eye:** The green dotted lines mark the 95% CI: [{ci_lo:.2f}, {ci_hi:.2f}]. "
                "Start at B = 20: the histogram is choppy and the CI boundaries jump around. "
                "Slide B up to 500+: the shape stabilizes, the ends of the interval stop jumping, and you can see the slight **right skew** in the distribution. "
                "The interval does not get narrower with more resamples: its width is set by the sample size (40 here), and B only removes the simulation noise. "
                "The skew means the upper and lower CI bounds are not equidistant from the mean — "
                "this is exactly why BCa correction exists (the green lines here are simple percentile bounds). "
                "**In your own results:** overlapping bootstrap CIs for two models do not show that the models perform the same, "
                "and overlap is not a test of their difference: models scored on the same test rows can differ reliably "
                "even when their intervals overlap."
            )

        misconception(
            "A 95% bootstrap confidence interval does not mean there is a 95% probability that the true value lies inside this one realized interval. It means the interval-generating procedure is designed to capture the true value about 95% of the time over repeated samples."
        )

        self_check(
            "Two models differ by 0.01 in AUROC and their bootstrap confidence intervals overlap heavily. Overlap is not a test of their difference — so what would you look at to judge whether one model is truly better?"
        )

        app_connection(
            "<strong>Train &amp; Compare</strong> computes 95% BCa bootstrap intervals "
            "(1,000 resamples of the test rows) for the models you mark for reporting, once "
            "the test set is opened. Before that, the spread across cross-validation folds "
            "shows how much the scores move. Subgroup intervals on the Explainability page "
            "use 200 resamples."
        )

        references([
            "Efron, B. & Tibshirani, R.J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall/CRC.",
            "DiCiccio, T.J. & Efron, B. (1996). Bootstrap confidence intervals. *Statistical Science*, 11(3), 189–228.",
        ])

    # ── Interpreting Stability ───────────────────────────────────────────────
    with tabs[3]:
        st.markdown("""
Stability results require judgment to interpret. Not all instability is bad, and
not all stability is good.
""")

        section("Stable Results: When to Trust Them")
        st.markdown("""
A model that produces consistent metrics across seeds and tight bootstrap CIs is
reliable in the sense that *this particular dataset and method consistently produce
this result*. But consistency is necessary, not sufficient: a model can be stably
bad (consistently mediocre performance) or stably overfit (consistently memorizing
noise).

Check stability alongside *absolute* performance: a model with AUROC 0.92 ± 0.01
is both good and stable. A model with AUROC 0.55 ± 0.01 is stable but useless.
""")

        section("Unstable Results: What They Tell You")
        st.markdown("""
Instability is a signal that your analysis is data-limited in some way:

- **All models unstable:** The dataset is probably too small or too noisy for reliable
  prediction. Consider whether the prediction task is feasible.
- **Only complex models unstable:** Simpler models (Ridge, logistic) are stable but
  complex ones (neural net, deep trees) are not. The complex models don't have
  enough data to learn their additional parameters reliably.
- **Feature importance unstable:** Different seeds produce different "top features."
  This means no individual feature has a strong, robust signal — the model is
  finding different weak patterns in each split.
""")

        section("Reporting Sensitivity Results")
        st.markdown("""
For publication, sensitivity analysis transforms a single number into a
credible range:

- Report metrics as **mean ± SD across seeds** (e.g., "AUROC: 0.87 ± 0.03 across
  8 random seeds").
- Report **bootstrap 95% CIs** alongside point estimates (e.g., "RMSE: 4.2 [3.8, 4.7]").
- If feature importance is unstable, report the *consensus* features (those
  consistently in the top ranks) rather than a single ranking.
""")

        app_connection(
            "The <strong>Sensitivity Analysis</strong> page provides the raw material "
            "for these reporting patterns: seed sensitivity results with coefficients of "
            "variation, and feature dropout impact charts. The <strong>Train &amp; Compare</strong> "
            "page provides bootstrap intervals for the test-set metrics of the models you mark."
        )


# ══════════════════════════════════════════════════════════════════════════════
# Chapter 8: Reporting Standards (TRIPOD)
# ══════════════════════════════════════════════════════════════════════════════

def render_reporting():
    intro(
        "The app's last step is a report you can defend and reproduce. Reporting "
        "standards like TRIPOD+AI exist because readers need to assess <em>how</em> you "
        "built your model, not just <em>how well</em> it performed. This chapter explains "
        "the standard the <strong>Report Export</strong> page helps you meet."
    )

    tabs = st.tabs([
        "TRIPOD+AI Guidelines",
        "Methods Section Writing",
        "Reproducibility",
    ])

    # ── TRIPOD+AI ────────────────────────────────────────────────────────────
    with tabs[0]:
        st.markdown(f"""
**TRIPOD** (Transparent Reporting of a multivariable prediction model for Individual
Prognosis Or Diagnosis) is a reporting checklist for prediction model studies,
written by an international group of methodologists to address poor reporting in
prediction modeling research. The 2015 statement had 22 items. {cite("Collins et al., 2015")}
In 2024 it was replaced by **TRIPOD+AI**: 27 items (52 with their sub-items) that
cover regression and machine-learning models alike, and a separate 13-item checklist
for abstracts. Its authors ask that the 2015 checklist no longer be used.
{cite("Collins et al., 2024")}
""", unsafe_allow_html=True)

        section("Why TRIPOD+AI Exists")
        st.markdown("""
Systematic reviews have found that most published prediction model studies fail
to report basic information needed to evaluate or reproduce the work:

- Many studies don't report how missing data was handled.
- Most don't describe the sample size relative to the number of predictors.
- Few describe the full modeling process (feature selection, hyperparameter tuning).
- Performance is often reported without confidence intervals or on training data only.

TRIPOD+AI gives a standard checklist so that readers and future researchers can
evaluate the quality and applicability of a prediction model. It describes what to
report, not how to build the model.
""")

        section("Key TRIPOD+AI Items")
        st.markdown("""
The items span the whole study, section by section. Some of the main ones:

**Title & Abstract (1–2):**
- Identify the study as developing or evaluating a prediction model, and name the
  target population and the outcome.
- Write the abstract to the 13-item TRIPOD+AI for Abstracts checklist.

**Methods (5–17):**
- The data sources and dates, the setting, and the eligibility criteria.
- Data preparation and quality checks (7), the outcome and its time horizon (8a),
  and how the predictors were chosen and defined (9a–9b).
- How the sample size was arrived at (10) and how missing data were handled (11).
- How the data were partitioned, how predictors were handled, the model type with
  its reason, tuning and internal validation, and every performance measure (12a–12e).
- New in TRIPOD+AI: class imbalance methods (13), fairness (14) and what the model
  outputs, with how any threshold was chosen (15).

**Open science and patient involvement (18–19):**
- Funding, conflicts of interest, protocol, registration, and data and code sharing.
- Any patient and public involvement, or a statement that there was none.

**Results (20–24):**
- The flow of participants, often as a flow diagram, and their characteristics
  (**Table 1**).
- The participants and outcome events in each analysis, and the full model.
- Performance with confidence intervals, including in key subgroups. For a
  probability model that means discrimination (AUROC) and calibration (a calibration
  plot, with the calibration slope and calibration-in-the-large).

**Discussion (25–27):**
- An overall interpretation, including fairness, and the limitations.
- How the model would be used in practice, and the next steps for research.
""")

        app_connection(
            "The <strong>Report Export</strong> page lists every TRIPOD+AI item and abstract "
            "item, and reads each one from the record the app keeps for it: the split, the "
            "preprocessing, the training record, the opened test set, the bootstrap "
            "intervals, Table 1, the flow diagram. An item is <strong>covered</strong> only "
            "when that record holds all of what the item asks (for example how missing data "
            "were handled, or how the data were partitioned), <strong>partly</strong> when the "
            "app has some of it and you add the rest, and <strong>yours</strong> when the app "
            "cannot know it, such as funding, ethics approval, data sharing or patient "
            "involvement. The count above the table covers only the items the app can help "
            "with. The generated methods section is structured to address these items."
        )

        references([
            "Collins, G.S., Reitsma, J.B., Altman, D.G., & Moons, K.G.M. (2015). Transparent Reporting of a multivariable prediction model for Individual Prognosis or Diagnosis (TRIPOD): The TRIPOD Statement. *Annals of Internal Medicine*, 162(1), 55–63.",
            "Collins, G.S., Moons, K.G.M., Dhiman, P., et al. (2024). TRIPOD+AI statement: Updated guidance for reporting clinical prediction models that use regression or machine learning methods. *BMJ*, 385, e078378.",
            "Moons, K.G.M., Altman, D.G., Reitsma, J.B., et al. (2015). Transparent Reporting of a multivariable prediction model for Individual Prognosis or Diagnosis (TRIPOD): Explanation and Elaboration. *Annals of Internal Medicine*, 162(1), W1–W73. (The TRIPOD+AI authors still point to it for background and examples.)",
        ])

    # ── Methods Section ──────────────────────────────────────────────────────
    with tabs[1]:
        st.markdown("""
Readers judge a prediction model largely by its methods section: whether the methods
are defensible, and described well enough to repeat. Systematic reviews of prediction
model studies repeatedly find methods described too vaguely to do either.
""")

        section("What a Complete Methods Section Contains")
        st.markdown("""
A defensible methods section addresses (at minimum):

**Study Population:**
- Data source and collection period.
- Inclusion/exclusion criteria.
- Sample size and number of events.

**Predictors:**
- How candidate predictors were selected.
- How continuous predictors were handled (transformations, binning).
- How categorical predictors were encoded.
- How missing data was handled (mechanism assumed, method used).

**Modeling:**
- Model type(s) and why chosen.
- Feature selection method and rationale.
- Hyperparameter tuning approach (cross-validation, grid search).
- Software and package versions.

**Evaluation:**
- How data was split (holdout ratio, stratification, random seed).
- Performance metrics and why each was chosen.
- How confidence intervals were computed (bootstrap parameters).
- How calibration was assessed.

**Sensitivity:**
- How stability was assessed (seed sensitivity, cross-validation variability).
""")

        section("Common Pitfalls")
        st.markdown("""
- **"We used machine learning to predict X."** Which algorithm? Which settings?
- **"Features were selected based on clinical relevance."** How? By whom? Any statistical validation?
- **"The model was validated."** On what data? Train or test? How was the split done?
- **"We achieved 95% accuracy."** With what confidence interval? On balanced or imbalanced classes?

The methods section generated by the app aims to avoid these pitfalls by recording
the decisions you made throughout the workflow. Read it and correct it: it describes
what the app logged, not what you intended.
""")

        app_connection(
            "The <strong>Report Export</strong> page generates a draft methods section "
            "that reflects your actual workflow: which features were selected and how, "
            "which preprocessing was applied to each model, which metrics were computed, "
            "and which sensitivity analyses were run. It is a starting point that you "
            "should review and adapt for your specific study context."
        )

    # ── Reproducibility ──────────────────────────────────────────────────────
    with tabs[2]:
        st.markdown("""
Reproducibility means that another researcher, given your data and description,
can arrive at the same results. This is the minimum standard for scientific
credibility — yet many published ML studies do not meet it.
""")

        section("What Makes a Study Reproducible")
        st.markdown("""
At minimum:
- **The exact data** (or a synthetic equivalent) is available.
- **The code** (or a complete algorithmic description) is available.
- **The random seeds** are reported for all stochastic steps.
- **Package versions** are documented (different versions can produce different results).
- **The full pipeline** (including preprocessing) is described, not just the model.
""")

        section("Session Files (.tmllab)")
        st.markdown("""
The sidebar's **Download Session** button saves the analysis as a `.tmllab` file: a
ZIP archive of plain data files (Parquet tables and JSON settings). It holds:

- The data you uploaded, and the datasets you built from it.
- Your configuration choices (outcome, feature selections, preprocessing settings) and
  the methodology log.
- The sealed test set's row labels, its share and its seed.
- The coaching notes and the record of what was run.

Trained models and fitted pipelines are **not** saved. **Upload Session File** restores
the data and settings, and you retrain on Train & Compare; retraining from the saved
settings should reproduce the original results. Because the file holds no executable
code, it is safe to open, and pandas can read it outside the app. Old `.pkl` session
files are refused.
""")

        section("CONSORT-Style Flow Diagrams")
        st.markdown("""
The app generates a flow diagram showing how data moved through the pipeline:
how many observations were in the original dataset, how many were excluded (and why),
how many ended up in training vs. test sets, and how many were used for each analysis.
This is modeled on the CONSORT flow diagram used in randomized controlled trials.
TRIPOD+AI asks you to report the flow of participants (item 20a), and a diagram is the usual way.
""")

        app_connection(
            "The <strong>Report Export</strong> page's ZIP holds the report draft, the metrics "
            "and predictions, the plots, a LaTeX version, and a manifest that records software "
            "versions, seeds and a hash of the data. It can also hold the fitted models and "
            "pipelines as joblib files; those load only with matching library versions, and, "
            "like any pickle, should be opened only from a trusted source. The TRIPOD+AI checklist "
            "downloads separately, the flow diagram is generated in its own panel, and the "
            "session itself is saved from the sidebar."
        )


# ══════════════════════════════════════════════════════════════════════════════
# Dispatch
# ══════════════════════════════════════════════════════════════════════════════

CHAPTER_RENDERERS = {
    "Data Quality & Assumptions": render_data_quality,
    "Feature Engineering & Selection": render_feature_engineering,
    "Model Families": render_model_families,
    "Preprocessing Theory": render_preprocessing,
    "Evaluation & Validation": render_evaluation,
    "Statistical Testing": render_statistical_testing,
    "Sensitivity & Robustness": render_sensitivity,
    "Reporting Standards (TRIPOD)": render_reporting,
}

CHAPTER_RENDERERS[chapter]()

# ── Technical FAQ ────────────────────────────────────────────────────────────
# Shown under every chapter, so a link to one of its anchors always lands. Every
# entry comes from the registry in ml/technical_faq; the first is the hard
# limits, rendered from the bundle the Upload & Audit card reads, whose "Where
# these limits come from" link opens it. Other pages link here with
# utils.faq_links.render_faq_link.
from utils.faq_links import TECHNICAL_FAQ_ANCHOR
from utils.technical_faq_ui import render_technical_faq

st.markdown("---")
st.header("Technical FAQ", anchor=TECHNICAL_FAQ_ANCHOR)
render_technical_faq()

# ── Footer ───────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #64748b; font-size: 0.82rem; padding: 0.5rem 0 1rem 0;">
    This reference is part of <strong style="color: #334155;">Tabular ML Lab</strong>.
    It is written for researchers — if something is unclear or incomplete, that's a
    bug worth reporting.
</div>
""", unsafe_allow_html=True)
