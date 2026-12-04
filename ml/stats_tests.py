"""
Conventional statistical significance tests (distribution-informed).
Used for EDA association tests, missingness scan, and model comparison.
"""
from __future__ import annotations

import numpy as np
from typing import Tuple, List, Optional, Union
from scipy import stats


# The name the app prints for its parametric two-sample test. Labels on the
# Hypothesis Testing page, the decision log, Table 1's test list and the
# manuscript all read it from here.
TWO_SAMPLE_T_TEST = "Welch's t-test"


def welch_t_test(x1: np.ndarray, x2: np.ndarray) -> Tuple[float, float, float]:
    """Welch's two-sample t-test, two-sided: `(t, df, p)`.

    `equal_var=False`. SciPy's default is Student's pooled-variance test;
    Welch's does not assume the groups share a variance, and it is R's
    `t.test` default. `df` is the Welch–Satterthwaite degrees of freedom.
    """
    res = stats.ttest_ind(np.asarray(x1, dtype=float), np.asarray(x2, dtype=float),
                          equal_var=False)
    return float(res.statistic), float(res.df), float(res.pvalue)


# The name the app prints for its parametric k-sample test, read the same way.
K_SAMPLE_ANOVA = "Welch's ANOVA"


def welch_anova(groups: List[np.ndarray]) -> Tuple[float, float, float, float]:
    """Welch's one-way ANOVA: `(F, df_between, df_within, p)`.

    statsmodels `anova_oneway(use_var="unequal", welch_correction=True)`, which
    is R's `oneway.test(var.equal = FALSE)`. Unlike the classic ANOVA
    (`scipy.stats.f_oneway`), it does not pool the group variances. Each group
    is weighted by n / s², so every group needs at least two values and a
    non-zero variance; callers check that first (`k_sample_location_test`).
    """
    from statsmodels.stats.oneway import anova_oneway
    res = anova_oneway([np.asarray(g, dtype=float) for g in groups],
                       use_var="unequal", welch_correction=True)
    df1, df2 = res.df
    return float(res.statistic), float(df1), float(df2), float(res.pvalue)


def welch_anova_defined(groups: List[np.ndarray]) -> bool:
    """True when every group has at least two values and some spread."""
    return all(len(g) >= 2 and np.var(np.asarray(g, dtype=float)) > 0 for g in groups)


def correlation_test(
    x: np.ndarray,
    y: np.ndarray,
    method: str = "pearson",
) -> Tuple[float, float, str]:
    """
    Correlation between two numeric vectors with p-value.

    Args:
        x: First numeric array
        y: Second numeric array
        method: 'pearson', 'spearman', or 'kendall'
    
    Returns:
        (r, p, test_name)
    """
    mask = ~(np.isnan(x) | np.isnan(y))
    x = np.asarray(x)[mask]
    y = np.asarray(y)[mask]
    if len(x) < 3 or len(y) < 3:
        return (float("nan"), float("nan"), "correlation (insufficient n)")
    if method == "spearman":
        r, p = stats.spearmanr(x, y)
        return (float(r), float(p), "Spearman")
    elif method == "kendall":
        r, p = stats.kendalltau(x, y)
        return (float(r), float(p), "Kendall's Tau")
    else:
        r, p = stats.pearsonr(x, y)
        return (float(r), float(p), "Pearson")


def two_sample_location_test(
    x1: np.ndarray,
    x2: np.ndarray,
    parametric: bool,
) -> Tuple[float, float, str]:
    """
    Compare location of two independent samples.

    Returns:
        (statistic, p_value, test_name)
    """
    x1 = np.asarray(x1)
    x2 = np.asarray(x2)
    x1 = x1[~np.isnan(x1)]
    x2 = x2[~np.isnan(x2)]
    if len(x1) < 2 or len(x2) < 2:
        return (float("nan"), float("nan"), "two-sample (insufficient n)")
    if parametric:
        stat, _df, p = welch_t_test(x1, x2)
        return (stat, p, TWO_SAMPLE_T_TEST)
    else:
        stat, p = stats.mannwhitneyu(x1, x2, alternative="two-sided")
        return (float(stat), float(p), "Mann–Whitney U")


def k_sample_location_test(
    groups: List[np.ndarray],
    parametric: bool,
) -> Tuple[float, float, str]:
    """
    Compare location across k independent groups.

    Returns:
        (statistic, p_value, test_name)
    """
    groups = [np.asarray(g)[~np.isnan(np.asarray(g))] for g in groups]
    groups = [g for g in groups if len(g) >= 1]
    if len(groups) < 2:
        return (float("nan"), float("nan"), "k-sample (insufficient groups)")
    if parametric:
        if not welch_anova_defined(groups):
            # One value or no spread gives that group no variance estimate,
            # and Welch's weights (n / s²) are undefined. An absence, labeled.
            return (float("nan"), float("nan"),
                    f"{K_SAMPLE_ANOVA} (undefined: a group has fewer than two "
                    f"values or no spread)")
        stat, _df1, _df2, p = welch_anova(groups)
        return (stat, p, K_SAMPLE_ANOVA)
    else:
        stat, p = stats.kruskal(*groups)
        return (float(stat), float(p), "Kruskal–Wallis")


def categorical_association_test(
    contingency: np.ndarray,
    use_fisher: bool = False,
) -> Tuple[float, float, str]:
    """
    Test association between two categorical variables (contingency table).

    use_fisher: use Fisher exact for 2x2 when appropriate.

    Returns:
        (statistic, p_value, test_name)
    """
    contingency = np.asarray(contingency)
    if contingency.size == 0:
        return (float("nan"), float("nan"), "chi2/Fisher")
    if use_fisher and contingency.shape == (2, 2):
        # The p-value is R's fisher.test p-value; the statistic is R's
        # estimate, the conditional MLE odds ratio (`fisher_conditional_or`),
        # not the sample odds ratio ad/bc scipy's fisher_exact returns.
        _, p = stats.fisher_exact(contingency)
        stat = fisher_conditional_or(contingency)[0]
        return (float(stat), float(p), "Fisher exact")
    try:
        chi2, p, dof, expected = stats.chi2_contingency(contingency)
        return (float(chi2), float(p), "chi-squared")
    except Exception:
        return (float("nan"), float("nan"), "chi-squared")


def fisher_conditional_or(
    contingency: np.ndarray,
    confidence_level: float = 0.95,
) -> Tuple[float, float, float]:
    """R's fisher.test estimate for a 2x2 table: the conditional MLE odds ratio.

    Returns (estimate, ci_low, ci_high), the conditional maximum-likelihood
    estimate and its exact conditional confidence interval, as R's
    ``fisher.test`` reports them. (R locates both with ``uniroot`` at its
    default tolerance; scipy finds the same roots more tightly, so the upper
    bound can differ from R's printout by up to about 1%.) A zero cell gives an
    infinite estimate and bound, as in R.
    """
    from scipy.stats.contingency import odds_ratio

    res = odds_ratio(np.asarray(contingency), kind="conditional")
    ci = res.confidence_interval(confidence_level=confidence_level)
    return (float(res.statistic), float(ci.low), float(ci.high))


def wilcoxon_signed_rank(d: np.ndarray) -> Tuple[float, float, str]:
    """Wilcoxon signed-rank test of zero median difference, R's convention.

    Owner decision: R's ``wilcox.test`` defaults (those of R 4.0-4.5). Zero
    differences are dropped. The exact null distribution is used when n < 50
    and there are no ties or zeros; otherwise the normal approximation with
    tie correction and continuity correction (``correct = TRUE``). The
    statistic is R's V, the sum of the ranks of the positive differences. The
    returned name says which distribution applied.

    R 4.6.0 changed its default to exact conditional inference with ties and
    zeros for n < 50; this follows the earlier rule, which is what
    ``wilcox.test(exact = FALSE)`` gives in R 4.6.0 for those cases.
    """
    d = np.asarray(d, dtype=float)
    d = d[~np.isnan(d)]
    nonzero = d[d != 0]
    zeros = len(nonzero) < len(d)
    n = len(nonzero)
    if n == 0:
        return (float("nan"), float("nan"), "Wilcoxon signed-rank (no nonzero differences)")
    ranks = stats.rankdata(np.abs(nonzero))
    v = float(ranks[nonzero > 0].sum())
    ties = len(np.unique(ranks)) < n
    if n < 50 and not ties and not zeros:
        p = stats.wilcoxon(nonzero, alternative="two-sided", method="exact").pvalue
        name = "Wilcoxon signed-rank (exact)"
    else:
        p = stats.wilcoxon(nonzero, alternative="two-sided", zero_method="wilcox",
                           correction=True, method="asymptotic").pvalue
        name = "Wilcoxon signed-rank (normal approximation with continuity correction)"
    return (v, float(p), name)


def cramers_v(contingency) -> float:
    """Cramér's V from the UNCORRECTED Pearson chi-square.

    sqrt(X2 / (n * (min(r, c) - 1))), as R's
    sqrt(chisq.test(t, correct = FALSE)$statistic / (n * (min(dim(t)) - 1)))
    and DescTools::CramerV(correct = FALSE). scipy applies Yates' correction
    to a 2x2 table by default, which would understate V.
    """
    table = np.asarray(contingency, dtype=float)
    if table.ndim != 2:
        return float("nan")
    n = float(table.sum())
    min_dim = min(table.shape) - 1
    if n <= 0 or min_dim <= 0:
        return float("nan")
    try:
        chi2 = float(stats.chi2_contingency(table, correction=False)[0])
    except Exception:
        return float("nan")
    return float(np.sqrt(chi2 / (n * min_dim)))


def categorical_association_summary(contingency, use_fisher: bool = False) -> dict:
    """Everything the Hypothesis Testing page reports for two categorical variables.

    The test is `categorical_association_test` (chi-square as R's chisq.test
    default, Yates on a 2x2 only; Fisher's exact test when asked on a 2x2).
    Cramér's V is the effect size, from the uncorrected chi-square whichever
    test gave the p-value. `dof` and `min_expected` describe the chi-square
    approximation (expected counts under independence).
    """
    stat, p, test_name = categorical_association_test(contingency, use_fisher=use_fisher)
    table = np.asarray(contingency, dtype=float)
    out = {
        "stat": stat,
        "p": p,
        "test_name": test_name,
        "n": int(table.sum()) if table.size else 0,
        "dof": None,
        "min_expected": None,
        "cramers_v": cramers_v(table) if table.size else float("nan"),
    }
    try:
        _, _, dof, expected = stats.chi2_contingency(table)
        out["dof"] = int(dof)
        out["min_expected"] = float(np.min(expected))
    except Exception:
        pass
    return out


def normality_check(series: Union[np.ndarray, list]) -> Tuple[float, float, str]:
    """
    Shapiro–Wilk normality test. Sample capped at 5000 for performance.

    Returns:
        (statistic, p_value, test_name)
    """
    x = np.asarray(series)
    x = x[~np.isnan(x)]
    if len(x) < 3:
        return (float("nan"), float("nan"), "Shapiro–Wilk")
    n = min(5000, len(x))
    if n < len(x):
        rng = np.random.default_rng(42)
        x = rng.choice(x, size=n, replace=False)
    stat, p = stats.shapiro(x)
    return (float(stat), float(p), "Shapiro–Wilk")


def friedman_test(block_data: np.ndarray) -> Tuple[float, float, str]:
    """
    Friedman test for k related samples (e.g. CV metric across models).
    block_data: (n_blocks, k) e.g. (n_folds, n_models).

    Returns:
        (statistic, p_value, test_name)
    """
    block_data = np.asarray(block_data)
    if block_data.size == 0 or block_data.shape[1] < 2:
        return (float("nan"), float("nan"), "Friedman")
    try:
        stat, p = stats.friedmanchisquare(*block_data.T)
        return (float(stat), float(p), "Friedman")
    except Exception:
        return (float("nan"), float("nan"), "Friedman")


def paired_location_test(diff: np.ndarray, parametric: bool) -> Tuple[float, float, str]:
    """
    Test whether mean/median of paired differences is zero.

    Returns:
        (statistic, p_value, test_name)
    """
    d = np.asarray(diff)
    d = d[~np.isnan(d)]
    if len(d) < 2:
        return (float("nan"), float("nan"), "paired (insufficient n)")
    if parametric:
        stat, p = stats.ttest_1samp(d, 0)
        return (float(stat), float(p), "paired t-test")
    else:
        return wilcoxon_signed_rank(d)
