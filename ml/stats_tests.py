"""
Conventional statistical significance tests (distribution-informed).
Used for EDA association tests, the missingness scan and the Hypothesis Testing
page. Not for comparing models on cross-validation fold scores: those scores
share training rows, so these tests' p-values would be too small there
(see `ml.eval.cv_fold_differences`).
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass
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
        # R 4.6.0's wilcox.test(x1, x2): W, exact (conditional on ties) when
        # both groups have fewer than 50 values.
        res = wilcoxon_rank_sum_test(x1, x2)
        return (res.statistic, res.p_value, res.label)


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


# ── Wilcoxon tests, as R 4.6.0's wilcox.test with its defaults ──────────────
#
# Read from R 4.6.0's own code (stats:::wilcox.test.default and the
# .wilcox_test_* helpers), with exact = NULL and correct = TRUE:
#
# Signed rank (one sample, or paired differences):
#   * Exact when n < 50, where n counts every non-missing difference,
#     zeros included.
#   * Exact: |d| is ranked with the zeros included (zeros take the smallest
#     ranks), V is the sum of the ranks of the positive differences, and the
#     null distribution is the permutation distribution of the NONZERO
#     differences' ranks (each sign equally likely). With ties or zeros it is
#     therefore conditional on the observed ranks (R 4.6.0 NEWS: "exact
#     (conditional) inference in case of ties"); half ranks are doubled to
#     integers. Two-sided: P(V >= V_obs) if V_obs exceeds the null mean
#     sum(ranks)/2, else P(V <= V_obs), doubled and capped at 1.
#   * Otherwise the normal approximation: zeros dropped, the remaining
#     differences re-ranked, the variance corrected for ties, and the
#     continuity correction (0.5 toward the mean) applied; two-sided p is
#     2 * min(p, 1 - p).
#
# Rank sum (Mann-Whitney, two independent samples):
#   * Exact when both samples have fewer than 50 observations; with ties the
#     exact distribution is conditional on the tied ranks.
#   * W = (sum of the first sample's ranks) - n1 (n1 + 1) / 2.
#   * Two-sided exact p = min(2 P(W <= w), 2 P(W >= w), 1).
#   * Otherwise the normal approximation with tie-corrected variance and the
#     continuity correction.
#
# R's tail sums compare support points with a 1e-8 slack and shift the upper
# tail by 1/4 so a half-integer statistic is counted once; this does the same.

_WILCOX_EXACT_LIMIT = 50
_ALTERNATIVES = ("two-sided", "less", "greater")


@dataclass(frozen=True)
class RankTestResult:
    """A Wilcoxon test as R reports it."""
    statistic: float
    p_value: float
    statistic_name: str        # "V" (signed rank) or "W" (rank sum)
    method: str                # R's method string
    exact: bool
    ties: bool
    zeros: int = 0
    n: int = 0

    @property
    def label(self) -> str:
        """The test's name for a table or caption: R's method, said plainly."""
        base = ("Wilcoxon signed-rank" if self.statistic_name == "V"
                else "Wilcoxon rank-sum (Mann-Whitney)")
        if not np.isfinite(self.p_value):
            return base
        if self.exact:
            if self.ties or self.zeros:
                return f"{base}, exact conditional on ties"
            return f"{base}, exact"
        return f"{base}, normal approximation with continuity correction"


def _alt(alternative: str) -> str:
    a = str(alternative).replace(".", "-").lower()
    if a not in _ALTERNATIVES:
        raise ValueError(f"alternative must be one of {_ALTERNATIVES}")
    return a


def _doubled(ranks: np.ndarray) -> Tuple[np.ndarray, int]:
    """Ranks as integers: doubled when any is a half rank, as R's .dsignrank."""
    f = 1 if np.all(ranks == np.floor(ranks)) else 2
    return np.rint(ranks * f).astype(np.int64), f


def _signed_rank_null(scores: np.ndarray) -> np.ndarray:
    """P(sum of the scores given a + sign = s), s = 0..sum(scores).

    Every subset of the scores is equally likely to be the positive ones.
    Counts are exact integers (n < 50, so at most 2**49), divided once.
    """
    total = int(scores.sum())
    counts = np.zeros(total + 1, dtype=np.int64)
    counts[0] = 1
    for a in scores.tolist():
        shifted = np.zeros_like(counts)
        shifted[a:] = counts[:total + 1 - a]
        counts = counts + shifted
    return counts.astype(float) / float(2 ** len(scores))


def _rank_sum_null(scores: np.ndarray, m: int) -> np.ndarray:
    """P(sum of the scores in a random m-subset = s), s = 0..sum(scores)."""
    total = int(scores.sum())
    counts = np.zeros((m + 1, total + 1))
    counts[0, 0] = 1.0
    for a in scores.tolist():
        nxt = counts.copy()
        nxt[1:, a:] += counts[:-1, :total + 1 - a]
        counts = nxt
    dist = counts[m]
    return dist / dist.sum()


def _tails(values: np.ndarray, probs: np.ndarray, q: float) -> Tuple[float, float]:
    """(P(S <= q), P(S >= q)) as R sums them: s < q + 1e-8, s >= q - 1/4 + 1e-8."""
    lower = float(np.sum(probs[values < q + 1e-8]))
    upper = float(np.sum(probs[values >= q - 0.25 + 1e-8]))
    return min(lower, 1.0), min(upper, 1.0)


def _normal_p(z_raw: float, sd: float, alternative: str) -> float:
    """R's continuity-corrected normal p-value (correct = TRUE)."""
    if alternative == "two-sided":
        correction = 0.5 * np.sign(z_raw)
    elif alternative == "greater":
        correction = 0.5
    else:
        correction = -0.5
    if not sd > 0:
        return float("nan")
    z = (z_raw - correction) / sd
    if alternative == "less":
        return float(stats.norm.cdf(z))
    if alternative == "greater":
        return float(stats.norm.sf(z))
    p = float(stats.norm.cdf(z))
    return float(2 * min(p, 1 - p))


def wilcoxon_signed_rank_test(d, alternative: str = "two-sided") -> RankTestResult:
    """Wilcoxon signed-rank test of a zero location, exactly as R 4.6.0.

    `d` is one sample, or the paired differences x - y. Missing values are
    dropped first, as R does.
    """
    alternative = _alt(alternative)
    d = np.asarray(d, dtype=float)
    d = d[~np.isnan(d)]
    n = len(d)
    if n == 0:
        return RankTestResult(float("nan"), float("nan"), "V",
                              "Wilcoxon signed rank test", False, False, 0, 0)
    zero = d == 0
    n_zero = int(zero.sum())
    if n < _WILCOX_EXACT_LIMIT:
        ranks = stats.rankdata(np.abs(d))
        ties = len(np.unique(ranks)) < n
        v = float(ranks[d > 0].sum())
        z = ranks[~zero]
        scores, f = _doubled(z)
        probs = _signed_rank_null(scores)
        values = np.arange(len(probs)) / f
        lower, upper = _tails(values, probs, v)
        if alternative == "two-sided":
            p = min(2 * (upper if v > z.sum() / 2 else lower), 1.0)
        elif alternative == "greater":
            p = upper
        else:
            p = lower
        return RankTestResult(v, float(p), "V", "Wilcoxon signed rank exact test",
                              True, bool(ties), n_zero, n)
    x = d[~zero]
    m = len(x)
    ranks = stats.rankdata(np.abs(x))
    ties = len(np.unique(ranks)) < m
    v = float(ranks[x > 0].sum())
    _, t = np.unique(ranks, return_counts=True)
    sd = float(np.sqrt(m * (m + 1) * (2 * m + 1) / 24 - np.sum(t ** 3 - t) / 48))
    p = _normal_p(v - m * (m + 1) / 4, sd, alternative)
    return RankTestResult(v, p, "V", "Wilcoxon signed rank test with continuity correction",
                          False, bool(ties), n_zero, n)


def wilcoxon_rank_sum_test(x, y, alternative: str = "two-sided") -> RankTestResult:
    """Wilcoxon rank-sum (Mann-Whitney) test, exactly as R 4.6.0.

    W is R's statistic, the Mann-Whitney U of the first sample.
    """
    alternative = _alt(alternative)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x = x[~np.isnan(x)]
    y = y[~np.isnan(y)]
    nx, ny = len(x), len(y)
    if nx == 0 or ny == 0:
        return RankTestResult(float("nan"), float("nan"), "W",
                              "Wilcoxon rank sum test", False, False, 0, nx + ny)
    ranks = stats.rankdata(np.concatenate([x, y]))
    ties = len(np.unique(ranks)) < len(ranks)
    w = float(ranks[:nx].sum() - nx * (nx + 1) / 2)
    if nx < _WILCOX_EXACT_LIMIT and ny < _WILCOX_EXACT_LIMIT:
        scores, f = _doubled(ranks)
        probs = _rank_sum_null(scores, nx)
        # A sum of the first sample's (scaled) ranks, expressed as W.
        values = np.arange(len(probs)) / f - nx * (nx + 1) / 2
        lower, upper = _tails(values, probs, w)
        if alternative == "two-sided":
            p = min(2 * lower, 2 * upper, 1.0)
        elif alternative == "greater":
            p = upper
        else:
            p = lower
        return RankTestResult(w, float(p), "W", "Wilcoxon rank sum exact test",
                              True, bool(ties), 0, nx + ny)
    _, t = np.unique(ranks, return_counts=True)
    big_n = nx + ny
    sd = float(np.sqrt((nx * ny / 12) * ((big_n + 1)
                                          - np.sum(t ** 3 - t) / (big_n * (big_n - 1)))))
    p = _normal_p(w - nx * ny / 2, sd, alternative)
    return RankTestResult(w, p, "W", "Wilcoxon rank sum test with continuity correction",
                          False, bool(ties), 0, nx + ny)


def wilcoxon_signed_rank(d: np.ndarray) -> Tuple[float, float, str]:
    """(V, two-sided p, label) of `wilcoxon_signed_rank_test`."""
    res = wilcoxon_signed_rank_test(d)
    return (res.statistic, res.p_value, res.label)


def rank_statistic_name(test_name: str) -> str:
    """'V' or 'W' for a Wilcoxon test's label, '' for any other test."""
    name = str(test_name or "")
    if name.startswith("Wilcoxon signed-rank"):
        return "V"
    if name.startswith("Wilcoxon rank-sum"):
        return "W"
    return ""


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


#: The largest sample Shapiro–Wilk is used on. Royston's approximation to its
#: p-value, which scipy uses, is valid for 3 to 5,000 values, and R's
#: shapiro.test() refuses more. Above it the app uses D'Agostino–Pearson's K²
#: test, built from the skewness and kurtosis of every value, which is meant for
#: large samples. The same rule decides Table 1, the Hypothesis Testing page
#: and the residual check on the EDA page.
SHAPIRO_WILK_MAX_N = 5000
SHAPIRO_WILK = "Shapiro–Wilk"
DAGOSTINO_PEARSON = "D'Agostino–Pearson"
NORMALITY_RULE = (f"Shapiro–Wilk up to {SHAPIRO_WILK_MAX_N:,} values, D'Agostino–Pearson "
                  f"above {SHAPIRO_WILK_MAX_N:,} (every value is used)")


def normality_check(series: Union[np.ndarray, list]) -> Tuple[float, float, str]:
    """
    The app's one normality test: Shapiro–Wilk up to `SHAPIRO_WILK_MAX_N`
    values, D'Agostino–Pearson above it, on every value.

    This used to test a random sample of 5,000 values above that size, while
    Table 1 switched to D'Agostino–Pearson, so one variable could get two
    verdicts. A random sample throws data away and makes the verdict depend
    on the seed; D'Agostino–Pearson uses every value and is meant for large
    samples.

    Returns:
        (statistic, p_value, test_name)
    """
    x = np.asarray(series, dtype=float)
    x = x[~np.isnan(x)]
    name = SHAPIRO_WILK if len(x) <= SHAPIRO_WILK_MAX_N else DAGOSTINO_PEARSON
    if len(x) < 3:
        return (float("nan"), float("nan"), name)
    if name == SHAPIRO_WILK:
        stat, p = stats.shapiro(x)
    else:
        stat, p = stats.normaltest(x)
    return (float(stat), float(p), name)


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
