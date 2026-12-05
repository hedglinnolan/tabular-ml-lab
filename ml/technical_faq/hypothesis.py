"""Technical FAQ: Table 1 and the hypothesis tests."""
from __future__ import annotations

import math
from statistics import NormalDist

from ml.technical_faq.model import F, S, T, Convention, Entry, Example, TableRow, Value, column

_N = NormalDist()
SCIPY = "SciPy 1.18.0"


def _t4_two_sided(t: float) -> float:
    """Two-sided p of Student's t on 4 df: 1 − sinθ(1 + cos²θ/2), tanθ = t/2."""
    s = abs(t) / math.sqrt(t * t + 4)
    return 1 - s * (1 + (1 - s * s) / 2)


def _normal_two_sided(z: float) -> float:
    return 2 * (1 - _N.cdf(abs(z)))


def _pair(a, b, la="Group 1", lb="Group 2"):
    """Two samples side by side."""
    n = max(len(a), len(b))
    return T(("$i$", la, lb), *((i + 1, a[i] if i < len(a) else "", b[i] if i < len(b) else "") for i in range(n)))


# ── Table 1 ──────────────────────────────────────────────────────────────────
_SMD_AGE = (57.666666666666664 - 45) / math.sqrt((25 + 38 / 6) / 2)

TABLE_ONE = Entry(
    anchor="table-one",
    title="Table 1: summaries, standardized differences, test choice and q-values",
    group="tests",
    summary="The characteristics table by group: mean ± SD or median [IQR] per variable, the standardized mean difference (SMD) for two groups, and one test per variable chosen by a stated rule, reported as Benjamini–Hochberg q-values.",
    surfaces=("Explore (EDA): Table 1", "Report Export: Table 1 (CSV, LaTeX)"),
    kind="custom",
    formula=(
        F(r"\mathrm{SMD}_{\text{continuous}} = \frac{\lvert \bar x_1 - \bar x_2\rvert}{\sqrt{(s_1^2 + s_2^2)/2}}"),
        F(r"\mathrm{SMD}_{\text{categorical}} = \sqrt{T^{\top} S^{-1} T},\qquad T = \hat p_1 - \hat p_2",
          "Yang & Dalton: $\\hat p$ are the category shares after the first category; $S$ is the average of the two multinomial covariance matrices (generalized inverse)"),
        F(r"\text{continuous: } \begin{cases}\text{Welch } t \ / \ \text{Welch ANOVA} & \text{every group normal}\\ \text{Wilcoxon rank-sum} \ / \ \text{Kruskal–Wallis} & \text{otherwise}\end{cases}",
          "a group counts as normal when it has 8 or more values and passes the app's normality rule, $p > 0.05$ (Shapiro–Wilk up to 5,000 values, D'Agostino–Pearson above, on every value). The summary and the test use this rule separately: the summary is mean ± SD when the pooled column passes it, else median [IQR]; the test is Welch's when every group passes it. A row can show mean ± SD beside a rank-based $p$, or median [IQR] beside Welch's"),
        F(r"\text{categorical: } \begin{cases}\text{Fisher's exact (any table size)} & \min E_{ij} < 5\\ \text{Pearson chi-square (Yates on a 2×2)} & \text{otherwise}\end{cases}"),
        F(r"q = \text{Benjamini–Hochberg over every } p \text{ in the table}", "raw p-values are not shown"),
    ),
    implementation=(
        "The application's own code: `ml/table_one.py` `generate_table1` (summaries, test choice, "
        "the family of p-values corrected once by `ml/multiplicity.py` `adjust`), `_smd`, "
        "`_smd_categorical`, `_is_normal`. Fisher's exact test for tables larger than 2×2 is "
        "`ml/fisher_rxc.py` `fisher_exact_rxc`, the network algorithm of R's `fisher.test`; "
        "beyond its work budget it switches to R's Monte Carlo estimator with B = 100,000 "
        "tables (seed 42) and the label says so."),
    meaning=(
        "An SMD above 0.1 is the usual sign of a meaningful imbalance between groups; it does "
        "not depend on sample size, unlike a p-value. The q-values are there because a 20-row "
        "Table 1 is 20 tests; a raw $p$ below 0.05 in one row means little on its own. In a "
        "randomized trial, baseline p-values test something known to be true by design and are "
        "often left out; the SMD is the better description."),
    verification=(
        "`tests/r/table_one_reference.R` computes both SMDs (the `tableone` definitions) and "
        "chooses the test by `chisq.test()$expected < 5`; `tests/r/fisher_rxc_reference.R` checks "
        "the r×c Fisher $p$ against `fisher.test`. Pinned by `tests/test_table_one_smd_and_fisher_rule.py` "
        "and `tests/test_table_one_uses_fisher_for_any_small_table.py` (largest difference 1.3e-15)."),
    rows=(TableRow("generate_table1, _smd, _smd_categorical, _is_normal (ml/table_one.py)", "custom (application code) using SciPy and statsmodels",
                   "R 4.6.0 tableone SMD definitions and the expected-count rule (tests/r/table_one_reference.R), pinned in tests/test_table_one_smd_and_fisher_rule.py; worked example agrees with R 4.6.0"),
          TableRow("fisher_exact_rxc (ml/fisher_rxc.py)", "custom (application code; FEXACT network algorithm)",
                   "R 4.6.0 fisher.test (tests/r/fisher_rxc_reference.R), pinned in tests/test_table_one_uses_fisher_for_any_small_table.py; worked example agrees with R 4.6.0")),
    r_scripts=("tests/r/table_one_reference.R", "tests/r/fisher_rxc_reference.R"),
    pytests=("tests/test_table_one_smd_and_fisher_rule.py", "tests/test_table_one_uses_fisher_for_any_small_table.py", "tests/test_table_one.py"),
    conventions=(
        Convention("SMD denominator: tableone's average variance versus a pooled weighted SD",
                   "The app divides by $\\sqrt{(s_1^2 + s_2^2)/2}$, the two variances averaged without "
                   "weighting by group size, as R's `tableone` and Austin (2009) do. A pooled SD "
                   "weighted by $n - 1$ gives a different value when the groups differ in size; "
                   "the unweighted average keeps the SMD from depending on the allocation ratio."),
        Convention("Expected, not observed, counts decide Fisher",
                   "Cochran's rule, as R's `chisq.test` warns, looks at expected counts under "
                   "independence. A table with an observed zero can still be fine for chi-square, "
                   "and one with no small observed count can have a small expected count."),
    ),
    references=("Austin PC. Balance diagnostics for comparing the distribution of baseline covariates between treatment groups. Stat Med 2009;28:3083-3107.",
                "Yang D, Dalton JE. A unified approach to measuring the effect size between two groups using SAS. SAS Global Forum 2012, paper 335.",
                "Mehta CR, Patel NR. A network algorithm for performing Fisher's exact test in r × c contingency tables. JASA 1983;78:427-434."),
    example=Example(
        data=(T(("Person", "Group", "Age", "Site", "Smoker"), (1, "A", 40, "a", "yes"), (2, "A", 45, "a", "yes"),
                (3, "A", 50, "c", "no"), (4, "B", 55, "b", "yes"), (5, "B", 58, "b", "no"), (6, "B", 60, "c", "no"),
                align="lcrcc"),),
        code=(
            "import pandas as pd\n"
            "from ml.table_one import Table1Config, _smd, _smd_categorical, generate_table1\n"
            "df = pd.DataFrame({'group': list('AAABBB'), 'age': [40, 45, 50, 55, 58, 60],\n"
            "                   'site': list('aacbbc'),\n"
            "                   'smoker': ['yes', 'yes', 'no', 'yes', 'no', 'no']})\n"
            "_, meta = generate_table1(df, Table1Config(grouping_var='group', continuous_vars=['age'],\n"
            "                          categorical_vars=['site', 'smoker'], show_smd=True))\n"
            "A, B = df[df.group == 'A'], df[df.group == 'B']\n"
            "result = {'SMD age': _smd(A.age, B.age), 'SMD site': _smd_categorical(A.site, B.site),\n"
            "          'SMD smoker': _smd_categorical(A.smoker, B.smoker)}\n"
            "for v in ('age', 'site', 'smoker'):\n"
            "    result[f'p {v}'] = meta['raw_p_values'][v]\n"
            "    result[f'q {v}'] = meta['q_values'][v]\n"
            "    result[f'test {v}'] = meta['tests_used'][v]"),
        steps=(
            S("Age: means 45 and 57.667, variances 25 and 6.333", r"\mathrm{SMD} = \frac{12.667}{\sqrt{(25 + 6.333)/2}} = 3.200177"),
            S("Smoker ('no' dropped): shares of 'yes' 2/3 and 1/3", r"\mathrm{SMD} = \frac{1/3}{\sqrt{(2/9 + 2/9)/2}} = 0.707107"),
            S("Site ('a' dropped): $T = (0 - 2/3,\\ 1/3 - 1/3)$", r"S = \tfrac{1}{9}\begin{pmatrix}1 & -1\\ -1 & 2\end{pmatrix},\quad S^{-1} = \begin{pmatrix}18 & 9\\ 9 & 9\end{pmatrix}"),
            S("So", r"\mathrm{SMD} = \sqrt{T^{\top}S^{-1}T} = \sqrt{(4/9)\cdot 18} = \sqrt{8} = 2.828427"),
            S("Age, 3 per group (too few to test normality): Wilcoxon rank-sum. All of A is below all of B, the most extreme of $\\binom{6}{3} = 20$ splits", r"p = 2/20 = 0.1"),
            S("Site: every expected count is 1, so Fisher on the 3×2 table; its 7 tables have probabilities 0.1 (six) and 0.4 (one)", r"p = \Pr(\text{table} \le 0.1) = 0.6"),
            S("Smoker: expected counts 1.5, so Fisher on the 2×2; the observed table is the most likely", r"p = 1"),
            S("Benjamini–Hochberg, $m = 3$, $p$ sorted 0.1, 0.6, 1", r"q_{\text{smoker}} = 1,\quad q_{\text{site}} = \min(\tfrac{3}{2}\cdot 0.6,\ 1) = 0.9,\quad q_{\text{age}} = \min(3\cdot 0.1,\ 0.9) = 0.3"),
        ),
        r_code=(
            "a <- c(40, 45, 50); b <- c(55, 58, 60); ys <- c(2, 1) / 3; site <- matrix(c(2, 0, 0, 2, 1, 1), 3, byrow = TRUE)\n"
            "p <- c(age = wilcox.test(a, b)$p.value, site = fisher.test(site)$p.value, smoker = fisher.test(matrix(c(1, 2, 2, 1), 2))$p.value); q <- p.adjust(p, 'BH')\n"
            "S <- matrix(c(1, -1, -1, 2), 2) / 9; Tv <- c(-2/3, 0)\n"
            "c(`SMD age` = abs(mean(a) - mean(b)) / sqrt((var(a) + var(b)) / 2), `SMD site` = sqrt(drop(t(Tv) %*% solve(S) %*% Tv)), `SMD smoker` = abs(diff(ys)) / sqrt(sum(ys * (1 - ys)) / 2), `p age` = p[['age']], `q age` = q[['age']], `p site` = p[['site']], `q site` = q[['site']], `p smoker` = p[['smoker']], `q smoker` = q[['smoker']])"),
        values=(
            Value("SMD age", "SMD, age", _SMD_AGE), Value("SMD site", "SMD, site", math.sqrt(8)),
            Value("SMD smoker", "SMD, smoker", (1 / 3) / math.sqrt((2 / 9 + 2 / 9) / 2)),
            Value("p age", "$p$, age (Wilcoxon rank-sum)", 2 / 20), Value("q age", "$q$, age", 0.3),
            Value("p site", "$p$, site (Fisher, 3×2)", 0.6), Value("q site", "$q$, site", 0.9),
            Value("p smoker", "$p$, smoker (Fisher, 2×2)", 1.0), Value("q smoker", "$q$, smoker", 1.0),
        ),
    ),
)

# ── Welch's t-test ───────────────────────────────────────────────────────────
WELCH_T = Entry(
    anchor="welch-t-test",
    title="Welch's t-test",
    group="tests",
    summary="Compares two group means without assuming the groups have the same variance; the app's parametric two-sample test, as R's t.test default.",
    surfaces=("Hypothesis Testing: two-sample comparison", "Table 1", "Explore (EDA): missingness screen"),
    kind="library",
    formula=(
        F(r"t = \frac{\bar x_1 - \bar x_2}{\sqrt{s_1^2/n_1 + s_2^2/n_2}}"),
        F(r"\nu = \frac{\left(s_1^2/n_1 + s_2^2/n_2\right)^2}{\dfrac{(s_1^2/n_1)^2}{n_1 - 1} + \dfrac{(s_2^2/n_2)^2}{n_2 - 1}}",
          "Welch–Satterthwaite degrees of freedom"),
        F(r"p = 2\,\Pr\big(T_\nu > \lvert t\rvert\big)"),
    ),
    implementation=(
        "`ml/stats_tests.py` `welch_t_test` calls `scipy.stats.ttest_ind(x1, x2, equal_var=False)` "
        "and returns $t$, the Welch–Satterthwaite df and the two-sided $p$; the label is *Welch's "
        "t-test* (`TWO_SAMPLE_T_TEST`). Missing values are dropped first."),
    meaning=(
        "A small $p$ says the two group means differ by more than the scatter within groups would "
        "easily produce. It says nothing about the size or clinical relevance of the difference: "
        "report the difference in means with its confidence interval beside it."),
    verification=(
        "`tests/r/welch_reference.R` runs `t.test()`; `tests/test_the_t_test_is_welch.py` pins $t$, df "
        "and $p$ (largest difference 1.8e-15)."),
    rows=(TableRow("welch_t_test (scipy.stats.ttest_ind, equal_var=False)", SCIPY,
                   "R 4.6.0 t.test() (tests/r/welch_reference.R), pinned in tests/test_the_t_test_is_welch.py; worked example agrees with R 4.6.0"),),
    r_scripts=("tests/r/welch_reference.R",),
    pytests=("tests/test_the_t_test_is_welch.py",),
    conventions=(
        Convention("Welch by default, as R, versus Student",
                   "SciPy's default is Student's pooled-variance test; R's `t.test` default is "
                   "Welch's. The app passes `equal_var=False`. With equal group sizes the $t$ "
                   "statistic is the same and only the df differ; with unequal variances and "
                   "sizes Student's test can be badly off. In the example's second pair, (1, 2, 3) "
                   "against (2, 6, 10), Welch's df is 2.25 and $p = 0.221$; Student's assumes "
                   "4 df and gives $p = 0.168$."),
    ),
    references=("Welch BL. The generalization of 'Student's' problem when several different population variances are involved. Biometrika 1947;34:28-35.",
                "Delacre M, Lakens D, Leys C. Why psychologists should by default use Welch's t-test instead of Student's t-test. 2017."),
    example=Example(
        data=(_pair((1, 2, 3), (3, 4, 5)),
              T(("$i$", "Group 1", "Group 2"), (1, 1, 2), (2, 2, 6), (3, 3, 10), caption="Second pair, for the convention note")),
        code=(
            "from scipy import stats\n"
            "from ml.stats_tests import welch_t_test\n"
            "t, df, p = welch_t_test([1, 2, 3], [3, 4, 5])\n"
            "t2, df2, p2 = welch_t_test([1, 2, 3], [2, 6, 10])\n"
            "result = {'t': t, 'df': df, 'p': p, 'Welch df, second pair': df2, 'Welch p, second pair': p2,\n"
            "          # for contrast only; the app does not run Student's test\n"
            "          'Student p, second pair': stats.ttest_ind([1, 2, 3], [2, 6, 10]).pvalue}"),
        steps=(
            S("Means 2 and 4; both variances 1", r"t = \frac{2 - 4}{\sqrt{1/3 + 1/3}} = -2.449490"),
            S("Degrees of freedom", r"\nu = \frac{(2/3)^2}{(1/3)^2/2 + (1/3)^2/2} = 4"),
            S(r"On 4 df, with $\tan\theta = \lvert t\rvert/2$: $\sin\theta = 0.774597$, $\cos^2\theta = 0.4$", r"p = 1 - \sin\theta\,\big(1 + \tfrac{1}{2}\cos^2\theta\big) = 0.070484"),
            S("Second pair: means 2 and 6, variances 1 and 16", r"\nu = \frac{(17/3)^2}{(1/3)^2/2 + (16/3)^2/2} = 2.249027"),
            S(r"Student's test on the second pair: the same $t = -1.680336$ on 4 df ($\sin\theta = 0.643268$, $\cos^2\theta = 0.586207$)", r"p = 0.168189"),
        ),
        r_code=(
            "w <- t.test(c(1, 2, 3), c(3, 4, 5)); w2 <- t.test(c(1, 2, 3), c(2, 6, 10))\n"
            "c(t = unname(w$statistic), df = unname(w$parameter), p = w$p.value, `Welch df, second pair` = unname(w2$parameter), `Welch p, second pair` = w2$p.value, `Student p, second pair` = t.test(c(1, 2, 3), c(2, 6, 10), var.equal = TRUE)$p.value)"),
        values=(
            Value("t", "$t$", -2 / math.sqrt(2 / 3)), Value("df", r"Welch $\nu$", 4.0),
            Value("p", "Two-sided $p$", _t4_two_sided(-2 / math.sqrt(2 / 3))),
            Value("Welch df, second pair", r"Welch $\nu$, second pair", (17 / 3) ** 2 / ((1 / 3) ** 2 / 2 + (16 / 3) ** 2 / 2)),
            Value("Welch p, second pair", "Welch $p$, second pair (fractional df)", None),
            Value("Student p, second pair", "Student $p$, second pair (contrast)", _t4_two_sided(-4 / math.sqrt(17 / 3))),
        ),
    ),
)

_D = (1, 2, 3, 6, 3)
_SD_D = math.sqrt(14 / 4)
_T_PAIRED = 3 / (_SD_D / math.sqrt(5))

PAIRED_T = Entry(
    anchor="paired-t-test",
    title="Paired t-test",
    group="tests",
    summary="Tests whether the mean of paired differences (after minus before, same person) is zero.",
    surfaces=("Hypothesis Testing: paired comparison",),
    kind="library",
    formula=(F(r"d_i = \text{after}_i - \text{before}_i,\qquad t = \frac{\bar d}{s_d/\sqrt{n}} \ \text{ on } n - 1 \text{ df},\qquad p = 2\Pr\big(T > \lvert t\rvert\big)"),),
    implementation=("`ml/stats_tests.py` `paired_location_test(diff, parametric=True)` calls "
                    "`scipy.stats.ttest_1samp(d, 0)` (two-sided); missing differences are dropped."),
    meaning=("Pairing removes the between-person variation, so a modest change that is "
             "consistent across people can be detected with few pairs."),
    verification=("Checked against R's `t.test(d)` (= `t.test(after, before, paired = TRUE)`) in the "
                  "worked example."),
    rows=(TableRow("paired_location_test (scipy.stats.ttest_1samp)", SCIPY, "R 4.6.0 t.test(paired = TRUE); worked example agrees with R 4.6.0"),),
    example=Example(
        data=(column("$d_i$", _D),),
        code=(
            "from ml.stats_tests import paired_location_test\n"
            "t, p, name = paired_location_test([1, 2, 3, 6, 3], parametric=True)\n"
            "result = {'t': t, 'p': p, 'test': name}"),
        steps=(
            S("Mean and SD of the differences", r"\bar d = 15/5 = 3,\quad s_d = \sqrt{14/4} = 1.870829"),
            S("Statistic, on 4 df", r"t = \frac{3}{1.870829/\sqrt{5}} = 3.585686"),
            S(r"$\sin\theta = 3.585686/\sqrt{3.585686^2 + 4} = 0.873334$, $\cos^2\theta = 0.237288$", r"p = 1 - 0.873334\cdot 1.118644 = 0.023050"),
        ),
        r_code="d <- c(1, 2, 3, 6, 3); w <- t.test(d)\nc(t = unname(w$statistic), p = w$p.value)",
        values=(Value("t", "$t$", _T_PAIRED), Value("p", "Two-sided $p$", _t4_two_sided(_T_PAIRED))),
    ),
)

# Welch's ANOVA on (1, 2, 3), (2, 4, 6), (5, 6, 7): weights n/s² = 3, 0.75, 3.
_W = (3.0, 0.75, 3.0)
_WS = sum(_W)
_LAM = sum((1 - w / _WS) ** 2 / 2 for w in _W)
_F = (24 / 2) / (1 + 2 * 1 / 8 * _LAM)
_DF2 = 8 / (3 * _LAM)

WELCH_ANOVA = Entry(
    anchor="welch-anova",
    title="Welch's ANOVA",
    group="tests",
    summary="Compares three or more group means without assuming equal variances; the app's parametric k-sample test, as R's oneway.test default.",
    surfaces=("Hypothesis Testing: multi-group comparison", "Table 1"),
    kind="library",
    formula=(
        F(r"w_g = \frac{n_g}{s_g^2},\qquad W = \sum_g w_g,\qquad \bar x_w = \frac{1}{W}\sum_g w_g \bar x_g"),
        F(r"F = \frac{\sum_g w_g(\bar x_g - \bar x_w)^2/(k-1)}{1 + \frac{2(k-2)}{k^2-1}\,\Lambda},\qquad \Lambda = \sum_g\frac{(1 - w_g/W)^2}{n_g - 1}",
          "on $k - 1$ and $(k^2 - 1)/(3\\Lambda)$ degrees of freedom"),
    ),
    implementation=(
        "`ml/stats_tests.py` `welch_anova` calls `statsmodels.stats.oneway.anova_oneway(groups, "
        "use_var='unequal', welch_correction=True)`. Undefined (reported as no $p$) when a group "
        "has fewer than two values or no spread."),
    meaning="As Welch's t-test, for three or more groups. A small $p$ says at least one group mean differs; it does not say which.",
    verification=("`tests/r/welch_reference.R` runs `oneway.test(var.equal = FALSE)`; "
                  "`tests/test_the_anova_is_welch.py` pins $F$, df and $p$ (largest difference 1.3e-13)."),
    rows=(TableRow("welch_anova (statsmodels anova_oneway, use_var='unequal')", "statsmodels 0.14.6",
                   "R 4.6.0 oneway.test(var.equal = FALSE) (tests/r/welch_reference.R), pinned in tests/test_the_anova_is_welch.py; worked example agrees with R 4.6.0"),),
    r_scripts=("tests/r/welch_reference.R",),
    pytests=("tests/test_the_anova_is_welch.py",),
    conventions=(
        Convention("Welch versus the classic ANOVA",
                   "The classic one-way ANOVA (`aov`, `scipy.stats.f_oneway`) pools the group "
                   "variances. When the smallest group has the largest variance it rejects too "
                   "often. The app uses Welch's version, as R's `oneway.test` does by default."),
    ),
    references=("Welch BL. On the comparison of several mean values: an alternative approach. Biometrika 1951;38:330-336.",),
    example=Example(
        data=(T(("$i$", "Group 1", "Group 2", "Group 3"), (1, 1, 2, 5), (2, 2, 4, 6), (3, 3, 6, 7)),),
        code=(
            "from ml.stats_tests import welch_anova\n"
            "F, df1, df2, p = welch_anova([[1, 2, 3], [2, 4, 6], [5, 6, 7]])\n"
            "result = {'F': F, 'df1': df1, 'df2': df2, 'p': p}"),
        steps=(
            S("Means 2, 4, 6; variances 1, 4, 1", r"w = (3,\ 0.75,\ 3),\quad W = 6.75,\quad \bar x_w = 27/6.75 = 4"),
            S("Between-group term", r"\tfrac{1}{2}\,(3\cdot 4 + 0.75\cdot 0 + 3\cdot 4) = 12"),
            S("Correction term", r"\Lambda = \tfrac{1}{2}\left[(1 - \tfrac{3}{6.75})^2 + (1 - \tfrac{0.75}{6.75})^2 + (1 - \tfrac{3}{6.75})^2\right] = 0.703704"),
            S("Statistic", r"F = \frac{12}{1 + 2\cdot 0.703704/8} = 10.204724"),
            S("Degrees of freedom", r"\nu_1 = 2,\quad \nu_2 = \frac{8}{3\cdot 0.703704} = 3.789474"),
            S(r"With 2 numerator df, $\Pr(F > f) = (1 + 2f/\nu_2)^{-\nu_2/2}$ exactly", r"p = (1 + 20.409449/3.789474)^{-1.894737} = 0.029807"),
        ),
        r_code=(
            "v <- c(1, 2, 3, 2, 4, 6, 5, 6, 7); g <- factor(rep(1:3, each = 3)); w <- oneway.test(v ~ g)\n"
            "c(F = unname(w$statistic), df1 = unname(w$parameter[1]), df2 = unname(w$parameter[2]), p = w$p.value)"),
        values=(Value("F", "Welch's $F$", _F), Value("df1", r"$\nu_1$", 2.0), Value("df2", r"$\nu_2$", _DF2),
                Value("p", "$p$-value", (1 + 2 * _F / _DF2) ** (-_DF2 / 2))),
    ),
)

# ── Wilcoxon tests ───────────────────────────────────────────────────────────
_D1 = (1, 2, 2, 3, -1, 4, 5, 5, -2, 6)
_D2 = (0, 1.5, 2.1, -0.3, 0, 3.2, 1.1, 2.7, -0.8, 1.9)

WILCOXON_SIGNED_RANK = Entry(
    anchor="wilcoxon-signed-rank",
    title="Wilcoxon signed-rank test (as R 4.6.0)",
    group="tests",
    summary="The rank-based test of whether paired differences are centered at zero. The app reproduces R 4.6.0's wilcox.test: R's statistic $V$ and, below 50 pairs, the exact p-value conditional on ties and zeros.",
    surfaces=("Hypothesis Testing: paired comparison (non-parametric)",),
    kind="custom",
    formula=(
        F(r"V = \sum_{i:\,d_i > 0} \operatorname{rank}\lvert d_i\rvert",
          "ranks over all $n$ differences, zeros included (zeros take the smallest ranks; ties get mid-ranks)"),
        F(r"p = \min\!\Big(1,\ 2\Pr\big(V \ge V_{\text{obs}}\big)\Big) \ \text{ if } V_{\text{obs}} > \mathbb{E}V, \text{ else } 2\Pr\big(V \le V_{\text{obs}}\big)",
          "for $n < 50$: exact, conditional on the observed ranks; each nonzero difference's rank is equally likely to be $+$ or $-$"),
        F(r"z = \frac{V - m(m+1)/4 - \tfrac{1}{2}\operatorname{sign}}{\sqrt{m(m+1)(2m+1)/24 - \sum(t^3 - t)/48}}",
          "for $n \\ge 50$: zeros dropped ($m$ nonzero), normal approximation with tie correction and continuity correction"),
    ),
    implementation=(
        "The application's own code: `ml/stats_tests.py` `wilcoxon_signed_rank_test`, written "
        "from R 4.6.0's `stats:::wilcox.test.default`. The exact null distribution is counted "
        "with integers (half ranks doubled), so it is exact, not simulated."),
    meaning=(
        "Use it for before/after measurements that are skewed or have outliers, where the mean "
        "difference is a poor summary. It tests whether positive and negative changes are "
        "balanced in size and number."),
    verification=(
        "`tests/r/wilcoxon_reference.R` prints R 4.6.0's `wilcox.test` results on tied and "
        "zero-containing samples; `tests/test_wilcoxon_tests_match_r_4_6.py` pins $V$ and $p$."),
    rows=(TableRow("wilcoxon_signed_rank_test (ml/stats_tests.py)", "custom (application code, R 4.6.0 algorithm)",
                   "R 4.6.0 wilcox.test (tests/r/wilcoxon_reference.R), pinned in tests/test_wilcoxon_tests_match_r_4_6.py; worked example agrees with R 4.6.0"),),
    r_scripts=("tests/r/wilcoxon_reference.R",),
    pytests=("tests/test_wilcoxon_tests_match_r_4_6.py", "tests/test_wilcoxon_and_fisher_follow_r.py"),
    conventions=(
        Convention("R 4.6.0 versus earlier R and SciPy on tied data",
                   "R 4.6.0 computes the exact p-value conditional on the observed ties and zeros "
                   "whenever there are fewer than 50 differences, and counts zeros toward that "
                   "threshold. R 4.0–4.5 fell back to the normal approximation whenever there were "
                   "ties or zeros, and SciPy's defaults drop zeros and report $\\min(W^{+}, W^{-})$ "
                   "rather than $V$. The exact conditional $p$ is preferred for small tied samples "
                   "because it uses the actual permutation distribution of the observed ranks: "
                   "nothing is approximated, while the normal curve, with or without the continuity "
                   "correction, can be noticeably off at these sizes. On the example's two samples:",
                   table=T(("Sample", "R 4.6.0", "R 4.0–4.5", "SciPy defaults"),
                           ("$d = (1, 2, 2, 3, -1, 4, 5, 5, -2, 6)$", "$V = 49.5$, $p = 0.025390625$", "$V = 49.5$, $p = 0.0278$", "5.5, $p = 0.025390625$"),
                           ("$(0, 1.5, 2.1, -0.3, 0, 3.2, 1.1, 2.7, -0.8, 1.9)$", "$V = 45$, $p = 0.0547$", "$V = 33$, $p = 0.0423$", "3.0, $p = 0.0391$"),
                           align="llll")),
    ),
    references=("Wilcoxon F. Individual comparisons by ranking methods. Biometrics Bulletin 1945;1:80-83.",
                "Hollander M, Wolfe DA, Chicken E. Nonparametric Statistical Methods, 3rd ed. 2014, chapter 3.",
                "R Core Team. NEWS for R 4.6.0: wilcox.test() now does exact (conditional) inference in case of ties."),
    example=Example(
        data=(T(("$i$", *(str(i) for i in range(1, 11))), ("$d_i$ (first)", *_D1), ("$d_i$ (with zeros)", *_D2),
                align="l" + "r" * 10),),
        code=(
            "import numpy as np\n"
            "from scipy import stats\n"
            "from ml.stats_tests import wilcoxon_signed_rank_test\n"
            "d1 = np.array([1, 2, 2, 3, -1, 4, 5, 5, -2, 6.0])\n"
            "d2 = np.array([0, 1.5, 2.1, -0.3, 0, 3.2, 1.1, 2.7, -0.8, 1.9])\n"
            "r1, r2 = wilcoxon_signed_rank_test(d1), wilcoxon_signed_rank_test(d2)\n"
            "# For contrast only: SciPy's defaults, and the continuity-corrected normal\n"
            "# approximation R 4.0-4.5 used with ties or zeros (zeros dropped)\n"
            "scipy_wilcoxon = stats.wilcoxon\n"
            "s1, s2 = scipy_wilcoxon(d1), scipy_wilcoxon(d2)\n"
            "old1, old2 = (scipy_wilcoxon(d, correction=True, method='asymptotic') for d in (d1, d2))\n"
            "result = {'V': r1.statistic, 'p': r1.p_value, 'V (zeros)': r2.statistic, 'p (zeros)': r2.p_value,\n"
            "          'R 4.0-4.5 p': old1.pvalue, 'R 4.0-4.5 p (zeros)': old2.pvalue,\n"
            "          'SciPy statistic': s1.statistic, 'SciPy p': s1.pvalue,\n"
            "          'SciPy statistic (zeros)': s2.statistic, 'SciPy p (zeros)': s2.pvalue}"),
        steps=(
            S(r"First sample: ranks of $\lvert d\rvert$ (the 1s share 1.5, the 2s 4, the 5s 8.5)", r"(1.5,\ 4,\ 4,\ 6,\ 1.5,\ 7,\ 8.5,\ 8.5,\ 4,\ 10)"),
            S("Negative differences have ranks 1.5 and 4", r"V = 55 - 5.5 = 49.5"),
            S(r"$V \ge 49.5$ means the minus ranks sum to at most 5.5: none, one 1.5 (2 ways), both 1.5s, one 4 (3), one 1.5 and one 4 (6)", r"p = 2\cdot\tfrac{13}{1024} = 0.025391"),
            S("Second sample: the zeros take ranks 1 and 2 (1.5 each); positive ranks", r"V = 6 + 8 + 10 + 5 + 9 + 7 = 45"),
            S(r"Null: signs of the nonzero ranks 3…10 (sum 52); $V \ge 45$ means minus ranks $\le 7$: none, {3}, {4}, {5}, {6}, {7}, {3, 4}", r"p = 2\cdot\tfrac{7}{256} = 0.054688"),
            S("R 4.0–4.5, first sample: normal approximation, tie-corrected variance 95.5", r"z = \frac{49.5 - 27.5 - 0.5}{\sqrt{95.5}} = 2.200071,\quad p = 0.027802"),
            S("R 4.0–4.5, second sample: zeros dropped, $m = 8$, $V = 33$", r"z = \frac{33 - 18 - 0.5}{\sqrt{51}} = 2.030405,\quad p = 0.042315"),
            S(r"SciPy reports $\min(W^+, W^-)$; with zeros dropped its exact $p$ counts 5 of 256 patterns", r"5.5,\ p = 0.025391;\quad 3,\ p = 2\cdot\tfrac{5}{256} = 0.039063"),
        ),
        r_code=(
            "d1 <- c(1, 2, 2, 3, -1, 4, 5, 5, -2, 6); d2 <- c(0, 1.5, 2.1, -0.3, 0, 3.2, 1.1, 2.7, -0.8, 1.9)\n"
            "a <- wilcox.test(d1); b <- wilcox.test(d2); a0 <- wilcox.test(d1, exact = FALSE); b0 <- wilcox.test(d2, exact = FALSE); s2 <- wilcox.test(d2[d2 != 0])\n"
            "c(V = unname(a$statistic), p = a$p.value, `V (zeros)` = unname(b$statistic), `p (zeros)` = b$p.value, `R 4.0-4.5 p` = a0$p.value, `R 4.0-4.5 p (zeros)` = b0$p.value, `SciPy statistic` = 55 - unname(a$statistic), `SciPy p` = a$p.value, `SciPy statistic (zeros)` = 36 - unname(s2$statistic), `SciPy p (zeros)` = s2$p.value)"),
        values=(
            Value("V", "$V$", 49.5), Value("p", "Exact conditional $p$", 2 * 13 / 1024),
            Value("V (zeros)", "$V$, sample with zeros", 45.0), Value("p (zeros)", "Exact conditional $p$, sample with zeros", 2 * 7 / 256),
            Value("R 4.0-4.5 p", "R 4.0–4.5 $p$ (contrast)", _normal_two_sided(21.5 / math.sqrt(95.5))),
            Value("R 4.0-4.5 p (zeros)", "R 4.0–4.5 $p$, sample with zeros (contrast)", _normal_two_sided(14.5 / math.sqrt(51))),
            Value("SciPy statistic", "SciPy statistic (contrast)", 5.5), Value("SciPy p", "SciPy $p$ (contrast)", 2 * 13 / 1024),
            Value("SciPy statistic (zeros)", "SciPy statistic, sample with zeros (contrast)", 3.0),
            Value("SciPy p (zeros)", "SciPy $p$, sample with zeros (contrast)", 2 * 5 / 256),
        ),
        note=("R before 4.6 is reproduced with R 4.6.0's exact = FALSE, which applies the same "
              "normal approximation the earlier versions used for tied or zero-containing data."),
    ),
)

_MW_SD = math.sqrt(0.75 * (7 - 24 / 30))
_MW_BIG_SD = math.sqrt(42 / 12 * (14 - 54 / (13 * 12)))

MANN_WHITNEY = Entry(
    anchor="mann-whitney",
    title="Wilcoxon rank-sum (Mann–Whitney) test (as R 4.6.0)",
    group="tests",
    summary="The rank-based comparison of two independent groups. The app reports R's $W$ and, when both groups have fewer than 50 values, R 4.6.0's exact p-value conditional on ties.",
    surfaces=("Hypothesis Testing: two-sample comparison (non-parametric)", "Table 1", "Explore (EDA): missingness screen"),
    kind="custom",
    formula=(
        F(r"W = \sum_{i \in \text{group 1}} \operatorname{rank}(x_i) - \frac{n_1(n_1 + 1)}{2}",
          "ranks over both groups together, mid-ranks for ties; R's $W$ is the Mann–Whitney $U$ of group 1"),
        F(r"p = \min\!\Big(1,\ 2\Pr(W \le w),\ 2\Pr(W \ge w)\Big)",
          "both groups under 50: exact, over all $\\binom{n_1 + n_2}{n_1}$ equally likely splits of the observed ranks; otherwise the normal approximation with tie and continuity corrections"),
    ),
    implementation=(
        "The application's own code: `ml/stats_tests.py` `wilcoxon_rank_sum_test`, written from "
        "R 4.6.0's `wilcox.test`, used by `two_sample_location_test` and Table 1. The label says "
        "whether the p-value is exact, exact conditional on ties, or approximate."),
    meaning=(
        "A small $p$ says values in one group tend to be larger than in the other. $W/(n_1 n_2)$ is the "
        "probability that a random value from group 1 exceeds one from group 2 (ties half), a "
        "useful effect size to report beside it."),
    verification=(
        "`tests/r/wilcoxon_reference.R` and `tests/r/welch_reference.R` print R 4.6.0's "
        "`wilcox.test(x, y)`; `tests/test_wilcoxon_tests_match_r_4_6.py` pins $W$ and $p$."),
    rows=(TableRow("wilcoxon_rank_sum_test (ml/stats_tests.py)", "custom (application code, R 4.6.0 algorithm)",
                   "R 4.6.0 wilcox.test(x, y) (tests/r/wilcoxon_reference.R), pinned in tests/test_wilcoxon_tests_match_r_4_6.py; worked example agrees with R 4.6.0"),),
    r_scripts=("tests/r/wilcoxon_reference.R",),
    pytests=("tests/test_wilcoxon_tests_match_r_4_6.py",),
    conventions=(
        Convention("The statistic is R's $W$",
                   "$W$ is the Mann–Whitney $U$ of the first group, as R reports it. SciPy's "
                   "`mannwhitneyu` reports the same $U$ for its first argument; other software "
                   "reports the rank sum itself or the smaller of $U_1$ and $U_2$."),
        Convention("Exact conditional $p$, R 4.6.0, versus earlier R and SciPy",
                   "With ties, R 4.0–4.5 and SciPy use the normal approximation. The exact "
                   "conditional $p$ counts the actual splits of the observed ranks, so small tied "
                   "samples need no approximation:",
                   table=T(("Sample", "R 4.6.0", "R 4.0–4.5 and SciPy"),
                           ("(1, 2, 2, 3, 4, 5) vs (2, 3, 3, 6, 7, 7, 8)", "$W = 9$, $p = 0.0874$", "$p = 0.0962$"),
                           align="lll")),
    ),
    references=("Mann HB, Whitney DR. On a test of whether one of two random variables is stochastically larger than the other. Ann Math Stat 1947;18:50-60.",
                "Hollander M, Wolfe DA, Chicken E. Nonparametric Statistical Methods, 3rd ed. 2014, chapter 4."),
    example=Example(
        data=(_pair((1, 2, 2), (2, 3, 4), "$x$", "$y$"),
              T(("$i$", *(str(i) for i in range(1, 8))), ("$x$", 1, 2, 2, 3, 4, 5, ""), ("$y$", 2, 3, 3, 6, 7, 7, 8),
                caption="The larger tied example", align="l" + "r" * 7)),
        code=(
            "from scipy import stats\n"
            "from ml.stats_tests import wilcoxon_rank_sum_test\n"
            "r = wilcoxon_rank_sum_test([1, 2, 2], [2, 3, 4])\n"
            "big = wilcoxon_rank_sum_test([1, 2, 2, 3, 4, 5], [2, 3, 3, 6, 7, 7, 8])\n"
            "# For contrast only: SciPy's normal approximation\n"
            "scipy_mwu = stats.mannwhitneyu\n"
            "result = {'W': r.statistic, 'p': r.p_value,\n"
            "          'normal approximation p (contrast)': scipy_mwu([1, 2, 2], [2, 3, 4], method='asymptotic').pvalue,\n"
            "          'W, larger example': big.statistic, 'p, larger example': big.p_value,\n"
            "          'SciPy p, larger example': scipy_mwu([1, 2, 2, 3, 4, 5], [2, 3, 3, 6, 7, 7, 8]).pvalue}"),
        steps=(
            S("Pooled ranks: 1 → 1; the three 2s share 2–4, so 3 each; 3 → 5; 4 → 6. $x$ has ranks (1, 3, 3)", r"W = 7 - \tfrac{3\cdot 4}{2} = 1"),
            S(r"$x$'s ranks are any 3 of (1, 3, 3, 3, 5, 6), $\binom{6}{3} = 20$ ways; only rank 1 with two of the 3s (3 ways) gives $W \le 1$",
              r"p = \min\!\left(2\cdot\tfrac{3}{20},\ 2\cdot 1,\ 1\right) = 0.3"),
            S("For contrast, the normal approximation: mean 4.5, tie-corrected variance 4.65", r"z = \frac{1 - 4.5 + 0.5}{\sqrt{4.65}} = -1.391215,\quad p = 0.164160"),
            S("Larger example: $x$ has pooled ranks (1, 3, 3, 6, 8, 9)", r"W = 30 - 21 = 9"),
            S("Its exact $p$ counts 1,716 splits (R 4.6.0: 0.0874; too many to list here); the normal approximation, variance 47.788462",
              r"z = \frac{9 - 21 + 0.5}{6.912920} = -1.663557,\quad p = 0.096202"),
        ),
        r_code=(
            "a <- wilcox.test(c(1, 2, 2), c(2, 3, 4)); b <- wilcox.test(c(1, 2, 2, 3, 4, 5), c(2, 3, 3, 6, 7, 7, 8))\n"
            "c(W = unname(a$statistic), p = a$p.value, `normal approximation p (contrast)` = wilcox.test(c(1, 2, 2), c(2, 3, 4), exact = FALSE)$p.value, `W, larger example` = unname(b$statistic), `p, larger example` = b$p.value, `SciPy p, larger example` = wilcox.test(c(1, 2, 2, 3, 4, 5), c(2, 3, 3, 6, 7, 7, 8), exact = FALSE)$p.value)"),
        values=(
            Value("W", "$W$", 1.0), Value("p", "Exact conditional $p$", 2 * 3 / 20),
            Value("normal approximation p (contrast)", "Normal approximation $p$ (contrast)", _normal_two_sided(3 / _MW_SD)),
            Value("W, larger example", "$W$, larger example", 9.0),
            Value("p, larger example", "Exact conditional $p$, larger example", None),
            Value("SciPy p, larger example", "SciPy / R 4.0–4.5 $p$, larger example (contrast)", _normal_two_sided(11.5 / _MW_BIG_SD)),
        ),
    ),
)

_H = 12 / 110 * (9 ** 2 / 3 + 13 ** 2 / 3 + 33 ** 2 / 4) - 33

KRUSKAL = Entry(
    anchor="kruskal-wallis",
    title="Kruskal–Wallis test",
    group="tests",
    summary="The rank-based comparison of three or more independent groups.",
    surfaces=("Hypothesis Testing: multi-group comparison (non-parametric)", "Table 1", "Explore (EDA): clustering", "Feature Selection: screening"),
    kind="library",
    formula=(
        F(r"H = \frac{\dfrac{12}{N(N+1)}\displaystyle\sum_g \frac{R_g^2}{n_g} - 3(N+1)}{1 - \dfrac{\sum (t^3 - t)}{N^3 - N}},\qquad p = \Pr\big(\chi^2_{k-1} > H\big)",
          "$R_g$ is group $g$'s rank sum (mid-ranks); $t$ are the sizes of tied groups"),
    ),
    implementation="`ml/stats_tests.py` `k_sample_location_test(groups, parametric=False)` calls `scipy.stats.kruskal(*groups)` (tie-corrected).",
    meaning="A small $p$ says at least one group tends to have larger values than another. Follow it with pairwise comparisons, corrected for multiplicity, to say which.",
    verification=("`tests/r/hypothesis_tests_reference.R` runs `kruskal.test`; "
                  "`tests/test_hypothesis_tests_match_r.py` pins $H$ and $p$ (largest difference 3.5e-18)."),
    rows=(TableRow("k_sample_location_test (scipy.stats.kruskal)", SCIPY,
                   "R 4.6.0 kruskal.test (tests/r/hypothesis_tests_reference.R), pinned in tests/test_hypothesis_tests_match_r.py; worked example agrees with R 4.6.0"),),
    r_scripts=("tests/r/hypothesis_tests_reference.R",),
    pytests=("tests/test_hypothesis_tests_match_r.py",),
    references=("Kruskal WH, Wallis WA. Use of ranks in one-criterion variance analysis. JASA 1952;47:583-621.",),
    example=Example(
        data=(T(("$i$", "Group 1", "Group 2", "Group 3"), (1, 1, 2, 6), (2, 3, 4, 8), (3, 5, 7, 9), (4, "", "", 10)),),
        code=(
            "from ml.stats_tests import k_sample_location_test\n"
            "H, p, name = k_sample_location_test([[1, 3, 5], [2, 4, 7], [6, 8, 9, 10]], parametric=False)\n"
            "result = {'H': H, 'p': p, 'test': name}"),
        steps=(
            S("The ten values are 1…10 without ties, so ranks equal values", r"R = (9,\ 13,\ 33)"),
            S("Statistic", r"H = \frac{12}{110}\left(\frac{81}{3} + \frac{169}{3} + \frac{1089}{4}\right) - 33 = 5.790909"),
            S(r"On 2 df, $\Pr(\chi^2_2 > H) = e^{-H/2}$", r"p = 0.055274"),
        ),
        r_code="w <- kruskal.test(list(c(1, 3, 5), c(2, 4, 7), c(6, 8, 9, 10)))\nc(H = unname(w$statistic), p = w$p.value)",
        values=(Value("H", "$H$", _H), Value("p", "$p$-value", math.exp(-_H / 2))),
    ),
)

_E = (7, 8, 7, 8)
_X2_YATES = sum(2.5 ** 2 / e for e in _E)
_X2_PLAIN = sum(9 / e for e in _E)
_TAB22 = T(("", "Column 1", "Column 2"), ("Row 1", 10, 5), ("Row 2", 4, 11), caption="2×2 table")
_TAB23 = T(("", "Column 1", "Column 2", "Column 3"), ("Row 1", 8, 4, 3), ("Row 2", 2, 6, 7), caption="2×3 table")

CHI_SQUARE = Entry(
    anchor="chi-square",
    title="Pearson's chi-square test (Yates on a 2×2)",
    group="tests",
    summary="Tests whether two categorical variables are associated, comparing observed counts with those expected under independence. On a 2×2 table the app applies Yates' continuity correction, as R's chisq.test does by default.",
    surfaces=("Hypothesis Testing: categorical association", "Table 1", "Explore (EDA): clustering, missingness screen"),
    kind="library",
    formula=(
        F(r"E_{ij} = \frac{(\text{row } i \text{ total})(\text{column } j \text{ total})}{n},\qquad X^2 = \sum_{ij}\frac{(O_{ij} - E_{ij})^2}{E_{ij}} \ \text{ on } (r-1)(c-1) \text{ df}"),
        F(r"X^2_{\text{Yates}} = \sum_{ij}\frac{\big(\lvert O_{ij} - E_{ij}\rvert - \tfrac{1}{2}\big)^2}{E_{ij}}", "2×2 tables only"),
    ),
    implementation=(
        "`ml/stats_tests.py` `categorical_association_test` and `categorical_association_summary` "
        "call `scipy.stats.chi2_contingency(table)` (default `correction=True`, which applies "
        "Yates only when df = 1). The result shows df and the smallest expected count."),
    meaning=(
        "A small $p$ says the distribution of one variable differs across the categories of the "
        "other. It says nothing about strength: with thousands of rows a trivial association is "
        "'significant'. Report Cramér's $V$ beside it. When an expected count is below 5 the "
        "approximation is poor; use Fisher's exact test (Table 1 switches automatically)."),
    verification=("`tests/r/hypothesis_tests_reference.R` runs `chisq.test` on a 2×2 (Yates) and a 2×3 "
                  "table; `tests/test_hypothesis_tests_match_r.py` pins them (largest difference 8.9e-16)."),
    rows=(TableRow("categorical_association_test (scipy.stats.chi2_contingency, correction=True)", SCIPY,
                   "R 4.6.0 chisq.test (tests/r/hypothesis_tests_reference.R), pinned in tests/test_hypothesis_tests_match_r.py; worked example agrees with R 4.6.0"),),
    r_scripts=("tests/r/hypothesis_tests_reference.R",),
    pytests=("tests/test_hypothesis_tests_match_r.py", "tests/test_hypothesis_testing_reports_cramers_v.py"),
    conventions=(
        Convention("Yates by default on a 2×2, as R",
                   "R's `chisq.test` and SciPy both apply Yates' correction to a 2×2 table by "
                   "default; many textbooks and SAS's default report the uncorrected statistic. "
                   "Yates makes the test conservative ($p$ larger). In the example the corrected "
                   "$p$ is 0.067 and the uncorrected 0.028. Cramér's $V$ always uses the uncorrected "
                   "statistic (see *Cramér's V*)."),
    ),
    references=("Yates F. Contingency tables involving small numbers and the χ² test. Suppl J R Stat Soc 1934;1:217-235.",),
    example=Example(
        data=(_TAB22, _TAB23),
        code=(
            "from scipy import stats\n"
            "from ml.stats_tests import categorical_association_summary\n"
            "s = categorical_association_summary([[10, 5], [4, 11]])\n"
            "s3 = categorical_association_summary([[8, 4, 3], [2, 6, 7]])\n"
            "plain = stats.chi2_contingency([[10, 5], [4, 11]], correction=False)  # contrast only\n"
            "result = {'X2 (Yates)': s['stat'], 'p (Yates)': s['p'], 'smallest expected': s['min_expected'],\n"
            "          'X2 uncorrected (contrast)': plain[0], 'p uncorrected (contrast)': plain[1],\n"
            "          'X2, 2x3': s3['stat'], 'p, 2x3': s3['p'], 'df, 2x3': s3['dof']}"),
        steps=(
            S("2×2: row totals 15, 15; column totals 14, 16; $n = 30$", r"E = (7,\ 8;\ 7,\ 8),\quad \lvert O - E\rvert = 3"),
            S("With Yates' correction", r"X^2 = 2.5^2\left(\tfrac{1}{7} + \tfrac{1}{8} + \tfrac{1}{7} + \tfrac{1}{8}\right) = 3.348214"),
            S(r"On 1 df, $p = \operatorname{erfc}\sqrt{X^2/2}$", r"p = 0.067278"),
            S("Uncorrected, for contrast", r"X^2 = 3^2\cdot 0.535714 = 4.821429,\quad p = 0.028108"),
            S("2×3: every expected count is 5, on 2 df", r"X^2 = \tfrac{1}{5}(9 + 1 + 4 + 9 + 1 + 4) = 5.6"),
            S(r"On 2 df, $p = e^{-X^2/2}$", r"p = 0.060810"),
        ),
        r_code=(
            "m <- matrix(c(10, 4, 5, 11), 2); m3 <- matrix(c(8, 2, 4, 6, 3, 7), 2); a <- chisq.test(m); b <- chisq.test(m, correct = FALSE); c3 <- chisq.test(m3)\n"
            "c(`X2 (Yates)` = unname(a$statistic), `p (Yates)` = a$p.value, `smallest expected` = min(a$expected), `X2 uncorrected (contrast)` = unname(b$statistic), `p uncorrected (contrast)` = b$p.value, `X2, 2x3` = unname(c3$statistic), `p, 2x3` = c3$p.value, `df, 2x3` = unname(c3$parameter))"),
        values=(
            Value("X2 (Yates)", "$X^2$ with Yates' correction", _X2_YATES), Value("p (Yates)", "$p$ with Yates' correction", math.erfc(math.sqrt(_X2_YATES / 2))),
            Value("smallest expected", "Smallest expected count", 7.0),
            Value("X2 uncorrected (contrast)", "$X^2$ uncorrected (contrast)", _X2_PLAIN),
            Value("p uncorrected (contrast)", "$p$ uncorrected (contrast)", math.erfc(math.sqrt(_X2_PLAIN / 2))),
            Value("X2, 2x3", "$X^2$, 2×3 table", 5.6), Value("p, 2x3", "$p$, 2×3 table", math.exp(-2.8)), Value("df, 2x3", "df, 2×3 table", 2),
        ),
    ),
)

CRAMERS_V = Entry(
    anchor="cramers-v",
    title="Cramér's V",
    group="tests",
    summary="The strength of association between two categorical variables, from 0 (none) to 1 (each category of one fixes the other).",
    surfaces=("Hypothesis Testing: categorical association", "Explore (EDA): clustering"),
    kind="custom",
    formula=(F(r"V = \sqrt{\frac{X^2}{n\,(\min(r, c) - 1)}}", "$X^2$ is the uncorrected Pearson chi-square"),),
    implementation=(
        "The application's own code: `ml/stats_tests.py` `cramers_v` and `ml/clustering.py` "
        "`_cramers_v`, both with `scipy.stats.chi2_contingency(table, correction=False)`."),
    meaning=("A common reading: about 0.1 small, 0.3 medium, 0.5 large for a 2×2 table (Cohen). "
             "Unlike the p-value, $V$ does not grow with the number of rows."),
    verification=("`tests/r/cramers_v_reference.R` computes `sqrt(chisq.test(correct = FALSE)` statistic "
                  "divided by $n(\\min(r, c) - 1)$, the `DescTools::CramerV` definition; "
                  "`tests/test_cramers_v_uses_the_uncorrected_chi_square.py` and "
                  "`tests/test_hypothesis_testing_reports_cramers_v.py` pin it."),
    rows=(TableRow("cramers_v (ml/stats_tests.py), _cramers_v (ml/clustering.py)", "custom (application code) using SciPy chi2_contingency(correction=False)",
                   "R 4.6.0 chisq.test(correct = FALSE), the DescTools::CramerV definition (tests/r/cramers_v_reference.R), pinned in tests/test_cramers_v_uses_the_uncorrected_chi_square.py; worked example agrees with R 4.6.0"),),
    r_scripts=("tests/r/cramers_v_reference.R",),
    pytests=("tests/test_cramers_v_uses_the_uncorrected_chi_square.py", "tests/test_hypothesis_testing_reports_cramers_v.py"),
    conventions=(
        Convention("$V$ uses the uncorrected statistic, even when the p-value is Yates-corrected",
                   "Yates' correction is about the p-value's approximation, not the effect size; "
                   "computing $V$ from the corrected $X^2$ understates it. `DescTools::CramerV` uses "
                   "the uncorrected statistic by default, as the app does. Bias-corrected $V$ "
                   "(Bergsma 2013) is smaller again in small samples and is not used."),
    ),
    references=("Cramér H. Mathematical Methods of Statistics. 1946.", "Bergsma W. A bias-correction for Cramér's V and Tschuprow's T. J Korean Stat Soc 2013;42:323-328."),
    example=Example(
        data=(_TAB22, _TAB23),
        code=(
            "import math\n"
            "from scipy import stats\n"
            "from ml.stats_tests import cramers_v\n"
            "yates = stats.chi2_contingency([[10, 5], [4, 11]])[0]   # contrast only\n"
            "result = {'V, 2x2': cramers_v([[10, 5], [4, 11]]), 'V, 2x3': cramers_v([[8, 4, 3], [2, 6, 7]]),\n"
            "          'V from the Yates X2 (contrast)': math.sqrt(yates / 30)}"),
        steps=(
            S(r"2×2: uncorrected $X^2 = 4.821429$, $n = 30$, $\min(r, c) - 1 = 1$", r"V = \sqrt{4.821429/30} = 0.400892"),
            S("2×3: $X^2 = 5.6$", r"V = \sqrt{5.6/30} = 0.432049"),
            S("From the Yates-corrected $X^2 = 3.348214$ the 2×2 value would be understated", r"\sqrt{3.348214/30} = 0.334077"),
        ),
        r_code=(
            "m <- matrix(c(10, 4, 5, 11), 2); m3 <- matrix(c(8, 2, 4, 6, 3, 7), 2); v <- function(t, ...) sqrt(unname(chisq.test(t, ...)$statistic) / (sum(t) * (min(dim(t)) - 1)))\n"
            "c(`V, 2x2` = v(m, correct = FALSE), `V, 2x3` = v(m3), `V from the Yates X2 (contrast)` = v(m))"),
        values=(Value("V, 2x2", "$V$, 2×2", math.sqrt(_X2_PLAIN / 30)), Value("V, 2x3", "$V$, 2×3", math.sqrt(5.6 / 30)),
                Value("V from the Yates X2 (contrast)", "$V$ from the corrected $X^2$ (contrast)", math.sqrt(_X2_YATES / 30))),
    ),
)

# Fisher on (1, 1 / 1, 5): margins 2 and 2 of 8, so a ∈ {0, 1, 2} with
# weights C(2, a) C(6, 2 − a) = 15, 12, 1. The conditional MLE and both CI
# limits are roots of quadratics.
_LO = (-12 + math.sqrt(144 + 4 * 15 * (1 / 0.975 - 1))) / 2
_HI = (0.975 * 12 + math.sqrt((0.975 * 12) ** 2 + 4 * 0.025 * 0.975 * 15)) / (2 * 0.025)

FISHER_EXACT = Entry(
    anchor="fisher-exact",
    title="Fisher's exact test and its conditional odds ratio",
    group="tests",
    summary="The exact test of association for a 2×2 table, with R's estimate of the odds ratio (the conditional maximum-likelihood estimate) and its exact 95% confidence interval.",
    surfaces=("Hypothesis Testing: categorical association (Fisher)", "Table 1", "Explore (EDA): missingness screen"),
    kind="library",
    formula=(
        F(r"\Pr(a;\ \psi) \propto \binom{m}{a}\binom{n - m}{k - a}\,\psi^{a}",
          "with the margins fixed, the top-left cell $a$ is noncentral hypergeometric; $\\psi$ is the odds ratio"),
        F(r"p = \sum_{x:\ \Pr(x;\,1)\, \le\, \Pr(a_{\text{obs}};\,1)} \Pr(x;\ 1)", "two-sided"),
        F(r"\mathbb{E}[a;\ \hat\psi] = a_{\text{obs}} \qquad \Pr(a \ge a_{\text{obs}};\ \psi_L) = 0.025 \qquad \Pr(a \le a_{\text{obs}};\ \psi_U) = 0.025",
          "the conditional MLE and the exact 95% interval"),
    ),
    implementation=(
        "`ml/stats_tests.py` `categorical_association_test(table, use_fisher=True)`: $p$ from "
        "`scipy.stats.fisher_exact(table)`; the estimate and interval from `fisher_conditional_or`, "
        "which calls `scipy.stats.contingency.odds_ratio(table, kind='conditional')` and its "
        "`confidence_interval(0.95)`. Larger tables in Table 1 use `ml/fisher_rxc.py`."),
    meaning=(
        "An odds ratio of 4 says the odds of the outcome are four times higher in the first row "
        "than in the second. With small counts the interval is wide, and a zero cell gives an "
        "infinite estimate or bound, as in R."),
    verification=(
        "`tests/r/hypothesis_tests_reference.R` reproduces `fisher.test`'s $p$, estimate and interval "
        "(its own root finder run to tolerance 1e-13); `tests/test_hypothesis_tests_match_r.py` and "
        "`tests/test_wilcoxon_and_fisher_follow_r.py` pin them (1.2e-12 relative)."),
    rows=(TableRow("categorical_association_test (scipy.stats.fisher_exact); fisher_conditional_or (scipy.stats.contingency.odds_ratio, kind='conditional')", SCIPY,
                   "R 4.6.0 fisher.test p, conditional MLE and CI (tests/r/hypothesis_tests_reference.R), pinned in tests/test_hypothesis_tests_match_r.py, tests/test_wilcoxon_and_fisher_follow_r.py; worked example agrees with R 4.6.0"),),
    r_scripts=("tests/r/hypothesis_tests_reference.R",),
    pytests=("tests/test_hypothesis_tests_match_r.py", "tests/test_wilcoxon_and_fisher_follow_r.py"),
    conventions=(
        Convention("Conditional MLE (R) versus the sample odds ratio $ad/bc$",
                   "SciPy's `fisher_exact` returns the sample odds ratio $ad/bc$ as its 'statistic'; "
                   "R's `fisher.test` reports the conditional maximum-likelihood estimate, which is "
                   "pulled toward 1 in small tables. The app reports R's estimate. In the example "
                   "$ad/bc = 5$ and the conditional MLE is $\\sqrt{15} = 3.873$. The p-values agree."),
        Convention("R's printed interval is rounded by its root finder",
                   "`fisher.test` finds the interval limits with `uniroot` at its default "
                   "tolerance, so its printed upper limit can differ from the exact root by up to "
                   "about 1% (here 466.62 against 469.25). The app's limits are the exact roots; the "
                   "R column is held to R's tolerance, and the reference script reruns R's own code "
                   "more tightly."),
    ),
    references=("Fisher RA. On the interpretation of χ² from contingency tables. J R Stat Soc 1922;85:87-94.",
                "Agresti A. Categorical Data Analysis, 3rd ed. 2013, section 3.5."),
    example=Example(
        data=(T(("", "Column 1", "Column 2"), ("Row 1", "$a = 1$", "$b = 1$"), ("Row 2", "$c = 1$", "$d = 5$")),),
        code=(
            "from ml.stats_tests import categorical_association_test, fisher_conditional_or\n"
            "t = [[1, 1], [1, 5]]\n"
            "stat, p, name = categorical_association_test(t, use_fisher=True)\n"
            "est, lo, hi = fisher_conditional_or(t)\n"
            "result = {'p': p, 'odds ratio (conditional MLE)': est, 'CI lower': lo, 'CI upper': hi,\n"
            "          'ad/bc (contrast)': (1 * 5) / (1 * 1)}"),
        steps=(
            S("Margins: first row 2, first column 2, $n = 8$; $a \\in \\{0, 1, 2\\}$ with weights", r"\binom{2}{a}\binom{6}{2-a} = 15,\ 12,\ 1 \quad(\text{total } 28)"),
            S("Tables no more likely than the observed $a = 1$ (12/28): $a = 1, 2$", r"p = \tfrac{13}{28} = 0.464286"),
            S(r"Conditional MLE: $\mathbb{E}[a;\psi] = \frac{12\psi + 2\psi^2}{15 + 12\psi + \psi^2} = 1$ gives $\psi^2 = 15$", r"\hat\psi = \sqrt{15} = 3.872983"),
            S(r"Lower limit: $\frac{15}{15 + 12\psi + \psi^2} = 0.975$, i.e. $\psi^2 + 12\psi - 15(1/0.975 - 1) = 0$", r"\psi_L = 0.031966"),
            S(r"Upper limit: $\frac{15 + 12\psi}{15 + 12\psi + \psi^2} = 0.025$, i.e. $0.025\psi^2 - 11.7\psi - 14.625 = 0$", r"\psi_U = 469.246679"),
            S("For contrast, the sample odds ratio", r"ad/bc = 5"),
        ),
        r_code=(
            "f <- fisher.test(matrix(c(1, 1, 1, 5), 2))\n"
            "c(p = f$p.value, `odds ratio (conditional MLE)` = unname(f$estimate), `CI lower` = f$conf.int[1], `CI upper` = f$conf.int[2], `ad/bc (contrast)` = 5)"),
        values=(
            Value("p", "$p$-value", 13 / 28),
            Value("odds ratio (conditional MLE)", "Odds ratio (conditional MLE)", math.sqrt(15), r_tol=1e-4),
            Value("CI lower", "95% CI lower limit", _LO, tol=1e-7, r_tol=1e-2),
            Value("CI upper", "95% CI upper limit", _HI, tol=1e-7, r_tol=1e-2),
            Value("ad/bc (contrast)", "Sample odds ratio $ad/bc$ (contrast)", 5.0),
        ),
    ),
)

_W3 = 4.5 / (42 / 9)

SHAPIRO_WILK = Entry(
    anchor="shapiro-wilk",
    title="Shapiro–Wilk normality test",
    group="tests",
    summary="Tests whether a sample could come from a normal distribution. It decides the default between parametric and rank-based tests on Hypothesis Testing and in Table 1.",
    surfaces=("Hypothesis Testing: normality test and the assumption check", "Table 1", "Explore (EDA)"),
    kind="library",
    formula=(
        F(r"W = \frac{\left(\sum_i a_i\, x_{(i)}\right)^2}{\sum_i (x_i - \bar x)^2}",
          "$x_{(i)}$ sorted; $a_i$ from the expected normal order statistics (Royston's approximation, algorithm AS R94); up to 5,000 values; above that the app uses D'Agostino–Pearson's $K^2$ on every value"),
        F(r"n = 3:\quad p = \frac{6}{\pi}\left(\arcsin\sqrt{W} - \arcsin\sqrt{3/4}\right)", "exact"),
    ),
    implementation=(
        "`ml/stats_tests.py` `normality_check` calls `scipy.stats.shapiro`; the Hypothesis Testing "
        "page defaults to the parametric test only when every sample has $n \\ge 8$ and $p > 0.05$ "
        "(`_parametric_default`). Above 5,000 values `normality_check` switches to "
        "`scipy.stats.normaltest` (D'Agostino–Pearson). Table 1's `_is_normal` and the EDA "
        "residual check use the same function."),
    meaning=(
        "A small $p$ says the sample is unlikely to be normal. In large samples it rejects for "
        "departures too small to matter, and in small samples it cannot detect large ones, so "
        "read it with a histogram or Q–Q plot. Normality of the raw outcome is rarely what a "
        "model assumes; regression assumes normal errors."),
    verification=("`tests/r/hypothesis_tests_reference.R` runs `shapiro.test`; "
                  "`tests/test_hypothesis_tests_match_r.py` pins $W$ and $p$ (largest difference 6.8e-16)."),
    rows=(TableRow("normality_check (scipy.stats.shapiro); _is_normal (ml/table_one.py)", SCIPY,
                   "R 4.6.0 shapiro.test (tests/r/hypothesis_tests_reference.R), pinned in tests/test_hypothesis_tests_match_r.py; worked example agrees with R 4.6.0"),),
    r_scripts=("tests/r/hypothesis_tests_reference.R",),
    pytests=("tests/test_hypothesis_tests_match_r.py",),
    references=("Shapiro SS, Wilk MB. An analysis of variance test for normality. Biometrika 1965;52:591-611.",
                "Royston P. Applied Statistics 1995;44:547-551."),
    example=Example(
        data=(column("$x_i$", (1, 2, 4)),),
        code=(
            "from ml.stats_tests import normality_check\n"
            "W, p, name = normality_check([1, 2, 4])\n"
            "result = {'W': W, 'p': p}"),
        steps=(
            S(r"For $n = 3$ the coefficients are exact, $a = (-1/\sqrt{2},\ 0,\ 1/\sqrt{2})$", r"\left(\textstyle\sum a_i x_{(i)}\right)^2 = \left(\tfrac{4 - 1}{\sqrt 2}\right)^2 = 4.5"),
            S(r"With $\bar x = 7/3$", r"\textstyle\sum (x - \bar x)^2 = 42/9"),
            S("Statistic", r"W = \frac{4.5}{42/9} = \frac{27}{28} = 0.964286"),
            S("Exact $p$", r"p = \tfrac{6}{\pi}\,(1.380671 - 1.047198) = 0.636887"),
        ),
        r_code="s <- shapiro.test(c(1, 2, 4))\nc(W = unname(s$statistic), p = s$p.value)",
        values=(Value("W", "$W$", _W3), Value("p", "$p$-value", 6 / math.pi * (math.asin(math.sqrt(_W3)) - math.asin(math.sqrt(0.75))))),
    ),
)

CORRELATION = Entry(
    anchor="correlation-tests",
    title="Correlation tests: Pearson, Spearman and Kendall",
    group="tests",
    summary="The correlation between two numeric variables with a p-value for no correlation: Pearson for a straight-line relationship, Spearman and Kendall for any monotone one.",
    surfaces=("Hypothesis Testing: correlation test", "Explore (EDA): linearity screen"),
    kind="library",
    formula=(
        F(r"t = r\,\sqrt{\frac{n-2}{1 - r^2}} \ \text{ on } n - 2 \text{ df}",
          "Pearson $r$; Spearman $\\rho$ is Pearson's $r$ on the ranks, and SciPy's $p$ for it uses the same $t$ approximation"),
        F(r"\tau_b = \frac{n_c - n_d}{\sqrt{(n_0 - n_1)(n_0 - n_2)}}",
          "Kendall: concordant minus discordant pairs; exact $p$ for small samples without ties"),
    ),
    implementation=(
        "`ml/stats_tests.py` `correlation_test` calls `scipy.stats.pearsonr`, `spearmanr` or "
        "`kendalltau` (defaults, two-sided) on the complete pairs; at least 3 pairs."),
    meaning=(
        "$r^2$ is the share of variance in one variable explained by a straight line in the other. "
        "Spearman and Kendall measure whether one tends to rise with the other. None of them is "
        "causal, and a correlation near 0 does not rule out a U-shaped relationship."),
    verification=("Checked against R's `cor.test` with each method in the worked example; Kendall's "
                  "variant b matches R's `cor.test(method = 'kendall')`."),
    rows=(TableRow("correlation_test (scipy.stats.pearsonr, spearmanr, kendalltau)", SCIPY,
                   "R 4.6.0 cor.test (worked example agrees with R 4.6.0)"),),
    conventions=(
        Convention("Spearman's $p$: $t$ approximation (SciPy) versus exact (R's default)",
                   "For fewer than 1,290 pairs without ties, R's `cor.test(method = 'spearman')` "
                   "computes an exact $p$ (algorithm AS 89); SciPy, and so the app, uses the $t$ "
                   "approximation, which R gives with `exact = FALSE`. In the example: 0.4 against "
                   "R's default 0.4167. The difference matters only for small samples."),
    ),
    references=("Kendall MG. Rank Correlation Methods, 4th ed. 1970.",),
    example=Example(
        data=(T(("$i$", "$x_i$", "$y_i$"), (1, 1, 2), (2, 2, 1), (3, 3, 4), (4, 4, 3)),),
        code=(
            "import numpy as np\n"
            "from ml.stats_tests import correlation_test\n"
            "x, y = np.array([1, 2, 3, 4.0]), np.array([2, 1, 4, 3.0])\n"
            "result = {}\n"
            "for m in ('pearson', 'spearman', 'kendall'):\n"
            "    r, p, name = correlation_test(x, y, method=m)\n"
            "    result[f'{m} r'], result[f'{m} p'] = r, p"),
        steps=(
            S(r"Deviations $x - 2.5 = (-1.5, -0.5, 0.5, 1.5)$, $y - 2.5 = (-0.5, -1.5, 1.5, 0.5)$", r"r = \frac{3}{\sqrt{5\cdot 5}} = 0.6"),
            S(r"With $n = 4$ (2 df) the two-sided $p$ is exactly $1 - \lvert r\rvert$", r"p = 0.4"),
            S(r"The values are already ranks, so Spearman equals Pearson (R's exact $p$ would be $10/24 = 0.4167$)", r"\rho = 0.6,\quad p = 0.4"),
            S("Kendall: of 6 pairs, 4 concordant and 2 discordant", r"\tau = \tfrac{4 - 2}{6} = 0.333333"),
            S("Exact $p$: orderings of 4 with 0…6 discordant pairs number 1, 3, 5, 6, 5, 3, 1; $\\lvert\\tau\\rvert \\ge 1/3$ in 18", r"p = \tfrac{18}{24} = 0.75"),
        ),
        r_code=(
            "x <- c(1, 2, 3, 4); y <- c(2, 1, 4, 3); a <- cor.test(x, y); b <- cor.test(x, y, method = 'spearman', exact = FALSE); k <- cor.test(x, y, method = 'kendall')\n"
            "c(`pearson r` = unname(a$estimate), `pearson p` = a$p.value, `spearman r` = unname(b$estimate), `spearman p` = b$p.value, `kendall r` = unname(k$estimate), `kendall p` = k$p.value)"),
        values=(
            Value("pearson r", "Pearson $r$", 0.6), Value("pearson p", "Pearson $p$", 0.4),
            Value("spearman r", r"Spearman $\rho$", 0.6), Value("spearman p", "Spearman $p$ ($t$ approximation)", 0.4),
            Value("kendall r", r"Kendall $\tau_b$", 1 / 3), Value("kendall p", "Kendall $p$ (exact)", 0.75),
        ),
    ),
)

MULTIPLICITY = Entry(
    anchor="multiplicity",
    title="Multiplicity: expected false positives, family-wise error, and adjusted p-values",
    group="tests",
    summary="How many 'significant' results chance alone would give in a family of tests, the chance of at least one, and the adjusted p-values (Benjamini–Hochberg by default) the app reports when a correction is applied.",
    surfaces=("Hypothesis Testing: multiple-testing warning and correction", "Table 1", "Report Export (Methods)"),
    kind="custom",
    formula=(
        F(r"\text{expected by chance} = \alpha\, m \qquad \text{family-wise error} = 1 - (1 - \alpha)^m"),
        F(r"q^{\mathrm{BH}}_{(i)} = \min_{j \ge i}\ \min\!\left(1,\ \frac{m\,p_{(j)}}{j}\right)", "Benjamini–Hochberg, $p$ sorted ascending"),
        F(r"q^{\mathrm{Holm}}_{(i)} = \max_{j \le i}\ \min\!\big(1,\ (m - j + 1)\,p_{(j)}\big) \qquad q^{\mathrm{Bonf}} = \min(1,\ m\,p)",
          "Benjamini–Yekutieli is also offered"),
    ),
    implementation=(
        "The application's own arithmetic, `ml/multiplicity.py` `expected_by_chance` and "
        "`family_wise_error_rate`, and `adjust`, a thin adapter over "
        "`statsmodels.stats.multitest.multipletests(p, alpha, method)` (default `fdr_bh`). A test "
        "without a p-value is carried through unadjusted, not counted as $p = 1$."),
    meaning=(
        "Run 20 tests on noise at $\\alpha = 0.05$ and expect one 'hit'; the chance of at least one is "
        "64%. That is why a count of uncorrected significant results means little, and why the "
        "app reports a corrected count or none. Benjamini–Hochberg q-values control the expected "
        "share of false discoveries; Holm and Bonferroni control the chance of any."),
    verification=("`tests/r/multiplicity_reference.R` checks the arithmetic and `p.adjust` with methods "
                  "BH, BY, bonferroni and holm; `tests/test_importance_and_multiplicity_match_r.py` pins "
                  "them (largest difference 5.6e-17)."),
    rows=(TableRow("expected_by_chance, family_wise_error_rate, adjust (ml/multiplicity.py; statsmodels multipletests)", "custom (application code) using statsmodels 0.14.6",
                   "R 4.6.0 arithmetic and p.adjust (tests/r/multiplicity_reference.R), pinned in tests/test_importance_and_multiplicity_match_r.py; worked example agrees with R 4.6.0"),),
    r_scripts=("tests/r/multiplicity_reference.R",),
    pytests=("tests/test_importance_and_multiplicity_match_r.py",),
    conventions=(
        Convention("What counts as the family is the researcher's decision",
                   "The app does not silently correct every test run in a session; the "
                   "correction is applied to a family the user declares, and it is recorded."),
    ),
    references=("Benjamini Y, Hochberg Y. J R Stat Soc B 1995;57:289-300.", "Holm S. A simple sequentially rejective multiple test procedure. Scand J Stat 1979;6:65-70."),
    example=Example(
        data=(T(("Test $j$", "1", "2", "3", "4"), ("$p_j$", 0.01, 0.02, 0.03, 0.5), align="lrrrr"),),
        data_note=r"And a family of twenty tests at $\alpha = 0.05$.",
        code=(
            "from ml.multiplicity import adjust, expected_by_chance, family_wise_error_rate\n"
            "fam = [{'test_name': f't{i}', 'p_value': p} for i, p in enumerate([0.01, 0.02, 0.03, 0.5])]\n"
            "bh = [t['q_value'] for t in adjust(fam, method='fdr_bh')['tests']]\n"
            "holm = [t['q_value'] for t in adjust(fam, method='holm')['tests']]\n"
            "bonf = [t['q_value'] for t in adjust(fam, method='bonferroni')['tests']]\n"
            "result = {'expected by chance (20 tests)': expected_by_chance(20), 'FWER (20 tests)': family_wise_error_rate(20),\n"
            "          'BH q1': bh[0], 'BH q2': bh[1], 'BH q3': bh[2], 'BH q4': bh[3],\n"
            "          'Holm q2': holm[1], 'Bonferroni q3': bonf[2]}"),
        steps=(
            S("Twenty tests", r"0.05\cdot 20 = 1,\qquad 1 - 0.95^{20} = 0.641514"),
            S("Benjamini–Hochberg: $m\\,p_{(j)}/j$", r"(0.04,\ 0.04,\ 0.04,\ 0.5)"),
            S("Running minimum from the largest down leaves them unchanged", r"q^{\mathrm{BH}} = (0.04,\ 0.04,\ 0.04,\ 0.5)"),
            S("Holm: $(m - j + 1)\\,p_{(j)} = (0.04, 0.06, 0.06, 0.5)$, made non-decreasing", r"q^{\mathrm{Holm}}_2 = 0.06"),
            S("Bonferroni", r"q^{\mathrm{Bonf}}_3 = 4\cdot 0.03 = 0.12"),
        ),
        r_code=(
            "p <- c(0.01, 0.02, 0.03, 0.5); bh <- p.adjust(p, 'BH')\n"
            "c(`expected by chance (20 tests)` = 0.05 * 20, `FWER (20 tests)` = 1 - 0.95^20, `BH q1` = bh[1], `BH q2` = bh[2], `BH q3` = bh[3], `BH q4` = bh[4], `Holm q2` = p.adjust(p, 'holm')[2], `Bonferroni q3` = p.adjust(p, 'bonferroni')[3])"),
        values=(
            Value("expected by chance (20 tests)", "Expected by chance, 20 tests", 1.0),
            Value("FWER (20 tests)", "Chance of at least one, 20 tests", 1 - 0.95 ** 20),
            Value("BH q1", "BH $q$, $p = 0.01$", 0.04), Value("BH q2", "BH $q$, $p = 0.02$", 0.04),
            Value("BH q3", "BH $q$, $p = 0.03$", 0.04), Value("BH q4", "BH $q$, $p = 0.5$", 0.5),
            Value("Holm q2", "Holm, $p = 0.02$", 0.06), Value("Bonferroni q3", "Bonferroni, $p = 0.03$", 0.12),
        ),
    ),
)

ENTRIES = (TABLE_ONE, WELCH_T, PAIRED_T, WELCH_ANOVA, WILCOXON_SIGNED_RANK, MANN_WHITNEY, KRUSKAL,
           CHI_SQUARE, CRAMERS_V, FISHER_EXACT, SHAPIRO_WILK, CORRELATION, MULTIPLICITY)
