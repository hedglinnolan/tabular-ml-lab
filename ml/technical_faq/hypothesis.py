"""Technical FAQ: Table 1 and the hypothesis tests."""
from __future__ import annotations

import math
from statistics import NormalDist

from ml.technical_faq.model import Convention, Entry, Example, TableRow, Value

_N = NormalDist()
SCIPY = "SciPy 1.18.0"


def _t4_two_sided(t: float) -> float:
    """Two-sided p of Student's t on 4 df: 1 − sinθ(1 + cos²θ/2), tanθ = t/2."""
    s = abs(t) / math.sqrt(t * t + 4)
    return 1 - s * (1 + (1 - s * s) / 2)


def _normal_two_sided(z: float) -> float:
    return 2 * (1 - _N.cdf(abs(z)))


# ── Table 1 ──────────────────────────────────────────────────────────────────
_AGE_B_VAR = (7.111111111111111 + 0.111111111111111 + 5.444444444444445) / 2
_SMD_AGE = (57.666666666666664 - 45) / math.sqrt((25 + 38 / 6) / 2)

TABLE_ONE = Entry(
    anchor="table-one",
    title="Table 1: summaries, standardized differences, test choice and q-values",
    group="tests",
    summary="The characteristics table by group: mean ± SD or median [IQR] per variable, the standardized mean difference (SMD) for two groups, and one test per variable chosen by a stated rule, reported as Benjamini–Hochberg q-values.",
    surfaces=("Explore (EDA): Table 1", "Report Export: Table 1 (CSV, LaTeX)"),
    kind="custom",
    formula=(
        "Summary: mean ± SD (n − 1) when Shapiro–Wilk p > 0.05 and n ≥ 8 (D'Agostino–Pearson from 5,000 rows),\n"
        "  else median [IQR] (type-7 quartiles); categories as n/observed (%)\n"
        "SMD, continuous: |m₁ − m₂| / sqrt((s₁² + s₂²)/2)\n"
        "SMD, categorical (Yang & Dalton): sqrt(Tᵀ S⁻¹ T), T = p₁ − p₂ over categories after the first,\n"
        "  S = average of the two multinomial covariance matrices (generalized inverse)\n"
        "Test, continuous: 2 groups, every group normal → Welch's t-test, else Wilcoxon rank-sum;\n"
        "  3+ groups → Welch's ANOVA or Kruskal–Wallis\n"
        "Test, categorical: any expected count < 5 → Fisher's exact test (exact for any table size),\n"
        "  else Pearson's chi-square (Yates on a 2×2)\n"
        "q = Benjamini–Hochberg over every p-value in the table; raw p-values are not shown"),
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
        "Table 1 is 20 tests; a raw p below 0.05 in one row means little on its own. In a "
        "randomized trial, baseline p-values test something known to be true by design and are "
        "often left out; the SMD is the better description."),
    verification=(
        "`tests/r/table_one_reference.R` computes both SMDs (the `tableone` definitions) and "
        "chooses the test by `chisq.test()$expected < 5`; `tests/r/fisher_rxc_reference.R` checks "
        "the r×c Fisher p against `fisher.test`. Pinned by `tests/test_table_one_smd_and_fisher_rule.py` "
        "and `tests/test_table_one_uses_fisher_for_any_small_table.py` (largest difference 1.3e-15)."),
    rows=(TableRow("generate_table1, _smd, _smd_categorical, _is_normal (ml/table_one.py)", "custom (application code) using SciPy and statsmodels",
                   "R 4.6.0 tableone SMD definitions and the expected-count rule (tests/r/table_one_reference.R), pinned in tests/test_table_one_smd_and_fisher_rule.py; worked example hand = live = R"),
          TableRow("fisher_exact_rxc (ml/fisher_rxc.py)", "custom (application code; FEXACT network algorithm)",
                   "R 4.6.0 fisher.test (tests/r/fisher_rxc_reference.R), pinned in tests/test_table_one_uses_fisher_for_any_small_table.py; worked example hand = live = R")),
    r_scripts=("tests/r/table_one_reference.R", "tests/r/fisher_rxc_reference.R"),
    pytests=("tests/test_table_one_smd_and_fisher_rule.py", "tests/test_table_one_uses_fisher_for_any_small_table.py", "tests/test_table_one.py"),
    conventions=(
        Convention("SMD denominator: tableone's average variance versus a pooled weighted SD",
                   "The app divides by sqrt((s₁² + s₂²)/2), the two variances averaged without "
                   "weighting by group size, as R's `tableone` and Austin (2009) do. A pooled SD "
                   "weighted by n − 1 gives a different value when the groups differ in size; "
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
        data=("Six people in two groups of three. Group A: age (40, 45, 50), site (a, a, c), smoker "
              "(yes, yes, no). Group B: age (55, 58, 60), site (b, b, c), smoker (yes, no, no)."),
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
        hand=(
            "**SMDs.** Age: means 45 and 57.667, variances 25 and 6.333, so SMD = 12.667/√15.667 = "
            "**3.200177**. Smoker (two levels, 'no' dropped): shares of 'yes' 2/3 and 1/3, so SMD = "
            "(1/3)/√((2/9 + 2/9)/2) = **0.707107**. Site (levels a, b, c; a dropped): T = (0 − 2/3, "
            "1/3 − 1/3) = (−2/3, 0); S = [[1/9, −1/9], [−1/9, 2/9]], S⁻¹ = [[18, 9], [9, 9]], so "
            "TᵀS⁻¹T = (4/9)·18 = 8 and SMD = √8 = **2.828427**.\n\n"
            "**Tests.** Age: three per group is too few to test normality, so the Wilcoxon rank-sum "
            "test. All of A is below all of B: W = 0, the most extreme of the C(6, 3) = 20 equally "
            "likely splits, so p = 2/20 = **0.1**. Site: every expected count is 1 (< 5), so "
            "Fisher's exact test on the 3×2 table. Its seven possible tables with these margins have "
            "probabilities 0.1 (six of them) and 0.4 (one with a, b and c split evenly), so "
            "p = P(table ≤ 0.1) = **0.6**. Smoker: expected counts 1.5, so Fisher on the 2×2 table; "
            "the observed table is the most likely one, p = **1**.\n\n"
            "**q-values** (Benjamini–Hochberg, m = 3, p sorted 0.1, 0.6, 1): "
            "q(smoker) = **1**, q(site) = min(0.6 · 3/2, 1) = **0.9**, q(age) = min(0.1 · 3, 0.9) = **0.3**."),
        r_code=(
            "a <- c(40, 45, 50); b <- c(55, 58, 60); ys <- c(2, 1) / 3; site <- matrix(c(2, 0, 0, 2, 1, 1), 3, byrow = TRUE)\n"
            "p <- c(age = wilcox.test(a, b)$p.value, site = fisher.test(site)$p.value, smoker = fisher.test(matrix(c(1, 2, 2, 1), 2))$p.value); q <- p.adjust(p, 'BH')\n"
            "S <- matrix(c(1, -1, -1, 2), 2) / 9; Tv <- c(-2/3, 0)\n"
            "c(`SMD age` = abs(mean(a) - mean(b)) / sqrt((var(a) + var(b)) / 2), `SMD site` = sqrt(drop(t(Tv) %*% solve(S) %*% Tv)), `SMD smoker` = abs(diff(ys)) / sqrt(sum(ys * (1 - ys)) / 2), `p age` = p[['age']], `q age` = q[['age']], `p site` = p[['site']], `q site` = q[['site']], `p smoker` = p[['smoker']], `q smoker` = q[['smoker']])"),
        values=(
            Value("SMD age", "SMD, age", _SMD_AGE), Value("SMD site", "SMD, site", math.sqrt(8)),
            Value("SMD smoker", "SMD, smoker", (1 / 3) / math.sqrt((2 / 9 + 2 / 9) / 2)),
            Value("p age", "p, age (Wilcoxon rank-sum)", 2 / 20), Value("q age", "q, age", 0.3),
            Value("p site", "p, site (Fisher, 3×2)", 0.6), Value("q site", "q, site", 0.9),
            Value("p smoker", "p, smoker (Fisher, 2×2)", 1.0), Value("q smoker", "q, smoker", 1.0),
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
        "t = (x̄₁ − x̄₂) / sqrt(s₁²/n₁ + s₂²/n₂)\n"
        "df = (s₁²/n₁ + s₂²/n₂)² / [ (s₁²/n₁)²/(n₁ − 1) + (s₂²/n₂)²/(n₂ − 1) ]   (Welch–Satterthwaite)\n"
        "p = 2 · P(T_df > |t|)"),
    implementation=(
        "`ml/stats_tests.py` `welch_t_test` calls `scipy.stats.ttest_ind(x1, x2, equal_var=False)` "
        "and returns t, the Welch–Satterthwaite df and the two-sided p; the label is *Welch's "
        "t-test* (`TWO_SAMPLE_T_TEST`). Missing values are dropped first."),
    meaning=(
        "A small p says the two group means differ by more than the scatter within groups would "
        "easily produce. It says nothing about the size or clinical relevance of the difference: "
        "report the difference in means with its confidence interval beside it."),
    verification=(
        "`tests/r/welch_reference.R` runs `t.test()`; `tests/test_the_t_test_is_welch.py` pins t, df "
        "and p (largest difference 1.8e-15)."),
    rows=(TableRow("welch_t_test (scipy.stats.ttest_ind, equal_var=False)", SCIPY,
                   "R 4.6.0 t.test() (tests/r/welch_reference.R), pinned in tests/test_the_t_test_is_welch.py; worked example hand = live = R"),),
    r_scripts=("tests/r/welch_reference.R",),
    pytests=("tests/test_the_t_test_is_welch.py",),
    conventions=(
        Convention("Welch by default, as R, versus Student",
                   "SciPy's default is Student's pooled-variance test; R's `t.test` default is "
                   "Welch's. The app passes `equal_var=False`. With equal group sizes the t "
                   "statistic is the same and only the df differ; with unequal variances and "
                   "sizes Student's test can be badly off. In the example's second pair, (1, 2, 3) "
                   "against (2, 6, 10), Welch's df is 2.25 and p = 0.221; Student's assumes "
                   "4 df and gives p = 0.168."),
    ),
    references=("Welch BL. The generalization of 'Student's' problem when several different population variances are involved. Biometrika 1947;34:28-35.",
                "Delacre M, Lakens D, Leys C. Why psychologists should by default use Welch's t-test instead of Student's t-test. 2017."),
    example=Example(
        data="Group 1: (1, 2, 3). Group 2: (3, 4, 5). For the convention note: (1, 2, 3) against (2, 6, 10).",
        code=(
            "from scipy import stats\n"
            "from ml.stats_tests import welch_t_test\n"
            "t, df, p = welch_t_test([1, 2, 3], [3, 4, 5])\n"
            "t2, df2, p2 = welch_t_test([1, 2, 3], [2, 6, 10])\n"
            "result = {'t': t, 'df': df, 'p': p, 'Welch df, second pair': df2, 'Welch p, second pair': p2,\n"
            "          # for contrast only; the app does not run Student's test\n"
            "          'Student p, second pair': stats.ttest_ind([1, 2, 3], [2, 6, 10]).pvalue}"),
        hand=(
            "1. Means 2 and 4; both variances 1; SE = √(1/3 + 1/3) = 0.816497; t = −2/0.816497 = "
            "**−2.449490**.\n"
            "2. df = (2/3)² / ((1/3)²/2 + (1/3)²/2) = **4**.\n"
            "3. On 4 df the two-sided p has a closed form: with tan θ = |t|/2, p = 1 − sin θ (1 + cos²θ/2). "
            "sin θ = 2.449490/√10 = 0.774597 and cos²θ = 0.4, so p = 1 − 0.774597 · 1.2 = **0.070484**.\n"
            "4. Second pair: means 2 and 6, variances 1 and 16. Welch: SE² = 17/3, df = (17/3)²/((1/3)²/2 + "
            "(16/3)²/2) = **2.249027**. Student: pooled variance 8.5, the same t = −1.680336 on 4 df: "
            "sin θ = 0.643268, cos²θ = 0.586207, p = **0.168189**."),
        r_code=(
            "w <- t.test(c(1, 2, 3), c(3, 4, 5)); w2 <- t.test(c(1, 2, 3), c(2, 6, 10))\n"
            "c(t = unname(w$statistic), df = unname(w$parameter), p = w$p.value, `Welch df, second pair` = unname(w2$parameter), `Welch p, second pair` = w2$p.value, `Student p, second pair` = t.test(c(1, 2, 3), c(2, 6, 10), var.equal = TRUE)$p.value)"),
        values=(
            Value("t", "t", -2 / math.sqrt(2 / 3)), Value("df", "Welch df", 4.0),
            Value("p", "Two-sided p", _t4_two_sided(-2 / math.sqrt(2 / 3))),
            Value("Welch df, second pair", "Welch df, second pair", (17 / 3) ** 2 / ((1 / 3) ** 2 / 2 + (16 / 3) ** 2 / 2)),
            Value("Welch p, second pair", "Welch p, second pair (fractional df)", None),
            Value("Student p, second pair", "Student p, second pair (contrast)", _t4_two_sided(-4 / math.sqrt(17 / 3))),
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
    formula="d_i = after_i − before_i;  t = d̄ / (s_d/√n) on n − 1 df;  p = 2 · P(T > |t|)",
    implementation=("`ml/stats_tests.py` `paired_location_test(diff, parametric=True)` calls "
                    "`scipy.stats.ttest_1samp(d, 0)` (two-sided); missing differences are dropped."),
    meaning=("Pairing removes the between-person variation, so a modest change that is "
             "consistent across people can be detected with few pairs."),
    verification=("Checked against R's `t.test(d)` (= `t.test(after, before, paired = TRUE)`) in the "
                  "worked example."),
    rows=(TableRow("paired_location_test (scipy.stats.ttest_1samp)", SCIPY, "R 4.6.0 t.test(paired = TRUE); worked example hand = live = R"),),
    example=Example(
        data="Five paired differences d = (1, 2, 3, 6, 3).",
        code=(
            "from ml.stats_tests import paired_location_test\n"
            "t, p, name = paired_location_test([1, 2, 3, 6, 3], parametric=True)\n"
            "result = {'t': t, 'p': p, 'test': name}"),
        hand=(
            "1. d̄ = 15/5 = 3; deviations (−2, −1, 0, 3, 0), squares sum to 14, s_d = √(14/4) = 1.870829.\n"
            "2. t = 3/(1.870829/√5) = **3.585686** on 4 df.\n"
            "3. sin θ = 3.585686/√(3.585686² + 4) = 0.873334; cos²θ = 0.237288; "
            "p = 1 − 0.873334 · 1.118644 = **0.023050**."),
        r_code="d <- c(1, 2, 3, 6, 3); w <- t.test(d)\nc(t = unname(w$statistic), p = w$p.value)",
        values=(Value("t", "t", _T_PAIRED), Value("p", "Two-sided p", _t4_two_sided(_T_PAIRED))),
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
        "w_g = n_g / s_g²,  W = Σ w_g,  x̄_w = Σ w_g x̄_g / W\n"
        "A = Σ w_g (x̄_g − x̄_w)² / (k − 1);   Λ = Σ (1 − w_g/W)² / (n_g − 1)\n"
        "F = A / (1 + 2(k − 2)Λ/(k² − 1)) on (k − 1, (k² − 1)/(3Λ)) df"),
    implementation=(
        "`ml/stats_tests.py` `welch_anova` calls `statsmodels.stats.oneway.anova_oneway(groups, "
        "use_var='unequal', welch_correction=True)`. Undefined (reported as no p) when a group "
        "has fewer than two values or no spread."),
    meaning="As Welch's t-test, for three or more groups. A small p says at least one group mean differs; it does not say which.",
    verification=("`tests/r/welch_reference.R` runs `oneway.test(var.equal = FALSE)`; "
                  "`tests/test_the_anova_is_welch.py` pins F, df and p (largest difference 1.3e-13)."),
    rows=(TableRow("welch_anova (statsmodels anova_oneway, use_var='unequal')", "statsmodels 0.14.6",
                   "R 4.6.0 oneway.test(var.equal = FALSE) (tests/r/welch_reference.R), pinned in tests/test_the_anova_is_welch.py; worked example hand = live = R"),),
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
        data="Three groups: (1, 2, 3), (2, 4, 6), (5, 6, 7).",
        code=(
            "from ml.stats_tests import welch_anova\n"
            "F, df1, df2, p = welch_anova([[1, 2, 3], [2, 4, 6], [5, 6, 7]])\n"
            "result = {'F': F, 'df1': df1, 'df2': df2, 'p': p}"),
        hand=(
            "1. Means 2, 4, 6; variances 1, 4, 1; weights w = 3/1, 3/4, 3/1 = (3, 0.75, 3); W = 6.75; "
            "x̄_w = (6 + 3 + 18)/6.75 = 4.\n"
            "2. A = (3·4 + 0.75·0 + 3·4)/2 = 12. Λ = [(1 − 3/6.75)² + (1 − 0.75/6.75)² + (1 − 3/6.75)²]/2 "
            "= 0.703704.\n"
            "3. F = 12/(1 + 2·1·0.703704/8) = **10.204724** on **2** and 8/(3 · 0.703704) = **3.789474** df.\n"
            "4. With 2 numerator df, P(F > f) = (1 + 2f/ν₂)^(−ν₂/2) exactly: "
            "p = (1 + 20.409449/3.789474)^(−1.894737) = **0.029807**."),
        r_code=(
            "v <- c(1, 2, 3, 2, 4, 6, 5, 6, 7); g <- factor(rep(1:3, each = 3)); w <- oneway.test(v ~ g)\n"
            "c(F = unname(w$statistic), df1 = unname(w$parameter[1]), df2 = unname(w$parameter[2]), p = w$p.value)"),
        values=(Value("F", "Welch's F", _F), Value("df1", "Numerator df", 2.0), Value("df2", "Denominator df", _DF2),
                Value("p", "p-value", (1 + 2 * _F / _DF2) ** (-_DF2 / 2))),
    ),
)

# ── Wilcoxon tests ───────────────────────────────────────────────────────────
_RS_TIES = (6 + 24 + 6) / 48

WILCOXON_SIGNED_RANK = Entry(
    anchor="wilcoxon-signed-rank",
    title="Wilcoxon signed-rank test (as R 4.6.0)",
    group="tests",
    summary="The rank-based test of whether paired differences are centered at zero. The app reproduces R 4.6.0's wilcox.test: R's statistic V and, below 50 pairs, the exact p-value conditional on ties and zeros.",
    surfaces=("Hypothesis Testing: paired comparison (non-parametric)",),
    kind="custom",
    formula=(
        "Rank |d_i| over all n differences, zeros included (zeros take the smallest ranks; ties get mid-ranks)\n"
        "V = sum of the ranks of the positive differences\n"
        "n < 50: exact conditional p. Null: each nonzero difference's rank is equally likely + or −.\n"
        "  Two-sided p = min(1, 2 · P(V ≥ V_obs)) if V_obs > mean, else 2 · P(V ≤ V_obs)\n"
        "n ≥ 50: zeros dropped, normal approximation with tie-corrected variance and continuity correction"),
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
        "zero-containing samples; `tests/test_wilcoxon_tests_match_r_4_6.py` pins V and p."),
    rows=(TableRow("wilcoxon_signed_rank_test (ml/stats_tests.py)", "custom (application code, R 4.6.0 algorithm)",
                   "R 4.6.0 wilcox.test (tests/r/wilcoxon_reference.R), pinned in tests/test_wilcoxon_tests_match_r_4_6.py; worked example hand = live = R"),),
    r_scripts=("tests/r/wilcoxon_reference.R",),
    pytests=("tests/test_wilcoxon_tests_match_r_4_6.py", "tests/test_wilcoxon_and_fisher_follow_r.py"),
    conventions=(
        Convention("R 4.6.0 versus earlier R and SciPy on tied data",
                   "R 4.6.0 computes the exact p-value conditional on the observed ties and "
                   "zeros whenever there are fewer than 50 differences, and counts zeros toward "
                   "that threshold. R 4.0–4.5 fell back to the normal approximation whenever there "
                   "were ties or zeros, and SciPy's defaults drop zeros and report "
                   "min(W⁺, W⁻) rather than V. On d = (1, 2, 2, 3, −1, 4, 5, 5, −2, 6): R 4.6.0 "
                   "V = 49.5, p = 0.025390625; R 4.0–4.5 p = 0.0278; SciPy statistic 5.5, "
                   "p = 0.025390625. On (0, 1.5, 2.1, −0.3, 0, 3.2, 1.1, 2.7, −0.8, 1.9): R 4.6.0 "
                   "V = 45, p = 0.0547; R 4.0–4.5 V = 33, p = 0.0423; SciPy statistic 3.0, "
                   "p = 0.0391. The exact conditional p is preferred for small tied samples "
                   "because it uses the actual permutation distribution of the observed ranks: "
                   "nothing is approximated, and the normal curve, with or without the "
                   "continuity correction, can be noticeably off at these sizes."),
    ),
    references=("Wilcoxon F. Individual comparisons by ranking methods. Biometrics Bulletin 1945;1:80-83.",
                "Hollander M, Wolfe DA, Chicken E. Nonparametric Statistical Methods, 3rd ed. 2014, chapter 3.",
                "R Core Team. NEWS for R 4.6.0: wilcox.test() now does exact (conditional) inference in case of ties."),
    example=Example(
        data="d = (1, 2, 2, 3, −1, 4, 5, 5, −2, 6), and the zero-containing (0, 1.5, 2.1, −0.3, 0, 3.2, 1.1, 2.7, −0.8, 1.9).",
        code=(
            "import numpy as np\n"
            "from scipy import stats\n"
            "from ml.stats_tests import wilcoxon_signed_rank_test\n"
            "d1 = np.array([1, 2, 2, 3, -1, 4, 5, 5, -2, 6.0])\n"
            "d2 = np.array([0, 1.5, 2.1, -0.3, 0, 3.2, 1.1, 2.7, -0.8, 1.9])\n"
            "r1, r2 = wilcoxon_signed_rank_test(d1), wilcoxon_signed_rank_test(d2)\n"
            "s1, s2 = stats.wilcoxon(d1), stats.wilcoxon(d2)   # SciPy defaults, for contrast\n"
            "result = {'V': r1.statistic, 'p': r1.p_value, 'V (zeros)': r2.statistic, 'p (zeros)': r2.p_value,\n"
            "          'R 4.0-4.5 p': 0.0, 'R 4.0-4.5 p (zeros)': 0.0,\n"
            "          'SciPy statistic': s1.statistic, 'SciPy p': s1.pvalue,\n"
            "          'SciPy statistic (zeros)': s2.statistic, 'SciPy p (zeros)': s2.pvalue}\n"
            "# R before 4.6: normal approximation with continuity correction (zeros dropped)\n"
            "from ml.stats_tests import _normal_p\n"
            "result['R 4.0-4.5 p'] = _normal_p(49.5 - 27.5, np.sqrt(10 * 11 * 21 / 24 - 36 / 48), 'two-sided')\n"
            "result['R 4.0-4.5 p (zeros)'] = _normal_p(33 - 18, np.sqrt(8 * 9 * 17 / 24), 'two-sided')"),
        hand=(
            "**First sample.** |d| sorted: 1, 1, 2, 2, 2, 3, 4, 5, 5, 6, so the ranks are 1.5 (the 1s), 4 "
            "(the 2s), 6, 7, 8.5 (the 5s), 10. Negative differences −1 and −2 have ranks 1.5 and 4; "
            "the rest are positive: V = 55 − 5.5 = **49.5**.\n"
            "Exact p: V ≥ 49.5 means the ranks given a minus sign sum to at most 5.5. Of the 2¹⁰ = 1024 "
            "sign patterns, those are: none (1), one 1.5 (2), both 1.5s (1), one 4 (3), one 1.5 and one 4 "
            "(6): 13. p = 2 · 13/1024 = **0.025391**.\n\n"
            "**Second sample.** The two zeros take ranks 1 and 2 (1.5 each); then 0.3 → 3, 0.8 → 4, 1.1 → 5, "
            "1.5 → 6, 1.9 → 7, 2.1 → 8, 2.7 → 9, 3.2 → 10. Positive ranks: 6 + 8 + 10 + 5 + 9 + 7 = **45**. "
            "The null permutes the signs of the eight nonzero ranks 3…10 (sum 52); V ≥ 45 means the "
            "minus ranks sum to at most 7: none, {3}, {4}, {5}, {6}, {7}, {3, 4} = 7 of 256. "
            "p = 2 · 7/256 = **0.054688**.\n\n"
            "**For contrast.** R 4.0–4.5, normal approximation: first sample, no zeros, variance "
            "10·11·21/24 − (6 + 24 + 6)/48 = 95.5; z = (49.5 − 27.5 − 0.5)/√95.5 = 2.200071, "
            "p = **0.027802**. Second sample, zeros dropped (n = 8, V = 33): z = (33 − 18 − 0.5)/√51 = "
            "2.030405, p = **0.042315**. SciPy reports min(W⁺, W⁻): **5.5** (first sample, p **0.025391**) "
            "and, with zeros dropped, **3** (exact over 256 patterns: 5 with a minus sum ≤ 3, "
            "p = **0.039063**)."),
        r_code=(
            "d1 <- c(1, 2, 2, 3, -1, 4, 5, 5, -2, 6); d2 <- c(0, 1.5, 2.1, -0.3, 0, 3.2, 1.1, 2.7, -0.8, 1.9)\n"
            "a <- wilcox.test(d1); b <- wilcox.test(d2); a0 <- wilcox.test(d1, exact = FALSE); b0 <- wilcox.test(d2, exact = FALSE); s2 <- wilcox.test(d2[d2 != 0])\n"
            "c(V = unname(a$statistic), p = a$p.value, `V (zeros)` = unname(b$statistic), `p (zeros)` = b$p.value, `R 4.0-4.5 p` = a0$p.value, `R 4.0-4.5 p (zeros)` = b0$p.value, `SciPy statistic` = 55 - unname(a$statistic), `SciPy p` = a$p.value, `SciPy statistic (zeros)` = 36 - unname(s2$statistic), `SciPy p (zeros)` = s2$p.value)"),
        values=(
            Value("V", "V", 49.5), Value("p", "Exact conditional p", 2 * 13 / 1024),
            Value("V (zeros)", "V, sample with zeros", 45.0), Value("p (zeros)", "Exact conditional p, sample with zeros", 2 * 7 / 256),
            Value("R 4.0-4.5 p", "R 4.0–4.5 p (contrast)", _normal_two_sided(21.5 / math.sqrt(95.5))),
            Value("R 4.0-4.5 p (zeros)", "R 4.0–4.5 p, sample with zeros (contrast)", _normal_two_sided(14.5 / math.sqrt(51))),
            Value("SciPy statistic", "SciPy statistic (contrast)", 5.5), Value("SciPy p", "SciPy p (contrast)", 2 * 13 / 1024),
            Value("SciPy statistic (zeros)", "SciPy statistic, sample with zeros (contrast)", 3.0),
            Value("SciPy p (zeros)", "SciPy p, sample with zeros (contrast)", 2 * 5 / 256),
        ),
        note=("R before 4.6 is reproduced with R 4.6.0's `exact = FALSE`, which applies the same "
              "normal approximation the earlier versions used for tied or zero-containing data."),
    ),
)

_MW_SD = math.sqrt(0.75 * (7 - 24 / 30))
_MW_BIG_SD = math.sqrt(42 / 12 * (14 - 54 / (13 * 12)))

MANN_WHITNEY = Entry(
    anchor="mann-whitney",
    title="Wilcoxon rank-sum (Mann–Whitney) test (as R 4.6.0)",
    group="tests",
    summary="The rank-based comparison of two independent groups. The app reports R's W and, when both groups have fewer than 50 values, R 4.6.0's exact p-value conditional on ties.",
    surfaces=("Hypothesis Testing: two-sample comparison (non-parametric)", "Table 1", "Explore (EDA): missingness screen"),
    kind="custom",
    formula=(
        "Rank all n₁ + n₂ values together (mid-ranks for ties)\n"
        "W = (sum of group 1's ranks) − n₁(n₁ + 1)/2   (R's W = the Mann–Whitney U of group 1)\n"
        "Both groups < 50: exact conditional p over all C(n₁ + n₂, n₁) equally likely splits of the observed ranks;\n"
        "  two-sided p = min(1, 2 · P(W ≤ w), 2 · P(W ≥ w))\n"
        "Otherwise: normal approximation, tie-corrected variance, continuity correction"),
    implementation=(
        "The application's own code: `ml/stats_tests.py` `wilcoxon_rank_sum_test`, written from "
        "R 4.6.0's `wilcox.test`, used by `two_sample_location_test` and Table 1. The label says "
        "whether the p-value is exact, exact conditional on ties, or approximate."),
    meaning=(
        "A small p says values in one group tend to be larger than in the other. W/(n₁n₂) is the "
        "probability that a random value from group 1 exceeds one from group 2 (ties half), a "
        "useful effect size to report beside it."),
    verification=(
        "`tests/r/wilcoxon_reference.R` and `tests/r/welch_reference.R` print R 4.6.0's "
        "`wilcox.test(x, y)`; `tests/test_wilcoxon_tests_match_r_4_6.py` pins W and p."),
    rows=(TableRow("wilcoxon_rank_sum_test (ml/stats_tests.py)", "custom (application code, R 4.6.0 algorithm)",
                   "R 4.6.0 wilcox.test(x, y) (tests/r/wilcoxon_reference.R), pinned in tests/test_wilcoxon_tests_match_r_4_6.py; worked example hand = live = R"),),
    r_scripts=("tests/r/wilcoxon_reference.R",),
    pytests=("tests/test_wilcoxon_tests_match_r_4_6.py",),
    conventions=(
        Convention("The statistic is R's W",
                   "W is the Mann–Whitney U of the first group, as R reports it. SciPy's "
                   "`mannwhitneyu` reports the same U for its first argument; other software "
                   "reports the rank sum itself or the smaller of U₁ and U₂."),
        Convention("Exact conditional p, R 4.6.0, versus earlier R and SciPy",
                   "With ties, R 4.0–4.5 and SciPy use the normal approximation. On "
                   "(1, 2, 2, 3, 4, 5) against (2, 3, 3, 6, 7, 7, 8): R 4.6.0 W = 9, p = 0.0874; "
                   "R 4.0–4.5 and SciPy p = 0.0962. The exact conditional p counts the actual "
                   "splits of the observed ranks, so small tied samples need no approximation."),
    ),
    references=("Mann HB, Whitney DR. On a test of whether one of two random variables is stochastically larger than the other. Ann Math Stat 1947;18:50-60.",
                "Hollander M, Wolfe DA, Chicken E. Nonparametric Statistical Methods, 3rd ed. 2014, chapter 4."),
    example=Example(
        data="x = (1, 2, 2), y = (2, 3, 4); and the larger tied example (1, 2, 2, 3, 4, 5) against (2, 3, 3, 6, 7, 7, 8).",
        code=(
            "from scipy import stats\n"
            "from ml.stats_tests import wilcoxon_rank_sum_test\n"
            "r = wilcoxon_rank_sum_test([1, 2, 2], [2, 3, 4])\n"
            "big = wilcoxon_rank_sum_test([1, 2, 2, 3, 4, 5], [2, 3, 3, 6, 7, 7, 8])\n"
            "result = {'W': r.statistic, 'p': r.p_value,\n"
            "          'normal approximation p (contrast)': stats.mannwhitneyu([1, 2, 2], [2, 3, 4], method='asymptotic').pvalue,\n"
            "          'W, larger example': big.statistic, 'p, larger example': big.p_value,\n"
            "          'SciPy p, larger example': stats.mannwhitneyu([1, 2, 2, 3, 4, 5], [2, 3, 3, 6, 7, 7, 8]).pvalue}"),
        hand=(
            "1. Pooled ranks: 1 → 1; the three 2s share ranks 2–4, so 3 each; 3 → 5; 4 → 6. x's ranks "
            "(1, 3, 3) sum to 7, so W = 7 − 3·4/2 = **1**.\n"
            "2. Exact conditional p: x's three ranks are any 3 of (1, 3, 3, 3, 5, 6), C(6, 3) = 20 ways. "
            "Only a sum of 7 (rank 1 with two of the three 3s, 3 ways) gives W ≤ 1. "
            "p = min(2 · 3/20, 2 · 1, 1) = **0.3**.\n"
            "3. For contrast, the normal approximation: mean 3·3/2 = 4.5, tie-corrected variance "
            "(9/12)(7 − 24/30) = 4.65, z = (1 − 4.5 + 0.5)/√4.65 = −1.391215, p = **0.164160**.\n"
            "4. Larger example: pooled ranks give x the ranks 1, 3, 3, 6, 8, 9 (sum 30), so W = 30 − 21 = "
            "**9**. Its exact p counts 1,716 splits (R 4.6.0: 0.0874, not repeated by hand). The normal "
            "approximation: mean 21, variance (42/12)(14 − 54/156) = 47.788462, z = (9 − 21 + 0.5)/6.912920 "
            "= −1.663557, p = **0.096202**."),
        r_code=(
            "a <- wilcox.test(c(1, 2, 2), c(2, 3, 4)); b <- wilcox.test(c(1, 2, 2, 3, 4, 5), c(2, 3, 3, 6, 7, 7, 8))\n"
            "c(W = unname(a$statistic), p = a$p.value, `normal approximation p (contrast)` = wilcox.test(c(1, 2, 2), c(2, 3, 4), exact = FALSE)$p.value, `W, larger example` = unname(b$statistic), `p, larger example` = b$p.value, `SciPy p, larger example` = wilcox.test(c(1, 2, 2, 3, 4, 5), c(2, 3, 3, 6, 7, 7, 8), exact = FALSE)$p.value)"),
        values=(
            Value("W", "W", 1.0), Value("p", "Exact conditional p", 2 * 3 / 20),
            Value("normal approximation p (contrast)", "Normal approximation p (contrast)", _normal_two_sided(3 / _MW_SD)),
            Value("W, larger example", "W, larger example", 9.0),
            Value("p, larger example", "Exact conditional p, larger example", None),
            Value("SciPy p, larger example", "SciPy / R 4.0–4.5 p, larger example (contrast)", _normal_two_sided(11.5 / _MW_BIG_SD)),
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
        "Rank all N values (mid-ranks); R_g = sum of group g's ranks\n"
        "H = [12/(N(N + 1)) Σ R_g²/n_g − 3(N + 1)] / [1 − Σ(t³ − t)/(N³ − N)]   (t = sizes of tied groups)\n"
        "p = P(χ²_{k−1} > H)"),
    implementation="`ml/stats_tests.py` `k_sample_location_test(groups, parametric=False)` calls `scipy.stats.kruskal(*groups)` (tie-corrected).",
    meaning="A small p says at least one group tends to have larger values than another. Follow it with pairwise comparisons, corrected for multiplicity, to say which.",
    verification=("`tests/r/hypothesis_tests_reference.R` runs `kruskal.test`; "
                  "`tests/test_hypothesis_tests_match_r.py` pins H and p (largest difference 3.5e-18)."),
    rows=(TableRow("k_sample_location_test (scipy.stats.kruskal)", SCIPY,
                   "R 4.6.0 kruskal.test (tests/r/hypothesis_tests_reference.R), pinned in tests/test_hypothesis_tests_match_r.py; worked example hand = live = R"),),
    r_scripts=("tests/r/hypothesis_tests_reference.R",),
    pytests=("tests/test_hypothesis_tests_match_r.py",),
    references=("Kruskal WH, Wallis WA. Use of ranks in one-criterion variance analysis. JASA 1952;47:583-621.",),
    example=Example(
        data="Three groups: (1, 3, 5), (2, 4, 7), (6, 8, 9, 10).",
        code=(
            "from ml.stats_tests import k_sample_location_test\n"
            "H, p, name = k_sample_location_test([[1, 3, 5], [2, 4, 7], [6, 8, 9, 10]], parametric=False)\n"
            "result = {'H': H, 'p': p, 'test': name}"),
        hand=(
            "1. The ten values are 1…10 with no ties, so ranks equal values: R = 9, 13, 33.\n"
            "2. H = 12/110 · (81/3 + 169/3 + 1089/4) − 33 = **5.790909**.\n"
            "3. On 2 df, P(χ² > H) = e^{−H/2} = **0.055274**."),
        r_code="w <- kruskal.test(list(c(1, 3, 5), c(2, 4, 7), c(6, 8, 9, 10)))\nc(H = unname(w$statistic), p = w$p.value)",
        values=(Value("H", "H", _H), Value("p", "p-value", math.exp(-_H / 2))),
    ),
)

_E = (7, 8, 7, 8)
_X2_YATES = sum(2.5 ** 2 / e for e in _E)
_X2_PLAIN = sum(9 / e for e in _E)

CHI_SQUARE = Entry(
    anchor="chi-square",
    title="Pearson's chi-square test (Yates on a 2×2)",
    group="tests",
    summary="Tests whether two categorical variables are associated, comparing observed counts with those expected under independence. On a 2×2 table the app applies Yates' continuity correction, as R's chisq.test does by default.",
    surfaces=("Hypothesis Testing: categorical association", "Table 1", "Explore (EDA): clustering, missingness screen"),
    kind="library",
    formula=(
        "E_ij = row_i · col_j / n\n"
        "X² = Σ (O_ij − E_ij)² / E_ij on (r − 1)(c − 1) df\n"
        "2×2 (Yates): X² = Σ (|O_ij − E_ij| − ½)² / E_ij;  p = P(χ²_df > X²)"),
    implementation=(
        "`ml/stats_tests.py` `categorical_association_test` and `categorical_association_summary` "
        "call `scipy.stats.chi2_contingency(table)` (default `correction=True`, which applies "
        "Yates only when df = 1). The result shows df and the smallest expected count."),
    meaning=(
        "A small p says the distribution of one variable differs across the categories of the "
        "other. It says nothing about strength: with thousands of rows a trivial association is "
        "'significant'. Report Cramér's V beside it. When an expected count is below 5 the "
        "approximation is poor; use Fisher's exact test (Table 1 switches automatically)."),
    verification=("`tests/r/hypothesis_tests_reference.R` runs `chisq.test` on a 2×2 (Yates) and a 2×3 "
                  "table; `tests/test_hypothesis_tests_match_r.py` pins them (largest difference 8.9e-16)."),
    rows=(TableRow("categorical_association_test (scipy.stats.chi2_contingency, correction=True)", SCIPY,
                   "R 4.6.0 chisq.test (tests/r/hypothesis_tests_reference.R), pinned in tests/test_hypothesis_tests_match_r.py; worked example hand = live = R"),),
    r_scripts=("tests/r/hypothesis_tests_reference.R",),
    pytests=("tests/test_hypothesis_tests_match_r.py", "tests/test_hypothesis_testing_reports_cramers_v.py"),
    conventions=(
        Convention("Yates by default on a 2×2, as R",
                   "R's `chisq.test` and SciPy both apply Yates' correction to a 2×2 table by "
                   "default; many textbooks and SAS's default report the uncorrected statistic. "
                   "Yates makes the test conservative (p larger). In the example the corrected "
                   "p is 0.067 and the uncorrected 0.028. Cramér's V always uses the uncorrected "
                   "statistic (see *Cramér's V*)."),
    ),
    references=("Yates F. Contingency tables involving small numbers and the χ² test. Suppl J R Stat Soc 1934;1:217-235.",),
    example=Example(
        data="A 2×2 table with rows (10, 5) and (4, 11); a 2×3 table with rows (8, 4, 3) and (2, 6, 7).",
        code=(
            "from scipy import stats\n"
            "from ml.stats_tests import categorical_association_summary\n"
            "s = categorical_association_summary([[10, 5], [4, 11]])\n"
            "s3 = categorical_association_summary([[8, 4, 3], [2, 6, 7]])\n"
            "plain = stats.chi2_contingency([[10, 5], [4, 11]], correction=False)  # contrast only\n"
            "result = {'X2 (Yates)': s['stat'], 'p (Yates)': s['p'], 'smallest expected': s['min_expected'],\n"
            "          'X2 uncorrected (contrast)': plain[0], 'p uncorrected (contrast)': plain[1],\n"
            "          'X2, 2x3': s3['stat'], 'p, 2x3': s3['p'], 'df, 2x3': s3['dof']}"),
        hand=(
            "1. 2×2: row totals 15, 15; column totals 14, 16; n = 30. Expected counts 7, 8, 7, 8 "
            "(smallest **7**). Every |O − E| = 3.\n"
            "2. Yates: X² = 2.5² · (1/7 + 1/8 + 1/7 + 1/8) = **3.348214**; on 1 df p = erfc(√(X²/2)) = **0.067278**.\n"
            "3. Uncorrected: X² = 9 · 0.535714 = **4.821429**, p = **0.028108**.\n"
            "4. 2×3: every expected count is 5; X² = (9 + 1 + 4 + 9 + 1 + 4)/5 = **5.6** on **2** df; "
            "p = e^{−X²/2} = **0.060810**."),
        r_code=(
            "m <- matrix(c(10, 4, 5, 11), 2); m3 <- matrix(c(8, 2, 4, 6, 3, 7), 2); a <- chisq.test(m); b <- chisq.test(m, correct = FALSE); c3 <- chisq.test(m3)\n"
            "c(`X2 (Yates)` = unname(a$statistic), `p (Yates)` = a$p.value, `smallest expected` = min(a$expected), `X2 uncorrected (contrast)` = unname(b$statistic), `p uncorrected (contrast)` = b$p.value, `X2, 2x3` = unname(c3$statistic), `p, 2x3` = c3$p.value, `df, 2x3` = unname(c3$parameter))"),
        values=(
            Value("X2 (Yates)", "X² with Yates' correction", _X2_YATES), Value("p (Yates)", "p with Yates' correction", math.erfc(math.sqrt(_X2_YATES / 2))),
            Value("smallest expected", "Smallest expected count", 7.0),
            Value("X2 uncorrected (contrast)", "X² uncorrected (contrast)", _X2_PLAIN),
            Value("p uncorrected (contrast)", "p uncorrected (contrast)", math.erfc(math.sqrt(_X2_PLAIN / 2))),
            Value("X2, 2x3", "X², 2×3 table", 5.6), Value("p, 2x3", "p, 2×3 table", math.exp(-2.8)), Value("df, 2x3", "df, 2×3 table", 2),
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
    formula="V = sqrt( X² / (n · (min(r, c) − 1)) ),  X² = the UNcorrected Pearson chi-square",
    implementation=(
        "The application's own code: `ml/stats_tests.py` `cramers_v` and `ml/clustering.py` "
        "`_cramers_v`, both with `scipy.stats.chi2_contingency(table, correction=False)`."),
    meaning=("A common reading: about 0.1 small, 0.3 medium, 0.5 large for a 2×2 table (Cohen). "
             "Unlike the p-value, V does not grow with the number of rows."),
    verification=("`tests/r/cramers_v_reference.R` computes sqrt(chisq.test(correct = FALSE)$statistic / "
                  "(n (min(dim) − 1))), the `DescTools::CramerV` definition; "
                  "`tests/test_cramers_v_uses_the_uncorrected_chi_square.py` and "
                  "`tests/test_hypothesis_testing_reports_cramers_v.py` pin it."),
    rows=(TableRow("cramers_v (ml/stats_tests.py), _cramers_v (ml/clustering.py)", "custom (application code) using SciPy chi2_contingency(correction=False)",
                   "R 4.6.0 chisq.test(correct = FALSE), the DescTools::CramerV definition (tests/r/cramers_v_reference.R), pinned in tests/test_cramers_v_uses_the_uncorrected_chi_square.py; worked example hand = live = R"),),
    r_scripts=("tests/r/cramers_v_reference.R",),
    pytests=("tests/test_cramers_v_uses_the_uncorrected_chi_square.py", "tests/test_hypothesis_testing_reports_cramers_v.py"),
    conventions=(
        Convention("V uses the uncorrected statistic, even when the p-value is Yates-corrected",
                   "Yates' correction is about the p-value's approximation, not the effect size; "
                   "computing V from the corrected X² understates it. `DescTools::CramerV` uses "
                   "the uncorrected statistic by default, as the app does. Bias-corrected V "
                   "(Bergsma 2013) is smaller again in small samples and is not used."),
    ),
    references=("Cramér H. Mathematical Methods of Statistics. 1946.", "Bergsma W. A bias-correction for Cramér's V and Tschuprow's T. J Korean Stat Soc 2013;42:323-328."),
    example=Example(
        data="The tables of the chi-square example: (10, 5 / 4, 11) and (8, 4, 3 / 2, 6, 7).",
        code=(
            "import math\n"
            "from scipy import stats\n"
            "from ml.stats_tests import cramers_v\n"
            "yates = stats.chi2_contingency([[10, 5], [4, 11]])[0]   # contrast only\n"
            "result = {'V, 2x2': cramers_v([[10, 5], [4, 11]]), 'V, 2x3': cramers_v([[8, 4, 3], [2, 6, 7]]),\n"
            "          'V from the Yates X2 (contrast)': math.sqrt(yates / 30)}"),
        hand=(
            "1. 2×2: uncorrected X² = 4.821429, n = 30, min(r, c) − 1 = 1: V = √(4.821429/30) = **0.400892**.\n"
            "2. 2×3: X² = 5.6: V = √(5.6/30) = **0.432049**.\n"
            "3. From the Yates-corrected X² = 3.348214 the 2×2 value would be √(3.348214/30) = **0.334077**, understated."),
        r_code=(
            "m <- matrix(c(10, 4, 5, 11), 2); m3 <- matrix(c(8, 2, 4, 6, 3, 7), 2); v <- function(t, ...) sqrt(unname(chisq.test(t, ...)$statistic) / (sum(t) * (min(dim(t)) - 1)))\n"
            "c(`V, 2x2` = v(m, correct = FALSE), `V, 2x3` = v(m3), `V from the Yates X2 (contrast)` = v(m))"),
        values=(Value("V, 2x2", "V, 2×2", math.sqrt(_X2_PLAIN / 30)), Value("V, 2x3", "V, 2×3", math.sqrt(5.6 / 30)),
                Value("V from the Yates X2 (contrast)", "V from the corrected X² (contrast)", math.sqrt(_X2_YATES / 30))),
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
        "With the margins fixed, a (top-left cell) follows the noncentral hypergeometric distribution:\n"
        "  P(a; ψ) ∝ C(m, a) C(n − m, k − a) ψ^a,   ψ = odds ratio\n"
        "p (two-sided) = Σ P(x; 1) over tables with P(x; 1) ≤ P(a_obs; 1)\n"
        "Conditional MLE: ψ̂ solves E[a; ψ] = a_obs\n"
        "95% CI: ψ_L solves P(a ≥ a_obs; ψ_L) = 0.025 and ψ_U solves P(a ≤ a_obs; ψ_U) = 0.025"),
    implementation=(
        "`ml/stats_tests.py` `categorical_association_test(table, use_fisher=True)`: p from "
        "`scipy.stats.fisher_exact(table)`; the estimate and interval from `fisher_conditional_or`, "
        "which calls `scipy.stats.contingency.odds_ratio(table, kind='conditional')` and its "
        "`confidence_interval(0.95)`. Larger tables in Table 1 use `ml/fisher_rxc.py`."),
    meaning=(
        "An odds ratio of 4 says the odds of the outcome are four times higher in the first row "
        "than in the second. With small counts the interval is wide, and a zero cell gives an "
        "infinite estimate or bound, as in R."),
    verification=(
        "`tests/r/hypothesis_tests_reference.R` reproduces `fisher.test`'s p, estimate and interval "
        "(its own root finder run to tolerance 1e-13); `tests/test_hypothesis_tests_match_r.py` and "
        "`tests/test_wilcoxon_and_fisher_follow_r.py` pin them (1.2e-12 relative)."),
    rows=(TableRow("categorical_association_test (scipy.stats.fisher_exact); fisher_conditional_or (scipy.stats.contingency.odds_ratio, kind='conditional')", SCIPY,
                   "R 4.6.0 fisher.test p, conditional MLE and CI (tests/r/hypothesis_tests_reference.R), pinned in tests/test_hypothesis_tests_match_r.py, tests/test_wilcoxon_and_fisher_follow_r.py; worked example hand = live = R"),),
    r_scripts=("tests/r/hypothesis_tests_reference.R",),
    pytests=("tests/test_hypothesis_tests_match_r.py", "tests/test_wilcoxon_and_fisher_follow_r.py"),
    conventions=(
        Convention("Conditional MLE (R) versus the sample odds ratio ad/bc",
                   "SciPy's `fisher_exact` returns the sample odds ratio ad/bc as its 'statistic'; "
                   "R's `fisher.test` reports the conditional maximum-likelihood estimate, which is "
                   "pulled toward 1 in small tables. The app reports R's estimate. In the example "
                   "ad/bc = 5 and the conditional MLE is √15 = 3.873. The p-values agree."),
        Convention("R's printed interval is rounded by its root finder",
                   "`fisher.test` finds the interval limits with `uniroot` at its default "
                   "tolerance, so its printed upper limit can differ from the exact root by up to "
                   "about 1%. The app's limits are the exact roots; the R value below is held to "
                   "R's tolerance, and the reference script reruns R's own code more tightly."),
    ),
    references=("Fisher RA. On the interpretation of χ² from contingency tables. J R Stat Soc 1922;85:87-94.",
                "Agresti A. Categorical Data Analysis, 3rd ed. 2013, section 3.5."),
    example=Example(
        data="The 2×2 table with rows (1, 1) and (1, 5).",
        code=(
            "from ml.stats_tests import categorical_association_test, fisher_conditional_or\n"
            "t = [[1, 1], [1, 5]]\n"
            "stat, p, name = categorical_association_test(t, use_fisher=True)\n"
            "est, lo, hi = fisher_conditional_or(t)\n"
            "result = {'p': p, 'odds ratio (conditional MLE)': est, 'CI lower': lo, 'CI upper': hi,\n"
            "          'ad/bc (contrast)': (1 * 5) / (1 * 1)}"),
        hand=(
            "1. Margins: first row 2, first column 2, n = 8. a can be 0, 1 or 2 with weights "
            "C(2, a)·C(6, 2 − a) = 15, 12, 1 (total 28).\n"
            "2. p: the observed a = 1 has probability 12/28; tables no more likely are a = 1 and a = 2: "
            "p = 13/28 = **0.464286**.\n"
            "3. Conditional MLE: E[a; ψ] = (12ψ + 2ψ²)/(15 + 12ψ + ψ²) = 1 gives ψ² = 15, ψ̂ = √15 = **3.872983**.\n"
            "4. Lower limit: P(a ≥ 1; ψ) = 0.025 means 15/(15 + 12ψ + ψ²) = 0.975, i.e. "
            "ψ² + 12ψ − 15(1/0.975 − 1) = 0: ψ_L = **0.031966**.\n"
            "5. Upper limit: P(a ≤ 1; ψ) = 0.025 means (15 + 12ψ)/(15 + 12ψ + ψ²) = 0.025, i.e. "
            "0.025ψ² − 11.7ψ − 14.625 = 0: ψ_U = **469.246679**.\n"
            "6. For contrast, ad/bc = 5·1/(1·1) = **5**."),
        r_code=(
            "f <- fisher.test(matrix(c(1, 1, 1, 5), 2))\n"
            "c(p = f$p.value, `odds ratio (conditional MLE)` = unname(f$estimate), `CI lower` = f$conf.int[1], `CI upper` = f$conf.int[2], `ad/bc (contrast)` = 5)"),
        values=(
            Value("p", "p-value", 13 / 28),
            Value("odds ratio (conditional MLE)", "Odds ratio (conditional MLE)", math.sqrt(15), r_tol=1e-4),
            Value("CI lower", "95% CI lower limit", _LO, tol=1e-7, r_tol=1e-2),
            Value("CI upper", "95% CI upper limit", _HI, tol=1e-7, r_tol=1e-2),
            Value("ad/bc (contrast)", "Sample odds ratio ad/bc (contrast)", 5.0),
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
        "W = (Σ a_i x_(i))² / Σ (x_i − x̄)²,  x_(i) sorted, a_i from the expected normal order statistics\n"
        "  (Royston's approximation, algorithm AS R94); n = 3 exactly: p = (6/π)(asin √W − asin √¾)\n"
        "Used on at most 5,000 values (a random 5,000, seed 42, when there are more)"),
    implementation=(
        "`ml/stats_tests.py` `normality_check` calls `scipy.stats.shapiro`; the Hypothesis Testing "
        "page defaults to the parametric test only when every sample has n ≥ 8 and p > 0.05 "
        "(`_parametric_default`). Table 1's `_is_normal` uses the same rule, with "
        "`scipy.stats.normaltest` from 5,000 rows."),
    meaning=(
        "A small p says the sample is unlikely to be normal. In large samples it rejects for "
        "departures too small to matter, and in small samples it cannot detect large ones, so "
        "read it with a histogram or Q–Q plot. Normality of the raw outcome is rarely what a "
        "model assumes; regression assumes normal errors."),
    verification=("`tests/r/hypothesis_tests_reference.R` runs `shapiro.test`; "
                  "`tests/test_hypothesis_tests_match_r.py` pins W and p (largest difference 6.8e-16)."),
    rows=(TableRow("normality_check (scipy.stats.shapiro); _is_normal (ml/table_one.py)", SCIPY,
                   "R 4.6.0 shapiro.test (tests/r/hypothesis_tests_reference.R), pinned in tests/test_hypothesis_tests_match_r.py; worked example hand = live = R"),),
    r_scripts=("tests/r/hypothesis_tests_reference.R",),
    pytests=("tests/test_hypothesis_tests_match_r.py",),
    references=("Shapiro SS, Wilk MB. An analysis of variance test for normality. Biometrika 1965;52:591-611.",
                "Royston P. Applied Statistics 1995;44:547-551."),
    example=Example(
        data="Three values: (1, 2, 4).",
        code=(
            "from ml.stats_tests import normality_check\n"
            "W, p, name = normality_check([1, 2, 4])\n"
            "result = {'W': W, 'p': p}"),
        hand=(
            "1. For n = 3 the coefficients are exact: a = (−1/√2, 0, 1/√2). Σ a_i x_(i) = (4 − 1)/√2, "
            "squared 4.5. Mean 7/3; Σ(x − x̄)² = 42/9. W = 4.5/(42/9) = 27/28 = **0.964286**.\n"
            "2. p = (6/π)(asin √W − asin √0.75) = 1.909859 · (1.380671 − 1.047198) = **0.636887**."),
        r_code="s <- shapiro.test(c(1, 2, 4))\nc(W = unname(s$statistic), p = s$p.value)",
        values=(Value("W", "W", _W3), Value("p", "p-value", 6 / math.pi * (math.asin(math.sqrt(_W3)) - math.asin(math.sqrt(0.75))))),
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
        "Pearson r; test t = r √((n − 2)/(1 − r²)) on n − 2 df\n"
        "Spearman ρ = Pearson r of the ranks; SciPy's p uses the same t approximation\n"
        "Kendall τ_b = (concordant − discordant) / sqrt((n₀ − n₁)(n₀ − n₂)); exact p for small samples without ties"),
    implementation=(
        "`ml/stats_tests.py` `correlation_test` calls `scipy.stats.pearsonr`, `spearmanr` or "
        "`kendalltau` (defaults, two-sided) on the complete pairs; at least 3 pairs."),
    meaning=(
        "r² is the share of variance in one variable explained by a straight line in the other. "
        "Spearman and Kendall measure whether one tends to rise with the other. None of them is "
        "causal, and a correlation near 0 does not rule out a U-shaped relationship."),
    verification=("Checked against R's `cor.test` with each method in the worked example; Kendall's "
                  "variant b matches R's `cor.test(method = 'kendall')`."),
    rows=(TableRow("correlation_test (scipy.stats.pearsonr, spearmanr, kendalltau)", SCIPY,
                   "R 4.6.0 cor.test (worked example hand = live = R)"),),
    conventions=(
        Convention("Spearman's p: t approximation (SciPy) versus exact (R's default)",
                   "For fewer than 1,290 pairs without ties, R's `cor.test(method = 'spearman')` "
                   "computes an exact p (algorithm AS 89); SciPy, and so the app, uses the t "
                   "approximation, which R gives with `exact = FALSE`. In the example: 0.4 against "
                   "R's default 0.4167. The difference matters only for small samples."),
    ),
    references=("Kendall MG. Rank Correlation Methods, 4th ed. 1970.",),
    example=Example(
        data="Four pairs: x = (1, 2, 3, 4), y = (2, 1, 4, 3).",
        code=(
            "import numpy as np\n"
            "from ml.stats_tests import correlation_test\n"
            "x, y = np.array([1, 2, 3, 4.0]), np.array([2, 1, 4, 3.0])\n"
            "result = {}\n"
            "for m in ('pearson', 'spearman', 'kendall'):\n"
            "    r, p, name = correlation_test(x, y, method=m)\n"
            "    result[f'{m} r'], result[f'{m} p'] = r, p"),
        hand=(
            "1. Deviations x − 2.5 = (−1.5, −0.5, 0.5, 1.5), y − 2.5 = (−0.5, −1.5, 1.5, 0.5): Σ products = 3, "
            "each Σ² = 5, so r = **0.6**. With n = 4 (2 df) the two-sided p is exactly 1 − |r| = **0.4**.\n"
            "2. The values are already ranks, so Spearman ρ = **0.6** with the same t-approximation p = **0.4**. "
            "(R's exact p: 5 of the 24 orderings have Σd² ≤ 4, so p = 10/24 = 0.4167.)\n"
            "3. Kendall: of 6 pairs, 4 are concordant and 2 discordant: τ = 2/6 = **0.333333**. Exact p: "
            "orderings of 4 with 0…6 discordant pairs number 1, 3, 5, 6, 5, 3, 1; |τ| ≥ 1/3 means ≤ 2 or ≥ 4 "
            "discordant: 18 of 24, p = **0.75**."),
        r_code=(
            "x <- c(1, 2, 3, 4); y <- c(2, 1, 4, 3); a <- cor.test(x, y); b <- cor.test(x, y, method = 'spearman', exact = FALSE); k <- cor.test(x, y, method = 'kendall')\n"
            "c(`pearson r` = unname(a$estimate), `pearson p` = a$p.value, `spearman r` = unname(b$estimate), `spearman p` = b$p.value, `kendall r` = unname(k$estimate), `kendall p` = k$p.value)"),
        values=(
            Value("pearson r", "Pearson r", 0.6), Value("pearson p", "Pearson p", 0.4),
            Value("spearman r", "Spearman ρ", 0.6), Value("spearman p", "Spearman p (t approximation)", 0.4),
            Value("kendall r", "Kendall τ_b", 1 / 3), Value("kendall p", "Kendall p (exact)", 0.75),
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
        "Expected by chance = α · m\n"
        "Family-wise error (uncorrected) = 1 − (1 − α)^m\n"
        "Benjamini–Hochberg: q_(i) = min_{j ≥ i} min(1, p_(j) · m/j)   (p sorted ascending)\n"
        "Holm: step-down max of p_(i) · (m − i + 1);  Bonferroni: min(1, p · m);  Benjamini–Yekutieli also offered"),
    implementation=(
        "The application's own arithmetic, `ml/multiplicity.py` `expected_by_chance` and "
        "`family_wise_error_rate`, and `adjust`, a thin adapter over "
        "`statsmodels.stats.multitest.multipletests(p, alpha, method)` (default `fdr_bh`). A test "
        "without a p-value is carried through unadjusted, not counted as p = 1."),
    meaning=(
        "Run 20 tests on noise at α = 0.05 and expect one 'hit'; the chance of at least one is "
        "64%. That is why a count of uncorrected significant results means little, and why the "
        "app reports a corrected count or none. Benjamini–Hochberg q-values control the expected "
        "share of false discoveries; Holm and Bonferroni control the chance of any."),
    verification=("`tests/r/multiplicity_reference.R` checks the arithmetic and `p.adjust` with methods "
                  "BH, BY, bonferroni and holm; `tests/test_importance_and_multiplicity_match_r.py` pins "
                  "them (largest difference 5.6e-17)."),
    rows=(TableRow("expected_by_chance, family_wise_error_rate, adjust (ml/multiplicity.py; statsmodels multipletests)", "custom (application code) using statsmodels 0.14.6",
                   "R 4.6.0 arithmetic and p.adjust (tests/r/multiplicity_reference.R), pinned in tests/test_importance_and_multiplicity_match_r.py; worked example hand = live = R"),),
    r_scripts=("tests/r/multiplicity_reference.R",),
    pytests=("tests/test_importance_and_multiplicity_match_r.py",),
    conventions=(
        Convention("What counts as the family is the researcher's decision",
                   "The app does not silently correct every test run in a session; the "
                   "correction is applied to a family the user declares, and it is recorded."),
    ),
    references=("Benjamini Y, Hochberg Y. J R Stat Soc B 1995;57:289-300.", "Holm S. A simple sequentially rejective multiple test procedure. Scand J Stat 1979;6:65-70."),
    example=Example(
        data="Twenty tests at α = 0.05; and a family of four p-values (0.01, 0.02, 0.03, 0.5).",
        code=(
            "from ml.multiplicity import adjust, expected_by_chance, family_wise_error_rate\n"
            "fam = [{'test_name': f't{i}', 'p_value': p} for i, p in enumerate([0.01, 0.02, 0.03, 0.5])]\n"
            "bh = [t['q_value'] for t in adjust(fam, method='fdr_bh')['tests']]\n"
            "holm = [t['q_value'] for t in adjust(fam, method='holm')['tests']]\n"
            "bonf = [t['q_value'] for t in adjust(fam, method='bonferroni')['tests']]\n"
            "result = {'expected by chance (20 tests)': expected_by_chance(20), 'FWER (20 tests)': family_wise_error_rate(20),\n"
            "          'BH q1': bh[0], 'BH q2': bh[1], 'BH q3': bh[2], 'BH q4': bh[3],\n"
            "          'Holm q2': holm[1], 'Bonferroni q3': bonf[2]}"),
        hand=(
            "1. 0.05 · 20 = **1** expected; 1 − 0.95²⁰ = 1 − 0.358486 = **0.641514**.\n"
            "2. BH with m = 4: p·m/rank = 0.04, 0.04, 0.04, 0.5; the running minimum from the largest down "
            "leaves q = (**0.04**, 0.04, 0.04, **0.5**).\n"
            "3. Holm: p·(m − i + 1) = 0.04, 0.06, 0.06, 0.5, made non-decreasing: the second is **0.06**.\n"
            "4. Bonferroni: 0.03 · 4 = **0.12**."),
        r_code=(
            "p <- c(0.01, 0.02, 0.03, 0.5); bh <- p.adjust(p, 'BH')\n"
            "c(`expected by chance (20 tests)` = 0.05 * 20, `FWER (20 tests)` = 1 - 0.95^20, `BH q1` = bh[1], `BH q2` = bh[2], `BH q3` = bh[3], `BH q4` = bh[4], `Holm q2` = p.adjust(p, 'holm')[2], `Bonferroni q3` = p.adjust(p, 'bonferroni')[3])"),
        values=(
            Value("expected by chance (20 tests)", "Expected by chance, 20 tests", 1.0),
            Value("FWER (20 tests)", "Chance of at least one, 20 tests", 1 - 0.95 ** 20),
            Value("BH q1", "BH q, p = 0.01", 0.04), Value("BH q2", "BH q, p = 0.02", 0.04),
            Value("BH q3", "BH q, p = 0.03", 0.04), Value("BH q4", "BH q, p = 0.5", 0.5),
            Value("Holm q2", "Holm, p = 0.02", 0.06), Value("Bonferroni q3", "Bonferroni, p = 0.03", 0.12),
        ),
    ),
)

ENTRIES = (TABLE_ONE, WELCH_T, PAIRED_T, WELCH_ANOVA, WILCOXON_SIGNED_RANK, MANN_WHITNEY, KRUSKAL,
           CHI_SQUARE, CRAMERS_V, FISHER_EXACT, SHAPIRO_WILK, CORRELATION, MULTIPLICITY)
