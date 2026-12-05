"""Technical FAQ: the checks on Upload & Audit and Explore (EDA)."""
from __future__ import annotations

import math
from fractions import Fraction
from statistics import NormalDist

from ml.technical_faq.model import F, S, T, Convention, Entry, Example, TableRow, Value, column

_N = NormalDist()


def _h(n: int) -> float:
    """H_{n-1} = 1 + 1/2 + … + 1/(n-1); digamma(n) = H_{n-1} − γ."""
    return math.fsum(1.0 / j for j in range(1, n))


HARD_LIMITS = Entry(
    anchor="hard-limits-where-each-comes-from",
    title="Hard limits: where each comes from",
    group="upload",
    summary="Values no person on record has had or no assay reports, so a value outside them is a suspected entry error. Each limit names its source.",
    surfaces=("Upload & Audit: hard-limits card", "Preprocess: plausibility filtering"),
    kind="reference",
    formula=(
        F(r"\text{flag } x \iff x < \text{floor}_v \ \text{ or } \ x > \text{ceiling}_v",
          "after converting $x$ to the limit's unit; when the column's unit is unclear, only values outside the limits in every unit it could be in"),
    ),
    implementation=(
        "The application's own code: `ml/hard_limits.py` `read_hard_limits` reads every numeric "
        "column against the bundle in `ml/physiology_reference.py` (`floor`, `ceiling`, and "
        "their `floor_source` / `ceiling_source`); `utils/hard_limit_card.py` renders the card "
        "and the source list above."),
    meaning=(
        "A fasting glucose of 5 mg/dL is not a rare patient; it is almost certainly 5 mmol/L "
        "typed into a mg/dL column, or a typo. Flagging is advisory: nothing changes until "
        "Preprocess is asked to set those values to missing or to drop those rows from the "
        "training data (held-out test rows are kept)."),
    verification=(
        "`tests/test_every_hard_limit_names_its_source.py` holds each limit to its cited source; "
        "`tests/test_impossible_values_are_flagged_at_upload.py` and "
        "`tests/test_the_hard_limits_card_is_brief.py` hold the flagging and the card."),
    rows=(TableRow("read_hard_limits (ml/hard_limits.py); floor/ceiling bundle (ml/physiology_reference.py)",
                   "custom (reference data with cited sources)",
                   "each limit checked against its source document (tests/test_every_hard_limit_names_its_source.py); flagging rule tests/test_impossible_values_are_flagged_at_upload.py; worked example agrees with R 4.6.0"),),
    pytests=("tests/test_every_hard_limit_names_its_source.py", "tests/test_impossible_values_are_flagged_at_upload.py"),
    example=Example(
        data=(column("glucose (mg/dL)", (90, 5, 110, 2000, 130, 95, 102, 88)),),
        code=(
            "import pandas as pd\n"
            "from ml.hard_limits import read_hard_limits\n"
            "(r,) = read_hard_limits(pd.DataFrame({'glucose': [90, 5, 110, 2000, 130, 95, 102, 88]}))\n"
            "result = {'floor': r.floor, 'ceiling': r.ceiling, 'n_outside': r.n_outside,\n"
            "          'n_present': r.n_present, 'read as': r.inferred_unit}"),
        steps=(
            S("Glucose's limits (the ceiling is the assay's highest reportable result)", r"\text{floor} = 10,\quad \text{ceiling} = 1456 \ \text{mg/dL}"),
            S("Rows 2 and 4 fall outside", r"5 < 10,\quad 2000 > 1456"),
            S("Flagged, of the values checked", r"2 \text{ of } 8"),
        ),
        r_code=(
            "x <- c(90, 5, 110, 2000, 130, 95, 102, 88)\n"
            "c(floor = 10, ceiling = 1456, n_outside = sum(x < 10 | x > 1456), n_present = length(x))"),
        values=(Value("floor", "Floor (mg/dL)", 10), Value("ceiling", "Ceiling (mg/dL)", 1456),
                Value("n_outside", "Values flagged", 2), Value("n_present", "Values checked", 8)),
    ),
)

PLAUSIBILITY_BAND = Entry(
    anchor="plausibility-band",
    title="The plausibility band (NHANES p01–p99) and its presets",
    group="eda",
    summary="For eleven clinical variables, the survey-weighted 1st and 99th percentiles of NHANES 2001–2018 adults. A column is flagged when more of its values fall outside than the chosen preset allows: 3%, 5% or 10%.",
    surfaces=("Explore (EDA): plausibility check", "Upload & Audit"),
    kind="reference",
    formula=(
        F(r"F(x) = \frac{\sum_{i:\,x_i \le x} w_i}{\sum_i w_i},\qquad Q_p = \min\{\, x : F(x) \ge p \,\}",
          "survey-weighted percentile; $w_i$ is the NHANES exam, fasting or dietary weight divided by 9 cycles; with equal weights this is R's quantile type 1"),
        F(r"\text{band} = [\,Q_{0.01},\ Q_{0.99}\,]", "each limit rounded outward to 2 decimals"),
        F(r"\text{out-rate} = \frac{\#\{x_i < Q_{0.01} \text{ or } x_i > Q_{0.99}\}}{n} \qquad \text{flag} \iff \text{out-rate} > s",
          "$s$ = 3% (Sensitive), 5% (Standard, the default) or 10% (Lenient)"),
    ),
    implementation=(
        "Reference data built by `scripts/build_nhanes_bands.py` (`weighted_percentile`, "
        "`round_outward`) from the NHANES public-use files, written to "
        "`scripts/nhanes_bands.json` and copied into `ml/physiology_reference.py`. The check is "
        "`ml/eda_actions.py` `plausibility_check`; the presets are `PLAUSIBILITY_PRESETS` and the "
        "rule `plausibility_band_exceeded` in `ml/physiology_reference.py`. The population is "
        "participants aged 20 and over, not pregnant, with a positive weight."),
    meaning=(
        "About 2% of the reference population falls outside its own band by design (1% each "
        "side), so a few values outside is expected. A clinical cohort can legitimately exceed "
        "that: a diabetes clinic will have many glucose values above the population's 99th "
        "percentile. The band is not a reference interval (the central 95% of a healthy "
        "population) and not a clinical threshold; it says 'unusual for US adults', nothing "
        "more. The presets only change when a column is flagged, never the band or the hard "
        "limits."),
    verification=(
        "`tests/test_the_improbability_band_is_nhanes_percentiles.py` holds the bundle equal to "
        "`scripts/nhanes_bands.json` and the percentile definition to R's type 1 for equal "
        "weights; `tests/test_the_plausibility_cutoff_has_presets.py` holds the presets."),
    rows=(TableRow("weighted_percentile, round_outward (scripts/build_nhanes_bands.py); p01/p99 bundle (ml/physiology_reference.py)",
                   "custom (reference data from NHANES 2001-2018 public-use files)",
                   "bundle held to the build output and the percentile definition to R quantile(type = 1) (tests/test_the_improbability_band_is_nhanes_percentiles.py); worked example agrees with R 4.6.0"),
          TableRow("plausibility_check (ml/eda_actions.py); PLAUSIBILITY_PRESETS, plausibility_band_exceeded (ml/physiology_reference.py)",
                   "rule (application code)", "tests/test_the_plausibility_cutoff_has_presets.py; worked example agrees with R 4.6.0")),
    pytests=("tests/test_the_improbability_band_is_nhanes_percentiles.py", "tests/test_the_plausibility_cutoff_has_presets.py"),
    conventions=(
        Convention("Weighted versus unweighted percentiles",
                   "NHANES oversamples some groups, so unweighted percentiles describe the sample, "
                   "not US adults. The build script reports the unweighted percentiles beside the "
                   "weighted ones as a check; the band uses the weighted ones."),
    ),
    references=("National Center for Health Statistics. NHANES 2001-2018 public-use data files and analytic guidelines.",
                "CLSI EP28-A3c. Defining, establishing, and verifying reference intervals in the clinical laboratory. 2010 (why p01-p99 is not a reference interval)."),
    example=Example(
        data=(T(("$i$", "$x_i$", "Weight $w_i$"), (1, 60, 0.5), (2, 70, 29.5), (3, 80, 40), (4, 90, 29.5), (5, 100, 0.5)),),
        data_note="Then a column of 25 values of which 1 falls outside its band: an out-rate of 4%.",
        code=(
            "from ml.physiology_reference import plausibility_band_exceeded\n"
            "from scripts.build_nhanes_bands import weighted_percentile\n"
            "x, w = [60, 70, 80, 90, 100], [0.5, 29.5, 40, 29.5, 0.5]\n"
            "out_rate = 1 / 25\n"
            "result = {'p01': weighted_percentile(x, w, 0.01), 'p99': weighted_percentile(x, w, 0.99),\n"
            "          'flag_sensitive': float(plausibility_band_exceeded(out_rate, 'Sensitive')),\n"
            "          'flag_standard': float(plausibility_band_exceeded(out_rate, 'Standard')),\n"
            "          'flag_lenient': float(plausibility_band_exceeded(out_rate, 'Lenient'))}"),
        steps=(
            S("Cumulative weight shares (total 100)", r"F = (0.005,\ 0.30,\ 0.70,\ 0.995,\ 1)"),
            S("First value whose share reaches 0.01", r"Q_{0.01} = 70"),
            S("First value whose share reaches 0.99", r"Q_{0.99} = 90"),
            S("Out-rate 4% against Sensitive's 3%: flagged", r"0.04 > 0.03 \;\Rightarrow\; 1"),
            S("Against Standard's 5% and Lenient's 10%: not flagged", r"0.04 \le 0.05 \;\Rightarrow\; 0"),
        ),
        r_code=(
            "x <- c(60, 70, 80, 90, 100); w <- c(0.5, 29.5, 40, 29.5, 0.5); F <- cumsum(w) / sum(w)\n"
            "c(p01 = x[which(F >= 0.01)[1]], p99 = x[which(F >= 0.99)[1]], flag_sensitive = as.numeric(1/25 > 0.03), flag_standard = as.numeric(1/25 > 0.05), flag_lenient = as.numeric(1/25 > 0.10))"),
        values=(
            Value("p01", "Weighted 1st percentile", 70), Value("p99", "Weighted 99th percentile", 90),
            Value("flag_sensitive", "Flagged under Sensitive (3%)", 1),
            Value("flag_standard", "Flagged under Standard (5%)", 0),
            Value("flag_lenient", "Flagged under Lenient (10%)", 0),
        ),
    ),
)

# Missingness screen: n = 12, events in rows 1–6. Hypergeometric weights for a
# column missing in 4 rows: C(6, a) C(6, 4 − a) / 495.
_HYP = {a: math.comb(6, a) * math.comb(6, 4 - a) / 495 for a in range(5)}


def _fisher_two_sided(a: int) -> float:
    return sum(p for p in _HYP.values() if p <= _HYP[a] * (1 + 1e-7))


_P_A, _P_B, _P_C = _fisher_two_sided(4), _fisher_two_sided(2), _fisher_two_sided(3)
_Q_C = min(_P_C * 3 / 2, _P_B)
_Q_A = min(_P_A * 3, _Q_C)
_M = "·"

MISSINGNESS_SCREEN = Entry(
    anchor="missingness-screen",
    title="The missingness screen and its Benjamini–Hochberg q-values",
    group="eda",
    summary="For each column with enough missing and present rows, a test of whether the outcome differs between the rows where it is missing and where it is present, with q-values that correct for testing up to 15 columns.",
    surfaces=("Explore (EDA): informative missingness",),
    kind="custom",
    formula=(
        F(r"\text{columns with} \ge 20 \text{ missing and} \ge 20 \text{ present rows; at most 15, most-missing first}"),
        F(r"\text{class outcome: } \max_k \big\lvert \Pr(y = k \mid \text{missing}) - \Pr(y = k \mid \text{present}) \big\rvert",
          "tested by Fisher's exact test on a 2×2 table, chi-square on larger ones"),
        F(r"\text{numeric outcome: } \bar y_{\text{missing}} - \bar y_{\text{present}} \ \text{ and } \ \frac{\bar y_{\text{missing}} - \bar y_{\text{present}}}{\mathrm{SD}(y)}",
          "tested by Welch's t-test when the whole outcome passes the app's normality rule ($p \\ge 0.05$; Shapiro–Wilk up to 5,000 values, D'Agostino–Pearson above), else by the Wilcoxon rank-sum test"),
        F(r"q_{(i)} = \min_{j \ge i}\ \min\!\left(1,\ \frac{m\,p_{(j)}}{j}\right)", "Benjamini–Hochberg over the $m$ columns tested"),
    ),
    implementation=(
        "The application's own code: `ml/eda_actions.py` `missingness_target_association(df, "
        "target, task_type, max_cols=15, min_group_n=20)`, using `ml/stats_tests.py` "
        "`categorical_association_test` (SciPy `fisher_exact` / `chi2_contingency`) and "
        "`two_sample_location_test`. The Benjamini–Hochberg step is written out in NumPy "
        "(step-up with a cumulative minimum from the largest $p$ down)."),
    meaning=(
        "A column whose missingness goes with the outcome is not missing completely at random "
        "(MCAR); it may still be missing at random (MAR) given the outcome. Being missing is "
        "itself informative (a test ordered only when a clinician was worried). "
        "Filling it with the median hides that; a missing-indicator column keeps it. The q-value "
        "is the false discovery rate at which the column would be called associated. Without "
        "it, 15 columns tested at $p < 0.05$ give at least one false hit about half the time "
        "($1 - 0.95^{15} = 0.54$), and 0.75 false hits on average."),
    verification=(
        "`tests/r/missingness_screen_reference.R` reruns the tests with `fisher.test`, "
        "`chisq.test` and `t.test`, and the q-values with `p.adjust(p, 'BH')`, including tied "
        "p-values; `tests/test_eda_diagnostics_match_r.py` pins them (largest difference "
        "3.3e-16). The Wilcoxon path is the rank-sum test checked in its own entry."),
    rows=(TableRow("missingness_target_association with Benjamini-Hochberg written out in NumPy (ml/eda_actions.py)",
                   "custom (application code) using SciPy 1.18.0 tests",
                   "R 4.6.0 fisher.test/chisq.test/t.test and p.adjust('BH') (tests/r/missingness_screen_reference.R), pinned in tests/test_eda_diagnostics_match_r.py; worked example agrees with R 4.6.0"),),
    r_scripts=("tests/r/missingness_screen_reference.R",),
    pytests=("tests/test_eda_diagnostics_match_r.py",),
    conventions=(
        Convention("Benjamini–Hochberg is the false discovery rate, not the family-wise error",
                   "BH controls the expected share of false positives among the columns called "
                   "associated. Bonferroni or Holm control the chance of any false positive and "
                   "are stricter; Multiplicity offers them where a family is declared."),
    ),
    references=("Benjamini Y, Hochberg Y. Controlling the false discovery rate. J R Stat Soc B 1995;57:289-300.",
                "Little RJA, Rubin DB. Statistical Analysis with Missing Data, 3rd ed. 2019."),
    example=Example(
        data=(T(("$i$", *(str(i) for i in range(1, 13))),
                ("$y$", *([1] * 6 + [0] * 6)),
                ("A", *(["–"] * 4 + [_M] * 8)),
                ("B", *([_M] * 4 + ["–"] * 4 + [_M] * 4)),
                ("C", *(["–"] * 3 + [_M] * 3 + ["–"] + [_M] * 5)),
                caption="Twelve rows; – marks a missing value, · a present one", align="l" + "c" * 12),),
        code=(
            "import numpy as np, pandas as pd\n"
            "from ml.eda_actions import missingness_target_association\n"
            "nan = np.nan\n"
            "df = pd.DataFrame({'y': [1] * 6 + [0] * 6,\n"
            "                   'A': [nan] * 4 + [1.0] * 8,\n"
            "                   'B': [1.0] * 4 + [nan] * 4 + [1.0] * 4,\n"
            "                   'C': [nan] * 3 + [1.0] * 3 + [nan] + [1.0] * 5})\n"
            "out = missingness_target_association(df, 'y', 'classification', min_group_n=4)\n"
            "t = out['table'].set_index('Column')\n"
            "result = {f'{k} {c}': t.loc[c, col] for c in 'ABC'\n"
            "          for k, col in (('p', 'p-value'), ('q', 'q-value (BH)'), ('gap', 'Max class-rate gap'))}\n"
            "result['n_significant'] = out['n_significant']"),
        steps=(
            S("Each column is missing in 4 of 12 rows, 6 of them events. Under no association, events among the missing rows $a$ are hypergeometric",
              r"\Pr(a) = \frac{\binom{6}{a}\binom{6}{4-a}}{495} = \tfrac{1}{495}(15,\ 120,\ 225,\ 120,\ 15)"),
            S("A has $a = 4$; tables no more likely: $a = 0, 4$", r"p_A = \tfrac{30}{495} = 0.060606"),
            S("B has $a = 2$, the most likely table", r"p_B = 1"),
            S("C has $a = 3$; tables no more likely: $a = 0, 1, 3, 4$", r"p_C = \tfrac{270}{495} = 0.545455"),
            S("Class-rate gaps (events among missing vs present rows)", r"A: \tfrac{4}{4} - \tfrac{2}{8} = 0.75,\quad B: 0,\quad C: \tfrac{3}{4} - \tfrac{3}{8} = 0.375"),
            S("Benjamini–Hochberg, $m = 3$, $p$ sorted A, C, B", r"q_B = 1,\quad q_C = \min(\tfrac{3}{2}\cdot 0.545455,\ 1) = 0.818182"),
            S("", r"q_A = \min(3\cdot 0.060606,\ 0.818182) = 0.181818"),
            S("Columns with $q < 0.05$", r"0"),
        ),
        r_code=(
            "y <- rep(1:0, each = 6); miss <- list(A = 1:4, B = 5:8, C = c(1:3, 7))\n"
            "p <- sapply(miss, function(i) fisher.test(table(seq_along(y) %in% i, y))$p.value); q <- p.adjust(p, 'BH')\n"
            "gap <- sapply(miss, function(i) abs(mean(y[i]) - mean(y[-i])))\n"
            "c(`p A` = p[['A']], `q A` = q[['A']], `gap A` = gap[['A']], `p B` = p[['B']], `q B` = q[['B']], `gap B` = gap[['B']], `p C` = p[['C']], `q C` = q[['C']], `gap C` = gap[['C']], n_significant = sum(q < 0.05))"),
        values=(
            Value("p A", "A: Fisher $p$", _P_A), Value("q A", "A: $q$", _Q_A), Value("gap A", "A: class-rate gap", 0.75),
            Value("p B", "B: Fisher $p$", _P_B), Value("q B", "B: $q$", _P_B), Value("gap B", "B: class-rate gap", 0.0),
            Value("p C", "C: Fisher $p$", _P_C), Value("q C", "C: $q$", _Q_C), Value("gap C", "C: class-rate gap", 0.375),
            Value("n_significant", "Columns with $q < 0.05$", 0),
        ),
        note="The app requires 20 missing and 20 present rows; the example lowers that to 4 (min_group_n=4) so twelve rows suffice.",
    ),
)

_MI_X0 = (1.0, 2.3, 3.1, 4.7, 5.2, 6.9, 7.4, 9.8)
_MI_X1 = (5.9, 8.3, 8.8, 10.6, 11.5, 12.1, 13.7, 15.2)
_MI_D0 = (3.7, 2.4, 2.1, 2.2, 2.1, 2.2, 2.4, 4.6)
_MI_D1 = (4.7, 2.4, 2.7, 1.8, 2.2, 1.6, 2.2, 3.7)
_MI_M0 = (3, 3, 3, 4, 4, 6, 6, 10)
_MI_M1 = (10, 6, 6, 4, 4, 3, 3, 3)
_MI = _h(16) + _h(3) - _h(8) - math.fsum(_h(m) for m in _MI_M0 + _MI_M1) / 16

MUTUAL_INFORMATION = Entry(
    anchor="mutual-information",
    title="Mutual information",
    group="eda",
    summary="How much knowing a predictor's value reduces uncertainty about the outcome, in nats, estimated from nearest neighbors; 0 means no association of any shape.",
    surfaces=("Explore (EDA): dose-response, linearity and interaction screens",),
    kind="library",
    formula=(
        F(r"\widehat{\mathrm{MI}} = \psi(n) + \psi(k) - \frac{1}{n}\sum_{i}\psi(N_{c(i)}) - \frac{1}{n}\sum_i \psi(m_i)",
          "class outcome (Ross 2014): $d_i$ is the distance from row $i$ to its $k$-th nearest row of the same class ($k = 3$); "
          "$m_i$ counts rows of any class closer than $d_i$, row $i$ included; $\\psi$ is the digamma function; a negative estimate is set to 0"),
        F(r"\psi(m) = H_{m-1} - \gamma,\qquad H_{m-1} = 1 + \tfrac{1}{2} + \dots + \tfrac{1}{m-1}",
          "numeric outcome: the Kraskov–Stögbauer–Grassberger estimator instead, also with $k = 3$"),
    ),
    implementation=(
        "`sklearn.feature_selection.mutual_info_classif(X, y, random_state=42)` (defaults "
        "`n_neighbors=3`, continuous features) in `ml/eda_actions.py` "
        "`_mutual_information_ranking`, one predictor at a time on its complete cases, at most "
        "1,000 rows (sampled with seed 42); `mutual_info_regression` for a numeric outcome. "
        "scikit-learn scales each feature by its SD and adds noise of about $10^{-10}$ to break "
        "ties.\n\n"
        "The *Suggested interactions* screen in `pages/02_EDA.py` is separate: on at most "
        "1,000 rows (seed 42) of up to 30 numeric predictors, with missing values filled by "
        "each column's median rather than dropped, it calls the same function for the "
        "outcome type (`random_state=42`), scores the product of each pair among the ten "
        "highest-ranked predictors, and reports the gain over the better of the two alone.\n\n"
        "When a class among a predictor's complete cases has fewer than 8 rows "
        "(`ml/eda_actions.py` `MI_MIN_CLASS_ROWS`), the estimate is kept but marked "
        "'(unreliable)', with a warning naming the class; the interaction gains are marked the "
        "same way."),
    meaning=(
        "Unlike a correlation, mutual information catches U-shaped and threshold relationships. "
        "With a class outcome it cannot exceed the outcome's entropy ($\\ln 2 = 0.693$ nats for "
        "two equal classes); with a numeric outcome it has no upper bound. There is no p-value "
        "here, so read it as a ranking: which predictors carry the most information about the outcome. With few "
        "rows it is noisy."),
    verification=(
        "A library call, checked against scikit-learn's documentation and Ross (2014); "
        "`tests/test_mutual_information_says_when_it_falls_back.py` holds the complete-case "
        "handling. The worked example reproduces the estimate in base R."),
    rows=(TableRow("sklearn.feature_selection.mutual_info_classif / mutual_info_regression (n_neighbors=3, random_state=42)", "scikit-learn 1.9.0",
                   "documentation check against Ross (2014); tests/test_mutual_information_says_when_it_falls_back.py; worked example agrees with R 4.6.0"),),
    pytests=("tests/test_mutual_information_says_when_it_falls_back.py",),
    conventions=(
        Convention("Small classes make scikit-learn's estimate depend on rounding",
                   "Whether the $k$-th neighbor itself is counted in $m_i$ depends on floating-point "
                   "rounding when a class has fewer than 8 rows (scikit-learn then measures "
                   "distances one way to find $d_i$ and another way to count $m_i$), and the "
                   "tie-breaking noise changes it from seed to seed. For a six-row class the "
                   "estimate can move by a third between seeds. The example uses classes of 8 rows, "
                   "where both steps measure distance the same way and the estimate is stable."),
        Convention("Nats versus bits",
                   "scikit-learn reports nats (natural log). Divide by $\\ln 2 = 0.693$ for bits."),
    ),
    references=("Ross BC. Mutual information between discrete and continuous data sets. PLoS ONE 2014;9:e87357.",
                "Kraskov A, Stögbauer H, Grassberger P. Estimating mutual information. 2004."),
    example=Example(
        data=(T(("Class 0: $x_i$", "$d_i$", "$m_i$", "Class 1: $x_i$", "$d_i$", "$m_i$"),
                *(r for r in zip(_MI_X0, _MI_D0, _MI_M0, _MI_X1, _MI_D1, _MI_M1)),
                caption="Sixteen rows, eight per class; the d and m columns are the first step below",
                align="rrrrrr"),),
        code=(
            "import numpy as np\n"
            "from sklearn.feature_selection import mutual_info_classif\n"
            "x = np.array([1.0, 2.3, 3.1, 4.7, 5.2, 6.9, 7.4, 9.8, 5.9, 8.3, 8.8, 10.6, 11.5, 12.1, 13.7, 15.2])\n"
            "y = np.repeat([0, 1], 8)\n"
            "result = {'MI (nats)': mutual_info_classif(x.reshape(-1, 1), y, random_state=42)[0]}"),
        steps=(
            S(r"For each row: $d_i$ = distance to its 3rd-nearest row of the same class; $m_i$ = rows closer than $d_i$, itself included (table above)",
              r"m = 3\ (\times 6),\ 4\ (\times 4),\ 6\ (\times 4),\ 10\ (\times 2)"),
            S(r"$\gamma$ cancels, leaving harmonic numbers", r"\widehat{\mathrm{MI}} = H_{15} + H_2 - H_7 - \overline{H_{m-1}}"),
            S("The three fixed terms", r"H_{15} = 3.318229,\quad H_2 = 1.5,\quad H_7 = 2.592857"),
            S("The mean over rows", r"\overline{H_{m-1}} = \tfrac{1}{16}(6\cdot 1.5 + 4\cdot 1.833333 + 4\cdot 2.283333 + 2\cdot 2.828968) = 1.945288"),
            S("Estimate, in nats", r"3.318229 + 1.5 - 2.592857 - 1.945288 = 0.280084"),
        ),
        r_code=(
            "x <- c(1.0, 2.3, 3.1, 4.7, 5.2, 6.9, 7.4, 9.8, 5.9, 8.3, 8.8, 10.6, 11.5, 12.1, 13.7, 15.2); y <- rep(0:1, each = 8); n <- 16\n"
            "m <- sapply(1:n, function(i) { d <- sort(abs(x[i] - x[y == y[i] & seq_len(n) != i]))[3]; sum(abs(x[i] - x) < d) })\n"
            "c(`MI (nats)` = digamma(n) + digamma(3) - digamma(8) - mean(digamma(m)))"),
        values=(Value("MI (nats)", "Mutual information (nats)", _MI),),
    ),
)

# x = (0, 1, …, 8, 14), y = 2 + 0.5x + e with e orthogonal to (1, x).
_LX = (0, 1, 2, 3, 4, 5, 6, 7, 8, 14)
_LY = (3, 1.5, 3, 3.5, 4, 4.5, 5, 4.5, 7, 9)
_LEV_DATA = T(("$i$", "$x_i$", "$y_i$"), *((i, a, b) for i, (a, b) in enumerate(zip(_LX, _LY), start=1)))
_H_MAX = 0.1 + 81 / 150
_COOK_MAX = Fraction(4, 15) / (2 * Fraction(1, 2) * Fraction(11, 15) ** 2)

LEVERAGE_COOK = Entry(
    anchor="leverage-and-cooks-distance",
    title="Leverage and Cook's distance (EDA influence screen)",
    group="eda",
    summary="From an ordinary least-squares fit of the outcome on the numeric predictors: how unusual each row's predictor values are (leverage), and how much the fit moves without it (Cook's distance).",
    surfaces=("Explore (EDA): influence diagnostics (continuous outcome)",),
    kind="custom",
    formula=(
        F(r"H = X(X^{\top}X)^{-1}X^{\top},\qquad h_i = H_{ii}",
          "$X$ = intercept and the numeric predictors ($n \\times k$), missing values filled with the column median; high leverage when $h_i > 2k/n$, counted only while $2k/n < 1$"),
        F(r"D_i = \frac{e_i^2\,h_i}{k\,s^2\,(1 - h_i)^2},\qquad s^2 = \frac{1}{n-k}\sum_i e_i^2", "counted when $D_i > 1$"),
    ),
    implementation=(
        "The application's own code: `ml/eda_actions.py` `influence_diagnostics` (OLS by "
        "`sklearn.linear_model.LinearRegression`, $H$ by `numpy.linalg.solve`). Refused when there "
        "are more than $n - 2$ predictors (`ml/regime.py` `ols_diagnostic_availability`), because "
        "the fit is then exact and every statistic is meaningless."),
    meaning=(
        "A high-leverage row has an unusual combination of predictor values (a 25-year-old with "
        "a BMI of 60); it can pull the fit toward itself. Cook's distance combines leverage with "
        "the size of the row's residual: a row with $D$ above 1 changes the fitted coefficients "
        "substantially on its own and deserves a look for an entry error."),
    verification=(
        "`tests/r/influence_reference.R` compares the leverages with `hatvalues(lm)` and the "
        "Cook's distances with `cooks.distance(lm)`; `tests/test_eda_diagnostics_match_r.py` and "
        "`tests/test_cooks_distance_matches_r.py` pin them; `tests/test_the_leverage_rule_says_k.py` "
        "holds the $2k/n$ rule."),
    rows=(TableRow("influence_diagnostics (ml/eda_actions.py)", "custom (application code) using scikit-learn and NumPy",
                   "R 4.6.0 hatvalues(lm), cooks.distance(lm) (tests/r/influence_reference.R, tests/r/leverage_rule_reference.R), pinned in tests/test_eda_diagnostics_match_r.py, tests/test_cooks_distance_matches_r.py; worked example agrees with R 4.6.0"),),
    r_scripts=("tests/r/influence_reference.R", "tests/r/leverage_rule_reference.R"),
    pytests=("tests/test_eda_diagnostics_match_r.py", "tests/test_cooks_distance_matches_r.py", "tests/test_the_leverage_rule_says_k.py"),
    conventions=(
        Convention("Cook's distance uses $s^2$ on $n - k$ degrees of freedom",
                   "As R's `cooks.distance`. Dividing SSE by $n$ instead inflates $D$ by $n/(n - k)$."),
        Convention("$D > 1$ here, median of $F$ on Train & Compare",
                   "The EDA screen counts $D > 1$, a common rule; the validity check on Train & "
                   "Compare uses Cook's own cut, the median of $F(k,\\ n-k)$."),
    ),
    references=("Cook RD. Technometrics 1977;19:15-18.",
                "Belsley DA, Kuh E, Welsch RE. Regression Diagnostics. 1980 (the 2k/n rule)."),
    example=Example(
        data=(_LEV_DATA,),
        data_note="Built as y = 2 + 0.5x plus residuals (1, −1, 0, 0, 0, 0, 0, −1, 1, 0), which are uncorrelated with x.",
        code=(
            "from types import SimpleNamespace\n"
            "import pandas as pd\n"
            "from ml.eda_actions import influence_diagnostics\n"
            "df = pd.DataFrame({'x': [0, 1, 2, 3, 4, 5, 6, 7, 8, 14],\n"
            "                   'y': [3, 1.5, 3, 3.5, 4, 4.5, 5, 4.5, 7, 9]})\n"
            "signals = SimpleNamespace(task_type_final='regression', numeric_cols=['x', 'y'])\n"
            "result = dict(influence_diagnostics(df, 'y', ['x'], signals, {})['stats'])"),
        steps=(
            S(r"$\bar x = 5$ and $\sum(x - 5)^2 = 150$; the residuals are orthogonal to $(1, x)$, so the fit is exact", r"\hat y = 2 + 0.5\,x"),
            S("Leverage in simple regression", r"h_i = \tfrac{1}{10} + \tfrac{(x_i - 5)^2}{150}"),
            S("Largest, at $x = 14$", r"h_{10} = 0.1 + 81/150 = 0.64"),
            S("High-leverage cut; only row 10 exceeds it", r"2k/n = 2\cdot 2/10 = 0.4 \;\Rightarrow\; 1 \text{ row}"),
            S("Error variance", r"s^2 = (1 + 1 + 1 + 1)/(10 - 2) = 0.5"),
            S(r"Row 1 ($x = 0$, $h = 4/15$) has the largest Cook's distance", r"D_1 = \frac{1\cdot 4/15}{2\cdot 0.5\cdot (11/15)^2} = \frac{60}{121} = 0.495868"),
            S("No row has $D > 1$", r"0"),
        ),
        r_code=(
            "x <- c(0:8, 14); y <- c(3, 1.5, 3, 3.5, 4, 4.5, 5, 4.5, 7, 9); f <- lm(y ~ x); h <- hatvalues(f); D <- cooks.distance(f)\n"
            "c(max_leverage = max(h), max_cooks = max(D), leverage_threshold = 2 * 2 / 10, n_high_leverage = sum(h > 0.4), n_high_cooks = sum(D > 1))"),
        values=(
            Value("max_leverage", "Largest leverage", _H_MAX),
            Value("max_cooks", "Largest Cook's distance", float(_COOK_MAX)),
            Value("leverage_threshold", "High-leverage cut $2k/n$", 0.4),
            Value("n_high_leverage", "Rows above $2k/n$", 1),
            Value("n_high_cooks", "Rows with $D > 1$", 0),
        ),
    ),
)

VIF = Entry(
    anchor="variance-inflation-factor",
    title="Variance inflation factor (VIF)",
    group="eda",
    summary="For each numeric predictor, $1/(1 - R^2)$ from regressing it on the other predictors: how much collinearity inflates the variance of its coefficient. The flag threshold scales with the number of predictors per row.",
    surfaces=("Explore (EDA): multicollinearity",),
    kind="custom",
    formula=(
        F(r"\mathrm{VIF}_j = \frac{1}{1 - R_j^2}",
          "$R_j^2$ from OLS of predictor $j$ on the others (with intercept), missing values filled with the column median"),
        F(r"\mathrm{VIF}_{\text{uncorrelated}} = \frac{n-1}{n-p},\qquad \text{flag when } \mathrm{VIF}_j > 10\cdot\frac{n-1}{n-p}",
          "refused when $p > n/2$"),
    ),
    implementation=(
        "The application's own code: `ml/eda_actions.py` `multicollinearity_vif` "
        "(`LinearRegression`, `r2_score`), gated and scaled by `ml/regime.py` "
        "`vif_availability`. An exact fit is reported as infinity, never as a large finite "
        "number."),
    meaning=(
        "A VIF of 5 means the coefficient's variance is five times what it would be with "
        "uncorrelated predictors, so its confidence interval is $\\sqrt{5} = 2.2$ times wider. Waist "
        "circumference and BMI together often give VIFs above 5. VIF matters for interpreting "
        "coefficients, much less for prediction. With many predictors per row even independent "
        "predictors have VIFs above 1, which is why the threshold is scaled."),
    verification=(
        "`tests/r/vif_reference.R` computes $1/(1 - R^2)$ after median filling and `diag(solve(cor(X)))`, "
        "the `car::vif` definition, in base R; `tests/test_eda_diagnostics_match_r.py` pins them "
        "(largest difference 7.1e-15)."),
    rows=(TableRow("multicollinearity_vif (ml/eda_actions.py); vif_availability (ml/regime.py)", "custom (application code) using scikit-learn",
                   "R 4.6.0 1/(1 - R^2) via lm and diag(solve(cor(X))), the car::vif definition (tests/r/vif_reference.R), pinned in tests/test_eda_diagnostics_match_r.py; worked example agrees with R 4.6.0"),),
    r_scripts=("tests/r/vif_reference.R",),
    pytests=("tests/test_eda_diagnostics_match_r.py", "tests/test_a_refused_diagnostic_does_not_read_as_a_result.py"),
    conventions=(
        Convention("A fixed 10 versus a scaled threshold",
                   "'VIF > 10' is a common fixed rule. On independent predictors the expected VIF "
                   "is $(n - 1)/(n - p)$, so at $p/n = 0.4$ a fixed 10 flags many predictors with no "
                   "collinearity at all. The app flags at 10 times that baseline and prints the "
                   "baseline beside every VIF."),
    ),
    references=("Fox J, Monette G. Generalized collinearity diagnostics. JASA 1992;87:178-183.",),
    example=Example(
        data=(T(("$i$", "$x_{1}$", "$x_{2}$"), (1, 1, 2), (2, 2, 1), (3, 3, 4), (4, 4, 3), (5, 5, 6)),),
        code=(
            "from types import SimpleNamespace\n"
            "import pandas as pd\n"
            "from ml.eda_actions import multicollinearity_vif\n"
            "df = pd.DataFrame({'x1': [1, 2, 3, 4, 5], 'x2': [2, 1, 4, 3, 6]})\n"
            "s = multicollinearity_vif(df, None, ['x1', 'x2'], SimpleNamespace(numeric_cols=['x1', 'x2']), {})['stats']\n"
            "vif = dict(s['vif'])\n"
            "result = {'VIF x1': vif['x1'], 'VIF x2': vif['x2'], 'baseline': s['vif_null_baseline'],\n"
            "          'flag threshold': s['vif_flag_threshold']}"),
        steps=(
            S("With two predictors, $R^2$ of one on the other is their squared correlation", r"\textstyle\sum(x_1 - 3)(x_2 - 3.2) = 10,\ \sum(x_1 - 3)^2 = 10,\ \sum(x_2 - 3.2)^2 = 14.8"),
            S("So", r"r^2 = \frac{10^2}{10\cdot 14.8} = \frac{100}{148}"),
            S("VIF, the same for both", r"\frac{1}{1 - 100/148} = \frac{148}{48} = 3.083333"),
            S("Baseline", r"\frac{n-1}{n-p} = \frac{4}{3} = 1.333333"),
            S("Flag threshold", r"10\cdot\tfrac{4}{3} = 13.333333"),
        ),
        r_code=(
            "x1 <- c(1, 2, 3, 4, 5); x2 <- c(2, 1, 4, 3, 6); v <- diag(solve(cor(cbind(x1, x2))))\n"
            "c(`VIF x1` = v[[1]], `VIF x2` = v[[2]], baseline = 4 / 3, `flag threshold` = 40 / 3)"),
        values=(
            Value("VIF x1", "VIF of $x_1$", 148 / 48), Value("VIF x2", "VIF of $x_2$", 148 / 48),
            Value("baseline", "VIF if uncorrelated", 4 / 3), Value("flag threshold", "Flag threshold", 40 / 3),
        ),
    ),
)


def _royston_w(xs):
    """Shapiro–Wilk W with Royston's (1992, 1995) coefficients, for 6 ≤ n ≤ 11."""
    x = sorted(xs)
    n = len(x)
    m = [_N.inv_cdf((i - 0.375) / (n + 0.25)) for i in range(1, n + 1)]
    mm = math.fsum(v * v for v in m)
    u = 1 / math.sqrt(n)
    an = m[-1] / math.sqrt(mm) + 0.221157 * u - 0.147981 * u ** 2 - 2.071190 * u ** 3 + 4.434685 * u ** 4 - 2.706056 * u ** 5
    an1 = m[-2] / math.sqrt(mm) + 0.042981 * u - 0.293762 * u ** 2 - 1.752461 * u ** 3 + 5.682633 * u ** 4 - 3.582633 * u ** 5
    phi = (mm - 2 * m[-1] ** 2 - 2 * m[-2] ** 2) / (1 - 2 * an ** 2 - 2 * an1 ** 2)
    a = [v / math.sqrt(phi) for v in m]
    a[-1], a[-2], a[0], a[1] = an, an1, -an, -an1
    mean = math.fsum(x) / n
    w = math.fsum(ai * xi for ai, xi in zip(a, x)) ** 2 / math.fsum((xi - mean) ** 2 for xi in x)
    g = -2.273 + 0.459 * n
    mu = 0.544 - 0.39978 * n + 0.025054 * n ** 2 - 0.0006714 * n ** 3
    s = math.exp(1.3822 - 0.77857 * n + 0.062767 * n ** 2 - 0.0020322 * n ** 3)
    p = 1 - _N.cdf((-math.log(g - math.log(1 - w)) - mu) / s)
    return w, p


_W10, _P10 = _royston_w([1, -1, 0, 0, 0, 0, 0, -1, 1, 0])

RESIDUAL_NORMALITY = Entry(
    anchor="residual-normality",
    title="Residual normality (EDA)",
    group="eda",
    summary="A Shapiro–Wilk test on the residuals of an ordinary least-squares fit of the outcome on the numeric predictors, with a Q–Q plot.",
    surfaces=("Explore (EDA): residual normality (continuous outcome)",),
    kind="custom",
    formula=(
        F(r"W = \frac{\left(\sum_i a_i\, e_{(i)}\right)^2}{\sum_i (e_i - \bar e)^2}",
          "$e$ = residuals of OLS of $y$ on the numeric predictors (median-filled), every row; $a_i$ from Royston's approximation; $p$ from his normalizing transformation (see *Shapiro–Wilk*). Above 5,000 residuals the test is D'Agostino–Pearson's instead"),
    ),
    implementation=(
        "The application's own code around a library test: `ml/eda_actions.py` "
        "`normality_residuals` fits `LinearRegression`, then tests the residuals with "
        "`ml/stats_tests.py` `normality_check`: `scipy.stats.shapiro` up to 5,000 values, "
        "`scipy.stats.normaltest` (D'Agostino–Pearson) above, always on every value "
        "(`scipy.stats.probplot` draws the Q–Q plot). Same refusal gate as the "
        "influence screen."),
    meaning=(
        "Normal residuals matter for the confidence intervals and p-values of a linear model's "
        "coefficients, not for prediction accuracy. With thousands of rows the test rejects for "
        "trivial departures; read the Q–Q plot: points bending away at the ends mean heavy tails "
        "or skew."),
    verification=(
        "`tests/r/residual_normality_reference.R` runs `shapiro.test(residuals(lm(...)))` after the "
        "same median filling; `tests/test_eda_diagnostics_match_r.py` pins $W$ and $p$ (largest "
        "difference 2.7e-19). Both use Royston's algorithm AS R94."),
    rows=(TableRow("normality_residuals (ml/eda_actions.py) with scipy.stats.shapiro", "custom (application code) using SciPy 1.18.0",
                   "R 4.6.0 shapiro.test(residuals(lm())) (tests/r/residual_normality_reference.R), pinned in tests/test_eda_diagnostics_match_r.py; worked example agrees with R 4.6.0"),),
    r_scripts=("tests/r/residual_normality_reference.R",),
    pytests=("tests/test_eda_diagnostics_match_r.py",),
    conventions=(
        Convention("One rule above 5,000 values",
                   "Royston's approximation to the Shapiro–Wilk $p$ holds up to 5,000 values, and "
                   "R's `shapiro.test` refuses more. Above that the app uses D'Agostino–Pearson on "
                   "every value, here, on Hypothesis Testing and in Table 1 alike, rather than "
                   "Shapiro–Wilk on a subsample."),
    ),
    references=("Royston P. Remark AS R94: a remark on algorithm AS 181. Applied Statistics 1995;44:547-551.",),
    example=Example(
        data=(_LEV_DATA,),
        data_note="The ten rows of the leverage example; the OLS residuals are (1, −1, 0, 0, 0, 0, 0, −1, 1, 0).",
        code=(
            "from types import SimpleNamespace\n"
            "import pandas as pd\n"
            "from ml.eda_actions import normality_residuals\n"
            "df = pd.DataFrame({'x': [0, 1, 2, 3, 4, 5, 6, 7, 8, 14],\n"
            "                   'y': [3, 1.5, 3, 3.5, 4, 4.5, 5, 4.5, 7, 9]})\n"
            "s = normality_residuals(df, 'y', ['x'], SimpleNamespace(task_type_final='regression', numeric_cols=['x', 'y']), {})['stats']\n"
            "result = {'W': float(s['shapiro_stat']), 'p': float(s['shapiro_p'])}"),
        steps=(
            S("Sorted residuals and their sum of squares", r"e_{(\cdot)} = (-1, -1, 0, 0, 0, 0, 0, 0, 1, 1),\quad \textstyle\sum (e - \bar e)^2 = 4"),
            S(r"Royston: $m_i = \Phi^{-1}\big((i - 0.375)/10.25\big)$, so $m_{10} = 1.546635$, $m_9 = 1.000491$, $\sum m^2 = 7.957279$", r"a_{10} = 0.573715,\quad a_9 = 0.328970"),
            S(r"Numerator, with $a_1 = -a_{10}$, $a_2 = -a_9$", r"\textstyle\sum a_i e_{(i)} = 2\,(0.573715 + 0.328970) = 1.805370"),
            S("Statistic", r"W = 1.805370^2 / 4 = 0.814840"),
            S(r"For $n \le 11$: $\gamma = -2.273 + 0.459n = 2.317$, $w = -\ln(\gamma - \ln(1 - W)) = -1.387177$; mean $-1.6198$, SD $0.115441$", r"z = 2.015087"),
            S("$p$-value", r"p = 1 - \Phi(2.015087) = 0.021948"),
        ),
        r_code=(
            "x <- c(0:8, 14); y <- c(3, 1.5, 3, 3.5, 4, 4.5, 5, 4.5, 7, 9); s <- shapiro.test(residuals(lm(y ~ x)))\n"
            "c(W = unname(s$statistic), p = s$p.value)"),
        values=(Value("W", "Shapiro–Wilk $W$", _W10), Value("p", "$p$-value", _P10)),
    ),
)

_ARI = (2 - 6 * 3 / 15) / ((6 + 3) / 2 - 6 * 3 / 15)

CLUSTERING_STABILITY = Entry(
    anchor="clustering-stability",
    title="Clustering: stability across seeds and the shuffled baseline",
    group="eda",
    summary="Whether k-means finds the same clusters from ten different random starts (adjusted Rand index), and whether the silhouette beats what the same pipeline scores on shuffled data with no structure.",
    surfaces=("Explore (EDA): clustering",),
    kind="custom",
    formula=(
        F(r"\mathrm{ARI} = \frac{\sum_{ij}\binom{n_{ij}}{2} - E}{\tfrac{1}{2}\left[\sum_i\binom{a_i}{2} + \sum_j\binom{b_j}{2}\right] - E},\qquad E = \frac{\sum_i\binom{a_i}{2}\sum_j\binom{b_j}{2}}{\binom{n}{2}}",
          "$n_{ij}$: rows in cluster $i$ of one labeling and $j$ of the other; $a_i$, $b_j$ their totals"),
        F(r"\text{stability} = \text{mean and minimum ARI over all pairs of 10 fits (seeds 42–51)}",
          "stable at 0.75 or more, suggestive at 0.50 or more, else unstable"),
        F(r"p = \frac{1 + \#\{\text{shuffled silhouette} \ge \text{observed}\}}{1 + 8}",
          "each variable shuffled on its own, 8 times; a k is recommended only when the silhouette beats the shuffled mean by at least 0.05 and by more than twice its SD"),
    ),
    implementation=(
        "The application's own code: `ml/clustering.py` `seed_stability` (refits "
        "`sklearn.cluster.KMeans` with `n_init=10` and seeds 42…51 (`MiniBatchKMeans` with 3 "
        "starts above 20,000 rows), scores pairs with "
        "`sklearn.metrics.adjusted_rand_score`) and `sweep_k` (silhouette by "
        "`sklearn.metrics.silhouette_score` on at most 4,000 rows; the shuffled-data baseline)."),
    meaning=(
        "A fixed seed makes a clustering reproducible; it does not make it stable. If ten random "
        "starts disagree (mean ARI below 0.5), the clusters are an artifact of the starting "
        "point. The shuffled baseline asks whether there is any cluster structure at all: with "
        "8 shuffles the smallest possible $p$ is $1/9 = 0.11$, so it can only fail to reject; the "
        "app recommends a k only when the silhouette clearly beats the baseline."),
    verification=(
        "`tests/r/clustering_reference.R` computes ARI from `table()` and `choose()` (the "
        "`mclust::adjustedRandIndex` definition) and the permutation $p$ in base R; "
        "`tests/test_clustering_statistics_match_r.py` pins them (largest difference 1.8e-17)."),
    rows=(TableRow("seed_stability, sweep_k (ml/clustering.py); adjusted_rand_score, silhouette_score, KMeans", "custom (application code) using scikit-learn 1.9.0",
                   "R 4.6.0 ARI from table()/choose() (mclust definition) and (1 + b)/(1 + m) (tests/r/clustering_reference.R), pinned in tests/test_clustering_statistics_match_r.py; worked example agrees with R 4.6.0"),),
    r_scripts=("tests/r/clustering_reference.R",),
    pytests=("tests/test_clustering_statistics_match_r.py", "tests/test_clustering.py"),
    conventions=(
        Convention("Verdict cut points are the app's",
                   "0.75 and 0.50 are reading rules for the mean ARI, not published standards."),
    ),
    references=("Hubert L, Arabie P. Comparing partitions. J Classification 1985;2:193-218.",
                "Rousseeuw PJ. Silhouettes. J Comput Appl Math 1987;20:53-65."),
    example=Example(
        data=(T(("$i$", "1", "2", "3", "4", "5", "6"), ("$L_1$", 0, 0, 0, 1, 1, 1), ("$L_2$", 1, 1, 1, 0, 0, 0),
                ("$L_3$", 0, 0, 1, 1, 2, 2), caption="Three labelings of six rows, as three seeds might give",
                align="lrrrrrr"),),
        code=(
            "import numpy as np\n"
            "from sklearn.metrics import adjusted_rand_score\n"
            "L = [np.array([0, 0, 0, 1, 1, 1]), np.array([1, 1, 1, 0, 0, 0]), np.array([0, 0, 1, 1, 2, 2])]\n"
            "ari = [adjusted_rand_score(L[i], L[j]) for i in range(3) for j in range(i + 1, 3)]\n"
            "result = {'ARI L1-L2': ari[0], 'ARI L1-L3': ari[1], 'mean ARI': float(np.mean(ari)),\n"
            "          'min ARI': float(np.min(ari))}"),
        steps=(
            S("$L_1$ and $L_2$ are the same split with the names swapped", r"\mathrm{ARI}(L_1, L_2) = 1"),
            S(r"$L_1$ against $L_3$: counts $n_{ij} = (2, 1, 0;\ 0, 1, 2)$", r"\textstyle\sum\binom{n_{ij}}{2} = 2,\quad \sum\binom{a_i}{2} = 6,\quad \sum\binom{b_j}{2} = 3"),
            S(r"With $\binom{6}{2} = 15$", r"E = \tfrac{6\cdot 3}{15} = 1.2,\quad \max = \tfrac{6 + 3}{2} = 4.5"),
            S("So (and the same for $L_2$ against $L_3$)", r"\mathrm{ARI}(L_1, L_3) = \frac{2 - 1.2}{4.5 - 1.2} = 0.242424"),
            S("Mean over the three pairs, below 0.50: unstable", r"\tfrac{1}{3}(1 + 0.242424 + 0.242424) = 0.494949"),
            S("Minimum", r"0.242424"),
        ),
        r_code=(
            "ari <- function(a, b) { t <- table(a, b); s <- sum(choose(t, 2)); sa <- sum(choose(rowSums(t), 2)); sb <- sum(choose(colSums(t), 2)); e <- sa * sb / choose(length(a), 2); (s - e) / ((sa + sb) / 2 - e) }\n"
            "L1 <- c(0, 0, 0, 1, 1, 1); L2 <- c(1, 1, 1, 0, 0, 0); L3 <- c(0, 0, 1, 1, 2, 2); a <- c(ari(L1, L2), ari(L1, L3), ari(L2, L3))\n"
            "c(`ARI L1-L2` = a[1], `ARI L1-L3` = a[2], `mean ARI` = mean(a), `min ARI` = min(a))"),
        values=(
            Value("ARI L1-L2", "ARI, $L_1$ vs $L_2$", 1.0), Value("ARI L1-L3", "ARI, $L_1$ vs $L_3$", _ARI),
            Value("mean ARI", "Mean ARI", (1 + 2 * _ARI) / 3), Value("min ARI", "Minimum ARI", _ARI),
        ),
        note=("The app refits k-means for each seed; the example starts from the labelings so the "
              "agreement score can be followed step by step."),
    ),
)

_KW_H = 12 / 110 * (6 ** 2 / 3 + 15 ** 2 / 3 + 34 ** 2 / 4) - 33

CLUSTERING_OUTCOME = Entry(
    anchor="clustering-and-the-outcome",
    title="Clustering and the outcome: Cramér's V and eta-squared",
    group="eda",
    summary="Whether the clusters, built without the outcome, differ in it: chi-square with Cramér's V for a class outcome, Kruskal–Wallis with eta-squared for a numeric one.",
    surfaces=("Explore (EDA): clustering, against the target",),
    kind="custom",
    formula=(
        F(r"V = \sqrt{\frac{X^2_{\text{uncorrected}}}{n\,(\min(r, c) - 1)}}",
          "class outcome: $p$ from the chi-square test (Yates on a 2×2, as R's chisq.test); reading threshold 0.15"),
        F(r"\eta^2 = \frac{\sum_g n_g(\bar y_g - \bar y)^2}{\sum_i (y_i - \bar y)^2}",
          "numeric outcome: $p$ from Kruskal–Wallis; reading threshold 0.06"),
    ),
    implementation=(
        "The application's own code: `ml/clustering.py` `target_association` (SciPy "
        "`chi2_contingency`, `kruskal`) and `_cramers_v` (`chi2_contingency(correction=False)`)."),
    meaning=(
        "Testing clusters against the variables they were built from is circular and always "
        "'significant'. The outcome was held out, so this is the one non-circular check: do the "
        "clusters mean something for what you care about? By Cohen's benchmarks a $V$ of 0.3 is "
        "medium for a 2×2 table (with more categories a smaller $V$ is medium), and an "
        "$\\eta^2$ of 0.06 is medium and 0.14 large. The app's reading thresholds, 0.15 for $V$ "
        "and 0.06 for $\\eta^2$, are its own rules for where it starts calling the association "
        "meaningful."),
    verification=(
        "`tests/r/clustering_reference.R` (`chisq.test`, `kruskal.test`, $\\eta^2$ from `aov` sums of "
        "squares) and `tests/r/cramers_v_reference.R`; `tests/test_clustering_statistics_match_r.py` "
        "and `tests/test_cramers_v_uses_the_uncorrected_chi_square.py` pin them."),
    rows=(TableRow("target_association, _cramers_v (ml/clustering.py)", "custom (application code) using SciPy 1.18.0",
                   "R 4.6.0 chisq.test, kruskal.test, aov sums of squares, DescTools CramerV definition (tests/r/clustering_reference.R, tests/r/cramers_v_reference.R), pinned in tests/test_clustering_statistics_match_r.py; worked example agrees with R 4.6.0"),),
    r_scripts=("tests/r/clustering_reference.R", "tests/r/cramers_v_reference.R"),
    pytests=("tests/test_clustering_statistics_match_r.py", "tests/test_cramers_v_uses_the_uncorrected_chi_square.py"),
    conventions=(
        Convention("$\\eta^2$ is a mean-based effect beside a rank test",
                   "The $p$-value is Kruskal–Wallis (ranks); $\\eta^2$ is computed from means. They can "
                   "disagree when a few extreme values move the means. $\\varepsilon^2 = H/(n - 1)$ is the "
                   "rank-based alternative."),
    ),
    references=("Cramér H. Mathematical Methods of Statistics. 1946.", "Cohen J. Statistical Power Analysis for the Behavioral Sciences, 2nd ed. 1988."),
    example=Example(
        data=(T(("$i$", *(str(i) for i in range(1, 11))),
                ("Cluster (2)", *([1] * 5 + [2] * 5)), ("Event", 1, 1, 1, 1, 0, 0, 0, 0, 0, 1),
                ("Cluster (3)", *([1] * 3 + [2] * 3 + [3] * 4)), ("Level", *range(1, 11)),
                caption="Ten rows: a class outcome against two clusters, and a numeric outcome against three",
                align="l" + "r" * 10),),
        code=(
            "import numpy as np, pandas as pd\n"
            "from ml.clustering import target_association\n"
            "df = pd.DataFrame({'event': [1, 1, 1, 1, 0, 0, 0, 0, 0, 1], 'level': np.arange(1.0, 11.0)})\n"
            "c = target_association(df, np.repeat([0, 1], 5), np.arange(10), 'event', 'classification')\n"
            "r = target_association(df, np.array([0] * 3 + [1] * 3 + [2] * 4), np.arange(10), 'level', 'regression')\n"
            "result = {'chi-square p (Yates)': c['p_value'], \"Cramér's V\": c['effect'],\n"
            "          'Kruskal-Wallis p': r['p_value'], 'eta-squared': r['effect']}"),
        steps=(
            S("Cluster 1 has 4 events of 5, cluster 2 has 1 of 5; every expected count is 2.5", r"X^2 = 4\cdot\frac{1.5^2}{2.5} = 3.6"),
            S("Cramér's V", r"V = \sqrt{3.6/10} = 0.6"),
            S("With Yates' correction, on 1 df", r"X^2 = 4\cdot\frac{(1.5 - 0.5)^2}{2.5} = 1.6,\quad p = \operatorname{erfc}\sqrt{0.8} = 0.205903"),
            S("Numeric outcome: no ties, so ranks are the values; rank sums 6, 15, 34", r"H = \frac{12}{110}\left(\frac{6^2}{3} + \frac{15^2}{3} + \frac{34^2}{4}\right) - 33 = 8.018182"),
            S("On 2 df", r"p = e^{-H/2} = 0.018150"),
            S("Grand mean 5.5, cluster means 2, 5, 8.5", r"\eta^2 = \frac{3\cdot 12.25 + 3\cdot 0.25 + 4\cdot 9}{82.5} = \frac{73.5}{82.5} = 0.890909"),
        ),
        r_code=(
            "e <- c(1, 1, 1, 1, 0, 0, 0, 0, 0, 1); k <- rep(1:2, each = 5); t <- table(k, e); y <- 1:10; g <- factor(rep(1:3, c(3, 3, 4))); a <- anova(lm(y ~ g))\n"
            "c(`chi-square p (Yates)` = chisq.test(t)$p.value, `Cramér's V` = sqrt(chisq.test(t, correct = FALSE)$statistic[[1]] / 10), `Kruskal-Wallis p` = kruskal.test(y, g)$p.value, `eta-squared` = a[1, 2] / sum(a[, 2]))"),
        values=(
            Value("chi-square p (Yates)", "Chi-square $p$ (Yates)", math.erfc(math.sqrt(0.8))),
            Value("Cramér's V", "Cramér's $V$", math.sqrt(0.36)),
            Value("Kruskal-Wallis p", "Kruskal–Wallis $p$", math.exp(-_KW_H / 2)),
            Value("eta-squared", r"$\eta^2$", 73.5 / 82.5),
        ),
    ),
)

DATA_SUFFICIENCY = Entry(
    anchor="data-sufficiency",
    title="Data sufficiency rating",
    group="eda",
    summary="A five-level rating (abundant, adequate, limited, scarce, critical) from the number of rows with an outcome, with sentences on the predictor-to-row ratio and, for a class outcome, events per candidate parameter.",
    surfaces=("Explore (EDA): insights", "Preprocess", "Report Export"),
    kind="rule",
    formula=(
        F(r"\text{level from } n: \begin{cases}\text{critical} & n < 50\\ \text{scarce} & 50 \le n < 100\\ \text{limited} & 100 \le n < 500\\ \text{adequate} & 500 \le n < 5000\\ \text{abundant} & n \ge 5000\end{cases}",
          "$n$: rows with an outcome value in the analysis population"),
        F(r"p/n > 1 \Rightarrow \text{critical},\quad p/n > 0.5 \Rightarrow \text{scarce};\qquad \mathrm{EPV} = \frac{\text{minority-class rows}}{\text{candidate parameters}}:\ < 5 \Rightarrow \text{critical},\ < 10 \Rightarrow \text{scarce}",
          "the two further checks; how they are combined with the level from $n$ is described below"),
    ),
    implementation=(
        "`ml/dataset_profile.py` `assess_data_sufficiency(n, p, task_type, minority_class_size, "
        "n_parameters)`. $p$ counts predictor columns; the parameter count counts a 5-level factor "
        "as 4, and with no event or parameter count no EPV is given (`ml/sample_size.py` "
        "`events_per_parameter`).\n\n"
        "The rating is the least favorable of the three: a ratio or EPV check can lower the level "
        "from $n$ but never raise it. When one of them sets the rating, the narrative says which "
        "and names the level the row count alone would give, rather than calling the sample "
        "adequate for most models. A further sentence warns about neural networks when "
        "$n < 20p$. Readers of the rating: the EDA card and insights, Preprocess, TRIPOD+AI item "
        "10, and the sample-size sentence in the exports, which is listed under Strengths only "
        "for *abundant* or *adequate*."),
    meaning=(
        "This is a rule of thumb, not a sample-size calculation; Riley et al. (2020) give the "
        "calculation. A low rating names the check that set it, so read that sentence first: 18 "
        "candidate parameters for 30 events is too few events however many rows there are."),
    verification=(
        "R 4.6.0 applies the same thresholds, keeping the least favorable level, in the worked "
        "example; `tests/test_the_sufficiency_rating_keeps_the_least_favorable_level.py` holds the "
        "rule and its readers. "
        "`tests/test_paper_alignment.py` checks that Train & Compare calls it."),
    rows=(TableRow("assess_data_sufficiency (ml/dataset_profile.py); events_per_parameter (ml/sample_size.py)", "custom (application code)",
                   "R 4.6.0 findInterval() and the same combination rule (worked example agrees with R 4.6.0)"),),
    pytests=("tests/test_the_sufficiency_rating_keeps_the_least_favorable_level.py", "tests/test_paper_alignment.py"),
    conventions=(
        Convention("The bands are the app's",
                   "The row and ratio bands and the EPV cut points of 5 and 10 are the app's "
                   "reading rules. Events per variable is a superseded heuristic (Riley et al. "
                   "2020), and the app says so beside it."),
    ),
    references=("Riley RD, et al. Calculating the sample size required for developing a clinical prediction model. BMJ 2020;368:m441.",),
    example=Example(
        data=(T(("Case", "Rows $n$", "Predictors $p$", "Minority-class rows", "Candidate parameters"),
                (1, 120, 15, 30, 18), (2, "1,000", 600, "—", "—"), (3, "1,000", 10, 300, 10),
                caption="Cases 1 and 3 have a class outcome; case 2 a numeric one", align="lrrrr"),),
        code=(
            "from ml.dataset_profile import DataSufficiencyLevel, assess_data_sufficiency\n"
            "from ml.sample_size import events_per_parameter\n"
            "order = list(DataSufficiencyLevel)        # abundant 0, adequate 1, limited 2, scarce 3, critical 4\n"
            "one, _ = assess_data_sufficiency(120, 15, 'classification', minority_class_size=30, n_parameters=18)\n"
            "two, said = assess_data_sufficiency(1000, 600, 'regression')\n"
            "three, _ = assess_data_sufficiency(1000, 10, 'classification', minority_class_size=300, n_parameters=10)\n"
            "result = {'level 1': order.index(one), 'EPV 1': events_per_parameter(30, 18),\n"
            "          'level 2': order.index(two), 'p/n 2': 600 / 1000, 'level 3': order.index(three),\n"
            "          'case 2 says': said.split('. ')[0]}"),
        steps=(
            S("Case 1: 120 rows gives *limited*", r"100 \le 120 < 500 \Rightarrow \text{level } 2"),
            S("Its EPV is below 5, which means *critical*; the less favorable level is kept",
              r"\mathrm{EPV} = 30/18 = 1.666667 \Rightarrow \text{level } 4"),
            S("Case 2: 1,000 rows gives *adequate*, but the ratio is above 0.5, which means *scarce*",
              r"p/n = 600/1000 = 0.6 \Rightarrow \text{level } 1 \to 3"),
            S("Case 3: 1,000 rows, $p/n = 0.01$ and EPV $= 300/10 = 30$; nothing lowers it",
              r"\text{level } 1"),
        ),
        r_code=(
            "rate <- function(n, p, events = NA, params = NA) { l <- 4 - findInterval(n, c(50, 100, 500, 5000))\n"
            "  if (p / n > 1) l <- max(l, 4) else if (p / n > 0.5) l <- max(l, 3)                  # the least favorable\n"
            "  e <- events / params; if (!is.na(e)) { if (e < 5) l <- max(l, 4) else if (e < 10) l <- max(l, 3) }; l }\n"
            "c(`level 1` = rate(120, 15, 30, 18), `EPV 1` = 30 / 18, `level 2` = rate(1000, 600), `p/n 2` = 600 / 1000,\n"
            "  `level 3` = rate(1000, 10, 300, 10))"),
        values=(Value("level 1", "Case 1 level (0 abundant … 4 critical)", 4),
                Value("EPV 1", "Case 1 EPV", 30 / 18),
                Value("level 2", "Case 2 level", 3),
                Value("p/n 2", "Case 2 $p/n$", 0.6),
                Value("level 3", "Case 3 level", 1)),
    ),
)

ENTRIES = (HARD_LIMITS, PLAUSIBILITY_BAND, DATA_SUFFICIENCY, MISSINGNESS_SCREEN, MUTUAL_INFORMATION, LEVERAGE_COOK, VIF,
           RESIDUAL_NORMALITY, CLUSTERING_STABILITY, CLUSTERING_OUTCOME)
