"""Technical FAQ: the checks on Upload & Audit and Explore (EDA)."""
from __future__ import annotations

import math
from fractions import Fraction
from statistics import NormalDist

from ml.technical_faq.model import Convention, Entry, Example, TableRow, Value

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
        "A value x in a column read as variable v (unit u) is flagged when x < floor_v or x > ceiling_v,\n"
        "after converting x to the limit's unit. When the column's unit is unclear, x is flagged only\n"
        "when it is outside the limits in every unit the column could be in."),
    implementation=(
        "The application's own code: `ml/hard_limits.py` `read_hard_limits` reads every numeric "
        "column against the bundle in `ml/physiology_reference.py` (`floor`, `ceiling`, and "
        "their `floor_source` / `ceiling_source`); `utils/hard_limit_card.py` renders the card "
        "and the source list below."),
    meaning=(
        "A fasting glucose of 5 mg/dL is not a rare patient; it is almost certainly 5 mmol/L "
        "typed into a mg/dL column, or a typo. Flagging is advisory: nothing changes until "
        "Preprocess is asked to set those values to missing or drop their rows."),
    verification=(
        "`tests/test_every_hard_limit_names_its_source.py` holds each limit to its cited source; "
        "`tests/test_impossible_values_are_flagged_at_upload.py` and "
        "`tests/test_the_hard_limits_card_is_brief.py` hold the flagging and the card."),
    rows=(TableRow("read_hard_limits (ml/hard_limits.py); floor/ceiling bundle (ml/physiology_reference.py)",
                   "custom (reference data with cited sources)",
                   "each limit checked against its source document (tests/test_every_hard_limit_names_its_source.py); flagging rule tests/test_impossible_values_are_flagged_at_upload.py; worked example hand = live = R"),),
    pytests=("tests/test_every_hard_limit_names_its_source.py", "tests/test_impossible_values_are_flagged_at_upload.py"),
    example=Example(
        data="A column named glucose with values (90, 5, 110, 2000, 130, 95, 102, 88), read as mg/dL.",
        code=(
            "import pandas as pd\n"
            "from ml.hard_limits import read_hard_limits\n"
            "(r,) = read_hard_limits(pd.DataFrame({'glucose': [90, 5, 110, 2000, 130, 95, 102, 88]}))\n"
            "result = {'floor': r.floor, 'ceiling': r.ceiling, 'n_outside': r.n_outside,\n"
            "          'n_present': r.n_present, 'read as': r.inferred_unit}"),
        hand=(
            "1. Glucose's limits are **10** mg/dL (floor) and **1456** mg/dL (ceiling, the assay's "
            "highest reportable result).\n"
            "2. 5 < 10 and 2000 > 1456: **2** of **8** values are flagged."),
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
        "Weighted percentile:  F(x) = Σ_{x_i ≤ x} w_i / Σ w_i;  p-th percentile = smallest x with F(x) ≥ p\n"
        "  (w_i = the NHANES exam, fasting or dietary weight / 9 cycles; equal weights give R's quantile type 1)\n"
        "Band = [p01, p99], each rounded outward to 2 decimals\n"
        "Out-rate = share of a column's values strictly below p01 or above p99 (in the band's unit)\n"
        "Flag when out-rate > preset share: Sensitive 3%, Standard 5% (default), Lenient 10%"),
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
                   "bundle held to the build output and the percentile definition to R quantile(type = 1) (tests/test_the_improbability_band_is_nhanes_percentiles.py); worked example hand = live = R"),
          TableRow("plausibility_check (ml/eda_actions.py); PLAUSIBILITY_PRESETS, plausibility_band_exceeded (ml/physiology_reference.py)",
                   "rule (application code)", "tests/test_the_plausibility_cutoff_has_presets.py; worked example hand = live = R")),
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
        data=("Five values (60, 70, 80, 90, 100) with survey weights (0.5, 29.5, 40, 29.5, 0.5). Then a "
              "column of 25 glucose values of which 1 falls outside its band (an out-rate of 4%)."),
        code=(
            "from ml.physiology_reference import plausibility_band_exceeded\n"
            "from scripts.build_nhanes_bands import weighted_percentile\n"
            "x, w = [60, 70, 80, 90, 100], [0.5, 29.5, 40, 29.5, 0.5]\n"
            "out_rate = 1 / 25\n"
            "result = {'p01': weighted_percentile(x, w, 0.01), 'p99': weighted_percentile(x, w, 0.99),\n"
            "          'flag_sensitive': float(plausibility_band_exceeded(out_rate, 'Sensitive')),\n"
            "          'flag_standard': float(plausibility_band_exceeded(out_rate, 'Standard')),\n"
            "          'flag_lenient': float(plausibility_band_exceeded(out_rate, 'Lenient'))}"),
        hand=(
            "1. Total weight 100. Cumulative shares in sorted order: 0.005, 0.30, 0.70, 0.995, 1.\n"
            "2. p01: the first value whose share reaches 0.01 is **70** (60 reaches only 0.005). "
            "p99: the first to reach 0.99 is **90**.\n"
            "3. An out-rate of 4% is above Sensitive's 3% (flagged, **1**) and not above Standard's "
            "5% or Lenient's 10% (not flagged, **0**)."),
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

MISSINGNESS_SCREEN = Entry(
    anchor="missingness-screen",
    title="The missingness screen and its Benjamini–Hochberg q-values",
    group="eda",
    summary="For each column with enough missing and present rows, a test of whether the outcome differs between the rows where it is missing and where it is present, with q-values that correct for testing up to 15 columns.",
    surfaces=("Explore (EDA): informative missingness",),
    kind="custom",
    formula=(
        "Columns with ≥ 20 missing and ≥ 20 present rows; at most 15, most-missing first.\n"
        "Class outcome: 2×2 table (missing/present × class) → Fisher's exact test; larger tables → chi-square.\n"
        "  Effect: largest |share of class k among missing rows − share among present rows|\n"
        "Numeric outcome: Welch's t-test if the whole outcome passes Shapiro–Wilk (p ≥ 0.05), else the\n"
        "  Wilcoxon rank-sum test.  Effect: mean difference, and difference / SD(outcome) (n − 1)\n"
        "Benjamini–Hochberg over the m tests: sort p ascending, q_(i) = min_{j ≥ i} min(1, p_(j) · m / j)"),
    implementation=(
        "The application's own code: `ml/eda_actions.py` `missingness_target_association(df, "
        "target, task_type, max_cols=15, min_group_n=20)`, using `ml/stats_tests.py` "
        "`categorical_association_test` (SciPy `fisher_exact` / `chi2_contingency`) and "
        "`two_sample_location_test`. The Benjamini–Hochberg step is written out in NumPy "
        "(step-up with a cumulative minimum from the largest p down)."),
    meaning=(
        "A column whose missingness goes with the outcome is not missing at random: being "
        "missing is itself informative (a test ordered only when a clinician was worried). "
        "Filling it with the median hides that; a missing-indicator column keeps it. The q-value "
        "is the false discovery rate at which the column would be called associated; with 15 "
        "columns tested at p < 0.05, one false hit is expected about half the time without it."),
    verification=(
        "`tests/r/missingness_screen_reference.R` reruns the tests with `fisher.test`, "
        "`chisq.test` and `t.test`, and the q-values with `p.adjust(p, 'BH')`, including tied "
        "p-values; `tests/test_eda_diagnostics_match_r.py` pins them (largest difference "
        "3.3e-16). The Wilcoxon path is the rank-sum test checked in its own entry."),
    rows=(TableRow("missingness_target_association with hand-written Benjamini-Hochberg (ml/eda_actions.py)",
                   "custom (application code) using SciPy 1.18.0 tests",
                   "R 4.6.0 fisher.test/chisq.test/t.test and p.adjust('BH') (tests/r/missingness_screen_reference.R), pinned in tests/test_eda_diagnostics_match_r.py; worked example hand = live = R"),),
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
        data=("Twelve rows; the outcome is 1 in rows 1–6 and 0 in rows 7–12. Column A is missing in "
              "rows 1–4; column B in rows 5–8; column C in rows 1–3 and 7."),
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
        hand=(
            "1. Each column is missing in 4 of 12 rows, 6 of which are events. Under no association the "
            "number of events among the 4 missing rows is hypergeometric: C(6, a)·C(6, 4 − a)/495 = "
            "15, 120, 225, 120, 15 (/495) for a = 0…4.\n"
            "2. Fisher's two-sided p adds every table no more likely than the one observed. A has 4 "
            "events missing: p = (15 + 15)/495 = **0.060606**. B has 2: every table counts, p = **1**. "
            "C has 3: p = (15 + 120 + 120 + 15)/495 = **0.545455**.\n"
            "3. Class-rate gaps: A, events are 4/4 of the missing rows against 2/8 of the present ones: "
            "**0.75**. B: 2/4 against 4/8: **0**. C: 3/4 against 3/8: **0.375**.\n"
            "4. Benjamini–Hochberg with m = 3, p sorted 0.060606 (A), 0.545455 (C), 1 (B): "
            "q_B = 1 · 3/3 = **1**; q_C = min(0.545455 · 3/2, 1) = **0.818182**; "
            "q_A = min(0.060606 · 3, 0.818182) = **0.181818**. None is below 0.05: **0** columns."),
        r_code=(
            "y <- rep(1:0, each = 6); miss <- list(A = 1:4, B = 5:8, C = c(1:3, 7))\n"
            "p <- sapply(miss, function(i) fisher.test(table(seq_along(y) %in% i, y))$p.value); q <- p.adjust(p, 'BH')\n"
            "gap <- sapply(miss, function(i) abs(mean(y[i]) - mean(y[-i])))\n"
            "c(`p A` = p[['A']], `q A` = q[['A']], `gap A` = gap[['A']], `p B` = p[['B']], `q B` = q[['B']], `gap B` = gap[['B']], `p C` = p[['C']], `q C` = q[['C']], `gap C` = gap[['C']], n_significant = sum(q < 0.05))"),
        values=(
            Value("p A", "A: Fisher p", _P_A), Value("q A", "A: q-value", _Q_A), Value("gap A", "A: class-rate gap", 0.75),
            Value("p B", "B: Fisher p", _P_B), Value("q B", "B: q-value", _P_B), Value("gap B", "B: class-rate gap", 0.0),
            Value("p C", "C: Fisher p", _P_C), Value("q C", "C: q-value", _Q_C), Value("gap C", "C: class-rate gap", 0.375),
            Value("n_significant", "Columns with q < 0.05", 0),
        ),
        note="The app requires 20 missing and 20 present rows; the example lowers that to 4 (min_group_n=4) so twelve rows suffice.",
    ),
)

_MI_X = (1.0, 2.3, 3.1, 4.7, 5.2, 6.9, 7.4, 9.8, 5.9, 8.3, 8.8, 10.6, 11.5, 12.1, 13.7, 15.2)
_MI_M = (3, 3, 3, 4, 4, 6, 6, 10, 10, 6, 6, 4, 4, 3, 3, 3)
_MI = _h(16) + _h(3) - _h(8) - math.fsum(_h(m) for m in _MI_M) / 16

MUTUAL_INFORMATION = Entry(
    anchor="mutual-information",
    title="Mutual information",
    group="eda",
    summary="How much knowing a predictor's value reduces uncertainty about the outcome, in nats, estimated from nearest neighbors; 0 means no association of any shape.",
    surfaces=("Explore (EDA): dose-response, linearity and interaction screens",),
    kind="library",
    formula=(
        "Class outcome (Ross 2014): for each row i, d_i = distance to its k-th nearest row of the same class (k = 3),\n"
        "  m_i = rows of any class closer than d_i, counting row i itself.\n"
        "  MI = ψ(n) + ψ(k) − mean ψ(N_class(i)) − mean ψ(m_i),  ψ = digamma; negative estimates set to 0\n"
        "Numeric outcome: the Kraskov–Stögbauer–Grassberger estimator (mutual_info_regression), k = 3"),
    implementation=(
        "`sklearn.feature_selection.mutual_info_classif(X, y, random_state=42)` (defaults "
        "`n_neighbors=3`, continuous features) in `ml/eda_actions.py` "
        "`_mutual_information_ranking`, one predictor at a time on its complete cases, at most "
        "1,000 rows (sampled with seed 42); `mutual_info_regression` for the interaction screen "
        "in `pages/02_EDA.py`. scikit-learn scales each feature by its SD and adds noise of "
        "about 1e−10 to break ties."),
    meaning=(
        "Unlike a correlation, mutual information catches U-shaped and threshold relationships. "
        "It has no fixed upper bound for a continuous predictor and no p-value here, so read it "
        "as a ranking: which predictors carry the most information about the outcome. With few "
        "rows it is noisy."),
    verification=(
        "A library call, checked against scikit-learn's documentation and Ross (2014); "
        "`tests/test_mutual_information_says_when_it_falls_back.py` holds the complete-case "
        "handling. The worked example reproduces the estimate by hand and in base R."),
    rows=(TableRow("sklearn.feature_selection.mutual_info_classif / mutual_info_regression (n_neighbors=3, random_state=42)", "scikit-learn 1.9.0",
                   "documentation check against Ross (2014); tests/test_mutual_information_says_when_it_falls_back.py; worked example hand = live = R"),),
    pytests=("tests/test_mutual_information_says_when_it_falls_back.py",),
    conventions=(
        Convention("Small classes make scikit-learn's estimate depend on rounding",
                   "Whether the k-th neighbor itself is counted in m_i depends on floating-point "
                   "rounding when a class has fewer than 8 rows (scikit-learn then measures "
                   "distances one way to find d_i and another way to count m_i), and the tie-"
                   "breaking noise changes it from seed to seed. For a six-row class the estimate "
                   "can move by a third between seeds. The example uses classes of 8 rows, where "
                   "both steps measure distance the same way and the estimate is stable."),
        Convention("Nats versus bits",
                   "scikit-learn reports nats (natural log). Divide by ln 2 = 0.693 for bits."),
    ),
    references=("Ross BC. Mutual information between discrete and continuous data sets. PLoS ONE 2014;9:e87357.",
                "Kraskov A, Stögbauer H, Grassberger P. Estimating mutual information. 2004."),
    example=Example(
        data=("Sixteen rows. Class 0: x = (1.0, 2.3, 3.1, 4.7, 5.2, 6.9, 7.4, 9.8). Class 1: "
              "x = (5.9, 8.3, 8.8, 10.6, 11.5, 12.1, 13.7, 15.2)."),
        code=(
            "import numpy as np\n"
            "from sklearn.feature_selection import mutual_info_classif\n"
            "x = np.array([1.0, 2.3, 3.1, 4.7, 5.2, 6.9, 7.4, 9.8, 5.9, 8.3, 8.8, 10.6, 11.5, 12.1, 13.7, 15.2])\n"
            "y = np.repeat([0, 1], 8)\n"
            "result = {'MI (nats)': mutual_info_classif(x.reshape(-1, 1), y, random_state=42)[0]}"),
        hand=(
            "1. For each row, d = distance to its 3rd-nearest row of the same class, and m = rows of "
            "either class closer than d, counting itself. Class 0: 1.0 (d 3.7, m 3); 2.3 (2.4, 3); "
            "3.1 (2.1, 3); 4.7 (2.2, 4); 5.2 (2.1, 4); 6.9 (2.2, 6); 7.4 (2.4, 6); 9.8 (4.6, 10). "
            "Class 1: 5.9 (4.7, 10); 8.3 (2.4, 6); 8.8 (2.7, 6); 10.6 (1.8, 4); 11.5 (2.2, 4); "
            "12.1 (1.6, 3); 13.7 (2.2, 3); 15.2 (3.7, 3).\n"
            "2. With ψ(n) = H_{n−1} − γ (H the harmonic numbers), γ cancels: MI = H₁₅ + H₂ − H₇ − "
            "mean H_{m−1}.\n"
            "3. H₁₅ = 3.318229, H₂ = 1.5, H₇ = 2.592857. The m values are 3 (six rows), 4 (four), "
            "6 (four) and 10 (two): mean H_{m−1} = (6·1.5 + 4·1.833333 + 4·2.283333 + 2·2.828968)/16 "
            "= 1.945288.\n"
            "4. MI = 3.318229 + 1.5 − 2.592857 − 1.945288 = **0.280084** nats."),
        r_code=(
            "x <- c(1.0, 2.3, 3.1, 4.7, 5.2, 6.9, 7.4, 9.8, 5.9, 8.3, 8.8, 10.6, 11.5, 12.1, 13.7, 15.2); y <- rep(0:1, each = 8); n <- 16\n"
            "m <- sapply(1:n, function(i) { d <- sort(abs(x[i] - x[y == y[i] & seq_len(n) != i]))[3]; sum(abs(x[i] - x) < d) })\n"
            "c(`MI (nats)` = digamma(n) + digamma(3) - digamma(8) - mean(digamma(m)))"),
        values=(Value("MI (nats)", "Mutual information (nats)", _MI),),
    ),
)

# x = (0, 1, …, 8, 14), y = 2 + 0.5x + e with e orthogonal to (1, x).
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
        "X = [1, predictors] (n × k, missing values filled with the column median), H = X(XᵀX)⁻¹Xᵀ\n"
        "leverage h_i = H_ii;  high when h_i > 2k/n (counted only while 2k/n < 1)\n"
        "s² = Σ e_i² / (n − k);  Cook's D_i = e_i² h_i / (k s² (1 − h_i)²);  counted when D_i > 1"),
    implementation=(
        "The application's own code: `ml/eda_actions.py` `influence_diagnostics` (OLS by "
        "`sklearn.linear_model.LinearRegression`, H by `numpy.linalg.solve`). Refused when there "
        "are more than n − 2 predictors (`ml/regime.py` `ols_diagnostic_availability`), because "
        "the fit is then exact and every statistic is meaningless."),
    meaning=(
        "A high-leverage row has an unusual combination of predictor values (a 25-year-old with "
        "a BMI of 60); it can pull the fit toward itself. Cook's distance combines leverage with "
        "the size of the row's residual: a row with D above 1 changes the fitted coefficients "
        "substantially on its own and deserves a look for an entry error."),
    verification=(
        "`tests/r/influence_reference.R` compares the leverages with `hatvalues(lm)` and the "
        "Cook's distances with `cooks.distance(lm)`; `tests/test_eda_diagnostics_match_r.py` and "
        "`tests/test_cooks_distance_matches_r.py` pin them; `tests/test_the_leverage_rule_says_k.py` "
        "holds the 2k/n rule."),
    rows=(TableRow("influence_diagnostics (ml/eda_actions.py)", "custom (application code) using scikit-learn and NumPy",
                   "R 4.6.0 hatvalues(lm), cooks.distance(lm) (tests/r/influence_reference.R, tests/r/leverage_rule_reference.R), pinned in tests/test_eda_diagnostics_match_r.py, tests/test_cooks_distance_matches_r.py; worked example hand = live = R"),),
    r_scripts=("tests/r/influence_reference.R", "tests/r/leverage_rule_reference.R"),
    pytests=("tests/test_eda_diagnostics_match_r.py", "tests/test_cooks_distance_matches_r.py", "tests/test_the_leverage_rule_says_k.py"),
    conventions=(
        Convention("Cook's distance uses s² on n − k degrees of freedom",
                   "As R's `cooks.distance`. Dividing SSE by n instead inflates D by n/(n − k)."),
        Convention("D > 1 here, median of F on Train & Compare",
                   "The EDA screen counts D > 1, a common rule; the validity check on Train & "
                   "Compare uses Cook's own cut, the median of F(k, n − k)."),
    ),
    references=("Cook RD. Technometrics 1977;19:15-18.",
                "Belsley DA, Kuh E, Welsch RE. Regression Diagnostics. 1980 (the 2k/n rule)."),
    example=Example(
        data=("Ten rows: x = (0, 1, 2, 3, 4, 5, 6, 7, 8, 14) and y = (3, 1.5, 3, 3.5, 4, 4.5, 5, 4.5, 7, 9), "
              "built as y = 2 + 0.5x plus residuals (1, −1, 0, 0, 0, 0, 0, −1, 1, 0)."),
        code=(
            "from types import SimpleNamespace\n"
            "import pandas as pd\n"
            "from ml.eda_actions import influence_diagnostics\n"
            "df = pd.DataFrame({'x': [0, 1, 2, 3, 4, 5, 6, 7, 8, 14],\n"
            "                   'y': [3, 1.5, 3, 3.5, 4, 4.5, 5, 4.5, 7, 9]})\n"
            "signals = SimpleNamespace(task_type_final='regression', numeric_cols=['x', 'y'])\n"
            "result = dict(influence_diagnostics(df, 'y', ['x'], signals, {})['stats'])"),
        hand=(
            "1. x̄ = 5 and Σ(x − 5)² = 150. The residuals sum to 0 and are uncorrelated with x, so "
            "the fit is exactly ŷ = 2 + 0.5x and the residuals are the e above.\n"
            "2. Leverage in simple regression: h = 1/n + (x − x̄)²/150. The largest is at x = 14: "
            "0.1 + 81/150 = **0.64**. The cut is 2k/n = 2·2/10 = **0.4**; only x = 14 exceeds it "
            "(x = 0 has 0.267): **1** row.\n"
            "3. s² = (1 + 1 + 1 + 1)/(10 − 2) = 0.5. The x = 14 row has residual 0, so D = 0. At x = 0: "
            "h = 0.1 + 25/150 = 4/15, D = 1·(4/15)/(2·0.5·(11/15)²) = 60/121 = **0.495868**, the "
            "largest (x = 1 gives 0.328, x = 8 0.227, x = 7 0.166). No D exceeds 1: **0** rows."),
        r_code=(
            "x <- c(0:8, 14); y <- c(3, 1.5, 3, 3.5, 4, 4.5, 5, 4.5, 7, 9); f <- lm(y ~ x); h <- hatvalues(f); D <- cooks.distance(f)\n"
            "c(max_leverage = max(h), max_cooks = max(D), leverage_threshold = 2 * 2 / 10, n_high_leverage = sum(h > 0.4), n_high_cooks = sum(D > 1))"),
        values=(
            Value("max_leverage", "Largest leverage", _H_MAX),
            Value("max_cooks", "Largest Cook's distance", float(_COOK_MAX)),
            Value("leverage_threshold", "High-leverage cut 2k/n", 0.4),
            Value("n_high_leverage", "Rows above 2k/n", 1),
            Value("n_high_cooks", "Rows with D > 1", 0),
        ),
    ),
)

VIF = Entry(
    anchor="variance-inflation-factor",
    title="Variance inflation factor (VIF)",
    group="eda",
    summary="For each numeric predictor, 1/(1 − R²) from regressing it on the other predictors: how much collinearity inflates the variance of its coefficient. The flag threshold scales with the number of predictors per row.",
    surfaces=("Explore (EDA): multicollinearity",),
    kind="custom",
    formula=(
        "VIF_j = 1 / (1 − R_j²),  R_j² from OLS of predictor j on the other predictors (with intercept),\n"
        "  missing values filled with the column median first\n"
        "VIF if uncorrelated (null baseline) = (n − 1)/(n − p);  flag when VIF_j > 10 × baseline;\n"
        "  refused when p > n/2"),
    implementation=(
        "The application's own code: `ml/eda_actions.py` `multicollinearity_vif` "
        "(`LinearRegression`, `r2_score`), gated and scaled by `ml/regime.py` "
        "`vif_availability`. An exact fit is reported as infinity, never as a large finite "
        "number."),
    meaning=(
        "A VIF of 5 means the coefficient's variance is five times what it would be with "
        "uncorrelated predictors, so its confidence interval is √5 = 2.2 times wider. Waist "
        "circumference and BMI together often give VIFs above 5. VIF matters for interpreting "
        "coefficients, much less for prediction. With many predictors per row even independent "
        "predictors have VIFs above 1, which is why the threshold is scaled."),
    verification=(
        "`tests/r/vif_reference.R` computes 1/(1 − R²) after median filling and `diag(solve(cor(X)))`, "
        "the `car::vif` definition, in base R; `tests/test_eda_diagnostics_match_r.py` pins them "
        "(largest difference 7.1e-15)."),
    rows=(TableRow("multicollinearity_vif (ml/eda_actions.py); vif_availability (ml/regime.py)", "custom (application code) using scikit-learn",
                   "R 4.6.0 1/(1 - R^2) via lm and diag(solve(cor(X))), the car::vif definition (tests/r/vif_reference.R), pinned in tests/test_eda_diagnostics_match_r.py; worked example hand = live = R"),),
    r_scripts=("tests/r/vif_reference.R",),
    pytests=("tests/test_eda_diagnostics_match_r.py", "tests/test_a_refused_diagnostic_does_not_read_as_a_result.py"),
    conventions=(
        Convention("A fixed 10 versus a scaled threshold",
                   "'VIF > 10' is a common fixed rule. On independent predictors the expected VIF "
                   "is (n − 1)/(n − p), so at p/n = 0.4 a fixed 10 flags many predictors with no "
                   "collinearity at all. The app flags at 10 times that baseline and prints the "
                   "baseline beside every VIF."),
    ),
    references=("Fox J, Monette G. Generalized collinearity diagnostics. JASA 1992;87:178-183.",),
    example=Example(
        data="Five rows of two predictors: x1 = (1, 2, 3, 4, 5), x2 = (2, 1, 4, 3, 6).",
        code=(
            "from types import SimpleNamespace\n"
            "import pandas as pd\n"
            "from ml.eda_actions import multicollinearity_vif\n"
            "df = pd.DataFrame({'x1': [1, 2, 3, 4, 5], 'x2': [2, 1, 4, 3, 6]})\n"
            "s = multicollinearity_vif(df, None, ['x1', 'x2'], SimpleNamespace(numeric_cols=['x1', 'x2']), {})['stats']\n"
            "vif = dict(s['vif'])\n"
            "result = {'VIF x1': vif['x1'], 'VIF x2': vif['x2'], 'baseline': s['vif_null_baseline'],\n"
            "          'flag threshold': s['vif_flag_threshold']}"),
        hand=(
            "1. With two predictors, R² of one on the other is their squared correlation. Deviations: "
            "x1 − 3 = (−2, −1, 0, 1, 2); x2 − 3.2 = (−1.2, −2.2, 0.8, −0.2, 2.8). Σ products = 10, "
            "Σ(x1 − 3)² = 10, Σ(x2 − 3.2)² = 14.8, so r² = 100/148.\n"
            "2. VIF = 1/(1 − 100/148) = 148/48 = **3.083333** for both.\n"
            "3. Baseline (n − 1)/(n − p) = 4/3 = **1.333333**; flag above 10 × 4/3 = **13.333333**."),
        r_code=(
            "x1 <- c(1, 2, 3, 4, 5); x2 <- c(2, 1, 4, 3, 6); v <- diag(solve(cor(cbind(x1, x2))))\n"
            "c(`VIF x1` = v[[1]], `VIF x2` = v[[2]], baseline = 4 / 3, `flag threshold` = 40 / 3)"),
        values=(
            Value("VIF x1", "VIF of x1", 148 / 48), Value("VIF x2", "VIF of x2", 148 / 48),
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
        "Residuals e of OLS of y on the numeric predictors (median-filled), first 5,000 rows\n"
        "Shapiro–Wilk W = (Σ a_i e_(i))² / Σ (e_i − ē)²,  a_i from Royston's approximation\n"
        "p-value from Royston's normalizing transformation (see Shapiro–Wilk)"),
    implementation=(
        "The application's own code around a library test: `ml/eda_actions.py` "
        "`normality_residuals` fits `LinearRegression`, then calls `scipy.stats.shapiro` on the "
        "residuals (`scipy.stats.probplot` draws the Q–Q plot). Same refusal gate as the "
        "influence screen."),
    meaning=(
        "Normal residuals matter for the confidence intervals and p-values of a linear model's "
        "coefficients, not for prediction accuracy. With thousands of rows the test rejects for "
        "trivial departures; read the Q–Q plot: points bending away at the ends mean heavy tails "
        "or skew."),
    verification=(
        "`tests/r/residual_normality_reference.R` runs `shapiro.test(residuals(lm(...)))` after the "
        "same median filling; `tests/test_eda_diagnostics_match_r.py` pins W and p (largest "
        "difference 2.7e-19). Both use Royston's algorithm AS R94."),
    rows=(TableRow("normality_residuals (ml/eda_actions.py) with scipy.stats.shapiro", "custom (application code) using SciPy 1.18.0",
                   "R 4.6.0 shapiro.test(residuals(lm())) (tests/r/residual_normality_reference.R), pinned in tests/test_eda_diagnostics_match_r.py; worked example hand = live = R"),),
    r_scripts=("tests/r/residual_normality_reference.R",),
    pytests=("tests/test_eda_diagnostics_match_r.py",),
    conventions=(
        Convention("First 5,000 rows here, a random 5,000 on Hypothesis Testing",
                   "Shapiro–Wilk is defined up to n = 5,000. This screen takes the first 5,000 "
                   "residuals; the Hypothesis Testing page draws 5,000 at random (seed 42). Above "
                   "5,000 rows the two can differ."),
    ),
    references=("Royston P. Remark AS R94: a remark on algorithm AS 181. Applied Statistics 1995;44:547-551.",),
    example=Example(
        data="The ten rows of the leverage example; the OLS residuals are (1, −1, 0, 0, 0, 0, 0, −1, 1, 0).",
        code=(
            "from types import SimpleNamespace\n"
            "import pandas as pd\n"
            "from ml.eda_actions import normality_residuals\n"
            "df = pd.DataFrame({'x': [0, 1, 2, 3, 4, 5, 6, 7, 8, 14],\n"
            "                   'y': [3, 1.5, 3, 3.5, 4, 4.5, 5, 4.5, 7, 9]})\n"
            "s = normality_residuals(df, 'y', ['x'], SimpleNamespace(task_type_final='regression', numeric_cols=['x', 'y']), {})['stats']\n"
            "result = {'W': float(s['shapiro_stat']), 'p': float(s['shapiro_p'])}"),
        hand=(
            "1. Sorted residuals: (−1, −1, 0, 0, 0, 0, 0, 0, 1, 1); Σ(e − ē)² = 4.\n"
            "2. Royston's coefficients for n = 10: m_i = Φ⁻¹((i − 0.375)/10.25), so m₁₀ = 1.546635 and "
            "m₉ = 1.000491, Σm² = 7.957279; with u = 1/√10, a₁₀ = 0.573715 and a₉ = 0.328970 from "
            "his polynomials (a₁ = −a₁₀, a₂ = −a₉).\n"
            "3. Σ a_i e_(i) = 0.573715 + 0.328970 + 0.328970 + 0.573715 = 1.805370, so "
            "W = 1.805370²/4 = **0.814840**.\n"
            "4. For n ≤ 11: γ = −2.273 + 0.459·10 = 2.317, w = −ln(γ − ln(1 − W)) = −1.387177; mean "
            "−1.6198 and SD 0.115441 (Royston's polynomials in n); z = 2.015087, p = 1 − Φ(z) = **0.021948**."),
        r_code=(
            "x <- c(0:8, 14); y <- c(3, 1.5, 3, 3.5, 4, 4.5, 5, 4.5, 7, 9); s <- shapiro.test(residuals(lm(y ~ x)))\n"
            "c(W = unname(s$statistic), p = s$p.value)"),
        values=(Value("W", "Shapiro–Wilk W", _W10), Value("p", "p-value", _P10)),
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
        "Adjusted Rand index between labelings A and B (contingency counts n_ij, row sums a_i, column sums b_j):\n"
        "  ARI = (Σ C(n_ij, 2) − E) / (½[Σ C(a_i, 2) + Σ C(b_j, 2)] − E),  E = Σ C(a_i, 2) Σ C(b_j, 2) / C(n, 2)\n"
        "Stability: mean and minimum ARI over all pairs of 10 fits (seeds 42…51);\n"
        "  stable ≥ 0.75, suggestive ≥ 0.50, else unstable\n"
        "Shuffled baseline: each variable shuffled on its own, 8 times; p = (1 + #{null silhouette ≥ observed}) / (1 + 8)"),
    implementation=(
        "The application's own code: `ml/clustering.py` `seed_stability` (refits "
        "`sklearn.cluster.KMeans` with `n_init=10` and seeds 42…51, scores pairs with "
        "`sklearn.metrics.adjusted_rand_score`) and `sweep_k` (silhouette by "
        "`sklearn.metrics.silhouette_score` on at most 4,000 rows; the shuffled-data baseline)."),
    meaning=(
        "A fixed seed makes a clustering reproducible; it does not make it stable. If ten random "
        "starts disagree (mean ARI below 0.5), the clusters are an artifact of the starting "
        "point. The shuffled baseline asks whether there is any cluster structure at all: with "
        "8 shuffles the smallest possible p is 1/9 = 0.11, so it can only fail to reject; the "
        "app recommends a k only when the silhouette beats the baseline by at least 0.05 and by "
        "more than twice the baseline's SD."),
    verification=(
        "`tests/r/clustering_reference.R` computes ARI from `table()` and `choose()` (the "
        "`mclust::adjustedRandIndex` definition) and the permutation p in base R; "
        "`tests/test_clustering_statistics_match_r.py` pins them (largest difference 1.8e-17)."),
    rows=(TableRow("seed_stability, sweep_k (ml/clustering.py); adjusted_rand_score, silhouette_score, KMeans", "custom (application code) using scikit-learn 1.9.0",
                   "R 4.6.0 ARI from table()/choose() (mclust definition) and (1 + b)/(1 + m) (tests/r/clustering_reference.R), pinned in tests/test_clustering_statistics_match_r.py; worked example hand = live = R"),),
    r_scripts=("tests/r/clustering_reference.R",),
    pytests=("tests/test_clustering_statistics_match_r.py", "tests/test_clustering.py"),
    conventions=(
        Convention("Verdict cut points are the app's",
                   "0.75 and 0.50 are reading rules for the mean ARI, not published standards."),
    ),
    references=("Hubert L, Arabie P. Comparing partitions. J Classification 1985;2:193-218.",
                "Rousseeuw PJ. Silhouettes. J Comput Appl Math 1987;20:53-65."),
    example=Example(
        data=("Three labelings of six rows, as three seeds might give: L1 = (0, 0, 0, 1, 1, 1), "
              "L2 = (1, 1, 1, 0, 0, 0), L3 = (0, 0, 1, 1, 2, 2)."),
        code=(
            "import numpy as np\n"
            "from sklearn.metrics import adjusted_rand_score\n"
            "L = [np.array([0, 0, 0, 1, 1, 1]), np.array([1, 1, 1, 0, 0, 0]), np.array([0, 0, 1, 1, 2, 2])]\n"
            "ari = [adjusted_rand_score(L[i], L[j]) for i in range(3) for j in range(i + 1, 3)]\n"
            "result = {'ARI L1-L2': ari[0], 'ARI L1-L3': ari[1], 'mean ARI': float(np.mean(ari)),\n"
            "          'min ARI': float(np.min(ari))}"),
        hand=(
            "1. L1 and L2 are the same split with the names swapped: ARI = **1**.\n"
            "2. L1 against L3: counts n_ij = 2, 1 (L1's first cluster) and 1, 2 (its second). "
            "Σ C(n_ij, 2) = 1 + 0 + 0 + 1 = 2. Row sums (3, 3): Σ C = 6. Column sums (2, 2, 2): Σ C = 3. "
            "C(6, 2) = 15, so E = 6·3/15 = 1.2, and the maximum is (6 + 3)/2 = 4.5. "
            "ARI = (2 − 1.2)/(4.5 − 1.2) = **0.242424**. L2 against L3 is the same.\n"
            "3. Mean of (1, 0.242424, 0.242424) = **0.494949**, below 0.50: unstable. "
            "Minimum **0.242424**."),
        r_code=(
            "ari <- function(a, b) { t <- table(a, b); s <- sum(choose(t, 2)); sa <- sum(choose(rowSums(t), 2)); sb <- sum(choose(colSums(t), 2)); e <- sa * sb / choose(length(a), 2); (s - e) / ((sa + sb) / 2 - e) }\n"
            "L1 <- c(0, 0, 0, 1, 1, 1); L2 <- c(1, 1, 1, 0, 0, 0); L3 <- c(0, 0, 1, 1, 2, 2); a <- c(ari(L1, L2), ari(L1, L3), ari(L2, L3))\n"
            "c(`ARI L1-L2` = a[1], `ARI L1-L3` = a[2], `mean ARI` = mean(a), `min ARI` = min(a))"),
        values=(
            Value("ARI L1-L2", "ARI, L1 vs L2", 1.0), Value("ARI L1-L3", "ARI, L1 vs L3", _ARI),
            Value("mean ARI", "Mean ARI", (1 + 2 * _ARI) / 3), Value("min ARI", "Minimum ARI", _ARI),
        ),
        note=("The app refits k-means for each seed; the example starts from the labelings so the "
              "agreement score can be followed by hand."),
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
        "Class outcome: chi-square on clusters × classes (Yates on a 2×2, as R's chisq.test) for p;\n"
        "  Cramér's V = sqrt( X²_uncorrected / (n (min(r, c) − 1)) ); reading threshold 0.15\n"
        "Numeric outcome: Kruskal–Wallis for p;  η² = Σ_g n_g (ȳ_g − ȳ)² / Σ (y_i − ȳ)²; reading threshold 0.06"),
    implementation=(
        "The application's own code: `ml/clustering.py` `target_association` (SciPy "
        "`chi2_contingency`, `kruskal`) and `_cramers_v` (`chi2_contingency(correction=False)`)."),
    meaning=(
        "Testing clusters against the variables they were built from is circular and always "
        "'significant'. The outcome was held out, so this is the one non-circular check: do the "
        "clusters mean something for what you care about? V of 0.3 or η² of 0.14 is a moderate "
        "association; the thresholds are where the app starts calling it meaningful."),
    verification=(
        "`tests/r/clustering_reference.R` (`chisq.test`, `kruskal.test`, η² from `aov` sums of "
        "squares) and `tests/r/cramers_v_reference.R`; `tests/test_clustering_statistics_match_r.py` "
        "and `tests/test_cramers_v_uses_the_uncorrected_chi_square.py` pin them."),
    rows=(TableRow("target_association, _cramers_v (ml/clustering.py)", "custom (application code) using SciPy 1.18.0",
                   "R 4.6.0 chisq.test, kruskal.test, aov sums of squares, DescTools CramerV definition (tests/r/clustering_reference.R, tests/r/cramers_v_reference.R), pinned in tests/test_clustering_statistics_match_r.py; worked example hand = live = R"),),
    r_scripts=("tests/r/clustering_reference.R", "tests/r/cramers_v_reference.R"),
    pytests=("tests/test_clustering_statistics_match_r.py", "tests/test_cramers_v_uses_the_uncorrected_chi_square.py"),
    conventions=(
        Convention("η² is a mean-based effect beside a rank test",
                   "The p-value is Kruskal–Wallis (ranks); η² is computed from means. They can "
                   "disagree when a few extreme values move the means. ε² = H/(n − 1) is the "
                   "rank-based alternative."),
    ),
    references=("Cramér H. Mathematical Methods of Statistics. 1946.", "Cohen J. Statistical Power Analysis for the Behavioral Sciences, 2nd ed. 1988."),
    example=Example(
        data=("Ten rows in two clusters (rows 1–5 and 6–10). Class outcome: (1, 1, 1, 1, 0, 0, 0, 0, 0, 1). "
              "Numeric outcome, with three clusters of 3, 3 and 4 rows: (1, 2, 3), (4, 5, 6), (7, 8, 9, 10)."),
        code=(
            "import numpy as np, pandas as pd\n"
            "from ml.clustering import target_association\n"
            "df = pd.DataFrame({'event': [1, 1, 1, 1, 0, 0, 0, 0, 0, 1], 'level': np.arange(1.0, 11.0)})\n"
            "c = target_association(df, np.repeat([0, 1], 5), np.arange(10), 'event', 'classification')\n"
            "r = target_association(df, np.array([0] * 3 + [1] * 3 + [2] * 4), np.arange(10), 'level', 'regression')\n"
            "result = {'chi-square p (Yates)': c['p_value'], \"Cramér's V\": c['effect'],\n"
            "          'Kruskal-Wallis p': r['p_value'], 'eta-squared': r['effect']}"),
        hand=(
            "**Class outcome.** Cluster 1 has 4 events of 5, cluster 2 has 1 of 5; every expected count "
            "is 2.5. Uncorrected X² = 4 · 1.5²/2.5 = 3.6, so V = √(3.6/10) = **0.6**. With Yates' "
            "correction X² = 4 · (1.5 − 0.5)²/2.5 = 1.6, and on 1 df p = erfc(√(1.6/2)) = **0.205903**.\n\n"
            "**Numeric outcome.** No ties, so the ranks are the values; rank sums 6, 15, 34. "
            "H = 12/(10·11) · (6²/3 + 15²/3 + 34²/4) − 3·11 = 8.018182; on 2 df p = e^{−H/2} = **0.018150**. "
            "Grand mean 5.5, cluster means 2, 5, 8.5: between sum of squares 3·12.25 + 3·0.25 + 4·9 = 73.5, "
            "total 82.5, η² = **0.890909**."),
        r_code=(
            "e <- c(1, 1, 1, 1, 0, 0, 0, 0, 0, 1); k <- rep(1:2, each = 5); t <- table(k, e); y <- 1:10; g <- factor(rep(1:3, c(3, 3, 4))); a <- anova(lm(y ~ g))\n"
            "c(`chi-square p (Yates)` = chisq.test(t)$p.value, `Cramér's V` = sqrt(chisq.test(t, correct = FALSE)$statistic[[1]] / 10), `Kruskal-Wallis p` = kruskal.test(y, g)$p.value, `eta-squared` = a[1, 2] / sum(a[, 2]))"),
        values=(
            Value("chi-square p (Yates)", "Chi-square p (Yates)", math.erfc(math.sqrt(0.8))),
            Value("Cramér's V", "Cramér's V", math.sqrt(0.36)),
            Value("Kruskal-Wallis p", "Kruskal–Wallis p", math.exp(-_KW_H / 2)),
            Value("eta-squared", "η²", 73.5 / 82.5),
        ),
    ),
)

ENTRIES = (HARD_LIMITS, PLAUSIBILITY_BAND, MISSINGNESS_SCREEN, MUTUAL_INFORMATION, LEVERAGE_COOK, VIF,
           RESIDUAL_NORMALITY, CLUSTERING_STABILITY, CLUSTERING_OUTCOME)
