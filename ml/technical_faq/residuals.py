"""Technical FAQ: residual summaries, residuals by bin, and Bland–Altman."""
from __future__ import annotations

import math

from ml.technical_faq.model import Convention, Entry, Example, TableRow, Value

_R = (-1.0, 1.0, -1.0, 3.0, 1.0)
_M2 = sum((r - 0.6) ** 2 for r in _R) / 5
_M3 = sum((r - 0.6) ** 3 for r in _R) / 5

RESIDUAL_SUMMARIES = Entry(
    anchor="residual-summaries",
    title="Residual summaries",
    group="residuals",
    summary="The mean, SD, median, quantiles, skewness and the residual-versus-prediction correlation printed with the residual plots and in the narrative.",
    surfaces=("Train & Compare: Per-model details", "Explore (EDA): OLS residual analysis", "Report Export (narrative)"),
    kind="custom",
    formula=(
        "r_i = y_i − ŷ_i\n"
        "mean, median; SD = sqrt( Σ (r_i − r̄)² / (n − 1) )\n"
        "quantiles q₅, q₂₅, q₇₅, q₉₅ by linear interpolation (R type 7); IQR = q₇₅ − q₂₅\n"
        "skewness g₁ = m₃ / m₂^{3/2},  m_k = (1/n) Σ (r_i − r̄)^k\n"
        "correlation of r with ŷ (Pearson)"),
    implementation=(
        "The application's own code: `ml/eval.py` `analyze_residuals_extended` (and "
        "`analyze_residuals` for the basic set): `numpy.mean`, `numpy.std(ddof=1)`, "
        "`numpy.median`, `numpy.percentile` (linear), `scipy.stats.skew` (default "
        "`bias=True`, so g₁) and `numpy.corrcoef`. Pairs with a non-finite value are dropped."),
    meaning=(
        "A mean far from 0 says the model is biased overall. A skewness above about 1 in "
        "absolute value says the errors have a long tail on one side (often a sign that the "
        "outcome should be modeled on a log scale). A clear correlation between residual and "
        "prediction says the errors depend on the predicted value; out of sample this is "
        "expected to some degree, because predictions are pulled toward the mean."),
    verification=(
        "`tests/r/residual_statistics_reference.R` (quantile type 7, e1071's type-1 skewness "
        "written in base R, `cor()`), pinned by `tests/test_residual_statistics_match_r.py`; the "
        "SD by `tests/test_standard_deviations_use_n_minus_1.py`."),
    rows=(TableRow("analyze_residuals, analyze_residuals_extended", "custom (application code, ml/eval.py) using NumPy and SciPy 1.18.0",
                   "R 4.6.0 quantile(type = 7), sd(), cor(), e1071 type-1 skewness in base R (tests/r/residual_statistics_reference.R), pinned in tests/test_residual_statistics_match_r.py; worked example hand = live = R"),),
    r_scripts=("tests/r/residual_statistics_reference.R", "tests/r/sample_sd_reference.R"),
    pytests=("tests/test_residual_statistics_match_r.py", "tests/test_standard_deviations_use_n_minus_1.py"),
    conventions=(
        Convention("Skewness g₁ versus G₁",
                   "The residual summary uses g₁ = m₃/m₂^{3/2} (`e1071::skewness(type = 1)`, "
                   "SciPy's default). The validity Q–Q check uses the adjusted G₁ = g₁·√(n(n−1))/(n−2) "
                   "(type 2, SAS and SPSS). They converge for large n; at n = 5 G₁ is 1.49 times g₁."),
        Convention("Quantile type",
                   "R offers nine quantile definitions; the app uses type 7, R's and NumPy's "
                   "default. SAS's default (type 3 style) can differ in small samples."),
    ),
    references=("Hyndman RJ, Fan Y. Sample quantiles in statistical packages. Am Stat 1996;50:361-365.",
                "Joanes DN, Gill CA. Comparing measures of sample skewness and kurtosis. The Statistician 1998;47:183-189."),
    example=Example(
        data="Observed y = (10, 12, 9, 15, 14); predicted ŷ = (11, 11, 10, 12, 13).",
        code=(
            "import numpy as np\n"
            "from ml.eval import analyze_residuals_extended\n"
            "s = analyze_residuals_extended(np.array([10, 12, 9, 15, 14.0]), np.array([11, 11, 10, 12, 13.0]))\n"
            "result = {k: s[k] for k in ('mean_residual', 'std_residual', 'median_residual', 'q25', 'q75',\n"
            "                            'iqr', 'q95', 'skew', 'residual_vs_predicted_corr')}"),
        hand=(
            "1. r = y − ŷ = (−1, 1, −1, 3, 1); sorted (−1, −1, 1, 1, 3). Mean = 3/5 = **0.6**; "
            "median = **1**.\n"
            "2. Deviations from 0.6: (−1.6, 0.4, −1.6, 2.4, 0.4); squares sum to 11.2. "
            "SD = √(11.2/4) = **1.673320**.\n"
            "3. Type-7 quantiles sit at position 1 + 4q in the sorted list: q₂₅ at 2 → **−1**; "
            "q₇₅ at 4 → **1**; IQR = **2**; q₉₅ at 4.8 → 1 + 0.8 · (3 − 1) = **2.6**.\n"
            "4. m₂ = 11.2/5 = 2.24; cubes of the deviations sum to 5.76, so m₃ = 1.152. "
            "g₁ = 1.152/2.24^1.5 = 1.152/3.352525 = **0.343622**.\n"
            "5. ŷ has mean 11.4 and deviations (−0.4, −0.4, −1.4, 0.6, 1.6), squares summing to "
            "5.2. Σ (r − r̄)(ŷ − mean ŷ) = 0.64 − 0.16 + 2.24 + 1.44 + 0.64 = 4.8. "
            "Correlation = 4.8/√(11.2 · 5.2) = **0.628971**."),
        r_code=(
            "y <- c(10, 12, 9, 15, 14); p <- c(11, 11, 10, 12, 13); r <- y - p; d <- r - mean(r)\n"
            "c(mean_residual = mean(r), std_residual = sd(r), median_residual = median(r), q25 = quantile(r, 0.25, names = FALSE), q75 = quantile(r, 0.75, names = FALSE), iqr = IQR(r), q95 = quantile(r, 0.95, names = FALSE), skew = mean(d^3) / mean(d^2)^1.5, residual_vs_predicted_corr = cor(r, p))"),
        values=(
            Value("mean_residual", "Mean residual", 3 / 5),
            Value("std_residual", "SD (n − 1)", math.sqrt(11.2 / 4)),
            Value("median_residual", "Median", 1.0),
            Value("q25", "25th percentile", -1.0),
            Value("q75", "75th percentile", 1.0),
            Value("iqr", "IQR", 2.0),
            Value("q95", "95th percentile", 1 + 0.8 * 2),
            Value("skew", "Skewness g₁", _M3 / _M2 ** 1.5),
            Value("residual_vs_predicted_corr", "Correlation of residual with prediction", 4.8 / math.sqrt(11.2 * 5.2)),
        ),
    ),
)

RESIDUALS_BY_BIN = Entry(
    anchor="residuals-by-bin",
    title="Residuals by bin of the predicted value",
    group="residuals",
    summary="Rows grouped by what the model predicted, with each group's MAE, RMSE and mean bias, and a label saying whether the model over- or under-predicts there.",
    surfaces=("Train & Compare: Per-model details (stratified residuals)", "Report Export (narrative)"),
    kind="custom",
    formula=(
        "Edges = quantiles of ŷ at 0, 1/B, …, 1 (linear; duplicates merged; the outer edges widened by 1e−9)\n"
        "Bin b holds rows with edge_b ≤ ŷ_i < edge_{b+1}.  Error e_i = ŷ_i − y_i (predicted minus observed)\n"
        "MAE_b = mean |e_i|,  RMSE_b = sqrt(mean e_i²),  bias_b = mean e_i\n"
        "Label: 'over' if bias_b > 0.1 · MAE_b, 'under' if bias_b < −0.1 · MAE_b, else 'balanced'\n"
        "Overall label = the label of the bin with the largest |bias|\n"
        "Quintile bias (narrative): the same bias in five equal-count bins of ŷ"),
    implementation=(
        "The application's own code: `ml/eval.py` `analyze_residuals_stratified(y_true, y_pred, "
        "n_bins=5, custom_edges=None, by='predicted')` and `analyze_pred_vs_actual` (quintile "
        "bias). Edges come from `numpy.percentile`; the user can set the bin count or custom "
        "edges on the page."),
    meaning=(
        "Bins are drawn on the predicted value, not on the observed one. Grouping by the "
        "observed outcome would show regression to the mean as if it were bias: the rows with "
        "the highest observed values are partly there because of noise, so any honest model "
        "'under-predicts' them. Grouped by prediction, an unbiased model has a bias near 0 in "
        "every bin. Note the sign: bias here is predicted minus observed, so 'over' means the "
        "model predicts too high in that range."),
    verification=(
        "`tests/r/residual_statistics_reference.R` rebuilds the edges with `quantile(type = 7)` "
        "and the bins with `cut(right = FALSE)`; `tests/test_residual_statistics_match_r.py` and "
        "`tests/test_residual_stratification.py` pin the per-bin numbers (largest difference "
        "2.8e-17)."),
    rows=(TableRow("analyze_residuals_stratified, analyze_pred_vs_actual", "custom (application code, ml/eval.py)",
                   "R 4.6.0 quantile(type = 7) + cut(right = FALSE) (tests/r/residual_statistics_reference.R), pinned in tests/test_residual_statistics_match_r.py, tests/test_residual_stratification.py; worked example hand = live = R"),),
    r_scripts=("tests/r/residual_statistics_reference.R",),
    pytests=("tests/test_residual_statistics_match_r.py", "tests/test_residual_stratification.py"),
    conventions=(
        Convention("The 10% labeling rule is a convention",
                   "Calling a bin 'over' when its bias exceeds 10% of its MAE is the app's own "
                   "reading aid, not a published test. Read the numbers; with few rows per bin a "
                   "label can flip by chance."),
    ),
    example=Example(
        data="Observed y = (10, 12, 9, 15, 14, 20); predicted ŷ = (11, 11, 10, 12, 13, 17); two bins.",
        code=(
            "import numpy as np\n"
            "from ml.eval import analyze_residuals_stratified\n"
            "s = analyze_residuals_stratified(np.array([10, 12, 9, 15, 14, 20.0]),\n"
            "                                 np.array([11, 11, 10, 12, 13, 17.0]), n_bins=2)\n"
            "b1, b2 = s['bins']\n"
            "result = {'low_n': b1['n'], 'low_mae': b1['mae'], 'low_rmse': b1['rmse'], 'low_bias': b1['mean_bias'],\n"
            "          'high_n': b2['n'], 'high_mae': b2['mae'], 'high_rmse': b2['rmse'], 'high_bias': b2['mean_bias'],\n"
            "          'labels': f\"{b1['bias_direction']}, {b2['bias_direction']}; overall {s['overall_bias_direction']}\"}"),
        hand=(
            "1. Sorted predictions (10, 11, 11, 12, 13, 17); the median edge is (11 + 12)/2 = 11.5.\n"
            "2. Low bin (ŷ < 11.5): rows 1–3 with ŷ = (11, 11, 10) and y = (10, 12, 9). Errors "
            "ŷ − y = (1, −1, 1): n = **3**, MAE = **1**, RMSE = **1**, bias = 1/3 = **0.333333** "
            "(> 0.1 · 1, so 'over').\n"
            "3. High bin: rows 4–6 with ŷ = (12, 13, 17) and y = (15, 14, 20). Errors (−3, −1, −3): "
            "n = **3**, MAE = 7/3 = **2.333333**, RMSE = √(19/3) = **2.516611**, bias = −7/3 = "
            "**−2.333333** ('under').\n"
            "4. The larger |bias| is the high bin's, so the overall label is 'under'."),
        r_code=(
            "y <- c(10, 12, 9, 15, 14, 20); p <- c(11, 11, 10, 12, 13, 17); e <- p - y\n"
            "b <- cut(p, c(min(p) - 1e-9, quantile(p, 0.5, type = 7), max(p) + 1e-9), right = FALSE)\n"
            "f <- function(k) c(n = sum(b == levels(b)[k]), mae = mean(abs(e[b == levels(b)[k]])), rmse = sqrt(mean(e[b == levels(b)[k]]^2)), bias = mean(e[b == levels(b)[k]]))\n"
            "v <- c(f(1), f(2)); names(v) <- c(paste0('low_', c('n', 'mae', 'rmse', 'bias')), paste0('high_', c('n', 'mae', 'rmse', 'bias'))); v"),
        values=(
            Value("low_n", "Low bin: rows", 3),
            Value("low_mae", "Low bin: MAE", 1.0),
            Value("low_rmse", "Low bin: RMSE", 1.0),
            Value("low_bias", "Low bin: mean bias", 1 / 3),
            Value("high_n", "High bin: rows", 3),
            Value("high_mae", "High bin: MAE", 7 / 3),
            Value("high_rmse", "High bin: RMSE", math.sqrt(19 / 3)),
            Value("high_bias", "High bin: mean bias", -7 / 3),
        ),
    ),
)

_D = (1.0, 0.0, -1.0, 2.0, 1.0)
_SD = math.sqrt(sum((d - 0.6) ** 2 for d in _D) / 4)

BLAND_ALTMAN = Entry(
    anchor="bland-altman",
    title="Bland–Altman agreement between two models",
    group="explain",
    summary="How closely two models' predictions agree: the mean difference (bias) and the 95% limits of agreement, mean ± 1.96 SD of the differences.",
    surfaces=("Explainability: model agreement", "Report Export"),
    kind="custom",
    formula=(
        "d_i = a_i − b_i   (model A's prediction minus model B's, same row)\n"
        "bias = d̄;  SD = sqrt( Σ (d_i − d̄)² / (n − 1) )\n"
        "limits of agreement = d̄ ± 1.96 · SD;   share of rows outside the limits"),
    implementation=(
        "The application's own code: `ml/eval.py` `analyze_bland_altman(a, b)` (numbers) and "
        "`visualizations.py` `plot_bland_altman` (plot), both with `numpy.std(ddof=1)`."),
    meaning=(
        "If the limits are −3 to +4 mg/dL, then for 95% of people the two models' predictions "
        "differ by no more than that. Whether that is close enough is a clinical judgment, not "
        "a statistical one. A bias far from 0 means one model predicts systematically higher."),
    verification=(
        "`tests/r/bland_altman_reference.R` computes mean(d) ± 1.96·sd(d), the BlandAltmanLeh "
        "definition, in base R; `tests/test_bland_altman_uses_the_sample_sd.py` pins it "
        "(difference 0)."),
    rows=(TableRow("analyze_bland_altman (ml/eval.py); plot_bland_altman (visualizations.py)", "custom (application code)",
                   "R 4.6.0 mean(d) +/- 1.96 sd(d), the BlandAltmanLeh definition (tests/r/bland_altman_reference.R), pinned in tests/test_bland_altman_uses_the_sample_sd.py; worked example hand = live = R"),),
    r_scripts=("tests/r/bland_altman_reference.R",),
    pytests=("tests/test_bland_altman_uses_the_sample_sd.py",),
    conventions=(
        Convention("1.96 versus 2, and exact limits",
                   "Bland and Altman's 1986 paper uses 2 SD in places and 1.96 in others; the "
                   "app uses 1.96. Exact tolerance intervals for small n (Carkeet 2015) are "
                   "wider and are not computed."),
    ),
    references=("Bland JM, Altman DG. Statistical methods for assessing agreement between two methods of clinical measurement. Lancet 1986;1:307-310.",),
    example=Example(
        data="Model A predicts (10, 12, 11, 14, 13); model B predicts (9, 12, 12, 12, 12) for the same five people.",
        code=(
            "import numpy as np\n"
            "from ml.eval import analyze_bland_altman\n"
            "s = analyze_bland_altman(np.array([10, 12, 11, 14, 13.0]), np.array([9, 12, 12, 12, 12.0]))\n"
            "result = {k: s[k] for k in ('mean_diff', 'std_diff', 'loa_low', 'loa_high', 'n_outside_loa')}"),
        hand=(
            "1. d = A − B = (1, 0, −1, 2, 1); bias = 3/5 = **0.6**.\n"
            "2. Deviations (0.4, −0.6, −1.6, 1.4, 0.4); squares sum to 5.2; SD = √(5.2/4) = **1.140175**.\n"
            "3. 1.96 · 1.140175 = 2.234744, so the limits are **−1.634744** and **2.834744**.\n"
            "4. No difference falls outside them: **0** rows."),
        r_code=(
            "d <- c(10, 12, 11, 14, 13) - c(9, 12, 12, 12, 12)\n"
            "c(mean_diff = mean(d), std_diff = sd(d), loa_low = mean(d) - 1.96 * sd(d), loa_high = mean(d) + 1.96 * sd(d), n_outside_loa = sum(abs(d - mean(d)) > 1.96 * sd(d)))"),
        values=(
            Value("mean_diff", "Bias (mean difference)", 0.6),
            Value("std_diff", "SD of the differences", _SD),
            Value("loa_low", "Lower limit of agreement", 0.6 - 1.96 * _SD),
            Value("loa_high", "Upper limit of agreement", 0.6 + 1.96 * _SD),
            Value("n_outside_loa", "Rows outside the limits", 0),
        ),
    ),
)

ENTRIES = (RESIDUAL_SUMMARIES, RESIDUALS_BY_BIN, BLAND_ALTMAN)
