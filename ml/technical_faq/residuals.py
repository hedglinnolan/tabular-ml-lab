"""Technical FAQ: residual summaries, residuals by bin, and Bland–Altman."""
from __future__ import annotations

import math

from ml.technical_faq.model import F, S, T, Convention, Entry, Example, TableRow, Value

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
        F(r"r_i = y_i - \hat y_i \qquad \mathrm{SD} = \sqrt{\frac{1}{n-1}\sum_{i=1}^{n}(r_i - \bar r)^2}"),
        F(r"Q_q = r_{(\lfloor h \rfloor)} + (h - \lfloor h \rfloor)\big(r_{(\lfloor h \rfloor + 1)} - r_{(\lfloor h \rfloor)}\big),\quad h = 1 + (n-1)q",
          "type-7 quantiles $Q_{0.05}, Q_{0.25}, Q_{0.75}, Q_{0.95}$; $\\mathrm{IQR} = Q_{0.75} - Q_{0.25}$"),
        F(r"g_1 = \frac{m_3}{m_2^{3/2}},\qquad m_k = \frac{1}{n}\sum_{i=1}^{n}(r_i - \bar r)^k",
          "skewness"),
        F(r"\operatorname{cor}(r, \hat y)", "Pearson correlation of residual with prediction"),
    ),
    implementation=(
        "The application's own code: `ml/eval.py` `analyze_residuals_extended` (and "
        "`analyze_residuals` for the basic set): `numpy.mean`, `numpy.std(ddof=1)`, "
        "`numpy.median`, `numpy.percentile` (linear), `scipy.stats.skew` (default "
        "`bias=True`, so $g_1$) and `numpy.corrcoef`. Pairs with a non-finite value are dropped."),
    meaning=(
        "A mean far from 0 says the model is biased overall. A skewness above about 1 in "
        "absolute value says the errors have a long tail on one side (often a sign that the "
        "outcome should be modeled on a log scale). A clear correlation between residual and "
        "prediction says the errors depend on the predicted value. Out of sample some "
        "correlation is expected: overfitted predictions are too extreme, so the residual "
        "$y - \\hat y$ tends to fall as the prediction rises (a negative correlation)."),
    verification=(
        "`tests/r/residual_statistics_reference.R` (quantile type 7, e1071's type-1 skewness "
        "written in base R, `cor()`), pinned by `tests/test_residual_statistics_match_r.py`; the "
        "SD by `tests/test_standard_deviations_use_n_minus_1.py`."),
    rows=(TableRow("analyze_residuals, analyze_residuals_extended", "custom (application code, ml/eval.py) using NumPy and SciPy 1.18.0",
                   "R 4.6.0 quantile(type = 7), sd(), cor(), e1071 type-1 skewness in base R (tests/r/residual_statistics_reference.R), pinned in tests/test_residual_statistics_match_r.py; worked example agrees with R 4.6.0"),),
    r_scripts=("tests/r/residual_statistics_reference.R", "tests/r/sample_sd_reference.R"),
    pytests=("tests/test_residual_statistics_match_r.py", "tests/test_standard_deviations_use_n_minus_1.py"),
    conventions=(
        Convention("Skewness $g_1$ versus $G_1$",
                   "The residual summary uses $g_1 = m_3/m_2^{3/2}$ (`e1071::skewness(type = 1)`, "
                   "SciPy's default). The validity Q–Q check uses the adjusted "
                   "$G_1 = g_1\\sqrt{n(n-1)}/(n-2)$ (type 2, SAS and SPSS). They converge for large $n$; "
                   "at $n = 5$, $G_1$ is 1.49 times $g_1$."),
        Convention("Quantile type",
                   "R offers nine quantile definitions; the app uses type 7, R's and NumPy's "
                   "default. SAS's default (type 3 style) can differ in small samples."),
    ),
    references=("Hyndman RJ, Fan Y. Sample quantiles in statistical packages. Am Stat 1996;50:361-365.",
                "Joanes DN, Gill CA. Comparing measures of sample skewness and kurtosis. The Statistician 1998;47:183-189."),
    example=Example(
        data=(T(("$i$", "$y_i$", r"$\hat y_i$"), (1, 10, 11), (2, 12, 11), (3, 9, 10), (4, 15, 12), (5, 14, 13)),),
        code=(
            "import numpy as np\n"
            "from ml.eval import analyze_residuals_extended\n"
            "s = analyze_residuals_extended(np.array([10, 12, 9, 15, 14.0]), np.array([11, 11, 10, 12, 13.0]))\n"
            "result = {k: s[k] for k in ('mean_residual', 'std_residual', 'median_residual', 'q25', 'q75',\n"
            "                            'iqr', 'q95', 'skew', 'residual_vs_predicted_corr')}"),
        steps=(
            S("Residuals, and sorted", r"r = (-1,\ 1,\ -1,\ 3,\ 1),\quad r_{(\cdot)} = (-1,\ -1,\ 1,\ 1,\ 3)"),
            S("Mean and median", r"\bar r = 3/5 = 0.6,\quad \operatorname{median} = 1"),
            S("SD, from deviations $(-1.6,\\ 0.4,\\ -1.6,\\ 2.4,\\ 0.4)$", r"\sqrt{11.2 / 4} = 1.673320"),
            S("Quartiles at positions $h = 2$ and $4$", r"Q_{0.25} = -1,\quad Q_{0.75} = 1,\quad \mathrm{IQR} = 2"),
            S("95th percentile at $h = 4.8$", r"1 + 0.8\cdot(3 - 1) = 2.6"),
            S("Moments", r"m_2 = 11.2/5 = 2.24,\quad m_3 = 5.76/5 = 1.152"),
            S("Skewness", r"g_1 = 1.152 / 2.24^{3/2} = 0.343622"),
            S("Correlation with $\\hat y$ (mean 11.4)", r"\frac{4.8}{\sqrt{11.2\cdot 5.2}} = 0.628971"),
        ),
        r_code=(
            "y <- c(10, 12, 9, 15, 14); p <- c(11, 11, 10, 12, 13); r <- y - p; d <- r - mean(r)\n"
            "c(mean_residual = mean(r), std_residual = sd(r), median_residual = median(r), q25 = quantile(r, 0.25, names = FALSE), q75 = quantile(r, 0.75, names = FALSE), iqr = IQR(r), q95 = quantile(r, 0.95, names = FALSE), skew = mean(d^3) / mean(d^2)^1.5, residual_vs_predicted_corr = cor(r, p))"),
        values=(
            Value("mean_residual", "Mean residual", 3 / 5),
            Value("std_residual", "SD ($n - 1$)", math.sqrt(11.2 / 4)),
            Value("median_residual", "Median", 1.0),
            Value("q25", "25th percentile", -1.0),
            Value("q75", "75th percentile", 1.0),
            Value("iqr", "IQR", 2.0),
            Value("q95", "95th percentile", 1 + 0.8 * 2),
            Value("skew", "Skewness $g_1$", _M3 / _M2 ** 1.5),
            Value("residual_vs_predicted_corr", r"Correlation of residual with $\hat y$", 4.8 / math.sqrt(11.2 * 5.2)),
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
        F(r"\text{edges} = Q_{0},\ Q_{1/B},\ \dots,\ Q_{1} \text{ of } \hat y",
          "type-7 quantiles; duplicates merged; the outer edges widened by $10^{-9}$"),
        F(r"\text{bin } b = \{\, i : \text{edge}_b \le \hat y_i < \text{edge}_{b+1} \,\},\qquad \varepsilon_i = \hat y_i - y_i",
          "note the sign: predicted minus observed"),
        F(r"\mathrm{MAE}_b = \overline{\lvert\varepsilon\rvert},\quad \mathrm{RMSE}_b = \sqrt{\overline{\varepsilon^2}},\quad \mathrm{bias}_b = \bar\varepsilon"),
        F(r"\text{label} = \begin{cases}\text{over} & \mathrm{bias}_b > 0.1\,\mathrm{MAE}_b\\ \text{under} & \mathrm{bias}_b < -0.1\,\mathrm{MAE}_b\\ \text{balanced} & \text{otherwise}\end{cases}",
          "the overall label is that of the bin with the largest |bias|; the narrative's quintile bias is the same bias in five equal-count bins"),
    ),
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
                   "R 4.6.0 quantile(type = 7) + cut(right = FALSE) (tests/r/residual_statistics_reference.R), pinned in tests/test_residual_statistics_match_r.py, tests/test_residual_stratification.py; worked example agrees with R 4.6.0"),),
    r_scripts=("tests/r/residual_statistics_reference.R",),
    pytests=("tests/test_residual_statistics_match_r.py", "tests/test_residual_stratification.py"),
    conventions=(
        Convention("The 10% labeling rule is a convention",
                   "Calling a bin 'over' when its bias exceeds 10% of its MAE is the app's own "
                   "reading aid, not a published test. Read the numbers; with few rows per bin a "
                   "label can flip by chance."),
    ),
    example=Example(
        data=(T(("$i$", "$y_i$", r"$\hat y_i$"), (1, 10, 11), (2, 12, 11), (3, 9, 10), (4, 15, 12), (5, 14, 13), (6, 20, 17)),),
        data_note="Two bins.",
        code=(
            "import numpy as np\n"
            "from ml.eval import analyze_residuals_stratified\n"
            "s = analyze_residuals_stratified(np.array([10, 12, 9, 15, 14, 20.0]),\n"
            "                                 np.array([11, 11, 10, 12, 13, 17.0]), n_bins=2)\n"
            "b1, b2 = s['bins']\n"
            "result = {'low_n': b1['n'], 'low_mae': b1['mae'], 'low_rmse': b1['rmse'], 'low_bias': b1['mean_bias'],\n"
            "          'high_n': b2['n'], 'high_mae': b2['mae'], 'high_rmse': b2['rmse'], 'high_bias': b2['mean_bias'],\n"
            "          'labels': f\"{b1['bias_direction']}, {b2['bias_direction']}; overall {s['overall_bias_direction']}\"}"),
        steps=(
            S("The median of the predictions is the edge", r"Q_{0.5}(10,\ 11,\ 11,\ 12,\ 13,\ 17) = 11.5"),
            S("Low bin, rows 1–3 ($\\hat y < 11.5$)", r"\varepsilon = \hat y - y = (1,\ -1,\ 1)"),
            S("Its summaries ($n = 3$)", r"\mathrm{MAE} = 1,\quad \mathrm{RMSE} = 1,\quad \mathrm{bias} = 1/3 = 0.333333 \ (\text{over})"),
            S("High bin, rows 4–6", r"\varepsilon = (-3,\ -1,\ -3)"),
            S("Its summaries ($n = 3$)", r"\mathrm{MAE} = 7/3 = 2.333333,\quad \mathrm{RMSE} = \sqrt{19/3} = 2.516611,\quad \mathrm{bias} = -2.333333 \ (\text{under})"),
            S("The larger |bias| is the high bin's", r"\text{overall: under}"),
        ),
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
        F(r"d_i = a_i - b_i", "model A's prediction minus model B's, for the same row"),
        F(r"\bar d \pm 1.96\,s_d,\qquad s_d = \sqrt{\frac{1}{n-1}\sum_{i=1}^{n}(d_i - \bar d)^2}",
          "the limits of agreement; also the share of rows outside them"),
    ),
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
                   "R 4.6.0 mean(d) +/- 1.96 sd(d), the BlandAltmanLeh definition (tests/r/bland_altman_reference.R), pinned in tests/test_bland_altman_uses_the_sample_sd.py; worked example agrees with R 4.6.0"),),
    r_scripts=("tests/r/bland_altman_reference.R",),
    pytests=("tests/test_bland_altman_uses_the_sample_sd.py",),
    conventions=(
        Convention("1.96 versus 2, and exact limits",
                   "Bland and Altman's 1986 paper uses 2 SD in places and 1.96 in others; the "
                   "app uses 1.96. Exact tolerance intervals for small $n$ (Carkeet 2015) are "
                   "wider and are not computed."),
    ),
    references=("Bland JM, Altman DG. Statistical methods for assessing agreement between two methods of clinical measurement. Lancet 1986;1:307-310.",),
    example=Example(
        data=(T(("$i$", "Model A: $a_i$", "Model B: $b_i$"), (1, 10, 9), (2, 12, 12), (3, 11, 12), (4, 14, 12), (5, 13, 12)),),
        code=(
            "import numpy as np\n"
            "from ml.eval import analyze_bland_altman\n"
            "s = analyze_bland_altman(np.array([10, 12, 11, 14, 13.0]), np.array([9, 12, 12, 12, 12.0]))\n"
            "result = {k: s[k] for k in ('mean_diff', 'std_diff', 'loa_low', 'loa_high', 'n_outside_loa')}"),
        steps=(
            S("Differences", r"d = a - b = (1,\ 0,\ -1,\ 2,\ 1)"),
            S("Bias", r"\bar d = 3/5 = 0.6"),
            S("SD, from deviations $(0.4,\\ -0.6,\\ -1.6,\\ 1.4,\\ 0.4)$", r"s_d = \sqrt{5.2 / 4} = 1.140175"),
            S("Limits of agreement", r"0.6 \pm 1.96\cdot 1.140175 = (-1.634744,\ 2.834744)"),
            S("Rows outside the limits", r"0"),
        ),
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
