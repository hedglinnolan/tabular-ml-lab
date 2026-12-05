"""Technical FAQ: the validity checks on Train & Compare."""
from __future__ import annotations

import math

from ml.technical_faq.model import F, S, T, Convention, Entry, Example, TableRow, Value

# Twenty residuals ±0.25, ±0.5, …, ±2.5 (exact in binary, so ties survive
# y − ŷ), alternating in sign along the prediction 1…20.
_N = 20
_M2 = 2 * 0.0625 * 385 / _N
_M4 = 2 * 0.25 ** 4 * 25333 / _N
_G2_SMALL = _M4 / _M2 ** 2 - 3
_G2 = ((_N + 1) * _G2_SMALL + 6) * (_N - 1) / ((_N - 2) * (_N - 3))
_RES = tuple((-1) ** i * 0.25 * math.ceil(i / 2) for i in range(1, 21))

VALIDITY_RESIDUALS = Entry(
    anchor="validity-residual-checks",
    title="Validity checks on residuals: pattern, spread and Q–Q",
    group="validity",
    summary="Three checks on the errors a regression model makes on rows it did not train on: a curve in the errors, errors that grow with the prediction, and skewed or heavy-tailed errors.",
    surfaces=("Train & Compare: Validity (continuous outcome)",),
    kind="custom",
    formula=(
        F(r"r_i = y_i - \hat y_i,\qquad z_i = \frac{\hat y_i - \bar{\hat y}}{\mathrm{SD}(\hat y)}",
          "out-of-fold (or validation) residuals; every check needs $n \\ge 20$"),
        F(r"\text{pattern share} = R^2\!\left(r \sim 1 + z + z^2 + z^3\right),\qquad F = \frac{\text{share}/3}{(1 - \text{share})/(n - 4)}",
          "warns when the share is at least 0.05 and $p < 0.01$ on $(3,\\ n-4)$ df; a straight-line part is named separately"),
        F(r"\rho = \operatorname{Spearman}\big(\lvert r_i\rvert,\ \hat y_i\big)", "spread: warns when $\\lvert\\rho\\rvert \\ge 0.30$"),
        F(r"G_1 = g_1\,\frac{\sqrt{n(n-1)}}{n-2},\qquad G_2 = \frac{(n+1)\,g_2 + 6}{(n-2)(n-3)}\,(n-1),\qquad g_2 = \frac{m_4}{m_2^2} - 3",
          "Q–Q: adjusted skewness and excess kurtosis; warns when $\\lvert G_1\\rvert > 1$ or $G_2 > 3$"),
    ),
    implementation=(
        "The application's own code: `ml/model_validity.py` `residual_pattern` (`numpy.linalg."
        "lstsq`, `scipy.stats.f.sf`), `spread_vs_fitted` (`scipy.stats.spearmanr`) and "
        "`residual_qq` (`scipy.stats.skew(bias=False)`, `scipy.stats.kurtosis(fisher=True, "
        "bias=False)`), with the cut points as module constants (`PATTERN_MIN_SHARE`, "
        "`PATTERN_MAX_P`, `SPREAD_MIN_RHO`, `QQ_MAX_ABS_SKEW`, `QQ_MAX_EXCESS_KURTOSIS`). They "
        "read the out-of-fold predictions when cross-validation ran, else the validation rows; "
        "never the test set."),
    meaning=(
        "A curve in the errors means the model misses a shape in the data, such as a "
        "threshold or a plateau. Errors that grow with the prediction mean one error band "
        "does not fit everyone: the model is less precise for people with high predicted "
        "values. Skewed or heavy-tailed errors matter mainly for the confidence intervals of "
        "a linear model's coefficients, which assume roughly normal errors; that is said "
        "beside the check."),
    verification=(
        "`tests/r/model_validity_reference.R` refits the cubic with `lm` and its F test, the "
        "Spearman correlation, and $G_1$/$G_2$ as e1071's type 2 in base R; "
        "`tests/test_model_validity_matches_r.py` pins them (largest difference 5e-16)."),
    rows=(TableRow("residual_pattern, spread_vs_fitted, residual_qq", "custom (application code, ml/model_validity.py) using NumPy and SciPy 1.18.0",
                   "R 4.6.0 lm() + F test, cor(method = 'spearman'), e1071 type-2 skewness and kurtosis in base R (tests/r/model_validity_reference.R), pinned in tests/test_model_validity_matches_r.py; worked example agrees with R 4.6.0"),),
    r_scripts=("tests/r/model_validity_reference.R",),
    pytests=("tests/test_model_validity_matches_r.py", "tests/test_validity_checks_from_known_truth.py"),
    conventions=(
        Convention("Cut points are the app's",
                   "The 5% share with $p < 0.01$, $\\lvert\\rho\\rvert \\ge 0.30$, $\\lvert G_1\\rvert > 1$ and "
                   "$G_2 > 3$ are reading rules stated in every sentence that uses them, not published "
                   "standards. The spread rule is the coach's existing one; the Q–Q cut points pass "
                   "Laplace errors (excess kurtosis 3) and warn on $t$ with 5 df (6)."),
        Convention("No formal heteroscedasticity test",
                   "Breusch–Pagan or White tests give a p-value that grows significant with $n$ for "
                   "any small departure; the app reports an effect size ($\\rho$) instead."),
    ),
    references=("Joanes DN, Gill CA. The Statistician 1998;47:183-189 (adjusted skewness and kurtosis).",
                "Cook RD, Weisberg S. Residuals and Influence in Regression. 1982."),
    example=Example(
        data=(T(("$i$", *(str(i) for i in range(1, 11))),
                (r"$\hat y_i$", *range(1, 11)), ("$r_i$", *_RES[:10]), align="l" + "r" * 10),
              T(("$i$", *(str(i) for i in range(11, 21))),
                (r"$\hat y_i$", *range(11, 21)), ("$r_i$", *_RES[10:]), align="l" + "r" * 10)),
        data_note=r"Twenty rows; $y = \hat y + r$. The residuals alternate in sign and grow in steps of 0.25.",
        code=(
            "import numpy as np\n"
            "from ml.model_validity import residual_pattern, residual_qq, spread_vs_fitted\n"
            "i = np.arange(1, 21)\n"
            "yhat = i.astype(float)\n"
            "y = yhat + (-1.0) ** i * 0.25 * np.ceil(i / 2)\n"
            "spread, qq, pattern = spread_vs_fitted(y, yhat), residual_qq(y, yhat), residual_pattern(y, yhat)\n"
            "result = {'spread_rho': spread.value, 'spread_warns': float(spread.status == 'warn'),\n"
            "          'G1': qq.plot['skew'], 'G2': qq.plot['excess_kurtosis'],\n"
            "          'qq_warns': float(qq.status == 'warn'),\n"
            "          'pattern (not worked through here)': f\"{pattern.cell}: {pattern.reason}\"}"),
        steps=(
            S(r"$\lvert r\rvert$ rises with $\hat y$ in tied pairs; pair $k$ gets the mean rank of $2k-1$ and $2k$", r"\operatorname{rank}\lvert r\rvert = (1.5,\ 1.5,\ 3.5,\ 3.5,\ \dots,\ 19.5,\ 19.5)"),
            S(r"Pearson on the ranks: $\sum \operatorname{rank}\lvert r\rvert\cdot\operatorname{rank}\hat y = 2865$, $\sum \operatorname{rank}\lvert r\rvert^2 = 2865$, $\sum\operatorname{rank}\hat y^2 = 2870$, $n\bar R^2 = 2205$",
              r"\rho = \frac{660}{\sqrt{660\cdot 665}} = 0.996234"),
            S(r"$\lvert\rho\rvert \ge 0.30$, so the spread check warns", r"1"),
            S("The residuals are symmetric about 0", r"G_1 = 0"),
            S("Moments", r"m_2 = \tfrac{2\cdot 0.25^2\cdot 385}{20} = 2.40625,\quad m_4 = \tfrac{2\cdot 0.25^4\cdot 25333}{20} = 9.895703"),
            S("Excess kurtosis", r"g_2 = 9.895703 / 2.40625^2 - 3 = -1.290909"),
            S("Adjusted", r"G_2 = \frac{21\cdot(-1.290909) + 6}{18\cdot 17}\cdot 19 = -1.310695"),
            S("Both inside the cut points, so the Q–Q check passes", r"0"),
        ),
        r_code=(
            "i <- 1:20; p <- i; r <- (-1)^i * 0.25 * ceiling(i / 2); n <- 20; d <- r - mean(r)\n"
            "g1 <- mean(d^3) / mean(d^2)^1.5; g2 <- mean(d^4) / mean(d^2)^2 - 3\n"
            "c(spread_rho = cor(abs(r), p, method = 'spearman'), spread_warns = 1, G1 = g1 * sqrt(n * (n - 1)) / (n - 2), G2 = ((n + 1) * g2 + 6) * (n - 1) / ((n - 2) * (n - 3)), qq_warns = 0)"),
        values=(
            Value("spread_rho", r"Spearman $\rho$ of $\lvert r\rvert$ with $\hat y$", math.sqrt(660 / 665)),
            Value("spread_warns", "Spread check warns (1 = yes)", 1),
            Value("G1", "Adjusted skewness $G_1$", 0.0),
            Value("G2", "Adjusted excess kurtosis $G_2$", _G2),
            Value("qq_warns", "Q–Q check warns (1 = yes)", 0),
        ),
        note=("The pattern check's cubic fit is shown live but not worked through step by step; "
              "tests/r/model_validity_reference.R checks it against lm()."),
    ),
)

VALIDITY_FIT = Entry(
    anchor="validity-fit-checks",
    title="Validity checks on the fit: overfitting gap, fold stability, influential rows, events per parameter, separation",
    group="validity",
    summary="Checks on how the model was fitted rather than on its errors: training-versus-unseen gap, folds that disagree more than chance, single rows that move the fit, too few events per predictor, and outcomes a predictor splits perfectly.",
    surfaces=("Train & Compare: Validity",),
    kind="custom",
    formula=(
        F(r"\text{gap} = s_{\text{train}} - s_{\text{unseen}}",
          "warns above 0.10 ($R^2$) or 0.05 (AUC, accuracy); not applicable to random forests and extra trees, which fit their training rows by design"),
        F(r"\text{fold stability} = \frac{\mathrm{SD}(\text{fold scores})}{\mathrm{SD}(\text{score on 200 random subsets of fold size})}",
          "subsets of the pooled out-of-fold rows, seed 0; warns above 2"),
        F(r"D_i = \frac{e_i^2\, h_i}{p\, s^2\,(1 - h_i)^2},\qquad s^2 = \frac{\mathrm{SSE}}{n - p}",
          "Cook's distance on the training rows; $h_i$ is the leverage, $p$ the number of coefficients; warns when any $D_i$ exceeds the median of $F(p,\\ n-p)$"),
        F(r"\mathrm{EPP} = \frac{\text{rarer-class count}}{\text{predictor columns after preprocessing}}", "warns below 10"),
        F(r"\max_{b\,\in\,[-1,1]^{p}} \sum_i s_i\, x_i^{\top} b \quad\text{subject to}\quad s_i\, x_i^{\top} b \ge 0",
          "separation: $s_i = \\pm 1$ by class, $x_i$ with the intercept; a positive optimum means some direction splits the classes"),
        F(r"\text{complete} \iff \exists\, b:\ s_i\, x_i^{\top} b \ge 1 \ \text{for every } i",
          "otherwise quasi-complete: every separating direction leaves some rows on the boundary (Albert & Anderson 1984)"),
    ),
    implementation=(
        "The application's own code: `ml/model_validity.py` `overfitting_gap`, `fold_stability`, "
        "`cooks_distance` (pseudo-inverse fit, `scipy.stats.f.ppf(0.5, p, n − p)`), "
        "`events_per_parameter` and `separation` (`scipy.optimize.linprog(method='highs')` on "
        "standardized predictors, the approach of Konis 2007, then a second, feasibility linear "
        "program that decides complete versus quasi-complete). Cut points are module "
        "constants (`GAP_LIMITS`, `STABILITY_MAX_RATIO`, `COOK_F_QUANTILE`, `EPP_MIN`)."),
    meaning=(
        "A large gap says the model learned its training rows better than the population. "
        "Folds that disagree more than chance say the fit depends on which rows it saw. A row "
        "above Cook's cut moves the coefficients past the edge of their 50% confidence region "
        "on its own: check it for an entry error before anything else. Fewer than 10 events "
        "per predictor column makes coefficients unstable (Peduzzi et al., 1996). Under "
        "separation the maximum-likelihood coefficients are infinite, so any finite estimate "
        "comes from the solver or a penalty."),
    verification=(
        "`tests/r/model_validity_reference.R` checks Cook's distance against "
        "`cooks.distance(lm)` with `qf(0.5, p, n − p)`, the fold SD with `sd()`, events per "
        "parameter and the overfitting gap; `tests/test_model_validity_matches_r.py` pins them. "
        "Fold stability's random subsets are checked by behavior in "
        "`tests/test_validity_checks_from_known_truth.py`, and the separation check in "
        "`tests/test_separation_is_named_for_what_it_is.py`; R reproduces the worked example's "
        "one-predictor separation cases from the sorted values."),
    rows=(TableRow("overfitting_gap, events_per_parameter, cooks_distance", "custom (application code, ml/model_validity.py) using SciPy 1.18.0",
                   "R 4.6.0 cooks.distance(lm), qf(), sd() (tests/r/model_validity_reference.R), pinned in tests/test_model_validity_matches_r.py; worked example agrees with R 4.6.0"),
          TableRow("fold_stability, separation", "custom (application code, ml/model_validity.py) using NumPy and SciPy linprog",
                   "behavior on constructed cases (tests/test_validity_checks_from_known_truth.py, tests/test_separation_is_named_for_what_it_is.py); separation's one-predictor cases agree with R 4.6.0 in the worked example")),
    r_scripts=("tests/r/model_validity_reference.R",),
    pytests=("tests/test_model_validity_matches_r.py", "tests/test_validity_checks_from_known_truth.py",
             "tests/test_separation_is_named_for_what_it_is.py"),
    conventions=(
        Convention("Cook's cut: median of $F$ versus $4/n$ or 1",
                   "Common rules flag $D > 1$ or $D > 4/n$. The app uses Cook's own reference, the "
                   "median of $F(p,\\ n-p)$, which is about 1 for large $n$ and lower for small $n$. "
                   "The EDA influence screen counts $D > 1$ (see *Leverage and Cook's distance*)."),
        Convention("Ten events per parameter",
                   "Ten is Peduzzi's rule of thumb; Riley et al. (2019) give sample-size criteria "
                   "that depend on the outcome rate and expected fit, and often ask for more."),
    ),
    references=("Cook RD. Detection of influential observation in linear regression. Technometrics 1977;19:15-18.",
                "Peduzzi P, et al. J Clin Epidemiol 1996;49:1373-1379.",
                "Konis K. Linear programming algorithms for detecting separated data in binary logistic regression models. DPhil thesis, Oxford, 2007."),
    example=Example(
        data=(
            T(("Check", "Input"), ("Overfitting gap", "R² 0.92 on training rows, 0.78 out of fold (a ridge model)"),
              ("Events per parameter", "30 events, 170 non-events, 4 predictor columns"),
              ("Separation A", "$x = 1, 2, 3, 4$; $y = 0, 0, 1, 1$"),
              ("Separation B", "$x = 1, 2, 3, 3, 4, 5$; $y = 0, 0, 0, 1, 1, 1$"), align="ll"),
            T(("$i$", "$x_i$", "$y_i$"), (1, 0, 1), (2, 1, 2), (3, 2, 2), (4, 3, 4), (5, 4, 5), (6, 8, 4),
              caption="Influence: one predictor, six training rows"),
        ),
        code=(
            "import numpy as np\n"
            "from ml.model_validity import cooks_distance, events_per_parameter, overfitting_gap, separation\n"
            "gap = overfitting_gap('ridge', 'R2', 0.92, 0.78, 'out-of-fold rows')\n"
            "epp = events_per_parameter(np.array([1] * 30 + [0] * 170), 4)\n"
            "cook = cooks_distance(np.array([[0.], [1], [2], [3], [4], [8]]), np.array([1, 2, 2, 4, 5, 4.]))\n"
            "result = {'gap': gap.value, 'gap_warns': float(gap.status == 'warn'),\n"
            "          'epp': epp.value, 'epp_warns': float(epp.status == 'warn'),\n"
            "          'cook_max': cook.value, 'cook_cut': cook.plot['cut'],\n"
            "          'rows_above_cut': int((cook.plot['cook'] > cook.plot['cut']).sum())}\n"
            "sep_a = separation(np.array([[1.], [2], [3], [4]]), np.array([0, 0, 1, 1]))\n"
            "sep_b = separation(np.array([[1.], [2], [3], [3], [4], [5]]), np.array([0, 0, 0, 1, 1, 1]))\n"
            "result.update({'A separated': float(sep_a.status == 'warn'), 'A complete': float(sep_a.cell == 'complete'),\n"
            "               'B separated': float(sep_b.status == 'warn'), 'B complete': float(sep_b.cell == 'complete'),\n"
            "               'B kind': sep_b.cell})"),
        steps=(
            S("Gap, above the 0.10 allowed for $R^2$, so it warns (1)", r"0.92 - 0.78 = 0.14"),
            S("Events per parameter, below 10, so it warns (1)", r"30 / 4 = 7.5"),
            S(r"Least squares: $\bar x = \bar y = 3$, $\sum(x-\bar x)^2 = 40$, $\sum(x-\bar x)(y-\bar y) = 16$", r"\hat y = 1.8 + 0.4\,x"),
            S("Residuals and error variance", r"e = (-0.8,\ -0.2,\ -0.6,\ 1.0,\ 1.6,\ -1.0),\quad s^2 = 5.6/4 = 1.4"),
            S("Leverage of row 6 ($x = 8$)", r"h_6 = \tfrac{1}{6} + \tfrac{25}{40} = \tfrac{19}{24}"),
            S("Its Cook's distance, the largest", r"D_6 = \frac{1^2\cdot 19/24}{2\cdot 1.4\cdot (5/24)^2} = \frac{456}{70} = 6.514286"),
            S(r"Cut: the median of $F(2,\,4)$; for 2 numerator df it is $\tfrac{\nu}{2}(2^{2/\nu} - 1)$", r"2(\sqrt{2} - 1) = 0.828427"),
            S("Rows above the cut", r"1"),
            S("Separation A: the largest $x$ without the event (2) is below the smallest with it (3), so every row is strictly on its side",
              r"\text{separated} = 1,\quad \text{complete} = 1"),
            S("Separation B: both outcomes have $x = 3$, so any dividing point leaves rows on it",
              r"\text{separated} = 1,\quad \text{complete} = 0 \ (\text{quasi-complete})"),
        ),
        r_code=(
            "x <- c(0, 1, 2, 3, 4, 8); y <- c(1, 2, 2, 4, 5, 4); D <- cooks.distance(lm(y ~ x))\n"
            "sep <- function(x, y) c(max(x[y == 0]) <= min(x[y == 1]), max(x[y == 0]) < min(x[y == 1]))   # one predictor, events on the right\n"
            "a <- sep(1:4, c(0, 0, 1, 1)); b <- sep(c(1, 2, 3, 3, 4, 5), c(0, 0, 0, 1, 1, 1))\n"
            "c(gap = 0.92 - 0.78, gap_warns = 1, epp = 30 / 4, epp_warns = 1, cook_max = max(D), cook_cut = qf(0.5, 2, 4), rows_above_cut = sum(D > qf(0.5, 2, 4)),\n"
            "  `A separated` = a[1], `A complete` = a[2], `B separated` = b[1], `B complete` = b[2])"),
        values=(
            Value("gap", "Overfitting gap ($R^2$)", 0.92 - 0.78),
            Value("gap_warns", "Gap check warns (1 = yes)", 1),
            Value("epp", "Events per parameter", 30 / 4),
            Value("epp_warns", "Events check warns (1 = yes)", 1),
            Value("cook_max", "Largest Cook's distance", 456 / 70, tol=1e-9),
            Value("cook_cut", "Cut: median of $F(2, 4)$", 2 * (math.sqrt(2) - 1)),
            Value("rows_above_cut", "Rows above the cut", 1),
            Value("A separated", "Separation A found (1 = yes)", 1),
            Value("A complete", "Separation A complete (1 = yes)", 1),
            Value("B separated", "Separation B found (1 = yes)", 1),
            Value("B complete", "Separation B complete (1 = yes)", 0),
        ),
        note=("Fold stability draws random subsets and is not shown here. With one predictor, "
              "separation can be read from the sorted values, which is how R checks it here; with "
              "several, the app needs its two linear programs."),
    ),
)

ENTRIES = (VALIDITY_RESIDUALS, VALIDITY_FIT)
