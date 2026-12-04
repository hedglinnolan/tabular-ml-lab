"""Technical FAQ: the validity checks on Train & Compare."""
from __future__ import annotations

import math

from ml.technical_faq.model import Convention, Entry, Example, TableRow, Value

# Twenty residuals ±0.25, ±0.5, …, ±2.5 (exact in binary, so ties survive
# y − ŷ), alternating in sign along the prediction 1…20.
_N = 20
_M2 = 2 * 0.0625 * 385 / _N
_M4 = 2 * 0.25 ** 4 * 25333 / _N
_G2_SMALL = _M4 / _M2 ** 2 - 3
_G2 = ((_N + 1) * _G2_SMALL + 6) * (_N - 1) / ((_N - 2) * (_N - 3))

VALIDITY_RESIDUALS = Entry(
    anchor="validity-residual-checks",
    title="Validity checks on residuals: pattern, spread and Q–Q",
    group="validity",
    summary="Three checks on the errors a regression model makes on rows it did not train on: a curve in the errors, errors that grow with the prediction, and skewed or heavy-tailed errors.",
    surfaces=("Train & Compare: Validity (continuous outcome)",),
    kind="custom",
    formula=(
        "Out-of-fold (or validation) residuals r_i = y_i − ŷ_i;  needs n ≥ 20\n"
        "Pattern:  z = (ŷ − mean ŷ)/SD₀(ŷ); regress r on (1, z, z², z³); share = R² of that fit;\n"
        "          F = (share/3) / ((1 − share)/(n − 4)) on (3, n − 4) df.\n"
        "          Warn when share ≥ 0.05 and p < 0.01 (a straight-line part is named separately)\n"
        "Spread:   ρ = Spearman correlation of |r_i| with ŷ_i;  warn when |ρ| ≥ 0.30\n"
        "Q–Q:      G₁ = adjusted skewness, G₂ = adjusted excess kurtosis (bias-corrected, SAS/SPSS 'type 2');\n"
        "          warn when |G₁| > 1 or G₂ > 3; the plot shows standardized residuals against Φ⁻¹((i − 0.5)/n)"),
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
        "Spearman correlation, and G₁/G₂ as e1071's type 2 in base R; "
        "`tests/test_model_validity_matches_r.py` pins them (largest difference 5e-16)."),
    rows=(TableRow("residual_pattern, spread_vs_fitted, residual_qq", "custom (application code, ml/model_validity.py) using NumPy and SciPy 1.18.0",
                   "R 4.6.0 lm() + F test, cor(method = 'spearman'), e1071 type-2 skewness and kurtosis in base R (tests/r/model_validity_reference.R), pinned in tests/test_model_validity_matches_r.py; worked example hand = live = R"),),
    r_scripts=("tests/r/model_validity_reference.R",),
    pytests=("tests/test_model_validity_matches_r.py", "tests/test_validity_checks_from_known_truth.py"),
    conventions=(
        Convention("Cut points are the app's",
                   "The 5% share with p < 0.01, |ρ| ≥ 0.30, |G₁| > 1 and G₂ > 3 are reading "
                   "rules stated in every sentence that uses them, not published standards. "
                   "The spread rule is the coach's existing one; the Q–Q cut points pass Laplace "
                   "errors (excess kurtosis 3) and warn on t with 5 df (6)."),
        Convention("No formal heteroscedasticity test",
                   "Breusch–Pagan or White tests give a p-value that grows significant with n for "
                   "any small departure; the app reports an effect size (ρ) instead."),
    ),
    references=("Joanes DN, Gill CA. The Statistician 1998;47:183-189 (G₁, G₂).",
                "Cook RD, Weisberg S. Residuals and Influence in Regression. 1982."),
    example=Example(
        data=("Twenty rows. Predictions ŷ = 1, 2, …, 20. Residuals alternate in sign and grow in "
              "steps of 0.25: −0.25, +0.25, −0.5, +0.5, …, −2.5, +2.5, so y = ŷ + r."),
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
            "          'pattern (not repeated by hand)': f\"{pattern.cell}: {pattern.reason}\"}"),
        hand=(
            "**Spread.** |r| = 0.25, 0.25, 0.5, 0.5, …, 2.5, 2.5 rises with ŷ in tied pairs. Pair k "
            "shares ranks 2k − 1 and 2k, so both get 2k − 0.5; ŷ has ranks 1…20. Pearson on the "
            "ranks: Σ(rank|r| · rank ŷ) = Σₖ (2k − 0.5)(4k − 1) = 2865; Σ rank|r|² = 2865; "
            "Σ rank ŷ² = 2870; 20 · 10.5² = 2205. ρ = 660/√(660 · 665) = √(660/665) = **0.996234** "
            "≥ 0.30, so the check warns (**1**).\n\n"
            "**Q–Q.** The residuals are symmetric about 0, so G₁ = **0**. With n = 20: "
            "m₂ = 2 · 0.25² · (1² + … + 10²)/20 = 2.40625; m₄ = 2 · 0.25⁴ · (1⁴ + … + 10⁴)/20 = "
            "2 · 0.00390625 · 25333/20 = 9.895703. g₂ = m₄/m₂² − 3 = −1.290909. "
            "G₂ = ((n + 1)g₂ + 6)(n − 1)/((n − 2)(n − 3)) = (21 · −1.290909 + 6) · 19/306 = "
            "**−1.310695**. Both inside the cut points: the check passes (**0**)."),
        r_code=(
            "i <- 1:20; p <- i; r <- (-1)^i * 0.25 * ceiling(i / 2); n <- 20; d <- r - mean(r)\n"
            "g1 <- mean(d^3) / mean(d^2)^1.5; g2 <- mean(d^4) / mean(d^2)^2 - 3\n"
            "c(spread_rho = cor(abs(r), p, method = 'spearman'), spread_warns = 1, G1 = g1 * sqrt(n * (n - 1)) / (n - 2), G2 = ((n + 1) * g2 + 6) * (n - 1) / ((n - 2) * (n - 3)), qq_warns = 0)"),
        values=(
            Value("spread_rho", "Spearman ρ of |residual| with prediction", math.sqrt(660 / 665)),
            Value("spread_warns", "Spread check warns (1 = yes)", 1),
            Value("G1", "Adjusted skewness G₁", 0.0),
            Value("G2", "Adjusted excess kurtosis G₂", _G2),
            Value("qq_warns", "Q–Q check warns (1 = yes)", 0),
        ),
        note=("The pattern check's cubic fit is shown live but not repeated by hand; "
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
        "Overfitting gap = score on training rows − score on unseen rows; warn above 0.10 (R²) or 0.05 (AUC, accuracy);\n"
        "  not applicable to random forests and extra trees, which fit their training rows by design\n"
        "Fold stability = SD of fold scores / SD of the score over 200 random subsets of the pooled\n"
        "  out-of-fold rows the size of a fold (seed 0); warn above 2\n"
        "Cook's distance D_i = e_i² h_i / (p s² (1 − h_i)²),  s² = SSE/(n − p),  h_i = leverage, p = coefficients;\n"
        "  read on the training rows; warn when any D_i > median of F(p, n − p)\n"
        "Events per parameter = rarer-class count / predictor columns after preprocessing; warn below 10\n"
        "Separation: linear program max Σ s_i x_iᵀb subject to s_i x_iᵀb ≥ 0, −1 ≤ b ≤ 1 (s_i = ±1);\n"
        "  a positive optimum means some direction splits the classes"),
    implementation=(
        "The application's own code: `ml/model_validity.py` `overfitting_gap`, `fold_stability`, "
        "`cooks_distance` (pseudo-inverse fit, `scipy.stats.f.ppf(0.5, p, n − p)`), "
        "`events_per_parameter` and `separation` (`scipy.optimize.linprog(method='highs')` on "
        "standardized predictors, the approach of Konis 2007). Cut points are module "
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
        "Fold stability's random subsets and the separation linear program are checked by "
        "behavior in `tests/test_validity_checks_from_known_truth.py`, not against R."),
    rows=(TableRow("overfitting_gap, events_per_parameter, cooks_distance", "custom (application code, ml/model_validity.py) using SciPy 1.18.0",
                   "R 4.6.0 cooks.distance(lm), qf(), sd() (tests/r/model_validity_reference.R), pinned in tests/test_model_validity_matches_r.py; worked example hand = live = R"),
          TableRow("fold_stability, separation", "custom (application code, ml/model_validity.py) using NumPy and SciPy linprog",
                   "behavior on constructed cases (tests/test_validity_checks_from_known_truth.py); not compared with R")),
    r_scripts=("tests/r/model_validity_reference.R",),
    pytests=("tests/test_model_validity_matches_r.py", "tests/test_validity_checks_from_known_truth.py"),
    conventions=(
        Convention("Cook's cut: median of F versus 4/n or 1",
                   "Common rules flag D > 1 or D > 4/n. The app uses Cook's own reference, the "
                   "median of F(p, n − p), which is about 1 for large n and lower for small n. "
                   "The EDA influence screen counts D > 1 (see *Leverage and Cook's distance*)."),
        Convention("Ten events per parameter",
                   "Ten is Peduzzi's rule of thumb; Riley et al. (2019) give sample-size criteria "
                   "that depend on the outcome rate and expected fit, and often ask for more."),
    ),
    references=("Cook RD. Detection of influential observation in linear regression. Technometrics 1977;19:15-18.",
                "Peduzzi P, et al. J Clin Epidemiol 1996;49:1373-1379.",
                "Konis K. Linear programming algorithms for detecting separated data in binary logistic regression models. DPhil thesis, Oxford, 2007."),
    example=Example(
        data=("Gap: R² 0.92 on the training rows, 0.78 out of fold (a ridge model). Events: 30 events "
              "and 170 non-events over 4 predictor columns. Influence: x = (0, 1, 2, 3, 4, 8), "
              "y = (1, 2, 2, 4, 5, 4)."),
        code=(
            "import numpy as np\n"
            "from ml.model_validity import cooks_distance, events_per_parameter, overfitting_gap\n"
            "gap = overfitting_gap('ridge', 'R2', 0.92, 0.78, 'out-of-fold rows')\n"
            "epp = events_per_parameter(np.array([1] * 30 + [0] * 170), 4)\n"
            "cook = cooks_distance(np.array([[0.], [1], [2], [3], [4], [8]]), np.array([1, 2, 2, 4, 5, 4.]))\n"
            "result = {'gap': gap.value, 'gap_warns': float(gap.status == 'warn'),\n"
            "          'epp': epp.value, 'epp_warns': float(epp.status == 'warn'),\n"
            "          'cook_max': cook.value, 'cook_cut': cook.plot['cut'],\n"
            "          'rows_above_cut': int((cook.plot['cook'] > cook.plot['cut']).sum())}"),
        hand=(
            "**Gap.** 0.92 − 0.78 = **0.14**, above the 0.10 allowed for R²: warns (**1**).\n\n"
            "**Events per parameter.** 30 events in the rarer class / 4 columns = **7.5**, below 10: "
            "warns (**1**).\n\n"
            "**Cook's distance.** x̄ = 3, ȳ = 3, Σ(x − x̄)² = 40, Σ(x − x̄)(y − ȳ) = 16, so the line is "
            "ŷ = 1.8 + 0.4x and the residuals are (−0.8, −0.2, −0.6, 1.0, 1.6, −1.0). SSE = 5.6 and "
            "s² = 5.6/(6 − 2) = 1.4. The last row (x = 8) has leverage h = 1/6 + 25/40 = 19/24, so "
            "D = 1² · (19/24)/(2 · 1.4 · (5/24)²) = 456/70 = **6.514286**, the largest. The cut is "
            "the median of F(2, 4); for 2 numerator df the median is ν(2^{2/ν} − 1)/2 = "
            "2(√2 − 1) = **0.828427**. **1** row is above it."),
        r_code=(
            "x <- c(0, 1, 2, 3, 4, 8); y <- c(1, 2, 2, 4, 5, 4); D <- cooks.distance(lm(y ~ x))\n"
            "c(gap = 0.92 - 0.78, gap_warns = 1, epp = 30 / 4, epp_warns = 1, cook_max = max(D), cook_cut = qf(0.5, 2, 4), rows_above_cut = sum(D > qf(0.5, 2, 4)))"),
        values=(
            Value("gap", "Overfitting gap (R²)", 0.92 - 0.78),
            Value("gap_warns", "Gap check warns (1 = yes)", 1),
            Value("epp", "Events per parameter", 30 / 4),
            Value("epp_warns", "Events check warns (1 = yes)", 1),
            Value("cook_max", "Largest Cook's distance", 456 / 70, tol=1e-9),
            Value("cook_cut", "Cut: median of F(2, 4)", 2 * (math.sqrt(2) - 1)),
            Value("rows_above_cut", "Rows above the cut", 1),
        ),
        note=("Fold stability draws random subsets and is not shown here. Separation is a linear "
              "program: the verdict (warn or pass) is reliable, but on completely separated data "
              "the solver can return a boundary solution, and the cell then says "
              "'quasi-complete'."),
    ),
)

ENTRIES = (VALIDITY_RESIDUALS, VALIDITY_FIT)
