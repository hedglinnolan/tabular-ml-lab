"""Technical FAQ: calibration, the C-statistic and decision curves."""
from __future__ import annotations

import math

from ml.technical_faq.model import Convention, Entry, Example, TableRow, Value

_P = (0.12, 0.18, 0.33, 0.37, 0.55, 0.64, 0.66, 0.82, 0.86, 0.93)
_Y = (0, 1, 0, 0, 1, 1, 0, 1, 1, 1)

CALIBRATION_CURVE = Entry(
    anchor="calibration-curve-brier-ece",
    title="Calibration curve, Brier score, ECE and MCE",
    group="calibration",
    summary="Whether predicted risks match observed event rates: the reliability curve over ten risk bins, the Brier score, and the average (ECE) and largest (MCE) gap between predicted and observed.",
    surfaces=("Train & Compare: Final estimate on the test set", "Report Export"),
    kind="custom",
    formula=(
        "Bins: [0, 0.1), [0.1, 0.2), …, [0.9, 1.0]   (ten equal widths; the last bin includes 1)\n"
        "For bin b with n_b rows:  p̄_b = mean predicted risk,  ō_b = observed event rate\n"
        "ECE   = Σ_b (n_b / n) · |ō_b − p̄_b|        (empty bins skipped)\n"
        "MCE   = max_b |ō_b − p̄_b|\n"
        "Brier = (1/n) Σ (p_i − y_i)²"),
    implementation=(
        "The application's own code: `ml/calibration.py` `calibration_classification(y_true, "
        "y_proba, n_bins=10)`. Bins are left-closed with edges `numpy.linspace(0, 1, 11)`; the "
        "last bin is closed on both sides. The curve plots ō_b against p̄_b for the non-empty "
        "bins. It is computed on the test rows of the models marked for the paper, for a "
        "two-class outcome."),
    meaning=(
        "A point above the diagonal means more events than predicted in that risk band; below "
        "means fewer. Brier is the mean squared error of the risk: 0 is perfect, and always "
        "predicting the event rate p̄ scores p̄(1 − p̄) (0.09 for a 10% outcome), which is the "
        "number to beat. ECE is the average distance of the curve from the diagonal, weighted "
        "by how many rows are in each band; MCE is the worst band. With few rows per bin both "
        "are noisy: a bin of 2 rows can only show 0%, 50% or 100%."),
    verification=(
        "`tests/r/calibration_curve_reference.R` recomputes the bins with `cut(right = FALSE)` "
        "and `tapply`, and the Brier score as `rms::val.prob` defines it, in base R; "
        "`tests/test_calibration_curve_matches_r.py` pins them (largest difference 1.1e-16)."),
    rows=(TableRow("calibration_classification (bins, Brier, ECE, MCE)", "custom (application code, ml/calibration.py)",
                   "R 4.6.0 cut()/tapply() and the rms::val.prob Brier definition (tests/r/calibration_curve_reference.R), pinned in tests/test_calibration_curve_matches_r.py; worked example hand = live = R"),),
    r_scripts=("tests/r/calibration_curve_reference.R",),
    pytests=("tests/test_calibration_curve_matches_r.py",),
    conventions=(
        Convention("Equal-width versus equal-count bins",
                   "The app uses ten equal-width bins, so a well-separated model leaves some "
                   "bins empty and others small. Equal-count bins (deciles of predicted risk) "
                   "or a smoothed curve (loess, as `rms::val.prob` draws) are common "
                   "alternatives, and ECE changes with the binning. The validity matrix's "
                   "small reliability plot uses equal-count groups instead."),
    ),
    references=("Van Calster B, et al. A calibration hierarchy for risk models was defined: from utopia to empirical data. J Clin Epidemiol 2016;74:167-176.",
                "Brier GW. Verification of forecasts expressed in terms of probability. 1950.",
                "Naeini MP, Cooper GF, Hauskrecht M. Obtaining well calibrated probabilities using Bayesian binning. AAAI 2015 (ECE, MCE)."),
    example=Example(
        data=("Ten rows. Predicted risk p = " + str(_P).replace(",)", ")") + "; observed "
              "y = " + str(_Y) + "."),
        code=(
            "import numpy as np\n"
            "from ml.calibration import calibration_classification\n"
            "p = np.array([0.12, 0.18, 0.33, 0.37, 0.55, 0.64, 0.66, 0.82, 0.86, 0.93])\n"
            "y = np.array([0, 1, 0, 0, 1, 1, 0, 1, 1, 1])\n"
            "c = calibration_classification(y, p)\n"
            "result = {'Brier': c.brier_score, 'ECE': c.ece, 'MCE': c.mce,\n"
            "          'bins_used': int((c.bin_counts > 0).sum())}"),
        hand=(
            "1. Bins with rows: [0.1, 0.2): 0.12, 0.18 → p̄ = 0.15, ō = 1/2. [0.3, 0.4): 0.33, "
            "0.37 → 0.35, 0/2. [0.5, 0.6): 0.55 → 0.55, 1/1. [0.6, 0.7): 0.64, 0.66 → 0.65, 1/2. "
            "[0.8, 0.9): 0.82, 0.86 → 0.84, 2/2. [0.9, 1.0]: 0.93 → 0.93, 1/1. That is **6** bins.\n"
            "2. Gaps |ō − p̄|: 0.35, 0.35, 0.45, 0.15, 0.16, 0.07.\n"
            "3. ECE = (2·0.35 + 2·0.35 + 1·0.45 + 2·0.15 + 2·0.16 + 1·0.07)/10 = 2.54/10 = **0.254**; "
            "MCE = **0.45**.\n"
            "4. Brier: (p − y)² = 0.0144, 0.6724, 0.1089, 0.1369, 0.2025, 0.1296, 0.4356, 0.0324, "
            "0.0196, 0.0049; their mean is 1.7572/10 = **0.17572**."),
        r_code=(
            "y <- c(0, 1, 0, 0, 1, 1, 0, 1, 1, 1); p <- c(.12, .18, .33, .37, .55, .64, .66, .82, .86, .93)\n"
            "b <- cut(p, seq(0, 1, 0.1), right = FALSE, include.lowest = TRUE); g <- abs(tapply(y, b, mean) - tapply(p, b, mean)); n <- table(b)\n"
            "c(Brier = mean((p - y)^2), ECE = sum(n * g, na.rm = TRUE) / length(y), MCE = max(g, na.rm = TRUE), bins_used = sum(n > 0))"),
        values=(
            Value("Brier", "Brier score", 1.7572 / 10),
            Value("ECE", "ECE", 2.54 / 10),
            Value("MCE", "MCE", 0.45),
            Value("bins_used", "Non-empty bins", 6),
        ),
    ),
)

# Two risk groups make the logistic fits solvable by hand: the slope model is
# saturated, and calibration-in-the-large is a quadratic in exp(a).
_X1, _X2 = -math.log(4.0), math.log(1.5)          # logit(0.2), logit(0.6)
_SLOPE = (math.log(1.5) - math.log(2 / 3)) / (_X2 - _X1)
_I01 = 1.2 * (_X1 + _X2)
_DET = 2.4 * 1.2 * (_X1 ** 2 + _X2 ** 2) - _I01 ** 2
_CITL = -0.5 * math.log(0.375)
_UQ1 = 0.25 / math.sqrt(0.375)
_PI1 = _UQ1 / (1 + _UQ1)

CALIBRATION_SLOPE = Entry(
    anchor="calibration-slope-and-citl",
    title="Calibration slope and calibration-in-the-large",
    group="calibration",
    summary="Two logistic fits of the outcome on the logit of predicted risk: the slope (1 is ideal; below 1, risks too extreme) and calibration-in-the-large (0 is ideal; above 0, risks too low on average).",
    surfaces=("Train & Compare: Performance on unseen data (table)", "Train & Compare: Validity",
              "Train & Compare: Final estimate on the test set (calibration figure)", "Report Export"),
    kind="custom",
    formula=(
        "lp_i = logit(p_i) = log(p_i / (1 − p_i)),   p clipped to [1e−8, 1 − 1e−8]\n"
        "Slope:  logit P(y_i = 1) = a + b · lp_i          → calibration slope = b̂\n"
        "CITL:   logit P(y_i = 1) = a + 1 · lp_i  (offset) → calibration-in-the-large = â\n"
        "Both by maximum likelihood (IRLS); SE from the inverse Fisher information;\n"
        "validity check warns when |b̂ − 1| > 0.20 and 1 ∉ b̂ ± 1.96 SE, or |â| > 0.20 and 0 ∉ â ± 1.96 SE"),
    implementation=(
        "The application's own code, in two places that compute the same fits: "
        "`ml/model_validity.py` `calibration_fit` (the performance table and the validity "
        "matrix, with standard errors) and `ml/calibration.py` `weak_calibration` (the test-set "
        "calibration figure). Both run unpenalized IRLS in NumPy, the algorithm of R's `glm`, "
        "and return no value (not 0 and 1) when a fit does not converge, as under separation."),
    meaning=(
        "Calibration-in-the-large asks whether the risks are right on average: +0.3 means the "
        "observed odds of the event are about e^0.3 = 1.35 times the predicted odds. The slope "
        "asks whether the spread is right: a slope of 0.7 says predicted risks are too far "
        "from the average (too extreme), the usual sign of overfitting; above 1, too timid. "
        "Both are read on rows the model did not train on."),
    verification=(
        "`tests/r/calibration_slope_reference.R` and `tests/r/calibration_reference.R` fit "
        "`glm(y ~ qlogis(p), binomial)` and `glm(y ~ offset(qlogis(p)), binomial)` in R; "
        "`tests/test_calibration_intercept_is_calibration_in_the_large.py` and "
        "`tests/test_validity_checks_from_known_truth.py` pin the estimates and standard "
        "errors (largest difference 2.2e-16)."),
    rows=(TableRow("calibration_fit (ml/model_validity.py); weak_calibration (ml/calibration.py)",
                   "custom (application code; IRLS in NumPy)",
                   "R 4.6.0 glm(binomial) with and without offset (tests/r/calibration_slope_reference.R, tests/r/calibration_reference.R), pinned in tests/test_calibration_intercept_is_calibration_in_the_large.py, tests/test_validity_checks_from_known_truth.py; worked example hand = live = R"),),
    r_scripts=("tests/r/calibration_slope_reference.R", "tests/r/calibration_reference.R"),
    pytests=("tests/test_calibration_intercept_is_calibration_in_the_large.py", "tests/test_validity_checks_from_known_truth.py"),
    conventions=(
        Convention("Calibration-in-the-large: slope fixed at 1, not the joint intercept",
                   "The intercept of the slope model (a in a + b·lp) is sometimes reported as "
                   "the 'calibration intercept'. It depends on the slope, so it does not say "
                   "whether risks are too high or too low on average. The app reports the "
                   "intercept with the slope fixed at 1 (an offset), as Van Calster et al. "
                   "(2016) and Steyerberg define calibration-in-the-large. In the example "
                   "below the joint intercept would be 0.222 against calibration-in-the-large "
                   "0.490. `rms::val.prob` prints the joint intercept as 'Intercept'."),
    ),
    references=("Van Calster B, et al. J Clin Epidemiol 2016;74:167-176.",
                "Steyerberg EW. Clinical Prediction Models, 2nd ed. 2019, chapter 15.",
                "Cox DR. Two further applications of a model for binary regression. Biometrika 1958;45:562-565."),
    example=Example(
        data=("Ten rows in two risk groups. Five rows predicted at 0.2, of which 2 had the event; "
              "five rows predicted at 0.6, of which 3 had the event."),
        code=(
            "import numpy as np\n"
            "from ml.calibration import weak_calibration\n"
            "from ml.model_validity import calibration_fit\n"
            "p = np.repeat([0.2, 0.6], 5)\n"
            "y = np.array([1, 1, 0, 0, 0, 1, 1, 1, 0, 0])\n"
            "fit = calibration_fit(y, p)               # performance table, validity matrix\n"
            "citl_fig, slope_fig = weak_calibration(y, p)  # test-set calibration figure\n"
            "result = {'slope': fit['slope'], 'slope_se': fit['slope_se'],\n"
            "          'citl': fit['citl'], 'citl_se': fit['citl_se'],\n"
            "          'slope_figure': slope_fig, 'citl_figure': citl_fig}"),
        hand=(
            "Write x = logit(p): x₁ = logit 0.2 = −ln 4 = −1.386294 and x₂ = logit 0.6 = ln 1.5 = 0.405465.\n\n"
            "**Slope.** With two groups the slope model fits each group's observed rate exactly "
            "(0.4 and 0.6), so b̂ = (logit 0.6 − logit 0.4)/(x₂ − x₁) = (2 ln 1.5)/(ln 6) = "
            "0.810930/1.791759 = **0.452589**.\n\n"
            "**Its standard error.** The Fisher information is Σ n·π(1 − π)·[1, x; x, x²] with "
            "n·π(1 − π) = 5·0.24 = 1.2 in each group: I = [[2.4, 1.2(x₁ + x₂)], [1.2(x₁ + x₂), "
            "1.2(x₁² + x₂²)]] = [[2.4, −1.176995], [−1.176995, 2.503457]]. Its determinant is "
            "4.622983, so Var(b̂) = 2.4/4.622983 = 0.519146 and SE = **0.720518**.\n\n"
            "**Calibration-in-the-large.** With the slope fixed at 1, â solves "
            "5·expit(a + x₁) + 5·expit(a + x₂) = 5 events. Put u = eᵃ, q₁ = e^x₁ = 0.25, "
            "q₂ = e^x₂ = 1.5; the equation becomes u²·q₁q₂ = 1, so u = 1/√0.375 and "
            "â = −½ ln 0.375 = **0.490415**.\n\n"
            "**Its standard error.** Fitted risks are π₁ = u·q₁/(1 + u·q₁) = 0.289898 and "
            "π₂ = 1 − π₁. Information = 10·π₁(1 − π₁) = 2.058570, so SE = 1/√2.058570 = **0.696975**.\n\n"
            "The figure's function gives the same two estimates."),
        r_code=(
            "y <- c(1, 1, 0, 0, 0, 1, 1, 1, 0, 0); p <- rep(c(0.2, 0.6), each = 5); ctl <- glm.control(epsilon = 1e-14, maxit = 100)\n"
            "f1 <- glm(y ~ qlogis(p), binomial, control = ctl); f0 <- glm(y ~ offset(qlogis(p)), binomial, control = ctl)\n"
            "c(slope = coef(f1)[[2]], slope_se = sqrt(vcov(f1)[2, 2]), citl = coef(f0)[[1]], citl_se = sqrt(vcov(f0)[1, 1]), slope_figure = coef(f1)[[2]], citl_figure = coef(f0)[[1]])"),
        values=(
            Value("slope", "Calibration slope", _SLOPE, tol=1e-8),
            Value("slope_se", "SE of the slope", math.sqrt(2.4 / _DET), tol=1e-8),
            Value("citl", "Calibration-in-the-large", _CITL, tol=1e-8),
            Value("citl_se", "SE of calibration-in-the-large", 1 / math.sqrt(10 * _PI1 * (1 - _PI1)), tol=1e-8),
            Value("slope_figure", "Slope (figure's function)", _SLOPE, tol=1e-8),
            Value("citl_figure", "Calibration-in-the-large (figure's function)", _CITL, tol=1e-8),
        ),
    ),
)

C_STATISTIC = Entry(
    anchor="c-statistic",
    title="C-statistic on the calibration figure",
    group="calibration",
    summary="The concordance statistic printed on the calibration figure: the same quantity as the two-class ROC-AUC, computed from ranks with ties counted as half.",
    surfaces=("Train & Compare: Final estimate on the test set (calibration figure)", "Report Export"),
    kind="custom",
    formula=(
        "r_i = rank of p_i among all n rows, tied values given their average rank\n"
        "C = ( Σ_{events} r_i − n₁(n₁ + 1)/2 ) / (n₁ · n₀)\n"
        "  = share of event/non-event pairs where the event has the higher risk, ties counted ½"),
    implementation=(
        "The application's own code: `ml/calibration.py` `c_statistic(y_true, y_proba)` "
        "(mid-ranks by a stable sort). It equals `roc_auc_score` on the same rows; it is "
        "computed here so the figure does not depend on another module."),
    meaning=("See *ROC-AUC*. A model that gives everyone the same risk scores exactly 0.5 "
             "here, because every pair is a tie."),
    verification=(
        "`tests/r/calibration_curve_reference.R` computes C three ways (mid-ranks, the pair "
        "count, and `wilcox.test`'s W/(n₁n₀)); `tests/test_calibration_curve_matches_r.py` "
        "pins it on tied risks (difference 0)."),
    rows=(TableRow("c_statistic", "custom (application code, ml/calibration.py)",
                   "R 4.6.0 rank()/pair count/wilcox.test W (tests/r/calibration_curve_reference.R), pinned in tests/test_calibration_curve_matches_r.py; worked example hand = live = R"),),
    r_scripts=("tests/r/calibration_curve_reference.R",),
    pytests=("tests/test_calibration_curve_matches_r.py",),
    references=("Harrell FE. Regression Modeling Strategies, 2nd ed. 2015, section 10.8.",),
    example=Example(
        data="Six rows: y = (0, 0, 1, 0, 1, 1), predicted risk (0.2, 0.4, 0.4, 0.6, 0.7, 0.9).",
        code=(
            "import numpy as np\n"
            "from ml.calibration import c_statistic\n"
            "result = {'C': c_statistic(np.array([0, 0, 1, 0, 1, 1]),\n"
            "                           np.array([0.2, 0.4, 0.4, 0.6, 0.7, 0.9]))}"),
        hand=(
            "1. Ranks of the risks: 0.2 → 1; the two 0.4s share ranks 2 and 3, so 2.5 each; "
            "0.6 → 4; 0.7 → 5; 0.9 → 6.\n"
            "2. Events have ranks 2.5, 5 and 6, summing to 13.5. With n₁ = n₀ = 3: "
            "C = (13.5 − 3·4/2)/(3·3) = 7.5/9 = **0.833333**.\n"
            "3. Check by pairs: the event at 0.4 beats 0.2, ties 0.4 (½) and loses to 0.6 → 1.5; "
            "the events at 0.7 and 0.9 beat all three → 3 + 3. Total 7.5 of 9."),
        r_code=(
            "y <- c(0, 0, 1, 0, 1, 1); p <- c(0.2, 0.4, 0.4, 0.6, 0.7, 0.9); r <- rank(p)\n"
            "c(C = (sum(r[y == 1]) - 3 * 4 / 2) / (3 * 3))"),
        values=(Value("C", "C-statistic", 7.5 / 9),),
    ),
)

REGRESSION_CALIBRATION = Entry(
    anchor="regression-calibration",
    title="Calibration of a continuous outcome: slope, calibration-in-the-large, R²",
    group="calibration",
    summary="The least-squares line of observed on predicted values: its slope (1 is ideal), the mean of observed minus predicted (0 is ideal), and the R² of that line.",
    surfaces=("Train & Compare: Final estimate on the test set", "Report Export"),
    kind="custom",
    formula=(
        "Slope = Σ (ŷ_i − mean ŷ)(y_i − ȳ) / Σ (ŷ_i − mean ŷ)²        (lm(y ~ ŷ))\n"
        "Calibration-in-the-large = (1/n) Σ (y_i − ŷ_i)                 (lm(y ~ offset(ŷ)))\n"
        "R² of the line = squared correlation of y and ŷ"),
    implementation=(
        "`ml/calibration.py` `calibration_regression`: the slope is "
        "`sklearn.linear_model.LinearRegression().fit(ŷ, y).coef_[0]`, calibration-in-the-large "
        "is `numpy.mean(y − ŷ)`, and R² is `sklearn.metrics.r2_score` of y against the fitted "
        "line. Non-finite predictions are dropped first."),
    meaning=(
        "A slope below 1 means the predictions spread out more than the outcome does (high "
        "predictions too high, low ones too low); above 1, they are squeezed toward the "
        "middle. Calibration-in-the-large is the average bias in the outcome's unit: +2 mg/dL "
        "means the model predicts 2 mg/dL too low on average. The line's intercept is not "
        "reported: it is the fitted outcome at a prediction of 0, which says nothing about "
        "average bias unless the slope is exactly 1."),
    verification=(
        "`tests/r/calibration_slope_reference.R` fits `lm(obs ~ pred)` and "
        "`lm(obs ~ offset(pred))`; `tests/test_calibration_intercept_is_calibration_in_the_large.py` "
        "pins slope, calibration-in-the-large and R² (largest difference 8.9e-16)."),
    rows=(TableRow("calibration_regression (LinearRegression, r2_score, numpy.mean)", "custom (application code, ml/calibration.py) using scikit-learn 1.9.0",
                   "R 4.6.0 lm() with and without offset (tests/r/calibration_slope_reference.R), pinned in tests/test_calibration_intercept_is_calibration_in_the_large.py; worked example hand = live = R"),),
    r_scripts=("tests/r/calibration_slope_reference.R",),
    pytests=("tests/test_calibration_intercept_is_calibration_in_the_large.py",),
    conventions=(
        Convention("Observed on predicted, not predicted on observed",
                   "The slope regresses the observed outcome on the prediction. Regressing "
                   "the prediction on the outcome gives a different slope (attenuated by the "
                   "outcome's noise) and is not a calibration measure."),
    ),
    references=("Steyerberg EW. Clinical Prediction Models, 2nd ed. 2019, chapter 15.",),
    example=Example(
        data="Observed y = (3, 5, 6, 10); predicted ŷ = (3, 4, 6, 7).",
        code=(
            "import numpy as np\n"
            "from ml.calibration import calibration_regression\n"
            "c = calibration_regression(np.array([3, 5, 6, 10.0]), np.array([3, 4, 6, 7.0]))\n"
            "result = {'slope': c.calibration_slope, 'citl': c.calibration_intercept, 'R2': c.calibration_r2}"),
        hand=(
            "1. Means: ȳ = 24/4 = 6 and mean ŷ = 20/4 = 5.\n"
            "2. Deviations: ŷ − 5 = (−2, −1, 1, 2); y − 6 = (−3, −1, 0, 4).\n"
            "3. Σ products = 6 + 1 + 0 + 8 = 15; Σ (ŷ − 5)² = 10; Σ (y − 6)² = 26.\n"
            "4. Slope = 15/10 = **1.5**. Calibration-in-the-large = mean(0, 1, 0, 3) = **1**. "
            "R² = 15²/(10·26) = **0.865385**."),
        r_code=(
            "y <- c(3, 5, 6, 10); p <- c(3, 4, 6, 7); f <- lm(y ~ p)\n"
            "c(slope = coef(f)[[2]], citl = coef(lm(y ~ 1 + offset(p)))[[1]], R2 = summary(f)$r.squared)"),
        values=(
            Value("slope", "Calibration slope", 15 / 10),
            Value("citl", "Calibration-in-the-large", 1.0),
            Value("R2", "R² of the calibration line", 15 ** 2 / (10 * 26)),
        ),
    ),
)

DECISION_CURVE = Entry(
    anchor="decision-curve",
    title="Decision curve: net benefit",
    group="calibration",
    summary="Net benefit at each threshold risk: true positives gained per person, minus false positives weighted by the odds at the threshold, against treating everyone or no one.",
    surfaces=("Library call ml.calibration.decision_curve_analysis; not yet shown on a page (the landing page says so)",),
    kind="custom",
    formula=(
        "Treat when p_i ≥ p_t.  TP, FP counted over all n rows.\n"
        "Net benefit (model)     = TP/n − FP/n · p_t/(1 − p_t)\n"
        "Net benefit (treat all) = π − (1 − π) · p_t/(1 − p_t)      (π = event rate)\n"
        "Net benefit (treat none) = 0;   thresholds p_t = 0.01, 0.02, …, 0.99"),
    implementation=(
        "The application's own code: `ml/calibration.py` `decision_curve_analysis(y_true, "
        "{model: risk}, thresholds=None)`, which returns a Plotly figure whose traces hold "
        "the three curves."),
    meaning=(
        "The threshold p_t is the risk at which you would act: choosing 20% says one missed "
        "event is worth four unnecessary treatments (0.8/0.2). A model is useful at that "
        "threshold when its curve is above both 'treat all' and 'treat none'. A net benefit "
        "of 0.05 equals finding 5 true events per 100 people with no false positives."),
    verification=(
        "`tests/r/decision_curve_reference.R` recomputes all 99 thresholds as `dcurves::dca` "
        "defines net benefit (treat if p ≥ p_t); `tests/test_calibration_curve_matches_r.py` "
        "pins them (difference 0)."),
    rows=(TableRow("decision_curve_analysis", "custom (application code, ml/calibration.py)",
                   "R 4.6.0 base-R net benefit as dcurves::dca defines it (tests/r/decision_curve_reference.R), pinned in tests/test_calibration_curve_matches_r.py; worked example hand = live = R"),),
    r_scripts=("tests/r/decision_curve_reference.R",),
    pytests=("tests/test_calibration_curve_matches_r.py",),
    references=("Vickers AJ, Elkin EB. Decision curve analysis. Med Decis Making 2006;26:565-574.",),
    example=Example(
        data="Five rows: y = (1, 0, 1, 0, 0), predicted risk (0.9, 0.6, 0.4, 0.3, 0.1); thresholds 0.25 and 0.5.",
        code=(
            "import numpy as np\n"
            "from ml.calibration import decision_curve_analysis\n"
            "fig = decision_curve_analysis(np.array([1, 0, 1, 0, 0]),\n"
            "                              {'model': np.array([0.9, 0.6, 0.4, 0.3, 0.1])},\n"
            "                              thresholds=np.array([0.25, 0.5]))\n"
            "curve = {t.name: list(t.y) for t in fig.data}\n"
            "result = {'model_at_0.25': curve['model'][0], 'model_at_0.5': curve['model'][1],\n"
            "          'treat_all_at_0.25': curve['Treat All'][0], 'treat_all_at_0.5': curve['Treat All'][1]}"),
        hand=(
            "1. At p_t = 0.25 the model treats rows with p ≥ 0.25: rows 1–4, so TP = 2 and "
            "FP = 2. Net benefit = 2/5 − 2/5 · (0.25/0.75) = 0.4 − 0.1333 = **0.266667**.\n"
            "2. At p_t = 0.5 it treats rows 1 and 2: TP = 1, FP = 1. Net benefit = 1/5 − 1/5 · 1 = **0**.\n"
            "3. Treat all, event rate 2/5: at 0.25, 0.4 − 0.6 · (1/3) = **0.2**; at 0.5, "
            "0.4 − 0.6 = **−0.2**."),
        r_code=(
            "y <- c(1, 0, 1, 0, 0); p <- c(0.9, 0.6, 0.4, 0.3, 0.1); nb <- function(t) mean(p >= t & y == 1) - mean(p >= t & y == 0) * t / (1 - t)\n"
            "c(`model_at_0.25` = nb(0.25), `model_at_0.5` = nb(0.5), `treat_all_at_0.25` = mean(y) - (1 - mean(y)) * 0.25 / 0.75, `treat_all_at_0.5` = mean(y) - (1 - mean(y)))"),
        values=(
            Value("model_at_0.25", "Model, threshold 0.25", 2 / 5 - 2 / 5 * (0.25 / 0.75)),
            Value("model_at_0.5", "Model, threshold 0.5", 0.0),
            Value("treat_all_at_0.25", "Treat all, threshold 0.25", 0.4 - 0.6 / 3),
            Value("treat_all_at_0.5", "Treat all, threshold 0.5", -0.2),
        ),
    ),
)

ENTRIES = (CALIBRATION_CURVE, CALIBRATION_SLOPE, C_STATISTIC, REGRESSION_CALIBRATION, DECISION_CURVE)
