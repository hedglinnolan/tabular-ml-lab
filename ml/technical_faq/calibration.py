"""Technical FAQ: calibration, the C-statistic and decision curves."""
from __future__ import annotations

import math

from ml.technical_faq.model import F, S, T, Convention, Entry, Example, TableRow, Value

_P = (0.12, 0.18, 0.3, 0.37, 0.55, 0.64, 0.7, 0.82, 0.86, 0.93)
_Y = (0, 1, 0, 0, 1, 1, 0, 1, 1, 1)

CALIBRATION_CURVE = Entry(
    anchor="calibration-curve-brier-ece",
    title="Calibration curve, Brier score, ECE and MCE",
    group="calibration",
    summary="Whether predicted risks match observed event rates: the reliability curve over ten risk bins, the Brier score, and the average (ECE) and largest (MCE) gap between predicted and observed.",
    surfaces=("Train & Compare: Final estimate on the test set", "Report Export"),
    kind="custom",
    formula=(
        F(r"B_b = [\,0.1(b-1),\ 0.1b\,), \quad b = 1, \dots, 10;\qquad p \in B_b \iff b = \min\big(\lfloor 10\,(p + 10^{-9})\rfloor,\ 9\big) + 1",
          "ten equal-width bins, the last one closed; a risk within $10^{-9}$ below an edge counts as on it"),
        F(r"\bar p_b = \text{mean predicted risk in } B_b \qquad \bar o_b = \text{observed event rate in } B_b"),
        F(r"\mathrm{ECE} = \sum_{b} \frac{n_b}{n}\,\lvert \bar o_b - \bar p_b \rvert \qquad "
          r"\mathrm{MCE} = \max_b \lvert \bar o_b - \bar p_b \rvert",
          "empty bins are skipped"),
        F(r"\mathrm{Brier} = \frac{1}{n}\sum_{i=1}^{n}(p_i - y_i)^2"),
    ),
    implementation=(
        "The application's own code: `ml/calibration.py` `calibration_classification(y_true, "
        "y_proba, n_bins=10)`. Bins are $[k/10, (k+1)/10)$, the last closed, and a risk goes to "
        "bin $\\lfloor 10\\,(p + 10^{-9})\\rfloor$ (`reliability_bin_index`), so a risk of exactly "
        "0.3, 0.6 or 0.7 falls in the bin that edge opens. The curve plots $\\bar o_b$ against $\\bar p_b$ for the "
        "non-empty bins. It is computed on the test rows of the models marked for the paper, "
        "for a two-class outcome. `y_proba` is the predicted probability of the event "
        "(column 1; see *F1* for how the event is set), and the section heading names it."),
    meaning=(
        "A point above the diagonal means more events than predicted in that risk band; below "
        "means fewer. Brier is the mean squared error of the risk: 0 is perfect, and always "
        "predicting the event rate $\\bar p$ scores $\\bar p(1 - \\bar p)$ (0.09 for a 10% outcome), "
        "which is the number to beat. ECE is the average distance of the curve from the "
        "diagonal, weighted by how many rows are in each band; MCE is the worst band. With few "
        "rows per bin both are noisy: a bin of 2 rows can only show 0%, 50% or 100%. With the "
        "other class as the event the curve is mirrored through $(0.5, 0.5)$ (apart from rows "
        "exactly on a bin edge, which change bins) and the Brier "
        "score is unchanged, since $(y - p)^2 = \\big((1 - y) - (1 - p)\\big)^2$."),
    verification=(
        "`tests/r/calibration_curve_reference.R` recomputes the bins by the same rule, printing "
        "`cut(right = FALSE)`'s bins beside them, and the bin means with `tapply`, and the Brier score as `rms::val.prob` defines it, in base R; "
        "`tests/test_calibration_curve_matches_r.py` pins them (largest difference 1.1e-16)."),
    rows=(TableRow("calibration_classification (bins, Brier, ECE, MCE)", "custom (application code, ml/calibration.py)",
                   "R 4.6.0 cut()/tapply() and the rms::val.prob Brier definition (tests/r/calibration_curve_reference.R), pinned in tests/test_calibration_curve_matches_r.py; worked example agrees with R 4.6.0"),),
    r_scripts=("tests/r/calibration_curve_reference.R",),
    pytests=("tests/test_calibration_curve_matches_r.py",),
    conventions=(
        Convention("Equal-width versus equal-count bins",
                   "The app uses ten equal-width bins, so a well-separated model leaves some "
                   "bins empty and others small. Equal-count bins (deciles of predicted risk) "
                   "or a smoothed curve (loess, as `rms::val.prob` draws) are common "
                   "alternatives, and ECE changes with the binning. The validity matrix's "
                   "small reliability plot uses equal-count groups instead."),
        Convention("Bin edges: the app versus cut(seq())",
                   "R's `cut(p, seq(0, 1, 0.1), right = FALSE)` builds its edges by "
                   "multiplication, so 0.3, 0.6 and 0.7 are stored as 0.30000000000000004, "
                   "0.6000000000000001 and 0.7000000000000001, and a risk of exactly 0.3 falls in "
                   "$[0.2, 0.3)$. The app counts a risk within $10^{-9}$ below an edge as on it. "
                   "The two differ only for risks on those edges, which are common for kNN votes "
                   "and tree leaves; in the example below ECE is 0.327 against 0.255."),
    ),
    references=("Van Calster B, et al. A calibration hierarchy for risk models was defined: from utopia to empirical data. J Clin Epidemiol 2016;74:167-176.",
                "Brier GW. Verification of forecasts expressed in terms of probability. 1950.",
                "Naeini MP, Cooper GF, Hauskrecht M. Obtaining well calibrated probabilities using Bayesian binning. AAAI 2015 (ECE, MCE)."),
    example=Example(
        data=(T(("$i$", "$p_i$", "$y_i$"), *((i, p, y) for i, (p, y) in enumerate(zip(_P, _Y), start=1))),),
        code=(
            "import numpy as np\n"
            "from ml.calibration import calibration_classification\n"
            "p = np.array([0.12, 0.18, 0.3, 0.37, 0.55, 0.64, 0.7, 0.82, 0.86, 0.93])\n"
            "y = np.array([0, 1, 0, 0, 1, 1, 0, 1, 1, 1])\n"
            "c = calibration_classification(y, p)\n"
            "# for contrast only: edges built as R's seq(0, 1, 0.1) builds them (0.30000000000000004, ...)\n"
            "old = np.minimum(np.searchsorted(np.arange(11) * 0.1, p, side='right') - 1, 9)\n"
            "ece_cut = sum((old == b).sum() * abs(y[old == b].mean() - p[old == b].mean()) for b in np.unique(old)) / len(p)\n"
            "result = {'Brier': c.brier_score, 'ECE': c.ece, 'MCE': c.mce,\n"
            "          'bins_used': int((c.bin_counts > 0).sum()), 'ECE_cut': ece_cut}"),
        steps=(
            S("A risk goes to bin $\\lfloor 10\\,(p + 10^{-9})\\rfloor$, so 0.3 opens $[0.3, 0.4)$ and 0.7 opens $[0.7, 0.8)$; seven bins hold rows",
              r"\text{bins used} = 7"),
            S("Their mean risks", r"\bar p_b = (0.15,\ 0.335,\ 0.55,\ 0.64,\ 0.7,\ 0.84,\ 0.93)"),
            S("Their event rates", r"\bar o_b = (\tfrac{1}{2},\ \tfrac{0}{2},\ \tfrac{1}{1},\ \tfrac{1}{1},\ \tfrac{0}{1},\ \tfrac{2}{2},\ \tfrac{1}{1})"),
            S("Gaps", r"\lvert \bar o_b - \bar p_b \rvert = (0.35,\ 0.335,\ 0.45,\ 0.36,\ 0.7,\ 0.16,\ 0.07)"),
            S("ECE, with bin sizes $(2, 2, 1, 1, 1, 2, 1)$",
              r"\tfrac{1}{10}(2\cdot 0.35 + 2\cdot 0.335 + 0.45 + 0.36 + 0.7 + 2\cdot 0.16 + 0.07) = 0.327"),
            S("MCE", r"\max_b \lvert \bar o_b - \bar p_b \rvert = 0.7"),
            S("Brier", r"\tfrac{1}{10}(0.0144 + 0.6724 + 0.09 + \dots + 0.0049) = \tfrac{1.7927}{10} = 0.17927"),
            S("For contrast, `cut(p, seq(0, 1, 0.1), right = FALSE)` puts 0.3 in $[0.2, 0.3)$ and 0.7 in $[0.6, 0.7)$",
              r"\mathrm{ECE} = \tfrac{1}{10}(0.7 + 0.3 + 0.37 + 0.45 + 2\cdot 0.17 + 0.32 + 0.07) = 0.255"),
        ),
        r_code=(
            "y <- c(0, 1, 0, 0, 1, 1, 0, 1, 1, 1); p <- c(.12, .18, .3, .37, .55, .64, .7, .82, .86, .93)\n"
            "gaps <- function(b) { g <- abs(tapply(y, b, mean) - tapply(p, b, mean)); n <- table(b); list(g = g, n = n) }\n"
            "a <- gaps(pmin(floor(10 * (p + 1e-9)), 9))                                  # the app's rule\n"
            "k <- gaps(cut(p, seq(0, 1, 0.1), right = FALSE, include.lowest = TRUE))      # for contrast\n"
            "c(Brier = mean((p - y)^2), ECE = sum(a$n * a$g) / 10, MCE = max(a$g), bins_used = length(a$n),\n"
            "  ECE_cut = sum(k$n * k$g, na.rm = TRUE) / 10)"),
        values=(
            Value("Brier", "Brier score", 1.7927 / 10),
            Value("ECE", "ECE", 3.27 / 10),
            Value("MCE", "MCE", 0.7),
            Value("bins_used", "Non-empty bins", 7),
            Value("ECE_cut", "ECE with `cut(seq())` bins (contrast)", 2.55 / 10),
        ),
    ),
)

# Two risk groups make the logistic fits solvable in closed form: the slope model is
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
        F(r"\ell_i = \operatorname{logit}(p_i) = \log\frac{p_i}{1 - p_i}",
          "$p$ clipped to $[10^{-8},\\ 1 - 10^{-8}]$"),
        F(r"\operatorname{logit}\Pr(y_i = 1) = a + b\,\ell_i \;\Rightarrow\; \text{calibration slope} = \hat b"),
        F(r"\operatorname{logit}\Pr(y_i = 1) = a + \ell_i \;\Rightarrow\; \text{calibration-in-the-large} = \hat a",
          "the slope fixed at 1 (an offset)"),
        F(r"\text{warn when } \lvert \hat b - 1\rvert > 0.2 \text{ and } 1 \notin \hat b \pm 1.96\,\mathrm{SE}"
          r"\quad\text{or}\quad \lvert \hat a\rvert > 0.2 \text{ and } 0 \notin \hat a \pm 1.96\,\mathrm{SE}",
          "maximum likelihood by IRLS; standard errors from the inverse Fisher information"),
    ),
    implementation=(
        "The application's own code, in two places that compute the same fits: "
        "`ml/model_validity.py` `calibration_fit` (the performance table and the validity "
        "matrix, with standard errors) and `ml/calibration.py` `weak_calibration` (the test-set "
        "calibration figure). Both run unpenalized IRLS in NumPy, the algorithm of R's `glm`, "
        "and return no value (not 0 and 1) when a fit does not converge, as under separation. "
        "Both read the predicted probability of the event (see *F1*), and the table header "
        "names it: *Calibration-in-the-large (event: obese)*."),
    meaning=(
        "Calibration-in-the-large asks whether the risks are right on average: +0.3 means the "
        "observed odds of the event are about $e^{0.3} = 1.35$ times the predicted odds. The slope "
        "asks whether the spread is right: a slope of 0.7 says predicted risks are too far "
        "from the average (too extreme), the usual sign of overfitting; above 1, too timid. "
        "Both are read on rows the model did not train on. With the other class as the event "
        "the slope is unchanged and calibration-in-the-large changes sign, since "
        "$\\operatorname{logit}(1 - p) = -\\operatorname{logit}(p)$."),
    verification=(
        "`tests/r/calibration_slope_reference.R` and `tests/r/calibration_reference.R` fit "
        "`glm(y ~ qlogis(p), binomial)` and `glm(y ~ offset(qlogis(p)), binomial)` in R; "
        "`tests/test_calibration_intercept_is_calibration_in_the_large.py` and "
        "`tests/test_validity_checks_from_known_truth.py` pin the estimates and standard "
        "errors (largest difference 2.2e-16)."),
    rows=(TableRow("calibration_fit (ml/model_validity.py); weak_calibration (ml/calibration.py)",
                   "custom (application code; IRLS in NumPy)",
                   "R 4.6.0 glm(binomial) with and without offset (tests/r/calibration_slope_reference.R, tests/r/calibration_reference.R), pinned in tests/test_calibration_intercept_is_calibration_in_the_large.py, tests/test_validity_checks_from_known_truth.py; worked example agrees with R 4.6.0"),),
    r_scripts=("tests/r/calibration_slope_reference.R", "tests/r/calibration_reference.R"),
    pytests=("tests/test_calibration_intercept_is_calibration_in_the_large.py", "tests/test_validity_checks_from_known_truth.py"),
    conventions=(
        Convention("Calibration-in-the-large: slope fixed at 1, not the joint intercept",
                   "The intercept of the slope model ($a$ in $a + b\\,\\ell$) is sometimes reported as "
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
        data=(T(("Group", "Rows", "Predicted risk $p$", "Events", "Observed rate"),
                ("1", 5, 0.2, 2, 0.4), ("2", 5, 0.6, 3, 0.6), align="lrrrr"),),
        data_note="Two risk groups keep both fits solvable in closed form.",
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
        steps=(
            S("Logits of the two risks", r"\ell_1 = \operatorname{logit} 0.2 = -\ln 4 = -1.386294,\quad \ell_2 = \ln 1.5 = 0.405465"),
            S("With two groups the slope model fits each observed rate exactly",
              r"\hat b = \frac{\operatorname{logit} 0.6 - \operatorname{logit} 0.4}{\ell_2 - \ell_1} = \frac{2\ln 1.5}{\ln 6} = 0.452589"),
            S("Fisher information, with $n\\,\\pi(1-\\pi) = 5 \\cdot 0.24 = 1.2$ per group",
              r"I = \begin{pmatrix} 2.4 & -1.176995 \\ -1.176995 & 2.503457 \end{pmatrix},\quad \det I = 4.622983"),
            S("Standard error of the slope", r"\mathrm{SE}(\hat b) = \sqrt{2.4 / 4.622983} = 0.720518"),
            S("With the slope fixed at 1, $\\hat a$ solves $5\\,\\mathrm{expit}(a + \\ell_1) + 5\\,\\mathrm{expit}(a + \\ell_2) = 5$; "
              "with $u = e^a$ this is $u^2 e^{\\ell_1 + \\ell_2} = 1$", r"\hat a = -\tfrac{1}{2}\ln 0.375 = 0.490415"),
            S("Fitted risks", r"\pi_1 = 0.289898,\quad \pi_2 = 1 - \pi_1"),
            S("Standard error", r"\mathrm{SE}(\hat a) = 1\big/\sqrt{10\,\pi_1(1 - \pi_1)} = 0.696975"),
        ),
        r_code=(
            "y <- c(1, 1, 0, 0, 0, 1, 1, 1, 0, 0); p <- rep(c(0.2, 0.6), each = 5); ctl <- glm.control(epsilon = 1e-14, maxit = 100)\n"
            "f1 <- glm(y ~ qlogis(p), binomial, control = ctl); f0 <- glm(y ~ offset(qlogis(p)), binomial, control = ctl)\n"
            "c(slope = coef(f1)[[2]], slope_se = sqrt(vcov(f1)[2, 2]), citl = coef(f0)[[1]], citl_se = sqrt(vcov(f0)[1, 1]), slope_figure = coef(f1)[[2]], citl_figure = coef(f0)[[1]])"),
        values=(
            Value("slope", "Calibration slope", _SLOPE, tol=1e-8),
            Value("slope_se", "SE of the slope", math.sqrt(2.4 / _DET), tol=1e-8),
            Value("citl", "Calibration-in-the-large", _CITL, tol=1e-8),
            Value("citl_se", "SE of calibration-in-the-large", 1 / math.sqrt(10 * _PI1 * (1 - _PI1)), tol=1e-8),
            Value("slope_figure", "Slope (the figure's function)", _SLOPE, tol=1e-8),
            Value("citl_figure", "Calibration-in-the-large (the figure's function)", _CITL, tol=1e-8),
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
        F(r"C = \frac{\sum_{i:\,y_i = 1} r_i \;-\; n_1(n_1 + 1)/2}{n_1\, n_0}",
          "$r_i$ is the rank of $p_i$ among all rows, tied values given their average rank"),
    ),
    implementation=(
        "The application's own code: `ml/calibration.py` `c_statistic(y_true, y_proba)` "
        "(mid-ranks by a stable sort). It equals `roc_auc_score` on the same rows; it is "
        "computed here so the figure does not depend on another module."),
    meaning=("See *ROC-AUC*. A model that gives everyone the same risk scores exactly 0.5 "
             "here, because every pair is a tie. Like AUC, it is the same whichever class "
             "is the event."),
    verification=(
        "`tests/r/calibration_curve_reference.R` computes C three ways (mid-ranks, the pair "
        "count, and `wilcox.test`'s $W/(n_1 n_0)$); `tests/test_calibration_curve_matches_r.py` "
        "pins it on tied risks (difference 0)."),
    rows=(TableRow("c_statistic", "custom (application code, ml/calibration.py)",
                   "R 4.6.0 rank()/pair count/wilcox.test W (tests/r/calibration_curve_reference.R), pinned in tests/test_calibration_curve_matches_r.py; worked example agrees with R 4.6.0"),),
    r_scripts=("tests/r/calibration_curve_reference.R",),
    pytests=("tests/test_calibration_curve_matches_r.py",),
    references=("Harrell FE. Regression Modeling Strategies, 2nd ed. 2015, section 10.8.",),
    example=Example(
        data=(T(("$i$", "$y_i$", "$p_i$"), (1, 0, 0.2), (2, 0, 0.4), (3, 1, 0.4), (4, 0, 0.6), (5, 1, 0.7), (6, 1, 0.9)),),
        code=(
            "import numpy as np\n"
            "from ml.calibration import c_statistic\n"
            "result = {'C': c_statistic(np.array([0, 0, 1, 0, 1, 1]),\n"
            "                           np.array([0.2, 0.4, 0.4, 0.6, 0.7, 0.9]))}"),
        steps=(
            S("Ranks of the risks; the two 0.4s share ranks 2 and 3", r"r = (1,\ 2.5,\ 2.5,\ 4,\ 5,\ 6)"),
            S("Rank sum of the events (rows 3, 5, 6)", r"2.5 + 5 + 6 = 13.5"),
            S("With $n_1 = n_0 = 3$", r"C = \frac{13.5 - 3\cdot 4/2}{3\cdot 3} = \frac{7.5}{9} = 0.833333"),
        ),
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
    summary="The least-squares line of observed on predicted values: its slope (1 is ideal), the mean of observed minus predicted (0 is ideal), and the $R^2$ of that line.",
    surfaces=("Train & Compare: Final estimate on the test set", "Report Export"),
    kind="custom",
    formula=(
        F(r"\text{slope} = \frac{\sum_i (\hat y_i - \bar{\hat y})(y_i - \bar y)}{\sum_i (\hat y_i - \bar{\hat y})^2}",
          "the OLS line of observed on predicted, `lm(y ~ prediction)`"),
        F(r"\text{calibration-in-the-large} = \frac{1}{n}\sum_{i=1}^{n}(y_i - \hat y_i)",
          "the intercept with the slope fixed at 1"),
        F(r"R^2 = \operatorname{cor}(y, \hat y)^2"),
    ),
    implementation=(
        "`ml/calibration.py` `calibration_regression`: the slope is "
        "`sklearn.linear_model.LinearRegression().fit(prediction, y).coef_[0]`, calibration-in-the-large "
        "is `numpy.mean(y − ŷ)`, and $R^2$ is `sklearn.metrics.r2_score` of $y$ against the fitted "
        "line. Non-finite predictions are dropped first."),
    meaning=(
        "A slope below 1 means the predictions are too extreme for how well they track the "
        "outcome: high predictions too high, low ones too low. The slope is "
        "$r\\cdot\\mathrm{SD}(y)/\\mathrm{SD}(\\hat y)$, so this can happen even when the "
        "predictions vary less than the outcome does. Above 1, the predictions are too timid: "
        "squeezed toward the middle. Calibration-in-the-large is the average bias in the outcome's unit: +2 mg/dL "
        "means the model predicts 2 mg/dL too low on average. The line's intercept is not "
        "reported: it is the fitted outcome at a prediction of 0, which says nothing about "
        "average bias unless the slope is exactly 1."),
    verification=(
        "`tests/r/calibration_slope_reference.R` fits `lm(obs ~ pred)` and "
        "`lm(obs ~ offset(pred))`; `tests/test_calibration_intercept_is_calibration_in_the_large.py` "
        "pins slope, calibration-in-the-large and $R^2$ (largest difference 8.9e-16)."),
    rows=(TableRow("calibration_regression (LinearRegression, r2_score, numpy.mean)", "custom (application code, ml/calibration.py) using scikit-learn 1.9.0",
                   "R 4.6.0 lm() with and without offset (tests/r/calibration_slope_reference.R), pinned in tests/test_calibration_intercept_is_calibration_in_the_large.py; worked example agrees with R 4.6.0"),),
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
        data=(T(("$i$", "$y_i$", r"$\hat y_i$"), (1, 3, 3), (2, 5, 4), (3, 6, 6), (4, 10, 7)),),
        code=(
            "import numpy as np\n"
            "from ml.calibration import calibration_regression\n"
            "c = calibration_regression(np.array([3, 5, 6, 10.0]), np.array([3, 4, 6, 7.0]))\n"
            "result = {'slope': c.calibration_slope, 'citl': c.calibration_intercept, 'R2': c.calibration_r2}"),
        steps=(
            S("Means", r"\bar y = 6,\quad \bar{\hat y} = 5"),
            S("Deviations", r"\hat y - 5 = (-2,\ -1,\ 1,\ 2),\quad y - 6 = (-3,\ -1,\ 0,\ 4)"),
            S("Sums", r"\textstyle\sum (\hat y - 5)(y - 6) = 15,\quad \sum(\hat y - 5)^2 = 10,\quad \sum(y - 6)^2 = 26"),
            S("Slope", r"15 / 10 = 1.5"),
            S("Calibration-in-the-large", r"\tfrac{1}{4}(0 + 1 + 0 + 3) = 1"),
            S("$R^2$", r"15^2 / (10\cdot 26) = 0.865385"),
        ),
        r_code=(
            "y <- c(3, 5, 6, 10); p <- c(3, 4, 6, 7); f <- lm(y ~ p)\n"
            "c(slope = coef(f)[[2]], citl = coef(lm(y ~ 1 + offset(p)))[[1]], R2 = summary(f)$r.squared)"),
        values=(
            Value("slope", "Calibration slope", 15 / 10),
            Value("citl", "Calibration-in-the-large", 1.0),
            Value("R2", "$R^2$ of the calibration line", 15 ** 2 / (10 * 26)),
        ),
    ),
)

DECISION_CURVE = Entry(
    anchor="decision-curve",
    title="Decision curve: net benefit",
    group="calibration",
    summary="Net benefit at each threshold risk: true positives gained per person, minus false positives weighted by the odds at the threshold, against treating everyone or no one.",
    surfaces=("Application code (ml.calibration.decision_curve_analysis); not yet shown on a page (the landing page says so)",),
    kind="custom",
    formula=(
        F(r"\mathrm{NB}(p_t) = \frac{TP}{n} - \frac{FP}{n}\cdot\frac{p_t}{1 - p_t}",
          "treat when $p_i \\ge p_t$; thresholds $p_t = 0.01, 0.02, \\dots, 0.99$"),
        F(r"\mathrm{NB}_{\text{all}}(p_t) = \pi - (1 - \pi)\,\frac{p_t}{1 - p_t} \qquad \mathrm{NB}_{\text{none}} = 0",
          "$\\pi$ is the event rate"),
    ),
    implementation=(
        "The application's own code: `ml/calibration.py` `decision_curve_analysis(y_true, "
        "{model: risk}, thresholds=None)`, which returns a Plotly figure whose traces hold "
        "the three curves. `risk` is the predicted probability of the event (see *F1*). Net "
        "benefit counts true and false positives for that class, so with the other class as "
        "the event the curve is a different one, not a mirror image."),
    meaning=(
        "The threshold $p_t$ is the risk at which you would act: choosing 20% says one missed "
        "event is worth four unnecessary treatments (0.8/0.2). A model is useful at that "
        "threshold when its curve is above both 'treat all' and 'treat none'. A net benefit "
        "of 0.05 equals finding 5 true events per 100 people with no false positives."),
    verification=(
        "`tests/r/decision_curve_reference.R` recomputes all 99 thresholds as `dcurves::dca` "
        "defines net benefit (treat if $p \\ge p_t$); `tests/test_calibration_curve_matches_r.py` "
        "pins them (difference 0)."),
    rows=(TableRow("decision_curve_analysis", "custom (application code, ml/calibration.py)",
                   "R 4.6.0 base-R net benefit as dcurves::dca defines it (tests/r/decision_curve_reference.R), pinned in tests/test_calibration_curve_matches_r.py; worked example agrees with R 4.6.0"),),
    r_scripts=("tests/r/decision_curve_reference.R",),
    pytests=("tests/test_calibration_curve_matches_r.py",),
    references=("Vickers AJ, Elkin EB. Decision curve analysis. Med Decis Making 2006;26:565-574.",),
    example=Example(
        data=(T(("$i$", "$y_i$", "$p_i$"), (1, 1, 0.9), (2, 0, 0.6), (3, 1, 0.4), (4, 0, 0.3), (5, 0, 0.1)),),
        data_note="Thresholds 0.25 and 0.5.",
        code=(
            "import numpy as np\n"
            "from ml.calibration import decision_curve_analysis\n"
            "fig = decision_curve_analysis(np.array([1, 0, 1, 0, 0]),\n"
            "                              {'model': np.array([0.9, 0.6, 0.4, 0.3, 0.1])},\n"
            "                              thresholds=np.array([0.25, 0.5]))\n"
            "curve = {t.name: list(t.y) for t in fig.data}\n"
            "result = {'model_at_0.25': curve['model'][0], 'model_at_0.5': curve['model'][1],\n"
            "          'treat_all_at_0.25': curve['Treat All'][0], 'treat_all_at_0.5': curve['Treat All'][1]}"),
        steps=(
            S("At $p_t = 0.25$ the model treats rows 1–4", r"TP = 2,\ FP = 2:\quad \tfrac{2}{5} - \tfrac{2}{5}\cdot\tfrac{0.25}{0.75} = 0.266667"),
            S("At $p_t = 0.5$ it treats rows 1–2", r"TP = 1,\ FP = 1:\quad \tfrac{1}{5} - \tfrac{1}{5}\cdot 1 = 0"),
            S("Treat all at $0.25$, event rate $\\pi = 0.4$", r"0.4 - 0.6\cdot\tfrac{1}{3} = 0.2"),
            S("Treat all at $0.5$", r"0.4 - 0.6 = -0.2"),
        ),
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
