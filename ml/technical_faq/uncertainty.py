"""Technical FAQ: bootstrap intervals and seed sensitivity."""
from __future__ import annotations

import math
from statistics import NormalDist

from ml.technical_faq.model import F, S, T, Convention, Entry, Example, TableRow, Value

_N = NormalDist()
_X = (1, 2, 3, 4, 10)
_BOOT = (2.4, 2.8, 3.2, 3.4, 3.6, 3.8, 4.4, 5.0, 5.8, 6.6)
_JACK = (4.75, 4.5, 4.25, 4.0, 2.5)
_Z0 = _N.inv_cdf(6 / 10)
_D = [4.0 - j for j in _JACK]
_A = sum(d ** 3 for d in _D) / (6 * sum(d ** 2 for d in _D) ** 1.5)


def _adjusted(z: float) -> float:
    return _N.cdf(_Z0 + (_Z0 + z) / (1 - _A * (_Z0 + z)))


def _type7(xs, prob):
    h = (len(xs) - 1) * prob
    lo = math.floor(h)
    return xs[lo] + (h - lo) * (xs[lo + 1] - xs[lo])


_AL, _AU = _adjusted(_N.inv_cdf(0.025)), _adjusted(_N.inv_cdf(0.975))

BCA = Entry(
    anchor="bootstrap-bca-intervals",
    title="Bootstrap BCa confidence intervals",
    group="test_set",
    summary="The 95% interval printed beside the test-set RMSE, MAE, $R^2$, median absolute error, accuracy, F1 and AUC: bootstrap resamples of the test rows (1,000 on Train & Compare, 500 for external validation, 200 for subgroup analysis), with Efron's bias-corrected and accelerated (BCa) adjustment.",
    surfaces=("Train & Compare: Final estimate on the test set", "Explainability: external validation", "Report Export"),
    kind="custom",
    formula=(
        F(r"\hat\theta = \text{metric on all } n \text{ rows}, \qquad \hat\theta^{*}_{b} = \text{metric on resample } b,\ \ b = 1, \dots, B"),
        F(r"z_0 = \Phi^{-1}\!\left(\frac{\#\{\hat\theta^{*}_{b} < \hat\theta\}}{B}\right)", "bias correction"),
        F(r"a = \frac{\sum_i d_i^{3}}{6\left(\sum_i d_i^{2}\right)^{3/2}}, \qquad d_i = \bar\theta_{(\cdot)} - \hat\theta_{(i)}",
          r"acceleration; $\hat\theta_{(i)}$ is the metric with row $i$ left out"),
        F(r"\alpha_{1,2} = \Phi\!\left(z_0 + \frac{z_0 + z_{\alpha}}{1 - a\,(z_0 + z_{\alpha})}\right), \quad z_\alpha = \Phi^{-1}(0.025),\ \Phi^{-1}(0.975)"),
        F(r"\text{interval} = \Big(Q_{\alpha_1}(\hat\theta^{*}),\ Q_{\alpha_2}(\hat\theta^{*})\Big)",
          r"$Q$ is the type-7 (linear) quantile of the replicates; $\alpha$ clamped to $[0.001,\ 0.999]$"),
    ),
    implementation=(
        "The application's own code: `ml/bootstrap.py` `bootstrap_metric` draws "
        "`numpy.random.RandomState(42).randint(0, n, n)` 1,000 times (500 for the external "
        "validation set on Explainability) and computes the metric on "
        "each resample; a resample the metric cannot score (one class only, for AUC) is dropped "
        "rather than replaced. `_jackknife_values` leaves out every row in turn (identical rows "
        "share one computation), `_bca_constants` gives $z_0$ and $a$, and `_bca_ci` the interval. "
        "`bootstrap_all_regression_metrics` and `bootstrap_all_classification_metrics` apply it "
        "to RMSE, MAE, $R^2$, median AE, accuracy, F1 and AUC. Log loss, average precision, the "
        "Brier score and the test-set calibration slope and calibration-in-the-large are shown "
        "without an interval. Subgroup analysis on Explainability calls `bootstrap_metric` with "
        "200 resamples."),
    meaning=(
        "The interval shows how much the metric would move if a different test set of the same "
        "size had been drawn from the same population. It does not include the uncertainty "
        "from fitting the model again on different training rows. BCa corrects the plain "
        "percentile interval for a statistic whose bootstrap distribution is shifted ($z_0$) or "
        "skewed ($a$), which is common for AUC near 1 and for $R^2$. Two models' intervals "
        "overlapping is not a test of their difference."),
    verification=(
        "`tests/r/bca_reference.R` writes the Efron–Tibshirani formulas in base R and applies "
        "them to the app's own replicates (`tests/r/fixtures`); "
        "`tests/test_bca_uses_the_full_jackknife.py` pins $z_0$, $a$ and both endpoints (largest "
        "difference 8.9e-15). The same script prints `boot::boot.ci(type = 'bca')` for "
        "contrast."),
    rows=(TableRow("bootstrap_metric, _bca_constants, _bca_ci, _jackknife_values", "custom (application code, ml/bootstrap.py)",
                   "R 4.6.0 Efron-Tibshirani BCa in base R on the app's replicates, boot::boot.ci for contrast (tests/r/bca_reference.R), pinned in tests/test_bca_uses_the_full_jackknife.py; worked example agrees with R 4.6.0"),),
    r_scripts=("tests/r/bca_reference.R",),
    pytests=("tests/test_bca_uses_the_full_jackknife.py", "tests/test_bootstrap.py"),
    conventions=(
        Convention("BCa: Efron–Tibshirani and SciPy versus boot::boot.ci",
                   "The app follows Efron & Tibshirani (1993, chapter 14) and matches SciPy's "
                   "`stats.bootstrap(method='BCa')` exactly on the same replicates. R's "
                   "`boot::boot.ci(type = 'bca')` computes the same $z_0$ and acceleration, but "
                   "reads the endpoints off the order statistics by interpolating on the normal "
                   "quantile scale, so its endpoints differ slightly (in the reference script, "
                   "4.6844–6.0674 against 4.6857–6.0250)."),
        Convention("Test-set rows only",
                   "Resampling the test rows describes test-set sampling variation. Bootstrapping "
                   "the whole pipeline (refitting the model on each resample, as in Harrell's "
                   "optimism bootstrap) answers a different question and is not done here."),
    ),
    references=("Efron B, Tibshirani RJ. An Introduction to the Bootstrap. 1993, chapter 14.",
                "DiCiccio TJ, Efron B. Bootstrap confidence intervals. Statistical Science 1996;11:189-228."),
    example=Example(
        data=(
            T(("$i$", "$x_i$", r"$\hat\theta_{(i)}$ (mean without row $i$)"),
              *((i, x, j) for i, (x, j) in enumerate(zip(_X, _JACK), start=1)),
              caption=r"The statistic is the mean: $\hat\theta = \bar x = 4$"),
            T(("$b$", *(str(b) for b in range(1, 11))), (r"$\hat\theta^{*}_{(b)}$", *_BOOT),
              caption="Ten bootstrap replicates, sorted (the app uses 1,000)", align="l" + "r" * 10),
        ),
        code=(
            "import numpy as np\n"
            "from ml.bootstrap import _bca_ci, _bca_constants\n"
            "boot = np.array([2.4, 2.8, 3.2, 3.4, 3.6, 3.8, 4.4, 5.0, 5.8, 6.6])\n"
            "jack = np.array([4.75, 4.5, 4.25, 4.0, 2.5])\n"
            "z0, a = _bca_constants(4.0, boot, jack)\n"
            "lower, upper = _bca_ci(4.0, boot, jack, alpha=0.05)\n"
            "result = {'z0': z0, 'a': a, 'lower': lower, 'upper': upper}"),
        steps=(
            S(r"Six of ten replicates are below $\hat\theta = 4$", r"z_0 = \Phi^{-1}(0.6) = 0.253347"),
            S("Jackknife deviations", r"d = 4 - \hat\theta_{(i)} = (-0.75,\ -0.5,\ -0.25,\ 0,\ 1.5)"),
            S("Their sums", r"\textstyle\sum d_i^2 = 3.125,\quad \sum d_i^3 = 2.8125"),
            S("Acceleration", r"a = \frac{2.8125}{6 \cdot 3.125^{3/2}} = 0.084853"),
            S(r"Lower level, $z_{0.025} = -1.959964$", r"\alpha_1 = \Phi\!\left(0.253347 + \frac{-1.706617}{1.144811}\right) = \Phi(-1.237394) = 0.107970"),
            S(r"Upper level, $z_{0.975} = 1.959964$", r"\alpha_2 = \Phi\!\left(0.253347 + \frac{2.213311}{0.812194}\right) = \Phi(2.978448) = 0.998551"),
            S(r"Lower limit, at position $1 + 9\alpha_1 = 1.971734$", r"2.4 + 0.971734 \cdot (2.8 - 2.4) = 2.788694"),
            S(r"Upper limit, at position $1 + 9\alpha_2 = 9.986963$", r"5.8 + 0.986963 \cdot (6.6 - 5.8) = 6.589570"),
        ),
        r_code=(
            "b <- c(2.4, 2.8, 3.2, 3.4, 3.6, 3.8, 4.4, 5.0, 5.8, 6.6); j <- c(4.75, 4.5, 4.25, 4, 2.5); t0 <- 4\n"
            "z0 <- qnorm(mean(b < t0)); d <- mean(j) - j; a <- sum(d^3) / (6 * sum(d^2)^1.5); z <- qnorm(c(0.025, 0.975))\n"
            "q <- quantile(b, pnorm(z0 + (z0 + z) / (1 - a * (z0 + z))), type = 7, names = FALSE)\n"
            "c(z0 = z0, a = a, lower = q[1], upper = q[2])"),
        values=(
            Value("z0", "Bias correction $z_0$", _Z0),
            Value("a", "Acceleration $a$", _A),
            Value("lower", "Lower 95% limit", _type7(_BOOT, _AL)),
            Value("upper", "Upper 95% limit", _type7(_BOOT, _AU)),
        ),
        note=("The example starts from given replicates so every step can be followed. In the "
              "app, the replicates come from 1,000 resamples drawn with seed 42, which R cannot "
              "reproduce; the reference script therefore feeds R the app's own replicates."),
    ),
)

_SEEDS = (1.00, 1.99, 2.23, 5.56)
_SEED_MEAN = sum(_SEEDS) / 4
_SEED_SD = math.sqrt(sum((v - _SEED_MEAN) ** 2 for v in _SEEDS) / 3)

SEED_SENSITIVITY = Entry(
    anchor="seed-sensitivity",
    title="Seed sensitivity: mean, SD, range and coefficient of variation across seeds",
    group="sensitivity",
    summary="The same model refitted after re-splitting the data with different random seeds; the spread of its metric across seeds shows how much of the result is split luck.",
    surfaces=("Sensitivity Analysis: Random Seed Sensitivity", "Report Export"),
    kind="custom",
    formula=(
        F(r"\bar m = \frac{1}{S}\sum_{s=1}^{S} m_s \qquad \mathrm{SD} = \sqrt{\frac{1}{S-1}\sum_{s=1}^{S}(m_s - \bar m)^2}",
          r"$m_s$ is the metric on seed $s$'s held-out rows after re-splitting the training and validation rows and refitting"),
        F(r"\mathrm{CV} = 100\cdot\frac{\mathrm{SD}}{\lvert\bar m\rvert}\ \%",
          "under 2% highly robust, 2–5% moderate, 5–10% some sensitivity, 10% or more sensitive"),
        F(r"\text{Robust (10\%)} \iff \max_s \frac{\lvert m_s - m_{\text{baseline}}\rvert}{\lvert m_{\text{baseline}}\rvert} \le 0.10"),
    ),
    implementation=(
        "The application's own code. `pages/08_Sensitivity_Analysis.py` pools the training and "
        "validation rows only; the sealed test rows are never trained on or scored. It "
        "re-splits the pool with each seed (`train_test_split`, stratified for a class outcome, "
        "holding out as many rows as the validation set, or a fifth of the pool when there is "
        "none, kept between 5% and 50%), refits the preprocessing and the model (whose own seed "
        "is varied too) and scores the held-out part with the scikit-learn metric functions. Its table (`_seed_summary_table`) uses pandas `Series.mean`, `Series.std` "
        "($n - 1$), `min`, `max`, and CV = SD/|mean|·100. `ml/sensitivity.py` "
        "`sensitivity_summary_table` computes the same mean, SD and range for the summary "
        "row; the worked example calls it, because a page module cannot be imported. A seed "
        "whose fit fails is counted and left out of the spread."),
    meaning=(
        "If the RMSE moves from 10.1 to 11.9 just by drawing a different test set, a 0.5 "
        "difference between two models on one split is within split luck. The CV puts the SD "
        "on the metric's own scale. The test rows are not in the pool, so the sweep opens "
        "nothing: it measures split sensitivity within the training and validation rows."),
    verification=(
        "`tests/r/sample_sd_reference.R` computes `mean()`, `sd()` and `range()`; "
        "`tests/test_seed_sensitivity_summary_matches_r.py` and "
        "`tests/test_standard_deviations_use_n_minus_1.py` pin them."),
    rows=(TableRow("_seed_summary_table (pages/08); sensitivity_summary_table, sensitivity_random_seeds (ml/sensitivity.py)",
                   "custom (application code; pandas)",
                   "R 4.6.0 mean()/sd()/range() (tests/r/sample_sd_reference.R), pinned in tests/test_seed_sensitivity_summary_matches_r.py, tests/test_standard_deviations_use_n_minus_1.py; worked example agrees with R 4.6.0"),),
    r_scripts=("tests/r/sample_sd_reference.R",),
    pytests=("tests/test_seed_sensitivity_summary_matches_r.py", "tests/test_standard_deviations_use_n_minus_1.py"),
    conventions=(
        Convention("The reading bands are the app's",
                   "The CV bands (under 2% highly robust, 2–5% moderate, 5–10% some sensitivity, "
                   "10% or more sensitive) and the 10% robustness rule are the app's own reading "
                   "rules, not published standards."),
        Convention("Sample SD ($n - 1$)",
                   "The SD divides by $S - 1$, as R's `sd()` and pandas' `std()`. With few seeds "
                   "the difference from dividing by $S$ is large: for four seeds, $\\sqrt{4/3} = 1.15$ times."),
    ),
    references=("Bouthillier X, et al. Accounting for variance in machine learning benchmarks. MLSys 2021.",),
    example=Example(
        data=(T(("Seed", "RMSE $m_s$"), ("42 (baseline)", 2.00), ("0", 1.00), ("99", 1.99), ("123", 2.23), ("456", 5.56)),),
        code=(
            "from ml.sensitivity import sensitivity_random_seeds, sensitivity_summary_table\n"
            "rmse = {42: 2.00, 0: 1.00, 99: 1.99, 123: 2.23, 456: 5.56}\n"
            "a = sensitivity_random_seeds(train_fn=lambda seed: seed,\n"
            "                             eval_fn=lambda seed: {'RMSE': rmse[seed]},\n"
            "                             seeds=[0, 99, 123, 456], baseline_seed=42)\n"
            "row = sensitivity_summary_table([a], 'RMSE').iloc[0]\n"
            "mean, sd = float(row['Mean']), float(row['Std'])  # the table prints 4 decimals\n"
            "lo, hi = (float(v) for v in row['Range'].strip('[]').split(','))\n"
            "result = {'mean': mean, 'sd': sd, 'min': lo, 'max': hi, 'cv_percent': 100 * sd / abs(mean),\n"
            "          'robust_10pct': float(row['Robust (10%)'] == '✅')}"),
        steps=(
            S("Mean of the four re-splits", r"\bar m = \tfrac{1}{4}(1.00 + 1.99 + 2.23 + 5.56) = 2.695"),
            S("Squared deviations, summing to 11.7945", r"(2.873025,\ 0.497025,\ 0.216225,\ 8.208225)"),
            S("SD, printed to 4 decimals", r"\sqrt{11.7945 / 3} = 1.982802 \approx 1.9828"),
            S("Range", r"1.00 \text{ to } 5.56"),
            S("Coefficient of variation", r"100 \cdot 1.9828 / 2.695 = 73.57\%"),
            S("Seed 0 is 50% below the baseline, so not robust", r"\text{Robust (10\%)} = 0"),
        ),
        r_code=(
            "m <- c(1.00, 1.99, 2.23, 5.56)\n"
            "c(mean = mean(m), sd = round(sd(m), 4), min = min(m), max = max(m), cv_percent = 100 * round(sd(m), 4) / round(mean(m), 4), robust_10pct = as.numeric(all(abs(m - 2) / 2 <= 0.1)))"),
        values=(
            Value("mean", "Mean across seeds", _SEED_MEAN),
            Value("sd", "SD across seeds (4 decimals)", round(_SEED_SD, 4)),
            Value("min", "Lowest", 1.00),
            Value("max", "Highest", 5.56),
            Value("cv_percent", "CV (%)", 100 * round(_SEED_SD, 4) / _SEED_MEAN),
            Value("robust_10pct", "Robust (10%) (1 = yes)", 0),
        ),
        note="The summary table prints four decimals, so the live values are read back from that text.",
    ),
)

ENTRIES = (BCA, SEED_SENSITIVITY)
