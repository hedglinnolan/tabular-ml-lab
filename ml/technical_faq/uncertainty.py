"""Technical FAQ: bootstrap intervals and seed sensitivity."""
from __future__ import annotations

import math
from statistics import NormalDist

from ml.technical_faq.model import Convention, Entry, Example, TableRow, Value

_N = NormalDist()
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
    summary="The 95% interval printed beside every test-set metric: bootstrap resamples of the test rows (1,000 on Train & Compare, 500 for external validation), with Efron's bias-corrected and accelerated (BCa) adjustment.",
    surfaces=("Train & Compare: Final estimate on the test set", "Explainability: external validation", "Report Export"),
    kind="custom",
    formula=(
        "θ̂ = metric on all n rows;  θ*_b = metric on resample b (n rows drawn with replacement), b = 1…B\n"
        "z₀ = Φ⁻¹( share of θ*_b below θ̂ )\n"
        "θ̂₍ᵢ₎ = metric with row i left out;  d_i = mean(θ̂₍·₎) − θ̂₍ᵢ₎\n"
        "a  = Σ d_i³ / ( 6 · (Σ d_i²)^{3/2} )\n"
        "α₁ = Φ( z₀ + (z₀ + z_{α/2}) / (1 − a(z₀ + z_{α/2})) ),   α₂ = same with z_{1−α/2}\n"
        "Interval = ( quantile_{α₁}(θ*), quantile_{α₂}(θ*) ),  linear interpolation (R type 7),\n"
        "           α₁, α₂ clamped to [0.001, 0.999]"),
    implementation=(
        "The application's own code: `ml/bootstrap.py` `bootstrap_metric` draws "
        "`numpy.random.RandomState(42).randint(0, n, n)` 1,000 times (500 for the external "
        "validation set on Explainability) and computes the metric on "
        "each resample; a resample the metric cannot score (one class only, for AUC) is dropped "
        "rather than replaced. `_jackknife_values` leaves out every row in turn (identical rows "
        "share one computation), `_bca_constants` gives z₀ and a, and `_bca_ci` the interval. "
        "`bootstrap_all_regression_metrics` and `bootstrap_all_classification_metrics` apply it "
        "to RMSE, MAE, R², median AE, accuracy, F1 and AUC."),
    meaning=(
        "The interval shows how much the metric would move if a different test set of the same "
        "size had been drawn from the same population. It does not include the uncertainty "
        "from fitting the model again on different training rows. BCa corrects the plain "
        "percentile interval for a statistic whose bootstrap distribution is shifted (z₀) or "
        "skewed (a), which is common for AUC near 1 and for R². Two models' intervals "
        "overlapping is not a test of their difference."),
    verification=(
        "`tests/r/bca_reference.R` writes the Efron–Tibshirani formulas in base R and applies "
        "them to the app's own replicates (`tests/r/fixtures`); "
        "`tests/test_bca_uses_the_full_jackknife.py` pins z₀, a and both endpoints (largest "
        "difference 8.9e-15). The same script prints `boot::boot.ci(type = 'bca')` for "
        "contrast."),
    rows=(TableRow("bootstrap_metric, _bca_constants, _bca_ci, _jackknife_values", "custom (application code, ml/bootstrap.py)",
                   "R 4.6.0 Efron-Tibshirani BCa in base R on the app's replicates, boot::boot.ci for contrast (tests/r/bca_reference.R), pinned in tests/test_bca_uses_the_full_jackknife.py; worked example hand = live = R"),),
    r_scripts=("tests/r/bca_reference.R",),
    pytests=("tests/test_bca_uses_the_full_jackknife.py", "tests/test_bootstrap.py"),
    conventions=(
        Convention("BCa: Efron–Tibshirani and SciPy versus boot::boot.ci",
                   "The app follows Efron & Tibshirani (1993, chapter 14) and matches SciPy's "
                   "`stats.bootstrap(method='BCa')` exactly on the same replicates. R's "
                   "`boot::boot.ci(type = 'bca')` computes the same z₀ and acceleration, but "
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
        data=("The statistic is the mean of x = (1, 2, 3, 4, 10), so θ̂ = 4. Its leave-one-out "
              "means are (4.75, 4.5, 4.25, 4, 2.5). Ten bootstrap replicates, already sorted: "
              "(2.4, 2.8, 3.2, 3.4, 3.6, 3.8, 4.4, 5.0, 5.8, 6.6). The app uses 1,000; ten keep "
              "the arithmetic on one screen."),
        code=(
            "import numpy as np\n"
            "from ml.bootstrap import _bca_ci, _bca_constants\n"
            "boot = np.array([2.4, 2.8, 3.2, 3.4, 3.6, 3.8, 4.4, 5.0, 5.8, 6.6])\n"
            "jack = np.array([4.75, 4.5, 4.25, 4.0, 2.5])\n"
            "z0, a = _bca_constants(4.0, boot, jack)\n"
            "lower, upper = _bca_ci(4.0, boot, jack, alpha=0.05)\n"
            "result = {'z0': z0, 'a': a, 'lower': lower, 'upper': upper}"),
        hand=(
            "1. Six of ten replicates are below 4: z₀ = Φ⁻¹(0.6) = **0.253347**.\n"
            "2. d = 4 − (4.75, 4.5, 4.25, 4, 2.5) = (−0.75, −0.5, −0.25, 0, 1.5). Σd² = 3.125 and "
            "Σd³ = 2.8125, so a = 2.8125/(6 · 3.125^1.5) = 2.8125/33.145630 = **0.084853**.\n"
            "3. With z₀.₀₂₅ = −1.959964: z₀ + z = −1.706617; 1 − a(−1.706617) = 1.144811; "
            "α₁ = Φ(0.253347 − 1.706617/1.144811) = Φ(−1.237394) = 0.107970.\n"
            "4. With z₀.₉₇₅ = 1.959964: z₀ + z = 2.213311; 1 − a(2.213311) = 0.812194; "
            "α₂ = Φ(0.253347 + 2.213311/0.812194) = Φ(2.978448) = 0.998551.\n"
            "5. Type-7 quantiles of the ten sorted replicates (position 1 + 9α): lower at "
            "1.971734 → 2.4 + 0.971734 · 0.4 = **2.788694**; upper at 9.986963 → "
            "5.8 + 0.986963 · 0.8 = **6.589570**."),
        r_code=(
            "b <- c(2.4, 2.8, 3.2, 3.4, 3.6, 3.8, 4.4, 5.0, 5.8, 6.6); j <- c(4.75, 4.5, 4.25, 4, 2.5); t0 <- 4\n"
            "z0 <- qnorm(mean(b < t0)); d <- mean(j) - j; a <- sum(d^3) / (6 * sum(d^2)^1.5); z <- qnorm(c(0.025, 0.975))\n"
            "q <- quantile(b, pnorm(z0 + (z0 + z) / (1 - a * (z0 + z))), type = 7, names = FALSE)\n"
            "c(z0 = z0, a = a, lower = q[1], upper = q[2])"),
        values=(
            Value("z0", "Bias correction z₀", _Z0),
            Value("a", "Acceleration a", _A),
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
        "For seeds s = 1…S: m_s = metric on that seed's test rows after re-splitting and refitting\n"
        "Mean = (1/S) Σ m_s;   SD = sqrt( Σ (m_s − mean)² / (S − 1) );   range = max − min\n"
        "CV (%) = 100 · SD / |mean|;   verdict bands: < 2% highly robust, 2–5% moderate, 5–10% some, ≥ 10% sensitive\n"
        "Robust (10%) in the summary table: every seed within 10% of the baseline seed's value"),
    implementation=(
        "The application's own code. `pages/08_Sensitivity_Analysis.py` pools the training, "
        "validation and test rows, re-splits them with each seed (`train_test_split`, same test "
        "share), refits the model and scores the new test rows with the scikit-learn metric "
        "functions. Its table (`_seed_summary_table`) uses pandas `Series.mean`, `Series.std` "
        "(n − 1), `min`, `max`, and CV = SD/|mean|·100. `ml/sensitivity.py` "
        "`sensitivity_summary_table` computes the same mean, SD and range for the summary "
        "row; the worked example calls it, because a page module cannot be imported. A seed "
        "whose fit fails is counted and left out of the spread."),
    meaning=(
        "If the RMSE moves from 10.1 to 11.9 just by drawing a different test set, a 0.5 "
        "difference between two models on one split is within split luck. The CV puts the SD "
        "on the metric's own scale. Pooling puts the sealed test rows back in, so this is a "
        "statement about split sensitivity, and the app records it as an opening of the test "
        "set."),
    verification=(
        "`tests/r/sample_sd_reference.R` computes `mean()`, `sd()` and `range()`; "
        "`tests/test_seed_sensitivity_summary_matches_r.py` and "
        "`tests/test_standard_deviations_use_n_minus_1.py` pin them."),
    rows=(TableRow("_seed_summary_table (pages/08); sensitivity_summary_table, sensitivity_random_seeds (ml/sensitivity.py)",
                   "custom (application code; pandas)",
                   "R 4.6.0 mean()/sd()/range() (tests/r/sample_sd_reference.R), pinned in tests/test_seed_sensitivity_summary_matches_r.py, tests/test_standard_deviations_use_n_minus_1.py; worked example hand = live = R"),),
    r_scripts=("tests/r/sample_sd_reference.R",),
    pytests=("tests/test_seed_sensitivity_summary_matches_r.py", "tests/test_standard_deviations_use_n_minus_1.py"),
    conventions=(
        Convention("Sample SD (n − 1)",
                   "The SD divides by S − 1, as R's `sd()` and pandas' `std()`. With few seeds "
                   "the difference from dividing by S is large: for four seeds, √(4/3) = 1.15 times."),
    ),
    references=("Bouthillier X, et al. Accounting for variance in machine learning benchmarks. MLSys 2021.",),
    example=Example(
        data=("Baseline seed 42 gives RMSE 2.00. Re-splits with seeds 0, 99, 123 and 456 give "
              "RMSE 1.00, 1.99, 2.23 and 5.56."),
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
        hand=(
            "1. Mean of the four re-splits = (1.00 + 1.99 + 2.23 + 5.56)/4 = 10.78/4 = **2.695**.\n"
            "2. Deviations (−1.695, −0.705, −0.465, 2.865); squares 2.873025, 0.497025, 0.216225, "
            "8.208225, summing to 11.7945. SD = √(11.7945/3) = 1.982802, printed **1.9828**.\n"
            "3. Range **1.00** to **5.56**. CV = 100 · 1.9828/2.695 = **73.57%**: very sensitive.\n"
            "4. Seed 0 is 50% below the baseline 2.00, so not every seed is within 10%: "
            "Robust (10%) = no (**0**)."),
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
