"""Technical FAQ: the Feature Selection page."""
from __future__ import annotations

import math

from ml.technical_faq.model import Convention, Entry, Example, TableRow, Value

# n = 4, so the Pearson test has 2 df and its two-sided p is exactly 1 − |r|.
_R1 = 8 / math.sqrt(10 * 8.75)
_R2 = -3.25 / math.sqrt(2.75 * 8.75)
_P1, _P2 = 1 - abs(_R1), 1 - abs(_R2)

UNIVARIATE_SCREENING = Entry(
    anchor="univariate-screening",
    title="Univariate screening with a false discovery rate",
    group="selection",
    summary="Each predictor tested against the outcome on its own, with Benjamini–Hochberg q-values; predictors with q below 0.05 are kept.",
    surfaces=("Feature Selection: univariate screening",),
    kind="library",
    formula=(
        "Continuous outcome: Pearson r with its t test, t = r √((n − 2)/(1 − r²)) on n − 2 df\n"
        "Two classes: Spearman ρ against the 0/1 outcome (a multiple of the rank-biserial correlation)\n"
        "Three or more classes: Kruskal–Wallis, scored by ε² = H/(n − 1)\n"
        "q = Benjamini–Hochberg adjusted p over all predictors; keep when q < α = 0.05"),
    implementation=(
        "`ml/feature_selection.py` `univariate_screening` calls `scipy.stats.pearsonr`, "
        "`spearmanr` or `kruskal` per predictor, then `statsmodels.stats.multitest."
        "multipletests(p, alpha=0.05, method='fdr_bh')`."),
    meaning=(
        "A screen, not a model: a predictor that matters only together with others can be "
        "missed, and one that is kept may be redundant with another. The q-value controls the "
        "expected share of false positives among the predictors kept."),
    verification=(
        "`tests/r/hypothesis_tests_reference.R` and `tests/r/multiplicity_reference.R` check the "
        "tests and `p.adjust('BH')`; `tests/test_screening_does_not_rank_class_codes.py` holds the "
        "choice of test. The worked example is checked by hand and in R."),
    rows=(TableRow("univariate_screening (pearsonr, spearmanr, kruskal; multipletests fdr_bh)", "SciPy 1.18.0; statsmodels 0.14.6",
                   "R 4.6.0 cor.test and p.adjust('BH') (worked example hand = live = R); tests/test_screening_does_not_rank_class_codes.py"),),
    r_scripts=("tests/r/multiplicity_reference.R",),
    pytests=("tests/test_screening_does_not_rank_class_codes.py", "tests/test_feature_selection.py"),
    references=("Benjamini Y, Hochberg Y. J R Stat Soc B 1995;57:289-300.",),
    example=Example(
        data="Four rows: y = (1, 2, 3, 5); x1 = (2, 1, 4, 5); x2 = (3, 1, 2, 1).",
        code=(
            "import numpy as np\n"
            "from ml.feature_selection import univariate_screening\n"
            "X = np.array([[2, 3], [1, 1], [4, 2], [5, 1.0]])\n"
            "r = univariate_screening(X, np.array([1, 2, 3, 5.0]), ['x1', 'x2'], task_type='regression')\n"
            "d = r.details\n"
            "result = {'|r| x1': d['test_statistics']['x1'], 'p x1': d['raw_p_values']['x1'],\n"
            "          'p x2': d['raw_p_values']['x2'], 'q x1': d['corrected_p_values']['x1'],\n"
            "          'q x2': d['corrected_p_values']['x2'], 'kept': len(r.selected_features)}"),
        hand=(
            "1. y − 2.75 = (−1.75, −0.75, 0.25, 2.25), Σ² = 8.75. x1 − 3 = (−1, −2, 1, 2), Σ² = 10, "
            "Σ products = 8: r₁ = 8/√87.5 = **0.855236**. x2 − 1.75 = (1.25, −0.75, 0.25, −0.75), "
            "Σ² = 2.75, Σ products = −3.25: r₂ = −0.662541.\n"
            "2. With n = 4 the t test has 2 df, and its two-sided p simplifies to 1 − |r|: "
            "p₁ = **0.144764**, p₂ = **0.337459**.\n"
            "3. Benjamini–Hochberg, m = 2: q₂ = 0.337459 · 2/2 = **0.337459**; "
            "q₁ = min(0.144764 · 2, 0.337459) = **0.289528**. Neither is below 0.05: **0** kept."),
        r_code=(
            "y <- c(1, 2, 3, 5); x1 <- c(2, 1, 4, 5); x2 <- c(3, 1, 2, 1); p <- c(cor.test(x1, y)$p.value, cor.test(x2, y)$p.value); q <- p.adjust(p, 'BH')\n"
            "c(`|r| x1` = abs(cor(x1, y)), `p x1` = p[1], `p x2` = p[2], `q x1` = q[1], `q x2` = q[2], kept = sum(q < 0.05))"),
        values=(
            Value("|r| x1", "|r| for x1", abs(_R1)), Value("p x1", "p for x1", _P1), Value("p x2", "p for x2", _P2),
            Value("q x1", "q for x1", min(_P1 * 2, _P2)), Value("q x2", "q for x2", _P2), Value("kept", "Predictors kept", 0),
        ),
    ),
)

_P, _CUTOFF, _PFER = 50, 0.75, 1.0
_Q = math.floor(math.sqrt(_PFER * (2 * _CUTOFF - 1) * _P))

STABILITY_SELECTION = Entry(
    anchor="stability-selection",
    title="Stability selection (Meinshausen–Bühlmann) with a cutoff and an error bound",
    group="selection",
    summary="The lasso is fitted on many half-samples, each stopped after q predictors enter; a predictor is kept when it is selected in at least the cutoff share of half-samples, and q is chosen so the expected number of falsely kept predictors stays below a stated bound (PFER).",
    surfaces=("Feature Selection: stability selection",),
    kind="custom",
    formula=(
        "B half-samples (size ⌊n/2⌋, drawn without replacement). In each, the lasso path is followed until q\n"
        "predictors have entered; Ŝ_b = those q predictors.\n"
        "Selection frequency π̂_j = (1/B) Σ_b 1[j ∈ Ŝ_b];  keep j when π̂_j ≥ π_thr (the cutoff)\n"
        "Error control (Meinshausen & Bühlmann 2010, Theorem 1), for π_thr in (0.5, 1]:\n"
        "  E[V] ≤ q² / ((2π_thr − 1) p),   V = number of unrelated predictors kept\n"
        "Given a PFER bound and π_thr:  q = ⌊ √(PFER · (2π_thr − 1) · p) ⌋"),
    implementation=(
        "The application's own code: `ml/feature_selection.py` `stability_selection`, with the "
        "cutoff, PFER and the resulting q reported beside the selection frequencies, following "
        "the design of R's `stabs::stabsel(sampling.type = 'MB')` and `stabsel_parameters`."),
    meaning=(
        "A predictor kept by stability selection was among the first q to enter the lasso in most "
        "half-samples, so its selection does not hinge on a few rows. The PFER is the number of "
        "unrelated predictors you are prepared to keep by mistake, on average: with PFER 1, "
        "expect at most one. The bound assumes the selection of unrelated predictors is no "
        "better than random (exchangeability), so treat it as a guide, not a guarantee."),
    verification=(
        "`tests/r/stability_selection_reference.R` reruns the half-sampling and per-half-sample "
        "selections in base R and `tests/test_stability_selection_counts_match_r.py` pins the "
        "counts. The worked example checks the error-bound arithmetic against `stabs`'s formula "
        "and the at-or-above rule."),
    rows=(TableRow("stability_selection (ml/feature_selection.py)", "custom (application code) using scikit-learn lasso",
                   "R 4.6.0 base-R lasso on the same half-samples (tests/r/stability_selection_reference.R), pinned in tests/test_stability_selection_counts_match_r.py; error bound per stabs::stabsel_parameters (worked example hand = live = R)"),),
    r_scripts=("tests/r/stability_selection_reference.R",),
    pytests=("tests/test_stability_selection_counts_match_r.py",),
    conventions=(
        Convention("'Greater than' in stabs's documentation, 'at or above' in its code",
                   "The `stabs` documentation describes keeping predictors whose selection "
                   "frequency is greater than the cutoff; its code keeps those at or above it "
                   "(`>=`). The app follows the code, so a predictor selected in exactly 75 of 100 "
                   "half-samples is kept at a cutoff of 0.75."),
        Convention("Complementary pairs",
                   "Shah and Samworth (2013) draw half-samples in complementary pairs and give "
                   "tighter bounds under extra assumptions (`sampling.type = 'SS'` in `stabs`). The "
                   "app uses Meinshausen and Bühlmann's original sampling and bound."),
    ),
    references=("Meinshausen N, Bühlmann P. Stability selection. J R Stat Soc B 2010;72:417-473.",
                "Hofner B, Boccuto L, Göker M. Controlling false discoveries in high-dimensional situations: boosting with stability selection. BMC Bioinformatics 2015;16:144 (the stabs package)."),
    example=Example(
        data=("p = 50 predictors, cutoff π_thr = 0.75, PFER bound 1. Four predictors' selection "
              "frequencies: 0.80, 0.75, 0.74, 0.30."),
        code=(
            "import math\n"
            "p, cutoff, pfer = 50, 0.75, 1.0\n"
            "q = math.floor(math.sqrt(pfer * (2 * cutoff - 1) * p))\n"
            "freq = [0.80, 0.75, 0.74, 0.30]\n"
            "result = {'q': q, 'bound on E[V]': q ** 2 / ((2 * cutoff - 1) * p),\n"
            "          'kept': sum(f >= cutoff for f in freq)}"),
        hand=(
            "1. q = ⌊√(1 · (2 · 0.75 − 1) · 50)⌋ = ⌊√25⌋ = **5** predictors per half-sample.\n"
            "2. The bound: q²/((2π_thr − 1)p) = 25/(0.5 · 50) = **1** falsely kept predictor, on average, at most.\n"
            "3. Kept at or above 0.75: 0.80 and 0.75, so **2**."),
        r_code=(
            "p <- 50; cutoff <- 0.75; PFER <- 1; q <- floor(sqrt(PFER * (2 * cutoff - 1) * p))\n"
            "c(q = q, `bound on E[V]` = q^2 / ((2 * cutoff - 1) * p), kept = sum(c(0.80, 0.75, 0.74, 0.30) >= cutoff))"),
        values=(Value("q", "Predictors per half-sample (q)", _Q),
                Value("bound on E[V]", "Bound on falsely kept predictors", _Q ** 2 / ((2 * _CUTOFF - 1) * _P)),
                Value("kept", "Predictors kept", 2)),
        note=("This example computes the error-control arithmetic directly. It is to call the "
              "application's stability-selection function once the Meinshausen–Bühlmann version "
              "is merged."),
    ),
    status=("Written for the Meinshausen–Bühlmann version of stability selection (a cutoff, a PFER "
            "bound and q chosen from them), which is being merged. Until it is, the page may still "
            "run the earlier fixed-penalty screen."),
)

ENTRIES = (UNIVARIATE_SCREENING, STABILITY_SELECTION)
