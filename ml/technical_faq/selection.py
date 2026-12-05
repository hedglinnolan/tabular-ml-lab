"""Technical FAQ: the Feature Selection page."""
from __future__ import annotations

import math

from ml.technical_faq.model import F, S, T, Convention, Entry, Example, TableRow, Value

# n = 4, so the Pearson test has 2 df and its two-sided p is exactly 1 − |r|.
_R1 = 8 / math.sqrt(10 * 8.75)
_R2 = -3.25 / math.sqrt(2.75 * 8.75)
_P1, _P2 = 1 - abs(_R1), 1 - abs(_R2)

UNIVARIATE_SCREENING = Entry(
    anchor="univariate-screening",
    title="Univariate screening with a false discovery rate",
    group="selection",
    summary="Each predictor tested against the outcome on its own, with Benjamini–Hochberg q-values; predictors with $q$ at or below 0.05 are kept.",
    surfaces=("Feature Selection: univariate screening",),
    kind="library",
    formula=(
        F(r"t = r\,\sqrt{\frac{n-2}{1 - r^2}} \ \text{ on } n - 2 \text{ df}",
          "continuous outcome: Pearson $r$; two classes: Spearman $\\rho$ against the 0/1 outcome; "
          "three or more classes: Kruskal–Wallis, scored by $\\varepsilon^2 = H/(n-1)$"),
        F(r"q_{(i)} = \min_{j \ge i}\ \min\!\left(1,\ \frac{m\, p_{(j)}}{j}\right)",
          "Benjamini–Hochberg over the $m$ predictors; keep when $q < 0.05$"),
    ),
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
        "choice of test. R reproduces the worked example."),
    rows=(TableRow("univariate_screening (pearsonr, spearmanr, kruskal; multipletests fdr_bh)", "SciPy 1.18.0; statsmodels 0.14.6",
                   "R 4.6.0 cor.test and p.adjust('BH') (worked example agrees with R 4.6.0); tests/test_screening_does_not_rank_class_codes.py"),),
    r_scripts=("tests/r/multiplicity_reference.R",),
    pytests=("tests/test_screening_does_not_rank_class_codes.py", "tests/test_feature_selection.py"),
    references=("Benjamini Y, Hochberg Y. J R Stat Soc B 1995;57:289-300.",),
    example=Example(
        data=(T(("$i$", "$y_i$", "$x_{1}$", "$x_{2}$"), (1, 1, 2, 3), (2, 2, 1, 1), (3, 3, 4, 2), (4, 5, 5, 1)),),
        code=(
            "import numpy as np\n"
            "from ml.feature_selection import univariate_screening\n"
            "X = np.array([[2, 3], [1, 1], [4, 2], [5, 1.0]])\n"
            "r = univariate_screening(X, np.array([1, 2, 3, 5.0]), ['x1', 'x2'], task_type='regression')\n"
            "d = r.details\n"
            "result = {'|r| x1': d['test_statistics']['x1'], 'p x1': d['raw_p_values']['x1'],\n"
            "          'p x2': d['raw_p_values']['x2'], 'q x1': d['corrected_p_values']['x1'],\n"
            "          'q x2': d['corrected_p_values']['x2'], 'kept': len(r.selected_features)}"),
        steps=(
            S(r"Deviations: $y - 2.75$, $x_1 - 3$, $x_2 - 1.75$; sums of squares $8.75$, $10$, $2.75$", r"\textstyle\sum (x_1 - 3)(y - 2.75) = 8,\quad \sum (x_2 - 1.75)(y - 2.75) = -3.25"),
            S("Correlations", r"r_1 = \frac{8}{\sqrt{10\cdot 8.75}} = 0.855236,\quad r_2 = \frac{-3.25}{\sqrt{2.75\cdot 8.75}} = -0.662541"),
            S(r"With $n = 4$ (2 df) the two-sided p is exactly $1 - \lvert r\rvert$", r"p_1 = 0.144764,\quad p_2 = 0.337459"),
            S("Benjamini–Hochberg, $m = 2$", r"q_2 = 0.337459,\quad q_1 = \min(2\cdot 0.144764,\ 0.337459) = 0.289528"),
            S("Neither $q$ is below 0.05", r"\text{kept} = 0"),
        ),
        r_code=(
            "y <- c(1, 2, 3, 5); x1 <- c(2, 1, 4, 5); x2 <- c(3, 1, 2, 1); p <- c(cor.test(x1, y)$p.value, cor.test(x2, y)$p.value); q <- p.adjust(p, 'BH')\n"
            "c(`|r| x1` = abs(cor(x1, y)), `p x1` = p[1], `p x2` = p[2], `q x1` = q[1], `q x2` = q[2], kept = sum(q < 0.05))"),
        values=(
            Value("|r| x1", r"$\lvert r\rvert$ for $x_1$", abs(_R1)), Value("p x1", "$p$ for $x_1$", _P1), Value("p x2", "$p$ for $x_2$", _P2),
            Value("q x1", "$q$ for $x_1$", min(_P1 * 2, _P2)), Value("q x2", "$q$ for $x_2$", _P2), Value("kept", "Predictors kept", 0),
        ),
    ),
)

_P = 20
_Q = math.floor(math.sqrt(1.0 * (2 * 0.75 - 1) * _P))          # 3

STABILITY_SELECTION = Entry(
    anchor="stability-selection",
    title="Stability selection (Meinshausen–Bühlmann) with a cutoff and an error bound",
    group="selection",
    summary="The lasso is fitted on 100 random halves of the rows, each stopped once $q$ predictors have entered; a predictor is kept when it is selected in at least the cutoff share of the halves, and $q$ and the cutoff bound the expected number of kept predictors that are unrelated to the outcome (the PFER).",
    surfaces=("Feature Selection: stability selection",),
    kind="custom",
    formula=(
        F(r"\hat\pi_j = \frac{1}{B}\sum_{b=1}^{B}\mathbf{1}\big[j \in \hat S_b\big] \qquad \text{keep } j \iff \hat\pi_j \ge \pi_{\text{thr}}",
          "$\\hat S_b$: the predictors among the first $q$ to enter the lasso path on half $b$ "
          "($\\lfloor n/2\\rfloor$ rows, drawn without replacement); $B$ counts the halves whose fit succeeded"),
        F(r"\mathbb{E}[V] \le \frac{q^2}{(2\pi_{\text{thr}} - 1)\,p},\qquad \tfrac{1}{2} < \pi_{\text{thr}} \le 1",
          "Meinshausen & Bühlmann (2010), Theorem 1; $V$ is the number of kept predictors unrelated "
          "to the outcome, $p$ the number of candidates"),
        F(r"q = \Big\lfloor \sqrt{\mathrm{PFER}\cdot(2\pi_{\text{thr}} - 1)\cdot p}\Big\rfloor",
          "the cutoff and the PFER chosen: $q$ rounded down, so the bound reported, "
          "$q^2/((2\\pi_{\\text{thr}} - 1)p)$, is at most the PFER asked for"),
        F(r"\mathrm{PFER} = \frac{q^2}{(2\pi_{\text{thr}} - 1)\,p}",
          "the cutoff and $q$ chosen: the bound follows"),
    ),
    implementation=(
        "The application's own code: `ml/feature_selection.py` `stability_selection`, with the "
        "parameters of R's `stabs` (`stabsel_parameters`, `sampling.type = 'MB'`, "
        "`assumption = 'none'`). On the page you choose the cutoff (0.6 to 0.9, default 0.75) and "
        "either the PFER (default 1), from which $q$ follows, or $q$, from which the bound follows "
        "(`stability_parameters`).\n\n"
        "Each of 100 halves is $\\lfloor n/2\\rfloor$ rows drawn without replacement "
        "(`numpy.random.RandomState(seed)`, the session's random seed, 42 by default), and the "
        "features are standardized on that half's own "
        "rows (mean 0, SD with divisor $n$, as glmnet and lars do). A numeric outcome follows the "
        "exact lasso path (`sklearn.linear_model.lars_path(method='lasso')`). Two classes follow "
        "the L1-penalized logistic path, and three or more the multinomial path, where a predictor "
        "has entered once any class's coefficient for it is non-zero; the app solves these itself "
        "(active-set Newton) at 150 penalties, $\\lambda_{\\max}\\cdot 10^{-k/50}$ for "
        "$k = 1, \\dots, 150$, and certifies each by its Karush–Kuhn–Tucker conditions (largest "
        "violation at most $10^{-8}$, or the half counts as failed).\n\n"
        "Walking down the path, at most $q$ predictors may ever have been non-zero "
        "(`_first_q_on_path`, the rule of `stabs`' `glmnet.lasso` with `pmax = q`). Predictors "
        "entering at the same point enter together, and none of them is selected if together "
        "they would pass $q$; a predictor that left the path still counts toward $q$. The "
        "frequencies are shares of the halves whose fit succeeded, and the run is refused when "
        "fewer than half succeed. The page shows the cutoff, $q$, the bound (to three significant "
        "digits, as `stabs` prints it) and every predictor's frequency."),
    meaning=(
        "A predictor kept by stability selection was among the first $q$ to enter the lasso in most "
        "halves, so its selection does not hinge on a few rows. The PFER is the number of unrelated "
        "predictors you are prepared to keep by mistake, on average: with a bound of 0.9, expect at "
        "most 0.9. The bound rests on two assumptions of Meinshausen and Bühlmann's theorem: the "
        "unrelated predictors are equally likely to be selected (exchangeability), and the lasso "
        "does no worse than random guessing. It needs no assumption about the distribution of the "
        "data, the number of predictors or the penalty. When predictors are strongly correlated "
        "the first assumption is doubtful, so read the bound as a guide."),
    verification=(
        "`tests/r/stability_selection_reference.R` writes out `stabs`' `stabsel_parameters`, the "
        "LARS-lasso path and an L1 logistic and multinomial solver (proximal Newton with "
        "coordinate descent, a different algorithm from the app's) in base R, runs them on the "
        "app's own 100 halves (`tests/r/fixtures/stability_subsamples.csv`) and certifies every "
        "logistic fit by its Karush–Kuhn–Tucker conditions; "
        "`tests/test_stability_selection_counts_match_r.py` pins the parameters, every half's "
        "selected set, the counts and the stable sets. R reproduces the worked example's "
        "parameters, path rule and cutoff."),
    rows=(TableRow("stability_selection (ml/feature_selection.py)",
                   "custom (application code): scikit-learn lars_path; its own KKT-certified L1 logistic and multinomial solver",
                   "R 4.6.0 base-R stabsel_parameters, LARS-lasso and L1 logistic/multinomial on the app's 100 halves (tests/r/stability_selection_reference.R), pinned in tests/test_stability_selection_counts_match_r.py; worked example agrees with R 4.6.0"),),
    r_scripts=("tests/r/stability_selection_reference.R",),
    pytests=("tests/test_stability_selection_counts_match_r.py",),
    conventions=(
        Convention("'Greater than' in stabs's documentation, 'at or above' in its code",
                   "The `stabs` documentation describes keeping predictors whose selection "
                   "frequency is greater than the cutoff; its code keeps those at or above it "
                   "(`>=`). The app follows the code, so a predictor selected in exactly 75 of 100 "
                   "halves is kept at a cutoff of 0.75."),
        Convention("Meinshausen–Bühlmann sampling, not stabs's default",
                   "`stabsel` defaults to Shah and Samworth's complementary pairs "
                   "(`sampling.type = 'SS'`, `assumption = 'unimodal'`), which gives tighter bounds "
                   "under extra assumptions about the distribution of the selection frequencies. "
                   "The app uses Meinshausen and Bühlmann's original sampling and bound "
                   "(`sampling.type = 'MB'`, `assumption = 'none'`), so pass those to `stabsel` "
                   "to compare."),
        Convention("Fewer than q on a half",
                   "When predictors tie at the point where the $q$-th would enter, the conservative "
                   "rule selects none of them, so a half can select fewer than $q$. "
                   "`stabs`' `glmnet.lasso` (`pmax = q`) is conservative in the same way."),
    ),
    references=("Meinshausen N, Bühlmann P. Stability selection. J R Stat Soc B 2010;72:417-473.",
                "Shah RD, Samworth RJ. Variable selection with error control: another look at stability selection. J R Stat Soc B 2013;75:55-80.",
                "Hofner B, Boccuto L, Göker M. Controlling false discoveries in high-dimensional situations: boosting with stability selection. BMC Bioinformatics 2015;16:144 (the stabs package).",
                "Efron B, Hastie T, Johnstone I, Tibshirani R. Least angle regression. Ann Stat 2004;32:407-499."),
    example=Example(
        data=(T(("Setting", "Choice 1", "Choice 2"), ("Candidates $p$", 20, 20),
                (r"Cutoff $\pi_{\text{thr}}$", 0.75, 0.8), ("PFER", 1, "follows"), ("$q$", "follows", 3),
                caption="The two ways the page sets the parameters", align="lrr"),
              T(("Path point", "Non-zero predictors"), (1, "$x_3$"), (2, "$x_3, x_7$"), (3, "$x_3, x_7, x_1, x_9$"),
                caption="One half's lasso path, largest penalty first ($q = 3$)", align="ll"),
              T(("Predictor", "$x_3$", "$x_7$", "$x_1$", "$x_9$"), ("Halves selecting it, of 100", 92, 75, 74, 12),
                caption="Selection counts over 100 halves whose fit succeeded", align="lrrrr")),
        code=(
            "from ml.feature_selection import stability_parameters, _first_q_on_path\n"
            "one = stability_parameters(20, cutoff=0.75, pfer=1.0)    # q follows\n"
            "two = stability_parameters(20, cutoff=0.8, q=3)          # the bound follows\n"
            "path = [frozenset({3}), frozenset({3, 7}), frozenset({3, 7, 1, 9})]\n"
            "chosen = _first_q_on_path(path, q=one['q'])              # x1 and x9 enter together\n"
            "freq = {3: 92 / 100, 7: 75 / 100, 1: 74 / 100, 9: 12 / 100}\n"
            "result = {'q': one['q'], 'bound': one['pfer_bound'], 'bound, q = 3 and cutoff 0.8': two['pfer_bound'],\n"
            "          'selected on this half': len(chosen),\n"
            "          'selected set': ', '.join(f'x{j}' for j in sorted(chosen)),\n"
            "          'kept': sum(f >= one['cutoff'] for f in freq.values())}"),
        steps=(
            S("Choice 1: $q$ from the cutoff and the PFER, rounded down",
              r"q = \big\lfloor\sqrt{1\cdot(2\cdot 0.75 - 1)\cdot 20}\big\rfloor = \lfloor\sqrt{10}\rfloor = \lfloor 3.162\rfloor = 3"),
            S("The bound that $q$ achieves, below the PFER of 1 asked for",
              r"\frac{3^2}{(2\cdot 0.75 - 1)\cdot 20} = \frac{9}{10} = 0.9"),
            S("Choice 2: the bound from the cutoff and $q$",
              r"\frac{3^2}{(2\cdot 0.8 - 1)\cdot 20} = \frac{9}{12} = 0.75"),
            S("On the half shown, $x_1$ and $x_9$ enter together and would make 4 > 3, so neither is selected",
              r"\hat S = \{x_3, x_7\}:\ 2 \text{ selected}"),
            S("Kept at or above 0.75: $x_3$ (0.92) and $x_7$ (0.75, exactly the cutoff), not $x_1$ (0.74)",
              r"2 \text{ kept}"),
        ),
        r_code=(
            "pars <- function(p, cutoff = NULL, q = NULL, PFER = NULL) {   # stabs::stabsel_parameters, assumption 'none'\n"
            "  if (is.null(cutoff)) cutoff <- min(1, (q^2 / (PFER * p) + 1) / 2)\n"
            "  if (is.null(q)) q <- floor(sqrt(PFER * (2 * cutoff - 1) * p))\n"
            "  c(q = q, cutoff = cutoff, bound = q^2 / ((2 * cutoff - 1) * p)) }\n"
            "one <- pars(20, cutoff = 0.75, PFER = 1); two <- pars(20, cutoff = 0.8, q = 3)\n"
            "ever <- c(); chosen <- c()\n"
            "for (nz in list(3, c(3, 7), c(3, 7, 1, 9))) { if (length(union(ever, nz)) > one[['q']]) break; ever <- union(ever, nz); chosen <- nz }\n"
            "c(q = one[['q']], bound = one[['bound']], `bound, q = 3 and cutoff 0.8` = two[['bound']],\n"
            "  `selected on this half` = length(chosen), kept = sum(c(92, 75, 74, 12) / 100 >= one[['cutoff']]))"),
        values=(Value("q", "Predictors per half $q$", _Q),
                Value("bound", r"Bound on $\mathbb{E}[V]$, choice 1", _Q ** 2 / ((2 * 0.75 - 1) * _P)),
                Value("bound, q = 3 and cutoff 0.8", r"Bound on $\mathbb{E}[V]$, choice 2", 9 / 12),
                Value("selected on this half", "Selected on the half shown", 2),
                Value("kept", "Predictors kept", 2)),
        data_note=("The path and the counts are made up to show the rules; the reference script "
                   "runs the whole procedure on the app's own halves."),
    ),
)

ENTRIES = (UNIVARIATE_SCREENING, STABILITY_SELECTION)
