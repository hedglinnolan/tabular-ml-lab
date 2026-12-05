"""Technical FAQ: the Feature Selection page."""
from __future__ import annotations

import math

from ml.technical_faq.model import F, S, T, Convention, Entry, Example, TableRow, Value

SKL = "scikit-learn 1.9.0"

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

# The LASSO and RFE-CV examples share one design: eight rows, three ±1 columns
# with mean 0 and SD 1 (so standardizing leaves them as they are), mutually
# orthogonal, so the lasso is soft-thresholding and ridge is a division.
_FS_DATA = T(("$i$", "$x_1$", "$x_2$", "$x_3$", "$y$", "Fold"),
             (1, 1, 1, 1, 12.9, 1), (2, 1, 1, -1, 12.4, 1), (3, 1, -1, 1, 11.7, 2), (4, 1, -1, -1, 10.8, 2),
             (5, -1, 1, 1, 9.1, 3), (6, -1, 1, -1, 8.9, 3), (7, -1, -1, 1, 6.8, 4), (8, -1, -1, -1, 9.0, 5),
             caption="Eight training rows; the folds are scikit-learn's for cv=5: consecutive rows, not shuffled")
_FS_CODE = (
    "import numpy as np\n"
    "x1 = [1, 1, 1, 1, -1, -1, -1, -1]\n"
    "x2 = [1, 1, -1, -1, 1, 1, -1, -1]\n"
    "x3 = [1, -1, 1, -1, 1, -1, 1, -1]\n"
    "X = np.column_stack([x1, x2, x3])\n"
    "y = np.array([12.9, 12.4, 11.7, 10.8, 9.1, 8.9, 6.8, 9.0])\n")
_FS_R = (
    "X <- cbind(x1 = rep(c(1, -1), each = 4), x2 = rep(rep(c(1, -1), each = 2), 2), x3 = rep(c(1, -1), 4))\n"
    "y <- c(12.9, 12.4, 11.7, 10.8, 9.1, 8.9, 6.8, 9.0); folds <- c(1, 1, 2, 2, 3, 3, 4, 5)\n")
_ALPHA = 1.75 * 10 ** (-117 / 99)

LASSO_PATH = Entry(
    anchor="lasso-path",
    title="LASSO path: the penalty chosen by cross-validation, and the predictors it keeps",
    group="selection",
    summary="The lasso fitted to the standardized predictors at the penalty with the lowest cross-validated error; predictors with a non-zero coefficient are kept, and the path figure shows every coefficient as the penalty falls.",
    surfaces=("Feature Selection: LASSO Path (on by default)",),
    kind="library",
    formula=(
        F(r"\hat\beta(\alpha) = \arg\min_{\beta_0,\,\beta}\ \frac{1}{2n}\sum_{i=1}^{n}\big(y_i - \beta_0 - z_i^{\top}\beta\big)^2 + \alpha\sum_{j=1}^{p}\lvert\beta_j\rvert",
          "numeric outcome; $z_i$ are the predictors standardized on the training rows (SD with divisor $n$)"),
        F(r"\alpha_k = \alpha_{\max}\cdot 10^{-3k/99},\quad k = 0, \dots, 99,\qquad \alpha_{\max} = \max_j \tfrac{1}{n}\big\lvert z_j^{\top}(y - \bar y)\big\rvert",
          "the grid: 100 penalties from the one at which nothing enters down to $\\alpha_{\\max}/1000$"),
        F(r"\hat\alpha = \alpha_{k^*},\quad k^* = \arg\min_k \frac{1}{K}\sum_{f=1}^{K}\mathrm{MSE}_f(\alpha_k) \qquad \text{keep } j \iff \lvert\hat\beta_j(\hat\alpha)\rvert > 10^{-10}",
          "$K$ folds of consecutive rows; the folds' errors are averaged without weighting by fold size"),
        F(r"\hat\beta_j = \operatorname{sign}(c_j)\,\max\big(\lvert c_j\rvert - \alpha,\ 0\big),\qquad c_j = \tfrac{1}{n}\,z_j^{\top}(y - \bar y)",
          "when the standardized columns are orthogonal, as in the worked example, the lasso is soft-thresholding"),
        F(r"\text{keep } j \iff \max_k \lvert\hat\beta_{jk}\rvert > 10^{-10},\qquad \text{score}_j = \max_k \lvert\hat\beta_{jk}\rvert",
          "three or more classes: one coefficient per class $k$; a predictor is kept when any class uses it"),
    ),
    implementation=(
        "`ml/feature_selection.py` `lasso_path_selection`, on the training rows, with missing values "
        "filled by each column's median for selection only (`SimpleImputer(strategy='median')`) and "
        "the numeric predictors standardized (`StandardScaler`).\n\n"
        "A numeric outcome uses `sklearn.linear_model.LassoCV(cv=K, alphas=100, "
        "random_state=seed, max_iter=10000)`, with $K$ from the page's slider (3 to 10, default 5). "
        "With a whole number for `cv`, scikit-learn splits consecutive rows (`KFold`, not shuffled), "
        "so the seed plays no part. The predictors kept are those with a non-zero coefficient at "
        "the chosen penalty, `alpha_`, refitted on all training rows; the path figure is "
        "`sklearn.linear_model.lasso_path` on the same grid.\n\n"
        "A class outcome uses `LogisticRegressionCV(cv=K, l1_ratios=(1.0,), solver='saga', Cs=100, "
        "scoring='accuracy', max_iter=10000)` with stratified folds. It picks the inverse penalty "
        "$C$ with the best mean accuracy; the page reports $\\alpha = 1/C$ and draws no path. "
        "With three or more classes the fit has one row of coefficients per class: a predictor is "
        "kept when any class's coefficient is non-zero (the rule stability selection uses), and its "
        "score is its largest absolute coefficient across classes. The score column says so "
        "(*Largest |standardized coefficient| across classes*), and every class's coefficients "
        "are kept with the result (`coefficients_by_class`)."),
    meaning=(
        "A predictor the lasso keeps still adds to the prediction once the others are in the model, "
        "at the penalty that predicted held-out rows best. That penalty tends to keep more "
        "predictors than truly matter, some of them noise (Meinshausen & Bühlmann 2006), so read the "
        "kept set as a generous shortlist; stability selection asks how often each one would be "
        "kept. Among correlated predictors the lasso tends to keep one and drop the rest, and which "
        "one can change with a few rows. Coefficients are per SD of the predictor."),
    verification=(
        "R 4.6.0 reproduces the worked example in base R: coordinate descent for the lasso, "
        "scikit-learn's grid and its unshuffled folds, the penalty with the lowest mean error, and "
        "the refit on all rows. `tests/test_feature_selection.py` exercises the function."),
    rows=(TableRow("lasso_path_selection (ml/feature_selection.py): LassoCV / LogisticRegressionCV(l1)", SKL,
                   "R 4.6.0 base-R coordinate descent with scikit-learn's grid and folds (worked example agrees with R 4.6.0)"),),
    pytests=("tests/test_feature_selection.py", "tests/test_the_lasso_reads_every_class.py"),
    conventions=(
        Convention("Lowest error, not the one-standard-error rule",
                   "R's `glmnet::cv.glmnet` reports both `lambda.min`, the penalty with the lowest "
                   "error, and `lambda.1se`, the largest penalty within one standard error of it, "
                   "which keeps fewer predictors and is often the one reported. The app uses the "
                   "lowest-error penalty. For a numeric outcome glmnet's $\\lambda$ is on the same "
                   "scale as scikit-learn's $\\alpha$: both put $1/(2n)$ on the squared error."),
        Convention("Folds are consecutive rows",
                   "With `cv=5` scikit-learn's folds are blocks of consecutive rows, not shuffled, so "
                   "a file sorted by date or by outcome gives folds that differ systematically. "
                   "`cv.glmnet` assigns folds at random."),
        Convention("Three or more classes: any class, largest coefficient",
                   "`glmnet`'s multinomial lasso can group a predictor's coefficients so that all "
                   "classes enter together (`type.multinomial = 'grouped'`); scikit-learn penalizes "
                   "each coefficient on its own, so a predictor can be used by one class and not "
                   "another. The app keeps it if any class uses it and ranks it by its largest "
                   "absolute coefficient, which can rank a predictor that matters a little for "
                   "every class below one that matters a lot for one."),
        Convention("$\\alpha$ for a class outcome is $1/C$",
                   "scikit-learn's $C$ multiplies the summed log loss, so $1/C$ is not on the scale "
                   "of the numeric-outcome $\\alpha$ (which multiplies a mean) and grows with $n$. "
                   "Compare it only within one data set."),
    ),
    references=("Tibshirani R. Regression shrinkage and selection via the lasso. J R Stat Soc B 1996;58:267-288.",
                "Friedman J, Hastie T, Tibshirani R. Regularization paths for generalized linear models via coordinate descent. J Stat Softw 2010;33(1).",
                "Meinshausen N, Bühlmann P. High-dimensional graphs and variable selection with the lasso. Ann Stat 2006;34:1436-1462."),
    example=Example(
        data=(_FS_DATA,),
        code=(
            _FS_CODE
            + "from ml.feature_selection import lasso_path_selection\n"
            "fit = lasso_path_selection(X, y, ['x1', 'x2', 'x3'], cv_folds=5)\n"
            "b = fit.details['coefficients']\n"
            "result = {'alpha': fit.details['optimal_alpha'], 'b1': b['x1'], 'b2': b['x2'], 'b3': b['x3'],\n"
            "          'kept': fit.details['n_selected'], 'kept set': ', '.join(fit.selected_features)}"),
        steps=(
            S("The columns are ±1 with mean 0 and SD 1, so standardizing leaves them as they are; they are orthogonal",
              r"z_j^{\top} z_k = 0 \quad (j \ne k)"),
            S("Each predictor against the centered outcome", r"c_j = \tfrac{1}{8}\, z_j^{\top}(y - \bar y) = (1.75,\ 0.625,\ -0.075)"),
            S("The grid starts where nothing enters", r"\alpha_{\max} = 1.75,\quad \alpha_k = 1.75\cdot 10^{-3k/99}"),
            S("Five folds (rows 1–2, 3–4, 5–6, 7, 8): the lowest mean error is at $k = 39$",
              r"\hat\alpha = 1.75\cdot 10^{-117/99} = 0.115138"),
            S("Soft-thresholding at $\\hat\\alpha$",
              r"\hat\beta_1 = 1.75 - 0.115138 = 1.634862,\quad \hat\beta_2 = 0.625 - 0.115138 = 0.509862"),
            S("$\\lvert c_3\\rvert = 0.075 < 0.115138$, so $x_3$ is dropped", r"\hat\beta_3 = 0:\ 2 \text{ kept}"),
        ),
        r_code=(
            _FS_R
            + "lasso <- function(X, y, a) { Xc <- scale(X, scale = FALSE); yc <- y - mean(y); b <- rep(0, ncol(X))\n"
            "  repeat { old <- b; for (j in seq_along(b)) { z <- sum(Xc[, j] * (yc - Xc[, -j, drop = FALSE] %*% b[-j])) / nrow(X)\n"
            "    b[j] <- sign(z) * max(abs(z) - a, 0) / mean(Xc[, j]^2) }; if (max(abs(b - old)) < 1e-14) break }\n"
            "  list(b = b, b0 = mean(y) - sum(colMeans(X) * b)) }\n"
            "grid <- max(abs(crossprod(X, y - mean(y)))) / 8 * 10^(-3 * (0:99) / 99)\n"
            "cv <- sapply(grid, function(a) mean(sapply(1:5, function(k) { f <- lasso(X[folds != k, ], y[folds != k], a)\n"
            "  mean((y[folds == k] - X[folds == k, , drop = FALSE] %*% f$b - f$b0)^2) })))\n"
            "a <- grid[which.min(cv)]; b <- lasso(X, y, a)$b\n"
            "c(alpha = a, b1 = b[1], b2 = b[2], b3 = b[3], kept = sum(abs(b) > 1e-10))"),
        values=(Value("alpha", r"Chosen penalty $\hat\alpha$", _ALPHA),
                Value("b1", r"$\hat\beta_1$", 1.75 - _ALPHA),
                Value("b2", r"$\hat\beta_2$", 0.625 - _ALPHA),
                Value("b3", r"$\hat\beta_3$", 0.0),
                Value("kept", "Predictors kept", 2)),
    ),
)

RFE_CV = Entry(
    anchor="rfe-cv",
    title="RFE-CV: recursive elimination with a cross-validated number of predictors",
    group="selection",
    summary="A ridge (or logistic) model is refitted on fewer and fewer standardized predictors, dropping the one with the smallest coefficient each time; cross-validation picks how many to keep.",
    surfaces=("Feature Selection: RFE-CV (on by default up to 500 predictors)",),
    kind="library",
    formula=(
        F(r"\hat\beta = \arg\min_{\beta_0,\,\beta}\ \sum_{i}\big(y_i - \beta_0 - z_i^{\top}\beta\big)^2 + \lVert\beta\rVert^2",
          "numeric outcome: ridge with $\\alpha = 1$ on the standardized predictors; a class outcome uses L2 logistic regression with $C = 1$"),
        F(r"S_{m-1} = S_m \setminus \Big\{\arg\min_{j \in S_m} \hat\beta_j^2\Big\}",
          "one predictor dropped per step, refitting each time, down to one (for several classes, the squared coefficients are summed over classes)"),
        F(r"m^{*} = \min\Big\{m : \overline{\mathrm{score}}(m) = \max_{m'} \overline{\mathrm{score}}(m')\Big\}",
          "score: minus the mean squared error (numeric) or accuracy (class), averaged over $K$ folds, with the elimination rerun on each fold's training rows; a tie goes to fewer predictors"),
    ),
    implementation=(
        "`ml/feature_selection.py` `rfe_cv_selection`: `sklearn.feature_selection.RFECV(estimator, "
        "step=1, cv=K, scoring=..., min_features_to_select=1, n_jobs=-1)` on the training rows, "
        "median-filled and standardized as for the LASSO path (once, on all training rows, not "
        "within each fold). The estimator is `Ridge(alpha=1.0)` with "
        "`scoring='neg_mean_squared_error'` for a numeric outcome, and `LogisticRegression("
        "max_iter=1000)` (L2, $C = 1$) with `scoring='accuracy'` for a class outcome. Folds are "
        "consecutive rows (`KFold`) for a numeric outcome and stratified (`StratifiedKFold`, not "
        "shuffled) for a class outcome. After the folds choose $m^*$, the elimination is run once "
        "more on all training rows to $m^*$ predictors; those are kept, and the rest are ranked 2, "
        "3, … from the last dropped. The page turns it off by default above 500 predictors."),
    meaning=(
        "RFE-CV keeps the smallest set at which held-out error stopped improving, for this model "
        "and penalty. The ranking follows coefficient size in a model that holds the others "
        "fixed, so among correlated predictors it can drop one that matters on its own. The "
        "chosen size is itself noisy with few rows: look at how flat the mean error is around "
        "it."),
    verification=(
        "R 4.6.0 reproduces the worked example in base R: the ridge solution "
        "$(Z^{\\top}Z + I)^{-1}Z^{\\top}(y - \\bar y)$ on centered columns, the elimination inside "
        "each fold, the mean error at each size, and the final elimination on all rows. "
        "`tests/test_feature_selection.py` exercises the function."),
    rows=(TableRow("rfe_cv_selection (ml/feature_selection.py): RFECV with Ridge(alpha=1) / LogisticRegression", SKL,
                   "R 4.6.0 base-R ridge and elimination with scikit-learn's folds (worked example agrees with R 4.6.0)"),),
    pytests=("tests/test_feature_selection.py",),
    conventions=(
        Convention("Fewer predictors on a tie",
                   "When two sizes give the same mean score, scikit-learn takes the smaller. R's "
                   "`caret::rfe` picks the best size by default too, and offers a tolerance rule "
                   "(the smallest size within a set percentage of the best), which the app does not use."),
        Convention("Standardized once, not within each fold",
                   "The predictors are scaled on all training rows before the folds are drawn, so "
                   "each fold's held-out rows helped set the scale. This changes the numbers only "
                   "slightly; the sealed test rows are not involved."),
    ),
    references=("Guyon I, Weston J, Barnhill S, Vapnik V. Gene selection for cancer classification using support vector machines. Mach Learn 2002;46:389-422.",
                "scikit-learn User Guide, section 1.13.3 'Recursive feature elimination'."),
    example=Example(
        data=(_FS_DATA,),
        code=(
            _FS_CODE
            + "from joblib import parallel_config\n"
            "from sklearn.linear_model import Ridge\n"
            "from ml.feature_selection import rfe_cv_selection\n"
            "with parallel_config(backend='threading'):     # no worker processes for the page\n"
            "    fit = rfe_cv_selection(X, y, ['x1', 'x2', 'x3'], cv_folds=5)\n"
            "mse = [-s for s in fit.details['cv_scores']]     # with 1, 2, 3 predictors\n"
            "b = Ridge(alpha=1.0).fit(X, y).coef_            # the first elimination step, all rows\n"
            "result = {'b3': b[2], 'mse 1': mse[0], 'mse 2': mse[1], 'mse 3': mse[2],\n"
            "          'kept': fit.details['n_features_optimal'], 'rank x3': fit.details['rankings']['x3'],\n"
            "          'kept set': ', '.join(fit.selected_features)}"),
        steps=(
            S("Ridge with $\\alpha = 1$ on all 8 rows; the columns are orthogonal with $z_j^{\\top}z_j = 8$",
              r"\hat\beta_j = \frac{z_j^{\top}(y - \bar y)}{8 + 1} = \Big(\frac{14}{9},\ \frac{5}{9},\ \frac{-0.6}{9}\Big) = (1.555556,\ 0.555556,\ -0.066667)"),
            S("The smallest $\\hat\\beta_j^2$ is $x_3$'s, so it goes first", r"\text{rank}(x_3) = 2"),
            S("Five folds (rows 1–2, 3–4, 5–6, 7, 8); in each, the elimination is rerun on the training rows and the held-out error recorded",
              r"\overline{\mathrm{MSE}} = 2.113045\ (1),\quad 1.561383\ (2),\quad 1.972007\ (3)"),
            S("The lowest mean error is at 2 predictors", r"m^{*} = 2:\ x_1,\ x_2 \text{ kept}"),
        ),
        r_code=(
            _FS_R
            + "ridge <- function(X, y) { Xc <- scale(X, scale = FALSE)\n"
            "  b <- drop(solve(crossprod(Xc) + diag(ncol(X)), crossprod(Xc, y - mean(y)))); list(b = b, b0 = mean(y) - sum(colMeans(X) * b)) }\n"
            "mse <- matrix(NA, 5, 3)\n"
            "for (k in 1:5) { S <- 1:3; tr <- folds != k\n"
            "  repeat { f <- ridge(X[tr, S, drop = FALSE], y[tr]); mse[k, length(S)] <- mean((y[!tr] - X[!tr, S, drop = FALSE] %*% f$b - f$b0)^2)\n"
            "    if (length(S) == 1) break; S <- S[-which.min(f$b^2)] } }\n"
            "cv <- colMeans(mse); m <- min(which(cv == min(cv)))\n"
            "S <- 1:3; out <- c(); while (length(S) > m) { d <- S[which.min(ridge(X[, S, drop = FALSE], y)$b^2)]; out <- c(out, d); S <- setdiff(S, d) }\n"
            "rank <- rep(1, 3); rank[rev(out)] <- seq_along(out) + 1\n"
            "c(b3 = unname(ridge(X, y)$b[3]), `mse 1` = cv[1], `mse 2` = cv[2], `mse 3` = cv[3], kept = m, `rank x3` = rank[3])"),
        values=(Value("b3", r"$\hat\beta_3$, all rows", -0.6 / 9),
                Value("mse 1", "Mean CV squared error, 1 predictor", None),
                Value("mse 2", "Mean CV squared error, 2 predictors", None),
                Value("mse 3", "Mean CV squared error, 3 predictors", None),
                Value("kept", "Predictors kept", 2),
                Value("rank x3", "Rank of $x_3$", 2)),
        note=("The three cross-validated errors come from refits inside each fold, which are not "
              "worked through here; R reproduces them."),
    ),
)

CONSENSUS = Entry(
    anchor="consensus-features",
    title="Consensus features: kept by at least two of the selection methods",
    group="selection",
    summary="A predictor joins the consensus list when at least $\\max(2, \\lfloor M/2\\rfloor)$ of the $M$ selection methods that ran kept it; with the page's four methods that is always two.",
    surfaces=("Feature Selection: consensus features", "Report Export"),
    kind="rule",
    formula=(
        F(r"\text{keep } j \iff \#\{\text{methods that kept } j\} \ \ge\ \max\big(2,\ \lfloor M/2\rfloor\big)",
          "$M$: the methods that ran successfully (LASSO Path, RFE-CV, univariate screening, stability selection)"),
    ),
    implementation=(
        "`ml/feature_selection.py` `consensus_features(results, min_methods)` counts, for each "
        "predictor, how many methods' kept lists contain it. `pages/04_Feature_Selection.py` passes "
        "`min_methods = max(2, M // 2)`, and the function floors it at 2 again, so a single method "
        "gives an empty list rather than its own picks. The list is ordered by count, most first, "
        "ties in the order the methods reported them."),
    meaning=(
        "Agreement between methods built on different ideas (a penalized fit, elimination, "
        "one-at-a-time tests, resampling) suggests a predictor's selection does not hinge on one "
        "method's quirks. It is not independent confirmation: every method saw the same training "
        "rows. With four methods, two votes suffice, so the list is lenient."),
    verification=(
        "R 4.6.0 counts the votes and applies the threshold in the worked example; "
        "`tests/test_feature_selection.py` exercises the function."),
    rows=(TableRow("consensus_features (ml/feature_selection.py)", "custom (application code)",
                   "R 4.6.0 table() of the kept lists (worked example agrees with R 4.6.0)"),),
    pytests=("tests/test_feature_selection.py",),
    example=Example(
        data=(T(("Method", "Kept"), ("LASSO Path", "a, b, c"), ("RFE-CV", "a, b"), ("Univariate", "a, d"),
                ("Stability", "a, c"), caption="Four methods' kept lists", align="ll"),),
        code=(
            "from ml.feature_selection import FeatureSelectionResult, consensus_features\n"
            "def ran(name, kept):\n"
            "    return FeatureSelectionResult(name, kept, list('abcd'), {}, {}, '')\n"
            "results = [ran('LASSO', ['a', 'b', 'c']), ran('RFE-CV', ['a', 'b']),\n"
            "           ran('Univariate', ['a', 'd']), ran('Stability', ['a', 'c'])]\n"
            "threshold = max(2, len(results) // 2)          # as pages/04_Feature_Selection.py\n"
            "both = consensus_features(results, min_methods=threshold)\n"
            "alone = consensus_features(results[:1], min_methods=max(2, 1 // 2))\n"
            "result = {'threshold': threshold, 'kept': len(both), 'kept set': ', '.join(both),\n"
            "          'kept, LASSO alone': len(alone)}"),
        steps=(
            S("Four methods ran", r"\max(2,\ \lfloor 4/2\rfloor) = 2"),
            S("Votes: a 4, b 2, c 2, d 1; a, b and c reach 2", r"3 \text{ kept}"),
            S("With LASSO alone the floor of 2 cannot be met", r"0 \text{ kept}"),
        ),
        r_code=(
            "kept <- list(LASSO = c(\"a\", \"b\", \"c\"), RFE = c(\"a\", \"b\"), Univariate = c(\"a\", \"d\"), Stability = c(\"a\", \"c\"))\n"
            "n <- table(unlist(kept)); threshold <- max(2, length(kept) %/% 2)\n"
            "c(threshold = threshold, kept = sum(n >= threshold), `kept, LASSO alone` = sum(table(kept$LASSO) >= max(2, 1 %/% 2)))"),
        values=(Value("threshold", "Votes needed", 2),
                Value("kept", "Consensus predictors", 3),
                Value("kept, LASSO alone", "Consensus with one method", 0)),
    ),
)

ENTRIES = (UNIVARIATE_SCREENING, LASSO_PATH, RFE_CV, STABILITY_SELECTION, CONSENSUS)
