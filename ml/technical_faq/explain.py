"""Technical FAQ: permutation importance, partial dependence and SHAP."""
from __future__ import annotations

import math

from ml.technical_faq.model import F, S, T, Convention, Entry, Example, TableRow, Value

SKL = "scikit-learn 1.9.0"

# x1 = 1..6 and y = 1 + 2·x1 exactly, so the fitted line is exact and the R²
# after shuffling x1 is 1 − Σ(x − x_shuffled)² / Σ(x − mean x)².
_SS = 17.5
_PI = (40 / _SS, 14 / _SS, 16 / _SS)
_PI_MEAN = sum(_PI) / 3
_PI_SD0 = math.sqrt(sum((v - _PI_MEAN) ** 2 for v in _PI) / 3)

PERMUTATION_IMPORTANCE = Entry(
    anchor="permutation-importance",
    title="Permutation importance",
    group="explain",
    summary="How much a model's score on the test rows drops when one predictor's values are shuffled, averaged over repeated shuffles: $R^2$ for a continuous outcome, accuracy for a class outcome.",
    surfaces=("Explainability: Permutation Importance", "Report Export (Methods, figures)"),
    kind="library",
    formula=(
        F(r"I_j = \frac{1}{K}\sum_{k=1}^{K}\big(s_0 - s_{jk}\big)",
          "$s_0$ is the score on the test rows ($R^2$ or accuracy); $s_{jk}$ the score after shuffling predictor $j$ in repeat $k$"),
        F(r"\mathrm{Std}_j = \sqrt{\frac{1}{K}\sum_{k=1}^{K}\big(s_0 - s_{jk} - I_j\big)^2}",
          "scikit-learn's spread over repeats, dividing by $K$"),
    ),
    implementation=(
        "`sklearn.inspection.permutation_importance(estimator, X, y, n_repeats=<slider, default "
        "10>, scoring='r2' or 'accuracy', random_state=42, n_jobs=-1)` in "
        "`pages/07_Explainability.py`. `X` is the test rows after the model's own preprocessing, "
        "so the columns shuffled are the ones the model sees (one-hot columns separately). "
        "`scoring` is passed explicitly (`ml/regime.py` `permutation_scoring`) so the label "
        "names the metric used. The table's *Importance* is `importances_mean`, *Std* is "
        "`importances_std`."),
    meaning=(
        "An importance of 0.15 for HbA1c means the model's $R^2$ on the test rows falls by 0.15, "
        "on average, when HbA1c is scrambled. It measures how much this model relies on the "
        "predictor, not whether the predictor causes the outcome. Two correlated predictors "
        "share credit: shuffling one leaves the other to carry the information, so both can "
        "look unimportant. Negative values (scores that improve when shuffled) mean the "
        "predictor is not used usefully."),
    verification=(
        "A library call, checked against scikit-learn's documentation; "
        "`tests/test_importance_and_pdp_say_what_they_measure.py` holds the scoring and labels. "
        "R reproduces the worked example's numbers from the "
        "shuffles scikit-learn drew."),
    rows=(TableRow("sklearn.inspection.permutation_importance (scoring='r2'/'accuracy', n_repeats, random_state=42)", SKL,
                   "documentation check; tests/test_importance_and_pdp_say_what_they_measure.py; worked example agrees with R 4.6.0"),),
    pytests=("tests/test_importance_and_pdp_say_what_they_measure.py",),
    conventions=(
        Convention("Std divides by the number of repeats",
                   "The *Std* column is scikit-learn's `importances_std`, NumPy's default "
                   "standard deviation, which divides by the number of repeats rather than "
                   "repeats − 1. It is the one SD on the page that does; with the default 10 "
                   "repeats the sample SD would be $\\sqrt{10/9} = 1.054$ times larger."),
        Convention("Test rows versus training rows",
                   "Computed on training rows, permutation importance reflects what the model "
                   "memorized as well as what generalizes. The app uses the test rows."),
    ),
    references=("Breiman L. Random forests. Machine Learning 2001;45:5-32.",
                "Fisher A, Rudin C, Dominici F. All models are wrong, but many are useful. JMLR 2019;20:1-81.",
                "scikit-learn User Guide, section 4.2 'Permutation feature importance'."),
    example=Example(
        data=(
            T(("$i$", "$x_{1}$", "$x_{2}$", "$y = 1 + 2x_1$"), (1, 1, 5, 3), (2, 2, 3, 5), (3, 3, 6, 7),
              (4, 4, 2, 9), (5, 5, 4, 11), (6, 6, 1, 13)),
            T(("$i$", "1", "2", "3", "4", "5", "6"), ("Repeat 1", 5, 1, 6, 3, 2, 4), ("Repeat 2", 3, 1, 2, 6, 5, 4),
              ("Repeat 3", 3, 1, 4, 5, 2, 6),
              caption="The shuffled x1 column in each of three repeats, as scikit-learn drew them from random_state = 42",
              align="lrrrrrr"),
        ),
        data_note="A linear regression fits these rows exactly, so the score before shuffling is 1.",
        code=(
            "import numpy as np\n"
            "from sklearn.inspection import permutation_importance\n"
            "from sklearn.linear_model import LinearRegression\n"
            "X = np.array([[1, 5], [2, 3], [3, 6], [4, 2], [5, 4], [6, 1.0]])\n"
            "y = 1 + 2 * X[:, 0]\n"
            "model = LinearRegression().fit(X, y)\n"
            "pi = permutation_importance(model, X, y, n_repeats=3, scoring='r2', random_state=42, n_jobs=-1)\n"
            "result = {'x1_repeat_1': pi.importances[0, 0], 'x1_repeat_2': pi.importances[0, 1],\n"
            "          'x1_repeat_3': pi.importances[0, 2], 'x1_importance': pi.importances_mean[0],\n"
            "          'x1_std': pi.importances_std[0], 'x2_importance': pi.importances_mean[1]}"),
        steps=(
            S(r"The fit is exact ($\hat y = 1 + 2x_1$), so after shuffling, the drop in $R^2$ is",
              r"s_0 - s_k = \frac{\sum_i (x_{1i} - x^{\text{shuf}}_{1i})^2}{\sum_i (x_{1i} - 3.5)^2} = \frac{\sum_i (x_{1i} - x^{\text{shuf}}_{1i})^2}{17.5}"),
            S("Repeat 1: differences $(-4, 1, -3, 1, 3, 2)$", r"40 / 17.5 = 2.285714"),
            S("Repeat 2: differences $(-2, 1, 1, -2, 0, 2)$", r"14 / 17.5 = 0.8"),
            S("Repeat 3: differences $(-2, 1, -1, -1, 3, 0)$", r"16 / 17.5 = 0.914286"),
            S("Importance of $x_1$", r"I_1 = \tfrac{1}{3}(2.285714 + 0.8 + 0.914286) = 1.333333"),
            S("Std over the three repeats, dividing by 3", r"\mathrm{Std}_1 = 0.675049"),
            S("$x_2$ has coefficient 0, so shuffling it changes nothing", r"I_2 = 0"),
        ),
        r_code=(
            "x <- 1:6; s <- rbind(c(5, 1, 6, 3, 2, 4), c(3, 1, 2, 6, 5, 4), c(3, 1, 4, 5, 2, 6))\n"
            "d <- apply(s, 1, function(z) sum((x - z)^2)) / sum((x - mean(x))^2)\n"
            "c(x1_repeat_1 = d[1], x1_repeat_2 = d[2], x1_repeat_3 = d[3], x1_importance = mean(d), x1_std = sqrt(mean((d - mean(d))^2)), x2_importance = 0)"),
        values=(
            Value("x1_repeat_1", "$x_1$, repeat 1", _PI[0]),
            Value("x1_repeat_2", "$x_1$, repeat 2", _PI[1]),
            Value("x1_repeat_3", "$x_1$, repeat 3", _PI[2]),
            Value("x1_importance", "$x_1$ importance (mean)", _PI_MEAN),
            Value("x1_std", "$x_1$ Std (divisor 3)", _PI_SD0),
            Value("x2_importance", "$x_2$ importance", 0.0),
        ),
        note=("The shuffles are the ones scikit-learn drew from its seed; R is given them rather "
              "than asked to draw its own."),
    ),
)

_X1 = (1, 2, 3, 4, 5)
_X2 = (3, 1, 4, 2, 5)
_PD_DATA = T(("$i$", "$x_{1}$", "$x_{2}$", "$y = 1 + 2x_1 + x_2$"),
             *((i, a, b, 1 + 2 * a + b) for i, (a, b) in enumerate(zip(_X1, _X2), start=1)))

PARTIAL_DEPENDENCE = Entry(
    anchor="partial-dependence",
    title="Partial dependence",
    group="explain",
    summary="The model's average prediction when one predictor is set to a value for every row and everything else is left as observed, traced over a grid of values.",
    surfaces=("Explainability: Partial Dependence", "Report Export (figures)"),
    kind="library",
    formula=(
        F(r"\mathrm{PD}_j(v) = \frac{1}{n}\sum_{i=1}^{n} f\big(x_i \text{ with } x_{ij} := v\big)"),
        F(r"v \in \{\,100 \text{ evenly spaced values from } Q_{0.05}(x_j) \text{ to } Q_{0.95}(x_j)\,\}",
          "all distinct values when there are fewer than 100; two-way plots use a 15 × 15 grid"),
    ),
    implementation=(
        "`sklearn.inspection.partial_dependence(model, X, features=[j], kind='average', "
        "percentiles=(0.05, 0.95), grid_resolution=100)` in `pages/07_Explainability.py`, on the "
        "rows after the model's preprocessing (at most 2,000, drawn with seed 42), for the four "
        "predictors with the largest permutation importance; pairs use `grid_resolution=15` on "
        "at most 1,000 rows (seed 43). For a two-class outcome the curve is the predicted "
        "probability of the event (column 1; see *F1*)."),
    meaning=(
        "A rising curve says the model predicts higher values as the predictor rises, holding "
        "the rest of each person's record fixed. It shows what the model does, which can differ "
        "from what happens in the population. When predictors are correlated the curve averages "
        "over combinations that may not exist (a BMI of 45 with a waist of 70 cm). The grid "
        "stops at the 5th and 95th percentiles, so the tails are not shown."),
    verification=(
        "A library call, checked against scikit-learn's documentation; "
        "`tests/test_importance_and_pdp_say_what_they_measure.py` and `tests/test_pdp_2d.py` hold "
        "the arguments. R reproduces the worked example's curve."),
    rows=(TableRow("sklearn.inspection.partial_dependence (kind='average', percentiles=(0.05, 0.95), grid_resolution=100 or 15)", SKL,
                   "documentation check; tests/test_importance_and_pdp_say_what_they_measure.py, tests/test_pdp_2d.py; worked example agrees with R 4.6.0"),),
    pytests=("tests/test_importance_and_pdp_say_what_they_measure.py", "tests/test_pdp_2d.py"),
    conventions=(
        Convention("Average versus individual curves",
                   "`kind='average'` gives one curve; individual conditional expectation (ICE) "
                   "curves, one per row, show whether the average hides opposite effects. "
                   "Accumulated local effects (Apley & Zhu, 2020) avoid the correlated-predictor "
                   "problem. Neither is computed here."),
    ),
    references=("Friedman JH. Greedy function approximation: a gradient boosting machine. Ann Stat 2001;29:1189-1232.",
                "scikit-learn User Guide, section 4.1 'Partial dependence and individual conditional expectation plots'."),
    example=Example(
        data=(_PD_DATA,),
        data_note="A linear regression fits these rows exactly.",
        code=(
            "import numpy as np\n"
            "from sklearn.inspection import partial_dependence\n"
            "from sklearn.linear_model import LinearRegression\n"
            "X = np.array([[1, 3], [2, 1], [3, 4], [4, 2], [5, 5.0]])\n"
            "model = LinearRegression().fit(X, 1 + 2 * X[:, 0] + X[:, 1])\n"
            "pd_ = partial_dependence(model, X, features=[0], kind='average', percentiles=(0.05, 0.95), grid_resolution=100)\n"
            "result = {f'PD(x1 = {v:g})': a for v, a in zip(pd_['grid_values'][0], pd_['average'][0])}"),
        steps=(
            S("$x_1$ has 5 distinct values, fewer than 100, so they are the grid", r"v \in \{1, 2, 3, 4, 5\}"),
            S("With every row's $x_1$ set to $v$", r"f = 1 + 2v + x_2,\quad \bar x_2 = 3"),
            S("So the curve is a line with the coefficient as slope", r"\mathrm{PD}(v) = 4 + 2v"),
            S("At $v = 1, \\dots, 5$", r"6,\ 8,\ 10,\ 12,\ 14"),
        ),
        r_code=(
            "d <- data.frame(x1 = 1:5, x2 = c(3, 1, 4, 2, 5)); d$y <- 1 + 2 * d$x1 + d$x2; f <- lm(y ~ x1 + x2, d)\n"
            "v <- sapply(1:5, function(g) mean(predict(f, transform(d, x1 = g)))); names(v) <- paste0('PD(x1 = ', 1:5, ')'); v"),
        values=tuple(Value(f"PD(x1 = {v})", f"$\\mathrm{{PD}}(x_1 = {v})$", 4 + 2 * v) for v in _X1),
    ),
)

# The stump splits at x1 <= 2.5: left leaf mean 6 (2 rows), right 38/3 (3 rows).
_LEFT, _RIGHT = 6.0, 38 / 3
_TREE_E = (2 * _LEFT + 3 * _RIGHT) / 5

SHAP_VALUES = Entry(
    anchor="shap-values",
    title="SHAP values",
    group="explain",
    summary="Each predictor's contribution to one person's prediction, relative to the average prediction, computed by the SHAP library's explainer for the model type.",
    surfaces=("Explainability: SHAP Values", "Report Export (figures, Methods)"),
    kind="library",
    formula=(
        F(r"f(x) = \mathbb{E}[f] + \sum_{j} \phi_j(x)", "the contributions add up to the prediction"),
        F(r"\phi_j = b_j\,\big(x_j - \bar x_j^{\text{background}}\big)",
          "linear model, LinearExplainer with an independent background"),
        F(r"\phi_j = \sum_{S \subseteq N\setminus\{j\}} \frac{\lvert S\rvert!\,(\lvert N\rvert - \lvert S\rvert - 1)!}{\lvert N\rvert!}\,\big(f_{S\cup\{j\}} - f_S\big)",
          "tree model, TreeExplainer ('tree_path_dependent'): exact Shapley values, with the expectations taken over the training rows that reached each node; other models use KernelExplainer's weighted-regression approximation"),
    ),
    implementation=(
        "SHAP 0.52 in `pages/07_Explainability.py`: `shap.TreeExplainer(model)` for tree models; "
        "`shap.LinearExplainer(model, X_background)` for linear models; otherwise "
        "`shap.KernelExplainer(model.predict_proba or model.predict, 50 background rows)` on at "
        "most 50 explained rows, after asking first when it would be slow. Background (slider, "
        "default 100) and explained rows (default 200) are a random sample of the test rows "
        "drawn with the session seed (`ml/regime.py` `shap_row_sample`), after the model's "
        "preprocessing. Tree models explain the raw model output: log-odds for gradient-boosted "
        "classifiers, probability for random forests."),
    meaning=(
        "A SHAP value of +0.8 mmol/L for waist circumference means that, for this person, the "
        "model's prediction is 0.8 higher than average because of their waist value, given how "
        "the explainer distributes credit. The mean absolute SHAP value ranks predictors by how "
        "much they move predictions. Like permutation importance, it describes the model, not "
        "causation, and correlated predictors split credit in ways that depend on the "
        "explainer."),
    verification=(
        "A library call, checked against the SHAP documentation; "
        "`tests/test_shap_samples_rows_at_random.py` holds the row sampling. R reproduces "
        "both explainers' values in the worked example."),
    rows=(TableRow("shap.TreeExplainer (tree_path_dependent), shap.LinearExplainer (independent masker), shap.KernelExplainer", "SHAP 0.52.0",
                   "documentation check; tests/test_shap_samples_rows_at_random.py; worked example agrees with R 4.6.0"),),
    pytests=("tests/test_shap_samples_rows_at_random.py", "tests/test_shap_and_sensitivity.py"),
    conventions=(
        Convention("Interventional versus path-dependent",
                   "TreeExplainer without background data uses the 'tree_path_dependent' "
                   "algorithm, which follows the training rows' paths; with background data and "
                   "`feature_perturbation='interventional'` it breaks the dependence between "
                   "predictors instead. The two can differ when predictors are correlated. The app "
                   "uses the default."),
        Convention("Log-odds versus probability",
                   "For gradient-boosted classifiers the SHAP values add up to the log-odds, not "
                   "the probability. A contribution of +0.5 multiplies this person's predicted odds "
                   "by $e^{0.5} = 1.65$ relative to the model's baseline. It is not an odds "
                   "ratio for the predictor, and not 0.5 on the risk scale."),
    ),
    references=("Lundberg SM, Lee S-I. A unified approach to interpreting model predictions. NeurIPS 2017.",
                "Lundberg SM, et al. From local explanations to global understanding with explainable AI for trees. Nat Mach Intell 2020;2:56-67."),
    example=Example(
        data=(_PD_DATA,),
        data_note=("Two models: the exact linear fit, and a regression tree of depth 1. All five rows "
                   "are the background."),
        code=(
            "import numpy as np\n"
            "import shap\n"
            "from sklearn.linear_model import LinearRegression\n"
            "from sklearn.tree import DecisionTreeRegressor\n"
            "X = np.array([[1, 3], [2, 1], [3, 4], [4, 2], [5, 5.0]])\n"
            "y = 1 + 2 * X[:, 0] + X[:, 1]\n"
            "lin = shap.LinearExplainer(LinearRegression().fit(X, y), X)\n"
            "phi_lin = lin.shap_values(X)\n"
            "tree = shap.TreeExplainer(DecisionTreeRegressor(max_depth=1, random_state=0).fit(X, y))\n"
            "phi_tree = np.asarray(tree.shap_values(X))\n"
            "result = {'linear E[f]': float(np.ravel(lin.expected_value)[0]),\n"
            "          'linear phi x1, row 1': phi_lin[0, 0], 'linear phi x2, row 5': phi_lin[4, 1],\n"
            "          'tree E[f]': float(np.ravel(tree.expected_value)[0]),\n"
            "          'tree phi x1, row 1': phi_tree[0, 0], 'tree phi x1, row 5': phi_tree[4, 0],\n"
            "          'tree phi x2, row 5': phi_tree[4, 1]}"),
        steps=(
            S(r"Linear model $\hat y = 1 + 2x_1 + x_2$; background means $\bar x_1 = \bar x_2 = 3$", r"\mathbb{E}[f] = 1 + 6 + 3 = 10"),
            S("Row 1 ($x_1 = 1$)", r"\phi_{x_1} = 2\,(1 - 3) = -4"),
            S("Row 5 ($x_2 = 5$)", r"\phi_{x_2} = 1\,(5 - 3) = 2"),
            S("Depth-1 tree: the best split is $x_1 \\le 2.5$ (within-leaf sum of squares 16.67, against 25 for the next best)",
              r"\text{leaves: } \{6, 6\} \to 6,\quad \{11, 11, 16\} \to 38/3"),
            S("Expected value over the training rows", r"\mathbb{E}[f] = \tfrac{1}{5}(2\cdot 6 + 3\cdot 38/3) = 10"),
            S("Only $x_1$ is used. Row 1", r"\phi_{x_1} = 6 - 10 = -4"),
            S("Row 5", r"\phi_{x_1} = 38/3 - 10 = 2.666667,\quad \phi_{x_2} = 0"),
        ),
        r_code=(
            "x1 <- 1:5; x2 <- c(3, 1, 4, 2, 5); y <- 1 + 2 * x1 + x2; b <- coef(lm(y ~ x1 + x2))\n"
            "L <- mean(y[x1 <= 2.5]); R <- mean(y[x1 > 2.5]); E <- mean(ifelse(x1 <= 2.5, L, R))\n"
            "c(`linear E[f]` = mean(fitted(lm(y ~ x1 + x2))), `linear phi x1, row 1` = b[[2]] * (x1[1] - mean(x1)), `linear phi x2, row 5` = b[[3]] * (x2[5] - mean(x2)), `tree E[f]` = E, `tree phi x1, row 1` = L - E, `tree phi x1, row 5` = R - E, `tree phi x2, row 5` = 0)"),
        values=(
            Value("linear E[f]", r"Linear: $\mathbb{E}[f]$", 10.0),
            Value("linear phi x1, row 1", r"Linear: $\phi_{x_1}$, row 1", -4.0),
            Value("linear phi x2, row 5", r"Linear: $\phi_{x_2}$, row 5", 2.0),
            Value("tree E[f]", r"Tree: $\mathbb{E}[f]$", _TREE_E),
            Value("tree phi x1, row 1", r"Tree: $\phi_{x_1}$, row 1", _LEFT - _TREE_E),
            Value("tree phi x1, row 5", r"Tree: $\phi_{x_1}$, row 5", _RIGHT - _TREE_E),
            Value("tree phi x2, row 5", r"Tree: $\phi_{x_2}$, row 5", 0.0),
        ),
    ),
)

SUBGROUP_ANALYSIS = Entry(
    anchor="subgroup-analysis",
    title="Subgroup analysis: the test-set metric within each group, with BCa intervals",
    group="explain",
    summary="The test-set RMSE (numeric outcome) or accuracy (class outcome) within each level of a chosen categorical variable, each with a 95% BCa bootstrap interval from 200 resamples; levels with fewer than 5 test rows are left out.",
    surfaces=("Explainability: Subgroup Analysis",),
    kind="custom",
    formula=(
        F(r"\mathrm{RMSE}_g = \sqrt{\frac{1}{n_g}\sum_{i \in g}(y_i - \hat y_i)^2} \qquad \mathrm{Accuracy}_g = \frac{1}{n_g}\sum_{i \in g}\mathbf{1}[\hat y_i = y_i]",
          r"for each level $g$ with $n_g \ge 5$ test rows, and for all test rows together ('Overall')"),
        F(r"\text{95\% interval}_g = \text{BCa over 200 resamples of the rows in } g",
          "as in *Bootstrap BCa confidence intervals*, with the seed restarted at 42 for every group"),
    ),
    implementation=(
        "`ml/publication.py` `subgroup_analysis(y_test, y_test_pred, labels, task_type, "
        "n_bootstrap=200)`, called from `pages/07_Explainability.py` for each model marked for the "
        "paper. The predictions are the stored test-set ones (for a classifier, labels read at a "
        "probability of 0.5). Each group's interval is `ml/bootstrap.py` `bootstrap_metric` on that "
        "group's rows alone, with `RandomState(42)` restarted for every group; a level with fewer "
        "than 5 test rows is skipped. The page offers any categorical column with at most 20 "
        "levels other than the outcome, and the forest plot (`plot_forest_subgroups`) draws the "
        "same numbers."),
    meaning=(
        "A subgroup's number shows how well the model does for those people on the held-out rows. "
        "Small groups give wide intervals, and with many groups one will look worse by chance. "
        "Whether two groups' intervals overlap is not a test of a difference between them. Nothing "
        "is refitted, so the analysis cannot show whether a separate model would do better for a "
        "group."),
    verification=(
        "R 4.6.0 reproduces each group's metric, the overall one and the 5-row rule in the worked "
        "example; the intervals use the bootstrap checked under *Bootstrap BCa confidence "
        "intervals*. `tests/test_publication.py` exercises the function."),
    rows=(TableRow("subgroup_analysis (ml/publication.py) with bootstrap_metric (ml/bootstrap.py)", "custom (application code)",
                   "R 4.6.0 sqrt(tapply(...)) and the n >= 5 rule (worked example agrees with R 4.6.0); intervals as in bootstrap-bca-intervals"),),
    pytests=("tests/test_publication.py",),
    conventions=(
        Convention("200 resamples here, 1,000 on Train & Compare",
                   "With 200 resamples an interval's ends move noticeably with the seed, more than "
                   "with the 1,000 used for the test-set intervals on Train & Compare. Treat the "
                   "third decimal of a subgroup interval as noise."),
    ),
    example=Example(
        data=(T(("Group", "Test rows $n_g$", r"Misses $y - \hat y$"), ("F", 6, "1, −1, 2, −2, 0, 0"),
                ("M", 5, "3, −1, 1, −1, 1"), ("X", 3, "0.5, −0.5, 1"), align="lrl"),),
        code=(
            "import numpy as np\n"
            "from ml.publication import subgroup_analysis\n"
            "miss = np.array([1, -1, 2, -2, 0, 0,  3, -1, 1, -1, 1,  0.5, -0.5, 1])\n"
            "y = np.linspace(80, 120, 14)                # any outcome values\n"
            "pred = y - miss\n"
            "group = np.array(['F'] * 6 + ['M'] * 5 + ['X'] * 3)\n"
            "table = subgroup_analysis(y, pred, group, task_type='regression', n_bootstrap=200)\n"
            "est = dict(zip(table['Subgroup'], table['_estimate']))\n"
            "ci = dict(zip(table['Subgroup'], table['95% CI']))\n"
            "result = {'overall': est['Overall'], 'F': est['F'], 'M': est['M'], 'groups shown': len(table) - 1,\n"
            "          'interval F': ci['F'], 'interval M': ci['M']}"),
        steps=(
            S("Overall, all 14 test rows", r"\sqrt{(10 + 13 + 1.5)/14} = \sqrt{1.75} = 1.322876"),
            S("F, 6 rows", r"\sqrt{(1 + 1 + 4 + 4 + 0 + 0)/6} = \sqrt{10/6} = 1.290994"),
            S("M, 5 rows", r"\sqrt{(9 + 1 + 1 + 1 + 1)/5} = \sqrt{13/5} = 1.612452"),
            S("X has 3 rows, fewer than 5, so it is left out", r"2 \text{ groups shown}"),
        ),
        r_code=(
            "miss <- c(1, -1, 2, -2, 0, 0, 3, -1, 1, -1, 1, 0.5, -0.5, 1); g <- rep(c(\"F\", \"M\", \"X\"), c(6, 5, 3))\n"
            "rmse <- tapply(miss, g, function(e) sqrt(mean(e^2)))\n"
            "c(overall = sqrt(mean(miss^2)), F = rmse[[\"F\"]], M = rmse[[\"M\"]], `groups shown` = sum(table(g) >= 5))"),
        values=(Value("overall", "Overall RMSE", math.sqrt(24.5 / 14)),
                Value("F", "RMSE in F", math.sqrt(10 / 6)),
                Value("M", "RMSE in M", math.sqrt(13 / 5)),
                Value("groups shown", "Groups shown", 2)),
        note=("The intervals come from 200 random resamples of each group's rows. R cannot redraw "
              "NumPy's resamples, so they are shown live, not compared; their arithmetic is the "
              "BCa entry's."),
    ),
)

ENTRIES = (PERMUTATION_IMPORTANCE, PARTIAL_DEPENDENCE, SHAP_VALUES, SUBGROUP_ANALYSIS)
