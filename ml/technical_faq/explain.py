"""Technical FAQ: permutation importance, partial dependence and SHAP."""
from __future__ import annotations

import math

from ml.technical_faq.model import Convention, Entry, Example, TableRow, Value

SKL = "scikit-learn 1.9.0"

# x1 = 1..6 and y = 1 + 2·x1 exactly, so the fitted line is exact and the R²
# after shuffling x1 is 1 − Σ(x − x_shuffled)² / Σ(x − x̄)².
_SS = 17.5
_PI = (40 / _SS, 14 / _SS, 16 / _SS)
_PI_MEAN = sum(_PI) / 3
_PI_SD0 = math.sqrt(sum((v - _PI_MEAN) ** 2 for v in _PI) / 3)

PERMUTATION_IMPORTANCE = Entry(
    anchor="permutation-importance",
    title="Permutation importance",
    group="explain",
    summary="How much a model's score on the test rows drops when one predictor's values are shuffled, averaged over repeated shuffles: R² for a continuous outcome, accuracy for a class outcome.",
    surfaces=("Explainability: Permutation Importance", "Report Export (Methods, figures)"),
    kind="library",
    formula=(
        "s₀ = score of the fitted model on the test rows (R² or accuracy)\n"
        "For predictor j and repeat k: shuffle column j's values among the rows, score again → s_{jk}\n"
        "importance_j = mean_k (s₀ − s_{jk});  Std = SD over the repeats (divisor = number of repeats)"),
    implementation=(
        "`sklearn.inspection.permutation_importance(estimator, X, y, n_repeats=<slider, default "
        "10>, scoring='r2' or 'accuracy', random_state=42, n_jobs=-1)` in "
        "`pages/07_Explainability.py`. `X` is the test rows after the model's own preprocessing, "
        "so the columns shuffled are the ones the model sees (one-hot columns separately). "
        "`scoring` is passed explicitly (`ml/regime.py` `permutation_scoring`) so the label "
        "names the metric used. The table's *Importance* is `importances_mean`, *Std* is "
        "`importances_std`."),
    meaning=(
        "An importance of 0.15 for HbA1c means the model's R² on the test rows falls by 0.15, "
        "on average, when HbA1c is scrambled. It measures how much this model relies on the "
        "predictor, not whether the predictor causes the outcome. Two correlated predictors "
        "share credit: shuffling one leaves the other to carry the information, so both can "
        "look unimportant. Negative values (scores that improve when shuffled) mean the "
        "predictor is not used usefully."),
    verification=(
        "A library call, checked against scikit-learn's documentation; "
        "`tests/test_importance_and_pdp_say_what_they_measure.py` holds the scoring and labels. "
        "The worked example reproduces scikit-learn's number by hand and in R from the "
        "shuffles it drew."),
    rows=(TableRow("sklearn.inspection.permutation_importance (scoring='r2'/'accuracy', n_repeats, random_state=42)", SKL,
                   "documentation check; tests/test_importance_and_pdp_say_what_they_measure.py; worked example hand = live = R"),),
    pytests=("tests/test_importance_and_pdp_say_what_they_measure.py",),
    conventions=(
        Convention("Std divides by the number of repeats",
                   "The *Std* column is scikit-learn's `importances_std`, NumPy's default "
                   "standard deviation, which divides by the number of repeats rather than "
                   "repeats − 1. It is the one SD on the page that does; with the default 10 "
                   "repeats the sample SD would be √(10/9) = 1.054 times larger."),
        Convention("Test rows versus training rows",
                   "Computed on training rows, permutation importance reflects what the model "
                   "memorized as well as what generalizes. The app uses the test rows."),
    ),
    references=("Breiman L. Random forests. Machine Learning 2001;45:5-32.",
                "Fisher A, Rudin C, Dominici F. All models are wrong, but many are useful. JMLR 2019;20:1-81.",
                "scikit-learn User Guide, section 4.2 'Permutation feature importance'."),
    example=Example(
        data=("Six rows: x1 = (1, 2, 3, 4, 5, 6), x2 = (5, 3, 6, 2, 4, 1), y = 1 + 2·x1 = "
              "(3, 5, 7, 9, 11, 13). A linear regression fits these exactly (R² = 1). Three repeats."),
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
        hand=(
            "1. The fit is exact (ŷ = 1 + 2·x1), so s₀ = R² = 1. After shuffling x1 the prediction is "
            "1 + 2·x1_shuffled, and R² = 1 − 4Σ(x1 − x1_shuffled)²/(4Σ(x1 − 3.5)²); the drop is "
            "Σ(x1 − x1_shuffled)²/17.5.\n"
            "2. scikit-learn shuffles with NumPy's `RandomState`, seeded from `random_state = 42`. For "
            "six rows its three shuffled x1 columns are (5, 1, 6, 3, 2, 4), (3, 1, 2, 6, 5, 4) and "
            "(3, 1, 4, 5, 2, 6).\n"
            "3. Repeat 1: differences (−4, 1, −3, 1, 3, 2), squares sum to 40, drop 40/17.5 = **2.285714**. "
            "Repeat 2: (−2, 1, 1, −2, 0, 2), 14, drop **0.8**. Repeat 3: (−2, 1, −1, −1, 3, 0), 16, "
            "drop **0.914286**.\n"
            "4. Importance = (2.285714 + 0.8 + 0.914286)/3 = **1.333333**. Std over the three repeats, "
            "dividing by 3: **0.675049**.\n"
            "5. x2's coefficient is 0, so shuffling it changes nothing: importance **0**."),
        r_code=(
            "x <- 1:6; s <- rbind(c(5, 1, 6, 3, 2, 4), c(3, 1, 2, 6, 5, 4), c(3, 1, 4, 5, 2, 6))\n"
            "d <- apply(s, 1, function(z) sum((x - z)^2)) / sum((x - mean(x))^2)\n"
            "c(x1_repeat_1 = d[1], x1_repeat_2 = d[2], x1_repeat_3 = d[3], x1_importance = mean(d), x1_std = sqrt(mean((d - mean(d))^2)), x2_importance = 0)"),
        values=(
            Value("x1_repeat_1", "x1, repeat 1", _PI[0]),
            Value("x1_repeat_2", "x1, repeat 2", _PI[1]),
            Value("x1_repeat_3", "x1, repeat 3", _PI[2]),
            Value("x1_importance", "x1 importance (mean)", _PI_MEAN),
            Value("x1_std", "x1 Std (divisor 3)", _PI_SD0),
            Value("x2_importance", "x2 importance", 0.0),
        ),
        note=("The shuffles are the ones scikit-learn drew from its seed; R is given them rather "
              "than asked to draw its own."),
    ),
)

_X1 = (1, 2, 3, 4, 5)
_X2 = (3, 1, 4, 2, 5)

PARTIAL_DEPENDENCE = Entry(
    anchor="partial-dependence",
    title="Partial dependence",
    group="explain",
    summary="The model's average prediction when one predictor is set to a value for every row and everything else is left as observed, traced over a grid of values.",
    surfaces=("Explainability: Partial Dependence", "Report Export (figures)"),
    kind="library",
    formula=(
        "PD_j(v) = (1/n) Σ_i f(x_i with x_ij replaced by v)\n"
        "Grid: 100 evenly spaced values from the 5th to the 95th percentile of x_j\n"
        "  (all distinct values when there are fewer than 100); 2-D plots: 15 × 15"),
    implementation=(
        "`sklearn.inspection.partial_dependence(model, X, features=[j], kind='average', "
        "percentiles=(0.05, 0.95), grid_resolution=100)` in `pages/07_Explainability.py`, on the "
        "rows after the model's preprocessing (at most 2,000, drawn with seed 42), for the four "
        "predictors with the largest permutation importance; pairs use `grid_resolution=15` on "
        "at most 1,000 rows (seed 43). For a classifier the curve is the predicted probability "
        "of the positive class."),
    meaning=(
        "A rising curve says the model predicts higher values as the predictor rises, holding "
        "the rest of each person's record fixed. It shows what the model does, which can differ "
        "from what happens in the population. When predictors are correlated the curve averages "
        "over combinations that may not exist (a BMI of 45 with a waist of 70 cm). The grid "
        "stops at the 5th and 95th percentiles, so the tails are not shown."),
    verification=(
        "A library call, checked against scikit-learn's documentation; "
        "`tests/test_importance_and_pdp_say_what_they_measure.py` and `tests/test_pdp_2d.py` hold "
        "the arguments. The worked example reproduces the curve by hand and in R."),
    rows=(TableRow("sklearn.inspection.partial_dependence (kind='average', percentiles=(0.05, 0.95), grid_resolution=100 or 15)", SKL,
                   "documentation check; tests/test_importance_and_pdp_say_what_they_measure.py, tests/test_pdp_2d.py; worked example hand = live = R"),),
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
        data=("Five rows: x1 = (1, 2, 3, 4, 5), x2 = (3, 1, 4, 2, 5), y = 1 + 2·x1 + x2 = "
              "(6, 6, 11, 11, 16). A linear regression fits these exactly."),
        code=(
            "import numpy as np\n"
            "from sklearn.inspection import partial_dependence\n"
            "from sklearn.linear_model import LinearRegression\n"
            "X = np.array([[1, 3], [2, 1], [3, 4], [4, 2], [5, 5.0]])\n"
            "model = LinearRegression().fit(X, 1 + 2 * X[:, 0] + X[:, 1])\n"
            "pd_ = partial_dependence(model, X, features=[0], kind='average', percentiles=(0.05, 0.95), grid_resolution=100)\n"
            "result = {f'PD(x1 = {v:g})': a for v, a in zip(pd_['grid_values'][0], pd_['average'][0])}"),
        hand=(
            "1. x1 has 5 distinct values, fewer than 100, so the grid is (1, 2, 3, 4, 5).\n"
            "2. With every row's x1 set to v, each prediction is 1 + 2v + x2, and the mean of x2 is "
            "(3 + 1 + 4 + 2 + 5)/5 = 3. So PD(v) = 4 + 2v.\n"
            "3. PD = **6**, **8**, **10**, **12**, **14** at v = 1…5: a line whose slope is the "
            "coefficient, as it should be for a linear model."),
        r_code=(
            "d <- data.frame(x1 = 1:5, x2 = c(3, 1, 4, 2, 5)); d$y <- 1 + 2 * d$x1 + d$x2; f <- lm(y ~ x1 + x2, d)\n"
            "v <- sapply(1:5, function(g) mean(predict(f, transform(d, x1 = g)))); names(v) <- paste0('PD(x1 = ', 1:5, ')'); v"),
        values=tuple(Value(f"PD(x1 = {v})", f"Partial dependence at x1 = {v}", 4 + 2 * v) for v in _X1),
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
        "f(x) = E[f] + Σ_j φ_j(x)   (contributions add up to the prediction)\n"
        "Linear model (LinearExplainer, independent background):  φ_j = b_j · (x_j − mean_background(x_j))\n"
        "Tree model (TreeExplainer, 'tree_path_dependent'): exact Shapley values of the tree, with E[f] and\n"
        "  the conditional expectations taken over the training rows that reached each node\n"
        "Other models: KernelExplainer, a weighted-regression approximation over a background sample"),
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
        "`tests/test_shap_samples_rows_at_random.py` holds the row sampling. The worked example "
        "reproduces both explainers' values by hand and in R."),
    rows=(TableRow("shap.TreeExplainer (tree_path_dependent), shap.LinearExplainer (independent masker), shap.KernelExplainer", "SHAP 0.52.0",
                   "documentation check; tests/test_shap_samples_rows_at_random.py; worked example hand = live = R"),),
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
                   "the probability. A contribution of +0.5 is an odds ratio of e^0.5 = 1.65 for "
                   "that person, not 0.5 on the risk scale."),
    ),
    references=("Lundberg SM, Lee S-I. A unified approach to interpreting model predictions. NeurIPS 2017.",
                "Lundberg SM, et al. From local explanations to global understanding with explainable AI for trees. Nat Mach Intell 2020;2:56-67."),
    example=Example(
        data=("The five rows of the partial dependence example: x1 = (1, 2, 3, 4, 5), "
              "x2 = (3, 1, 4, 2, 5), y = (6, 6, 11, 11, 16). Two models: the exact linear fit, and "
              "a regression tree of depth 1. All five rows are the background."),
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
        hand=(
            "**Linear model** ŷ = 1 + 2·x1 + x2. Background means: x1 = 3, x2 = 3, so "
            "E[f] = 1 + 6 + 3 = **10**. Row 1 (x1 = 1): φ_x1 = 2·(1 − 3) = **−4**. Row 5 (x2 = 5): "
            "φ_x2 = 1·(5 − 3) = **2**.\n\n"
            "**Depth-1 tree.** The best single split is x1 ≤ 2.5: the sum of squares within the two "
            "leaves is 16.67, against 25 for the next best (x1 ≤ 4.5 or x2 ≤ 4.5). Left leaf: rows "
            "1–2, mean 6. Right leaf: rows 3–5, mean 38/3 = 12.667. E[f] over the training rows = "
            "(2·6 + 3·38/3)/5 = **10**, the mean of y. Only x1 is used, so for row 1 "
            "φ_x1 = 6 − 10 = **−4**; for row 5 φ_x1 = 12.667 − 10 = **2.666667** and φ_x2 = **0**."),
        r_code=(
            "x1 <- 1:5; x2 <- c(3, 1, 4, 2, 5); y <- 1 + 2 * x1 + x2; b <- coef(lm(y ~ x1 + x2))\n"
            "L <- mean(y[x1 <= 2.5]); R <- mean(y[x1 > 2.5]); E <- mean(ifelse(x1 <= 2.5, L, R))\n"
            "c(`linear E[f]` = mean(fitted(lm(y ~ x1 + x2))), `linear phi x1, row 1` = b[[2]] * (x1[1] - mean(x1)), `linear phi x2, row 5` = b[[3]] * (x2[5] - mean(x2)), `tree E[f]` = E, `tree phi x1, row 1` = L - E, `tree phi x1, row 5` = R - E, `tree phi x2, row 5` = 0)"),
        values=(
            Value("linear E[f]", "Linear: expected value", 10.0),
            Value("linear phi x1, row 1", "Linear: φ for x1, row 1", -4.0),
            Value("linear phi x2, row 5", "Linear: φ for x2, row 5", 2.0),
            Value("tree E[f]", "Tree: expected value", _TREE_E),
            Value("tree phi x1, row 1", "Tree: φ for x1, row 1", _LEFT - _TREE_E),
            Value("tree phi x1, row 5", "Tree: φ for x1, row 5", _RIGHT - _TREE_E),
            Value("tree phi x2, row 5", "Tree: φ for x2, row 5", 0.0),
        ),
    ),
)

ENTRIES = (PERMUTATION_IMPORTANCE, PARTIAL_DEPENDENCE, SHAP_VALUES)
