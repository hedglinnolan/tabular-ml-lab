"""The Theory Reference describes what the app computes, and its statistics are right.

Each test pins one correction to `pages/11_Theory_Reference.py` or
`utils/theory_demos.py`. Where the claim is about the app, the test reads the
code it describes as well, so a change on either side shows up here.

The page's text is read as string constants from the syntax tree, with adjacent
literals folded and whitespace collapsed, so a phrase split across source lines
still matches.
"""
from __future__ import annotations

import ast
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

THEORY = ROOT / "pages" / "11_Theory_Reference.py"
DEMOS = ROOT / "utils" / "theory_demos.py"


def _field(v: ast.AST) -> str:
    """An f-string field as the reader sees it: a citation's text, a test's name."""
    from ml.stats_tests import K_SAMPLE_ANOVA, TWO_SAMPLE_T_TEST
    names = {"TWO_SAMPLE_T_TEST": TWO_SAMPLE_T_TEST, "K_SAMPLE_ANOVA": K_SAMPLE_ANOVA}
    inner = getattr(v, "value", None)
    if (isinstance(inner, ast.Call) and getattr(inner.func, "id", None) == "cite"
            and inner.args and isinstance(inner.args[0], ast.Constant)):
        return f"[{inner.args[0].value}]"
    if isinstance(inner, ast.Name) and inner.id in names:
        return names[inner.id]
    return "{}"


def _strings(path: Path = THEORY, function: str | None = None) -> list[str]:
    """Every string constant in `path` (or in one function of it)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    if function is not None:
        tree = next(n for n in ast.walk(tree)
                    if isinstance(n, ast.FunctionDef) and n.name == function)
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            out.append(node.value)
        elif isinstance(node, ast.JoinedStr):
            out.append("".join(v.value if isinstance(v, ast.Constant) else _field(v)
                               for v in node.values))
    return [" ".join(s.split()) for s in out]


def _corpus(path: Path = THEORY, function: str | None = None) -> str:
    return "\n".join(_strings(path, function))


def _chapter(function: str) -> str:
    """The text one chapter's render function writes."""
    return _corpus(THEORY, function)


def _source(*parts: str) -> str:
    return (ROOT.joinpath(*parts)).read_text(encoding="utf-8")


def _section_titles() -> list[str]:
    """The headings passed to `section(...)` on the page."""
    tree = ast.parse(THEORY.read_text(encoding="utf-8"))
    titles = []
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and getattr(node.func, "id", None) == "section"
                and node.args and isinstance(node.args[0], ast.Constant)):
            titles.append(node.args[0].value)
    return titles


# ── Data Quality & Assumptions ───────────────────────────────────────────────

def DQ() -> str:
    return _chapter("render_data_quality")


def test_the_imputers_named_are_the_ones_the_pipeline_builds():
    text = DQ()
    pipeline = _source("ml", "pipeline.py")
    assert "KNNImputer" not in pipeline, "KNN imputation exists now; say so on the page"
    assert "KNN, and iterative imputation" not in text
    assert "mean, median, KNN, and iterative imputation" not in text
    assert "This app does not offer KNN imputation" in text
    # The iterative imputer fills once (no sample_posterior, one fit).
    assert "IterativeImputer(" in pipeline and "sample_posterior=True" not in pipeline
    assert "it is a single imputation, not multiple imputation" in text
    assert "This is the gold standard under MAR" not in text


def test_the_skewness_formula_is_the_one_pandas_computes():
    text = DQ()
    assert r"G_1 = \frac{n}{(n-1)(n-2)}" in text
    x = np.array([1.0, 2.0, 2.5, 3.1, 4.0, 7.5, 12.0, 30.0])
    n, s = len(x), x.std(ddof=1)
    g1 = n / ((n - 1) * (n - 2)) * np.sum(((x - x.mean()) / s) ** 3)
    assert g1 == pytest.approx(pd.Series(x).skew(), rel=1e-12)


def test_the_skew_threshold_is_the_one_the_eda_page_flags():
    text = DQ()
    eda = _source("pages", "02_EDA.py")
    assert "heavily skewed (|skew| > 2)" in eda
    assert "flags features with |skewness| > 2" in text
    assert "(|skewness| > 1, |kurtosis| > 3)" not in text


def test_a_skewed_predictor_is_not_called_a_normality_violation():
    text = DQ()
    assert "Skewness also violates the normality assumption" not in text
    assert "that assumption is about the residuals, not the predictors" in text


def test_vif_inflates_the_variance_not_the_standard_error_by_its_value():
    text = DQ()
    assert "uncertainty is 5× larger than necessary" not in text
    assert "√5 ≈ 2.2 times larger" in text
    assert "the coefficient estimate is essentially noise" not in text


def test_the_collinearity_cut_offs_are_the_eda_pages():
    text = DQ()
    recommender = _source("ml", "eda_recommender.py")
    regime = _source("ml", "regime.py")
    assert "if corr_val > 0.85" in recommender
    assert "(|r| > 0.85)" in text and "(|r| > 0.8)" not in text
    assert '"flag_threshold": 10.0 * baseline' in regime
    assert "10 × (n − 1)/(n − p)" in text


def test_the_epv_section_says_the_rule_of_ten_is_superseded():
    from utils.theory_anchors import THEORY_ANCHORS
    text = DQ()
    anchor = THEORY_ANCHORS["sample_size"]["section"]
    assert anchor == "Events Per Candidate Parameter (EPV)"
    assert anchor in _section_titles(), "the coaching link names a heading the page lacks"
    assert "it remains a useful starting point" not in text
    assert "well-tested through simulation" not in text
    assert "criteria-based minimum sample size" in text


def test_the_two_sample_power_shortcut_is_per_group():
    text = DQ()
    assert r"n_{\text{per group}} \approx \frac{16 \, \sigma^2}{\delta^2}" in text
    assert "This is essentially the EPV ≥ 10 rule rewritten" not in text


def test_the_outlier_treatments_named_are_the_ones_preprocess_builds():
    text = DQ()
    ops = _source("ml", "preprocess_operators.py")
    assert 'if self.method == "mad"' in ops and '"iqr"' not in ops
    assert "IQR-based clipping" not in text
    assert "percentile or IQR-based" not in text
    assert "percentile clipping and MAD-based capping" in text


def test_a_wrong_value_is_set_to_missing_not_clipped():
    text = DQ()
    assert "→ **Clip** the feature, keep the row." not in text
    assert "**Set the value to missing** and impute it" in text
    assert "measurement error or entry-error in a feature column" not in text


def test_huber_regression_is_not_sold_as_a_cure_for_leverage():
    assert "It does not protect against a high-leverage point" in DQ()


def test_a_forest_is_not_told_to_use_few_trees():
    assert "Random Forest with few, shallow trees" not in DQ()


def test_the_edge_length_example_cites_the_book_that_has_it():
    text = DQ()
    i = text.index("curse of dimensionality**, and it affects distance-based methods")
    assert "Hastie et al., ESL §2.5" in text[i:i + 400]


def test_the_plausibility_bands_and_presets_are_described_as_coded():
    from ml.physiology_reference import PLAUSIBILITY_PRESETS, DEFAULT_PLAUSIBILITY_PRESET
    text = DQ()
    shares = ", ".join(f"{v:.0%}" for v in list(PLAUSIBILITY_PRESETS.values())[:-1])
    shares += f" or {list(PLAUSIBILITY_PRESETS.values())[-1]:.0%}"
    assert shares == "3%, 5% or 10%"
    assert f"more than {shares} of its values do" in text
    assert "(the Sensitive, Standard and Lenient presets; Standard is the default)" in text
    assert DEFAULT_PLAUSIBILITY_PRESET == "Standard"
    assert "survey-weighted NHANES 2001–2018 1st–99th percentile bands" in text


def test_the_validity_matrix_cooks_cut_off_is_named():
    from scipy.stats import f
    from ml import model_validity as mv
    assert mv.COOK_F_QUANTILE == 0.5
    text = DQ()
    assert "the median of the F distribution with k and n − k degrees of freedom" in text
    assert f"({f.ppf(0.5, 3, 97):.2f} for k = 3 and n = 100)" in text


# ── Feature Engineering & Selection ──────────────────────────────────────────

def FE() -> str:
    return _chapter("render_feature_engineering")


def test_tda_features_are_described_as_the_constants_that_got_them_removed():
    """#187: the page made dataset-level constants, so the option is gone."""
    text = FE()
    fe_page = _source("pages", "03_Feature_Engineering.py")
    assert "tda_features_array" not in fe_page
    assert "copied onto every row" in text
    assert "so the option was removed" in text
    assert "Betti numbers at various scales" not in text


def test_the_explainability_ratings_are_the_feature_engineering_pages():
    text = FE()
    fe_page = _source("pages", "03_Feature_Engineering.py")
    assert "**Explainability impact:** 🔴 **High** — \"Age×BMI interaction\"" in fe_page
    assert "**Explainability impact:** 🟡 **Medium** — \"`log(glucose)`\"" in fe_page
    assert "🔴 **High impact** — Polynomial features." in text
    assert "🟡 **Medium impact** — Mathematical transforms and PCA/UMAP." in text
    assert "🟡 **Medium impact** — Polynomial features." not in text
    assert "the orange and red techniques" not in text


def test_encoding_is_described_where_and_as_the_pipeline_does_it():
    text = FE()
    pipeline = _source("ml", "pipeline.py")
    assert "onehot_drop: str = 'if_binary'" in pipeline and "TargetEncoder(" in pipeline
    assert 'UNPENALIZED_LINEAR_MODELS = frozenset({"glm", "huber"})' in pipeline
    assert "The <strong>Feature Engineering</strong> page offers one-hot, ordinal, and target" not in text
    assert "automatically handles the reference category" not in text
    assert "one-hot drops one reference level per feature: the first level in sorted order" in text
    assert "dropping one only for a two-level feature" in text
    assert "leave-one-out target encoding with additive smoothing" not in text
    assert "scikit-learn's TargetEncoder, which this app uses, does both." in text


def test_rfe_cv_is_described_with_the_estimator_it_uses():
    text = FE()
    fs = _source("ml", "feature_selection.py")
    rfe = fs[fs.index("def rfe_cv_selection"):fs.index("def univariate_screening")]
    assert "Ridge(" in rfe and "LogisticRegression(" in rfe
    assert "so the selected features are tailored to the model you'll use downstream" not in text
    assert "it is not tailored to the model you train later" in text


def test_univariate_screening_names_the_tests_it_runs():
    text = FE()
    fs = _source("ml", "feature_selection.py")
    assert "kruskal(" in fs and "spearmanr(" in fs and "pearsonr(" in fs
    assert "With three or more classes it uses the **Kruskal-Wallis test**." in text
    assert "which captures monotone (not just linear) relationships. Each test" not in text


def test_the_consensus_rule_and_its_limits_are_stated():
    text = FE()
    page = _source("pages", "04_Feature_Selection.py")
    assert "consensus_threshold = max(2, len(results) // 2)" in page
    assert "the features chosen by at least two of the methods that ran" in text
    assert "four fundamentally different filters" not in text
    assert "it is not independent confirmation" in text


def test_the_leakage_callout_says_where_feature_selection_runs():
    text = FE()
    page = _source("pages", "04_Feature_Selection.py")
    assert "train_row_mask" in page
    assert "Feature selection is performed before the train-test split" not in text
    assert "Feature selection is not repeated inside each cross-validation fold" in text
    assert "A 0.1% gap on a complex model is a red flag" not in text


def test_ratio_and_binning_cautions_match_the_page_and_the_evidence():
    text = FE()
    fe_page = _source("pages", "03_Feature_Engineering.py")
    assert "denominator contains zeros" in fe_page
    assert "The app clips or warns when this occurs." not in text
    assert "skips a ratio whose denominator contains a zero" in text
    assert "ratios control for a confounding variable" not in text
    assert "that represent genuine regime changes" not in text


# ── Model Families ───────────────────────────────────────────────────────────

def MF() -> str:
    return _chapter("render_model_families")


def test_the_model_groups_are_the_train_pages():
    from ml.model_registry import get_registry
    groups = {spec.group for spec in get_registry().values()}
    assert groups == {"Linear", "Trees", "Boosting", "Distance", "Margin",
                      "Probabilistic", "Neural Net"}
    text = MF()
    assert ("seven groups: Linear, Trees, Boosting, Distance, Margin, Probabilistic "
            "and Neural Net") in text
    assert "organizes models into six families" not in text


def test_logistic_regression_is_penalized_and_the_glm_is_not():
    from ml.model_registry import get_registry
    from models.glm import GLMWrapper
    reg = get_registry()
    assert reg["logreg"].default_params["C"] == 1.0
    assert np.isinf(GLMWrapper(task_type="classification").model.C)
    text = MF()
    assert "the model named **Logistic Regression** is penalized" in text
    assert "**GLM (logistic)** is the unpenalized maximum-likelihood fit" in text
    assert "It has no Poisson or Gamma family." in text


def test_odds_ratios_are_not_called_comparable_across_studies():
    text = MF()
    assert "because they are interpretable and comparable across studies" not in text
    assert "(non-collapsibility)" in text


def test_the_forest_feature_subset_is_scikit_learns_default():
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from models.rf import RFWrapper
    assert RandomForestRegressor().max_features == 1.0
    assert RandomForestClassifier().max_features == "sqrt"
    assert "max_features" not in _source("models", "rf.py")
    assert RFWrapper(task_type="regression").model.max_features == 1.0
    text = MF()
    assert "(typically √p for classification, p/3 for regression)" not in text
    assert "takes √p for classification but all p for regression by default" in text


def test_the_tree_callout_does_not_claim_preprocessing_is_skipped():
    from ml.model_registry import get_registry
    from ml.pipeline import scaling_from_recipe
    # No scaling is required, so Smart Defaults fall back to the data's choice.
    assert scaling_from_recipe("rf", get_registry())["applied"] is None
    text = MF()
    assert "the coaching layer skips those preprocessing steps automatically" not in text
    assert "categorical features are split by subset membership" not in text


def test_naive_bayes_is_not_called_well_calibrated():
    text = MF()
    assert "well-calibrated, fast baseline" not in text
    assert "Naive Bayes probabilities are often poorly calibrated" in text


def test_the_network_takeaway_cites_evidence_not_round_numbers():
    text = MF()
    assert "(n > 5,000)" not in text
    assert "(Grinsztajn et al., 2022)" in text


def test_scaling_is_not_said_to_leave_every_linear_model_unchanged():
    text = MF()
    assert "Unlike linear models (where scaling only affects coefficient" not in text
    assert "It also changes the predictions of penalized linear models" in text


# ── Preprocessing Theory ─────────────────────────────────────────────────────

def PP() -> str:
    return _chapter("render_preprocessing")


def test_the_pipeline_steps_are_listed_in_the_order_they_are_built():
    pipeline = _source("ml", "pipeline.py")
    body = pipeline[pipeline.index("def build_preprocessing_pipeline"):]
    order = [body.index(s) for s in ("('imputer'", "('power_transform'", "'outlier',",
                                     "('scaler'", "('kmeans_features'", "('pca'")]
    assert order == sorted(order)
    text = PP()
    assert "3. **Power transform** (optional)" in text
    assert "4. **Outlier capping** (optional)" in text
    assert "5. **Feature transformation** — Log, power, or PCA transforms" not in text


def test_the_preprocess_modes_and_preference_are_named_as_on_screen():
    page = _source("pages", "05_Preprocess.py")
    assert "Smart Defaults (recommended)" in page and "Advanced (full control)" in page
    text = PP()
    assert "<strong>Smart Defaults</strong> (recommended)" in text
    assert "<strong>Auto</strong> (smart defaults" not in text
    # The interpretability preference was retired (only "High" ever did
    # anything); the chapter describes the notes at each transform instead.
    assert 'key="interpretability_mode"' not in page
    assert "_MEANING_NOTE" in page
    assert "Interpretability preference has three levels" not in text
    assert "says this at each control when you turn one on" in text
    assert "Allows most transforms but limits complexity" not in text


def test_rescaling_does_not_change_a_points_leverage():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(40, 2))
    X[0] = [8.0, -6.0]

    def hat(M):
        A = np.column_stack([np.ones(len(M)), M])
        return np.diag(A @ np.linalg.pinv(A.T @ A) @ A.T)

    med = np.median(X, axis=0)
    iqr = np.subtract(*np.percentile(X, [75, 25], axis=0))
    assert hat((X - med) / iqr) == pytest.approx(hat(X), rel=1e-9)
    text = PP()
    assert "it reduces the outlier's influence without altering the value" not in text
    assert "keeps exactly the same leverage and influence after any rescaling" in text


def test_the_preprocessing_chapter_lists_only_built_imputers_and_cappers():
    text = PP()
    titles = _section_titles()
    assert "KNN Imputation" not in titles and "Constant Fill" in titles
    assert "IQR-based clipping" not in text
    assert "MAD capping" in text
    pipeline = _source("ml", "pipeline.py")
    assert "max_iter=10" in pipeline
    assert "with up to 10 rounds" in text
    assert "it produces one completed dataset, not several" in text
    assert "This is the most principled approach under the MAR assumption" not in text


def test_lda_predictions_do_not_change_when_a_feature_is_rescaled():
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    rng = np.random.default_rng(5)
    X = rng.normal(size=(120, 3))
    y = (X[:, 0] + 0.5 * X[:, 1] + rng.normal(size=120) > 0).astype(int)
    p1 = LinearDiscriminantAnalysis().fit(X, y).predict_proba(X)
    Xs = X * np.array([1.0, 250.0, 0.01])
    p2 = LinearDiscriminantAnalysis().fit(Xs, y).predict_proba(Xs)
    assert p2 == pytest.approx(p1, abs=1e-8)
    text = PP()
    assert "| Probabilistic | **Depends** |" not in text
    assert "| Probabilistic | **No** |" in text


def test_the_smart_default_scaling_callout_matches_the_recipe():
    from ml.model_registry import get_registry
    from ml.pipeline import scaling_from_recipe
    reg = get_registry()
    for key in ("ridge", "lasso", "lda", "knn_reg", "svc", "nn"):
        assert scaling_from_recipe(key, reg)["applied"] == "standard", key
    for key in ("rf", "glm", "huber", "gaussian_nb"):
        assert scaling_from_recipe(key, reg)["applied"] is None, key
    text = PP()
    assert "no scaling for trees, and robust scaling when the EDA detected outliers" not in text
    assert "Smart Defaults give standard scaling to every model that needs it" in text


def test_the_split_text_describes_the_sealed_test_set():
    from utils.test_lockbox import DEFAULT_TEST_FRACTION
    assert DEFAULT_TEST_FRACTION == 0.15
    text = PP()
    assert "15% of the rows by default" in text
    assert "It opens only for the models you mark for reporting" in text
    assert "reserving the test set for final evaluation only" not in text


def test_standard_scaling_is_described_with_scikit_learns_divisor():
    from sklearn.preprocessing import StandardScaler
    x = np.array([[1.0], [2.0], [4.0], [7.0]])
    assert StandardScaler().fit(x).scale_[0] == pytest.approx(x.std(ddof=0))
    text = PP()
    assert "scikit-learn divides by n rather than n − 1 here" in text
    assert "It assumes that the feature is approximately normal" not in text


# ── Evaluation & Validation ──────────────────────────────────────────────────

def EV() -> str:
    return _chapter("render_evaluation")


def test_f1_auc_and_average_precision_are_defined_as_ml_eval_computes_them():
    from ml.eval import METRIC_DISPLAY_NAMES, f1_metric
    y = np.array([0, 0, 1, 1, 1, 0, 1, 0])
    p = np.array([0, 1, 1, 0, 1, 0, 1, 0])
    from sklearn.metrics import f1_score
    assert f1_metric(y, p) == pytest.approx(f1_score(y, p, pos_label=1))
    y3 = np.array([0, 1, 2, 2, 1, 0])
    p3 = np.array([0, 2, 2, 1, 1, 0])
    assert f1_metric(y3, p3) == pytest.approx(f1_score(y3, p3, average="macro"))
    src = _source("ml", "eval.py")
    assert "multi_class='ovr',\n                                                         average='macro'" in src
    assert METRIC_DISPLAY_NAMES["PR-AUC"] == "Average precision (PR-AUC)"
    text = EV()
    assert "it is the F1 of the positive class, the label that sorts last" in text
    assert "For three or more classes it is **macro F1**" in text
    assert "it reports the **macro one-vs-rest** AUC" in text
    assert "shown as \"Average precision (PR-AUC)\"" in text
    assert "how well the model *ranks* positive cases above negative ones" not in text


def test_the_metric_callouts_put_intervals_on_the_test_set_only():
    ui = _source("utils", "train_results_ui.py")
    assert "n_resamples=1000" in ui and "95% BCa" in ui
    text = EV()
    assert "95% BCa bootstrap intervals (1,000 resamples) appear only on the test set" in text
    assert "AUPRC for every trained classification model, with bootstrap 95% confidence" not in text
    assert "warns when accuracy is high but AUROC is low" not in text
    assert "flags models where R² is negative on the test set as severely overfitting" not in text


def test_r_squared_is_against_the_mean_of_the_rows_scored():
    from sklearn.metrics import r2_score
    y = np.array([10.0, 12.0, 9.0, 15.0])
    yhat = np.array([11.0, 11.5, 10.0, 13.0])
    assert r2_score(y, yhat) == pytest.approx(
        1 - np.sum((y - yhat) ** 2) / np.sum((y - y.mean()) ** 2))
    text = EV()
    assert "against the mean of the rows being scored" in text
    assert "simply predicting the training mean for every" not in text


def test_the_cv_average_and_the_fold_comparison_are_described_as_coded():
    from ml.eval import cv_metric_definition
    assert "not the square root of the mean MSE" in cv_metric_definition("RMSE")
    ui = _source("utils", "train_results_ui.py")
    assert "No p-value is given" in ui and "Nadeau & Bengio, 2003" in ui
    text = EV()
    assert "For RMSE that is the mean of the per-fold RMSEs" in text
    assert "It gives **no p-value**." in text
    assert "That spread *is* the uncertainty in your performance estimate." not in text


def test_tuning_is_described_on_the_rows_it_uses():
    page = _source("pages", "06_Train_and_Compare.py")
    body = page[page.index("def optimize_model_hyperparameters"):]
    body = body[:body.index("study = optuna.create_study")]
    assert "X_val_transformed" in body and "cross_val_score" not in body
    text = EV()
    assert "it scores each candidate setting on the validation set" in text
    assert "using CV performance as the objective" not in text


def test_calibration_directions_and_definitions_are_right():
    from ml import model_validity as mv
    from ml.calibration import calibration_regression
    assert mv.CAL_SLOPE_TOLERANCE == 0.20 and mv.CITL_TOLERANCE == 0.20
    y = np.array([3.0, 5.0, 7.0, 9.0, 12.0, 4.0])
    yhat = np.array([2.5, 5.5, 6.0, 9.5, 10.0, 4.5])
    assert calibration_regression(y, yhat).calibration_intercept == pytest.approx(np.mean(y - yhat))
    text = EV()
    assert "The model is *underconfident* — it predicts lower probabilities" not in text
    assert "the predicted risks are too low — the model underestimates" in text
    assert ("a calibration slope and intercept are computed by regressing the true values "
            "on the predicted values") not in text
    assert "Calibration-in-the-large is the mean of observed minus predicted" in text
    assert "more than 0.2 from 1, or calibration-in-the-large more than 0.2 from 0" in text
    assert "values above 0.05 typically warrant investigation" not in text
    assert "Positive = overconfident (predicts higher than reality)" not in text


def test_the_shap_sample_sizes_are_the_explainability_pages():
    page = _source("pages", "07_Explainability.py")
    assert 'st.slider("SHAP background samples", 50, 200, 100' in page
    assert 'st.slider("SHAP evaluation samples", 100, 500, 200' in page
    assert "X_ev[:min(50, len(X_ev))]" in page and "X_bg[:min(50, len(X_bg))]" in page
    text = EV()
    assert "SHAP explains a random sample of the validation rows (200 by default)" in text
    assert "against a random background sample (100 rows)" in text
    assert "KernelSHAP is slow, so it uses 50 of each." in text


def test_the_explainability_callouts_name_only_plots_the_page_draws():
    page = _source("pages", "07_Explainability.py")
    assert "shap.summary_plot(" in page and "dependence_plot" not in page
    assert "These are not yet built into this app" in page      # ICE
    text = EV()
    assert "SHAP dependence plots" not in text
    assert "ICE plots are available as an overlay on the PDP" not in text
    assert "It does not draw ICE curves" in text


def test_the_subgroup_callout_and_forest_plot_reading_are_right():
    page = _source("pages", "07_Explainability.py")
    assert "df_raw[c].nunique() <= 20" in page
    assert "if mask.sum() < 5:" in _source("ml", "publication.py")
    text = EV()
    assert "with 20 or fewer distinct values" in text
    assert "any categorical variable with ≤ 10 unique values" not in text
    assert "have significantly worse performance" not in text
    assert "It is not a formal test" in text


# ── Statistical Testing ──────────────────────────────────────────────────────

def ST() -> str:
    return _chapter("render_statistical_testing")


def test_the_chi_square_text_names_yates_and_cramers_v_uses_the_uncorrected_statistic():
    from scipy import stats
    from ml.stats_tests import cramers_v
    table = np.array([[12, 5], [7, 16]])
    chi2_yates = stats.chi2_contingency(table)[0]
    chi2_plain = stats.chi2_contingency(table, correction=False)[0]
    e = stats.contingency.expected_freq(table)
    assert chi2_yates == pytest.approx(np.sum((np.abs(table - e) - 0.5) ** 2 / e))
    assert cramers_v(table) == pytest.approx(np.sqrt(chi2_plain / table.sum()))
    text = ST()
    assert "On a 2×2 table the app applies **Yates' continuity correction**" in text
    assert "The app computes V from the chi-square statistic *without* Yates' correction" in text
    assert "divide them by √(min(r, c) − 1)" in text


def test_the_testing_callouts_name_the_effect_measures_the_page_shows():
    text = ST()
    assert "every test reports a p-value alongside effect sizes" not in text
    assert "EDA page uses Benjamini-Hochberg FDR correction" not in text
    assert "r² for a correlation, Cramér's V (or Fisher's odds ratio) for a table" in text
    assert "Results include the test statistic, p-value, and effect size." not in text


def test_post_hoc_advice_fits_welchs_anova():
    text = ST()
    assert "post-hoc tests like Tukey's HSD" not in text
    assert "Games-Howell procedure is the usual partner of Welch's ANOVA" in text


def test_table_one_rules_are_described_as_coded():
    from ml.table_one import Table1Config, _is_normal
    assert Table1Config().pvalue_correction == "fdr_bh"
    assert _is_normal(pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])) is False   # n < 8
    text = ST()
    assert "a variable with fewer than 8 values is treated as non-normal" in text
    assert "adjusted with the Benjamini-Hochberg procedure and shown as q-values" in text
    assert "Fisher's exact test when any expected count is below 5, for a table of any size" in text
    assert "Table 1 p-values help identify potential confounders" not in text
    assert "do not choose confounders by their Table 1 p-values" in text
    assert "overestimates differences at the tails" not in text


def test_the_shapiro_wilk_cap_and_the_pretest_caveat_are_stated():
    from ml.stats_tests import SHAPIRO_WILK_MAX_N
    assert SHAPIRO_WILK_MAX_N == 5000
    text = ST()
    assert "above 5,000 values it tests a random sample of 5,000" not in text
    assert "Shapiro-Wilk up to 5,000 values and D'Agostino-Pearson above 5,000" in text
    assert "[Rochon et al., 2012]" in text


# ── Sensitivity & Robustness ─────────────────────────────────────────────────

def SE() -> str:
    return _chapter("render_sensitivity")


def test_the_seed_labels_and_defaults_are_the_sensitivity_pages():
    page = _source("pages", "08_Sensitivity_Analysis.py")
    for label in ("**Highly robust.**", "**Moderately robust.**", "**Some instability.**",
                  "**Unstable.**"):
        assert label in page
    assert 'st.slider("Number of seeds to test", 3, 20, 8' in page
    text = SE()
    assert "**CV 2–5%:** Moderately robust" in text and "**CV 5–10%:** Some instability" in text
    assert "**CV 2–5%:** Acceptable" not in text
    assert "(8 by default, from 3 to 20)" in text
    assert "not to be confused with cross-validation" in text
    src = THEORY.read_text(encoding="utf-8")
    assert '"Moderately robust" if cv_pct < 5 else "Some instability"' in src


def test_feature_dropout_is_not_called_causal_and_matches_the_page():
    page = _source("pages", "08_Sensitivity_Analysis.py")
    assert "_fill = _col.median()" in page
    assert "1, min(len(feature_names), 30), min(len(feature_names), 15)" in page
    text = SE()
    assert "This provides a *causal* complement" not in text
    assert "None of the three is causal" in text
    assert "the feature is replaced by a constant on every row" in text
    assert "it can safely be removed" not in text
    assert "Removing it is beneficial." not in text
    assert "15 by default, up to 30" in text


def test_the_bootstrap_text_matches_the_bca_code_and_the_statistics():
    assert "Jackknife over every row" in _source("ml", "bootstrap.py")
    text = SE()
    assert "Its acceleration term comes from a full jackknife" in text
    assert "the CI tightens" not in text
    assert "The interval does not get narrower with more resamples" in text
    assert "(1,000 resamples) for every primary metric on every model" not in text
    assert "for the models you mark for reporting, once the test set is opened" in text


# ── Reporting Standards ──────────────────────────────────────────────────────

def RP() -> str:
    return _chapter("render_reporting")


def test_the_session_file_is_described_as_the_session_manager_writes_it():
    from utils import session_manager
    assert session_manager.SAVE_EXTENSION == "tmllab"
    assert "Trained models, fitted pipelines, and split arrays are NOT persisted" in (
        session_manager.__doc__)
    titles = _section_titles()
    assert "Session Files (.tmllab)" in titles and "Session Files (.pkl)" not in titles
    text = RP()
    assert "Trained models and fitted pipelines are **not** saved." in text
    assert "Even if a library version changes, the saved models and results remain intact" not in text


def test_tripod_plus_ai_is_named_and_the_trackers_basis_stated():
    from ml.publication import TRIPOD_ITEMS
    assert len(TRIPOD_ITEMS) == 52 + 13
    text = RP()
    assert "In 2024 it was replaced by **TRIPOD+AI**: 27 items (52 with their sub-items)" in text
    assert "The tracker lists 22 items drawn from the 2015 checklist" not in text
    assert "is a 22-item checklist for reporting prediction model" not in text
    assert "The count above the table covers only the items the app can help" in text


def test_the_export_callouts_list_what_is_exported():
    page = _source("pages", "10_Report_Export.py")
    assert "manifest['reproducibility'] = _build_reproducibility_manifest()" in page
    text = RP()
    assert ("bundles the methods section, Table 1, TRIPOD checklist, flow diagram, trained "
            "models, and session state into a") not in text
    assert "a manifest that records software versions, seeds and a hash of the data" in text
    assert "rebuilds Table 1 from the analysis cohort" in ST()


# ── utils/theory_demos.py ────────────────────────────────────────────────────

def DEMO_TEXT() -> str:
    return _corpus(DEMOS)


def test_the_demos_teach_the_same_statistics_as_the_page():
    text = DEMO_TEXT()
    assert "More samples → smoother distribution → narrower CI." not in text
    assert "but not a narrower interval" in text
    assert "More folds → less variation per fold" not in text
    assert "so the fold scores vary more" in text
    assert "Below the diagonal = overconfident. Above = underconfident." not in text
    assert "Below the diagonal = predicted risks too high; above = too low." in text
    assert "ECE > 0.05 warrants recalibration" not in text
    assert "Median imputation amplifies this." not in text
    assert "Robust methods (Huber, RANSAC) resist this." not in text
    assert "R² > 0.95 on tabular data is a red flag" not in text
    assert "all distances converge — the histogram narrows" not in text
    assert "% of variance)." not in text


def test_the_demo_seed_labels_are_the_sensitivity_pages():
    src = DEMOS.read_text(encoding="utf-8")
    assert ('"Highly robust" if cv_pct < 2 else "Moderately robust" if cv_pct < 5 '
            'else "Some instability" if cv_pct < 10 else "Unstable"') in src
