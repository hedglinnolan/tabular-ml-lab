"""Tests for NarrativeEngine — end-to-end manuscript generation from provenance.

Validates that the NarrativeEngine produces complete, correct, per-model-aware
manuscript sections from WorkflowProvenance + InsightLedger input.
"""

import pytest
from utils.workflow_provenance import WorkflowProvenance
from utils.insight_ledger import Insight, InsightLedger
from ml.narrative_engine import NarrativeEngine, ManuscriptDraft


@pytest.fixture
def full_provenance():
    """A complete workflow provenance record simulating a realistic analysis."""
    prov = WorkflowProvenance()

    prov.record_upload("glucose", "regression", ["age", "bmi", "insulin", "bp", "skin_thickness"], 768)
    prov.record_eda_analysis("Correlation Matrix")
    prov.record_eda_analysis("Distribution Plots")
    prov.record_table1()
    prov.record_feature_selection(
        method="consensus (mutual_info + f_regression)",
        n_before=5, n_after=3,
        features_kept=["age", "bmi", "insulin"],
        consensus_methods=["mutual_info", "f_regression"],
    )
    prov.record_split(
        strategy="stratified",
        train_n=538, val_n=115, test_n=115,
        random_seed=42,
    )
    prov.record_preprocessing(
        configs_by_model={
            "ridge": {"numeric_scaling": "standard", "categorical_encoding": "onehot",
                      "numeric_power_transform": "yeo-johnson", "numeric_outlier_treatment": "none"},
            "rf": {"numeric_scaling": "none", "categorical_encoding": "onehot",
                   "numeric_power_transform": "none", "numeric_outlier_treatment": "none"},
            "histgb_reg": {"numeric_scaling": "none", "categorical_encoding": "ordinal",
                          "numeric_power_transform": "none",
                          "numeric_outlier_treatment": "percentile_clip",
                          "numeric_outlier_params": {"lower": 5, "upper": 95}},
        },
        imputation_method="median",
    )
    prov.record_training(
        models_trained=["ridge", "rf", "histgb_reg"],
        primary_model="rf",
        selection_criteria="validation RMSE",
        use_cv=True, cv_folds=5,
        hyperparameters={
            "ridge": {"alpha": 1.0},
            "rf": {"n_estimators": 100, "max_depth": None},
            "histgb_reg": {"max_iter": 100, "learning_rate": 0.1},
        },
        metrics_by_model={
            "ridge": {"RMSE": 12.3, "R2": 0.78},
            "rf": {"RMSE": 10.1, "R2": 0.85},
            "histgb_reg": {"RMSE": 11.5, "R2": 0.81},
        },
    )
    prov.record_explainability(["SHAP", "Permutation Importance"], ["ridge", "rf", "histgb_reg"])
    prov.record_sensitivity(seed_stability=True, seed_stability_cv=2.3, feature_dropout=True)
    prov.record_statistical_test("Shapiro-Wilk", "residuals", 0.97, 0.03)
    prov.record_statistical_test("Breusch-Pagan", "residuals", 4.2, 0.12)

    return prov


@pytest.fixture
def full_ledger():
    """InsightLedger with resolved and acknowledged insights."""
    ledger = InsightLedger()

    # Resolved: skewness
    ledger.upsert(Insight(
        id="eda_skew_group", source_page="02_EDA", category="distribution",
        severity="warning", finding="3 features exhibit right skewness",
        implication="May affect linear models",
        model_scope=["linear", "neural"],
    ))
    ledger.resolve("eda_skew_group", "Yeo-Johnson for Ridge; raw for RF/HistGB", "05_Preprocess",
                   {"action_type": "power_transform", "per_model": {"ridge": "yeo-johnson", "rf": "none", "histgb_reg": "none"}})

    # Resolved: missing data
    ledger.upsert(Insight(
        id="eda_missing_moderate", source_page="02_EDA", category="data_quality",
        severity="warning", finding="2 features have 5-10% missing values",
        implication="May bias results",
    ))
    ledger.resolve("eda_missing_moderate", "Median imputation", "05_Preprocess",
                   {"action_type": "imputation", "method": "median"})

    # Acknowledged limitation
    ledger.upsert(Insight(
        id="eda_sufficiency_borderline", source_page="02_EDA", category="methodology",
        severity="warning", finding="Sample size (n=768) is adequate but not large for 5 predictors",
        implication="Limited power for complex interactions",
    ))
    ledger.acknowledge("eda_sufficiency_borderline", "Proceeded with regularization")

    # Strength
    ledger.upsert(Insight(
        id="eda_opportunity_clean_data", source_page="02_EDA", category="data_quality",
        severity="info", finding="Low overall missingness (<5%)",
        implication="Favorable for analysis",
    ))
    ledger.auto_acknowledge_gate("Preprocessing", source_pages=["02_EDA"])

    return ledger


class TestNarrativeEngineGeneration:

    def test_generates_all_sections(self, full_provenance, full_ledger):
        engine = NarrativeEngine(full_provenance, full_ledger)
        draft = engine.generate()

        assert draft.study_design != ""
        assert draft.predictor_variables != ""
        assert draft.missing_data != ""
        assert draft.data_preprocessing != ""
        assert draft.model_development != ""
        assert draft.model_evaluation != ""
        assert draft.sensitivity_analysis != ""
        assert draft.statistical_validation != ""
        assert draft.data_observations != ""
        assert draft.software_environment != ""

    def test_study_design_content(self, full_provenance):
        engine = NarrativeEngine(full_provenance)
        draft = engine.generate()

        assert "regression" in draft.study_design
        assert "768" in draft.study_design
        assert "glucose" in draft.study_design
        assert "stratified" in draft.study_design
        assert "538" in draft.study_design  # training n
        assert "seed=42" in draft.study_design

    def test_predictor_variables_with_selection(self, full_provenance):
        engine = NarrativeEngine(full_provenance)
        draft = engine.generate()

        assert "consensus" in draft.predictor_variables.lower()
        assert "5" in draft.predictor_variables  # before
        assert "3" in draft.predictor_variables  # after
        assert "age" in draft.predictor_variables
        assert "bmi" in draft.predictor_variables

    def test_per_model_preprocessing(self, full_provenance):
        """The core differentiator: per-model preprocessing described separately."""
        engine = NarrativeEngine(full_provenance)
        draft = engine.generate()

        # Should mention per-model differences using human-readable names
        assert "Ridge Regression" in draft.data_preprocessing
        assert "Random Forest" in draft.data_preprocessing
        assert "Histogram Gradient Boosting (Regression)" in draft.data_preprocessing

        # Ridge gets scaling + transform
        assert "z-score" in draft.data_preprocessing.lower() or "standardization" in draft.data_preprocessing.lower()
        assert "yeo-johnson" in draft.data_preprocessing.lower()

        # HistGB gets outlier clipping
        assert "percentile" in draft.data_preprocessing.lower() or "clip" in draft.data_preprocessing.lower()

    def test_identical_preprocessing_not_per_model(self):
        """When all models share preprocessing, don't describe per-model."""
        prov = WorkflowProvenance()
        prov.record_upload("target", "regression", ["a", "b"], 100)
        same = {"numeric_scaling": "standard", "categorical_encoding": "onehot"}
        prov.record_preprocessing({"ridge": same, "rf": same}, "mean")

        engine = NarrativeEngine(prov)
        draft = engine.generate()

        assert "All models shared" in draft.data_preprocessing
        assert "Ridge Regression" not in draft.data_preprocessing

    def test_model_development(self, full_provenance):
        engine = NarrativeEngine(full_provenance)
        draft = engine.generate()

        assert "Ridge Regression" in draft.model_development
        assert "Random Forest" in draft.model_development
        assert "Histogram Gradient Boosting (Regression)" in draft.model_development
        assert "5-fold" in draft.model_development
        assert "Random Forest" in draft.model_development  # primary model

    def test_model_development_does_not_promote_best_by_metric_to_primary(self):
        prov = WorkflowProvenance()
        prov.record_upload("glucose", "regression", ["age", "bmi"], 500)
        prov.record_training(
            models_trained=["ridge", "nn"],
            primary_model="",
            selection_criteria="validation Accuracy",
            metrics_by_model={
                "ridge": {"RMSE": 12.5, "R2": 0.20},
                "nn": {"RMSE": 12.1, "R2": 0.24},
            },
        )

        engine = NarrativeEngine(
            prov,
            manuscript_context={
                'selected_model_results': {
                    'ridge': {'metrics': {'RMSE': 12.5, 'R2': 0.20}},
                    'nn': {'metrics': {'RMSE': 12.1, 'R2': 0.24}},
                },
                'best_model_by_metric': 'nn',
                'best_metric_name': 'RMSE',
                'manuscript_primary_model': None,
            },
        )
        draft = engine.generate()

        # THE NAME'S PROPERTY, unchanged: a metric winner is not a primary model.
        assert "selected as the primary model" not in draft.model_development
        assert "no manuscript-primary model was explicitly selected" in draft.model_development

        # AND THE ASSERTION THAT WAS WRONG. `AUDIT-030`, and `LOOP.md` trap #3c
        # in its clearest form: this line read
        #
        #     assert "best held-out performance on validation RMSE" in ...
        #
        # It was green, it was about real behavior, and **the behavior it
        # protected was false.** `_get_export_best_model` ranks
        # `results['metrics']`, which is the test dict; no per-model validation
        # score is stored anywhere. So the fix had to make a passing assertion
        # fail, and the question was never how to make it pass again — it was
        # what the assertion claimed and whether that claim was true.
        assert "validation" not in draft.model_development.lower(), (
            "the Methods section still calls the held-out comparison a "
            f"validation one: {draft.model_development!r}")
        assert "scored best on the held-out set by RMSE" in draft.model_development

    def test_manuscript_context_overrides_population_and_feature_counts_when_provenance_is_sparse(self):
        prov = WorkflowProvenance()
        prov.record_upload("glucose", "regression", [f"base_{i}" for i in range(26)], 21849)
        prov.record_feature_engineering(
            transforms=["age × sugar", "age × weight"],
            n_created=2,
            n_before=26,
            n_after=28,
        )
        prov.record_feature_selection(
            method="consensus",
            n_before=28,
            n_after=19,
            features_kept=[f"feat_{i}" for i in range(19)],
        )
        prov.record_training(
            models_trained=["huber", "nn"],
            metrics_by_model={
                "huber": {"RMSE": 12.4},
                "nn": {"RMSE": 12.3},
            },
        )

        engine = NarrativeEngine(
            prov,
            manuscript_context={
                'feature_names_for_manuscript': [f"feat_{i}" for i in range(19)],
                'feature_counts': {'original': 26, 'candidate': 28, 'selected': 19, 'engineered': 2},
                'population_counts': {'upload_total': 21849, 'analysis_total': 19784},
                'selected_model_results': {
                    'huber': {'metrics': {'RMSE': 12.4}},
                    'nn': {'metrics': {'RMSE': 12.3}},
                },
                'best_model_by_metric': 'nn',
                'best_metric_name': 'RMSE',
            },
        )
        draft = engine.generate()

        assert "19,784 observations" in draft.study_design
        assert "21,849 observations" not in draft.study_design
        assert "26 predictor variables" in draft.predictor_variables
        assert "28 candidate predictors" in draft.predictor_variables
        assert "19 predictors for final modeling" in draft.predictor_variables

    def test_predictor_variables_describe_consensus_methods_with_workflow_wide_candidate_count(self):
        prov = WorkflowProvenance()
        prov.record_upload("glucose", "regression", [f"base_{i}" for i in range(26)], 21849)
        prov.record_feature_engineering(
            transforms=["Custom interaction (Multiply (A × B)): age_x_weight", "Custom interaction (Multiply (A × B)): age_x_sugar"],
            n_created=2,
            n_before=26,
            n_after=28,
        )
        prov.record_feature_selection(
            method="consensus",
            n_before=19,
            n_after=19,
            features_kept=[f"feat_{i}" for i in range(19)],
            consensus_methods=["lasso", "rfe", "univariate"],
        )

        engine = NarrativeEngine(
            prov,
            manuscript_context={
                'feature_names_for_manuscript': [f"feat_{i}" for i in range(19)],
                'feature_counts': {'original': 26, 'candidate': 28, 'selected': 19, 'engineered': 2},
            },
        )
        draft = engine.generate()

        assert "26 predictor variables" in draft.predictor_variables
        assert "28 candidate predictors" in draft.predictor_variables
        assert "reduced the candidate set from 28 to 19 predictors" in draft.predictor_variables
        assert "LASSO" in draft.predictor_variables
        assert "RFE-CV" in draft.predictor_variables
        assert "univariate screening" in draft.predictor_variables

    def test_hyperparameters_in_model_development(self, full_provenance):
        """#81: Hyperparameters should be described in human-readable prose."""
        engine = NarrativeEngine(full_provenance)
        draft = engine.generate()

        # Ridge should mention alpha and L2 regularization
        assert "alpha=1" in draft.model_development or "alpha=1.0" in draft.model_development
        assert "L2" in draft.model_development

        # Random Forest should mention number of trees and depth
        assert "100 trees" in draft.model_development
        assert "unrestricted depth" in draft.model_development or "max depth" in draft.model_development

        # HistGB should mention learning rate and iterations
        assert "learning rate" in draft.model_development.lower()
        assert "100 boosting iterations" in draft.model_development

    def test_model_evaluation_metrics(self, full_provenance):
        engine = NarrativeEngine(full_provenance)
        draft = engine.generate()

        assert "RMSE" in draft.model_evaluation  # spelled out as "root mean squared error (RMSE)"
        assert "R²" in draft.model_evaluation    # spelled out as "coefficient of determination (R²)"
        assert "10.1" in draft.model_evaluation  # RF RMSE value
        assert "Random Forest" in draft.model_evaluation  # human-readable model name

    def test_confidence_intervals_in_evaluation(self):
        """#83: Confidence intervals should be included when available."""
        prov = WorkflowProvenance()
        prov.record_upload("glucose", "regression", ["age", "bmi"], 500)
        prov.record_training(
            models_trained=["ridge", "rf"],
            primary_model="rf",
            metrics_by_model={
                "ridge": {
                    "RMSE": 12.34,
                    "RMSE_ci_lower": 11.95,
                    "RMSE_ci_upper": 12.73,
                    "R2": 0.72,
                    "R2_ci_lower": 0.68,
                    "R2_ci_upper": 0.76,
                },
                "rf": {
                    "RMSE": 10.12,
                    "R2": 0.85,
                    # No CIs for RF
                },
            },
        )

        engine = NarrativeEngine(prov)
        draft = engine.generate()

        # Ridge should show CIs
        assert "12.34" in draft.model_evaluation
        assert "95% CI" in draft.model_evaluation
        assert "11.95" in draft.model_evaluation or "12.0" in draft.model_evaluation  # formatted
        assert "12.73" in draft.model_evaluation or "12.7" in draft.model_evaluation

        # RF should show metrics without CIs
        assert "10.12" in draft.model_evaluation or "10.1" in draft.model_evaluation
        assert "0.85" in draft.model_evaluation

    def test_sensitivity_analysis(self, full_provenance):
        engine = NarrativeEngine(full_provenance)
        draft = engine.generate()

        assert "seed stability" in draft.sensitivity_analysis.lower()
        assert "feature dropout" in draft.sensitivity_analysis.lower()

    def test_statistical_validation(self, full_provenance):
        """`AUDIT-001`. This test asserted `"1 of 2" in ...` — it was pinning
        the defect.

        The old sentence was *"1 of 2 tests yielded statistically significant
        results (p < 0.05)"*: an uncorrected count with no correction named,
        written into the manuscript. `METABOLOMICS_PACK.md` §06.3 calls the
        general case an anti-pattern that would be flagged in review. A test
        asserting the substring was asserting that the app kept doing it.
        """
        engine = NarrativeEngine(full_provenance)
        draft = engine.generate()

        assert "Shapiro-Wilk" in draft.statistical_validation
        assert "Breusch-Pagan" in draft.statistical_validation
        assert "1 of 2" not in draft.statistical_validation
        assert "No correction for multiple comparisons" in draft.statistical_validation
        assert "not interpretable as a count" in draft.statistical_validation

    def test_statistical_validation_after_a_correction_is_recorded(
            self, full_provenance):
        """The other branch: a corrected count IS a result, and it names the
        method and the threshold."""
        summary = full_provenance.apply_multiplicity_correction()
        assert summary["n_adjusted"] == 2
        draft = NarrativeEngine(full_provenance).generate()
        assert "Benjamini-Hochberg FDR" in draft.statistical_validation
        assert "remained significant at q < 0.05" in draft.statistical_validation
        assert "not interpretable" not in draft.statistical_validation

    def test_data_observations_from_ledger(self, full_provenance, full_ledger):
        engine = NarrativeEngine(full_provenance, full_ledger)
        draft = engine.generate()

        # Resolved insights
        assert "skew" in draft.data_observations.lower() or "Yeo-Johnson" in draft.data_observations
        assert "power transformation was applied selectively by model family" in draft.data_observations.lower()
        assert "median imputation" in draft.data_observations.lower()
        # Discussion-only content should not leak into Data Observations
        assert "noted and accepted" not in draft.data_observations
        assert "favorable" not in draft.data_observations.lower()

    def test_create_resolve_narrate_full_cycle(self, full_provenance):
        """Full lifecycle in one test: create insight → resolve → generate manuscript → verify prose.

        Unlike fixture-based tests, this constructs the ledger inline so the
        entire create→resolve→narrate path is exercised in a single call stack.
        """
        ledger = InsightLedger()

        # --- CREATE: EDA detects skewness ---
        ledger.add(Insight(
            id="cycle_skew", source_page="02_EDA", category="distribution",
            severity="warning",
            finding="BMI and insulin exhibit moderate right skewness",
            implication="May violate normality assumptions for linear models",
            relevant_pages=["05_Preprocess"],
            model_scope=["linear"],
        ))

        # --- CREATE: EDA detects outliers ---
        ledger.add(Insight(
            id="cycle_outliers", source_page="02_EDA", category="data_quality",
            severity="warning",
            finding="Insulin contains extreme outliers beyond 3 IQR",
            implication="Could inflate error metrics for sensitive models",
            relevant_pages=["05_Preprocess"],
        ))

        # --- CREATE: an acknowledged limitation (should NOT appear in data_observations) ---
        ledger.add(Insight(
            id="cycle_sample_size", source_page="02_EDA", category="methodology",
            severity="warning",
            finding="Sample size is borderline for the number of predictors",
            implication="Limited statistical power for interaction terms",
        ))
        ledger.acknowledge("cycle_sample_size", "Accepted — using regularization to compensate")

        # Verify pre-resolution state (acknowledged insights are still "unresolved")
        assert len(ledger.get_unresolved()) == 3
        assert len(ledger.get_resolved()) == 0

        # --- RESOLVE: preprocessing addresses the findings ---
        ledger.resolve(
            "cycle_skew",
            "Applied Yeo-Johnson transform for Ridge; left raw for tree-based models",
            "05_Preprocess",
            {"action_type": "power_transform", "per_model": {"ridge": "yeo-johnson", "rf": "none"}},
        )
        ledger.resolve(
            "cycle_outliers",
            "Applied percentile clipping at 5th/95th for HistGradientBoosting",
            "05_Preprocess",
            {"action_type": "outlier_treatment", "method": "percentile_clip",
             "lower": 5, "upper": 95},
        )

        # Verify post-resolution state (1 acknowledged insight remains "unresolved")
        assert len(ledger.get_unresolved()) == 1
        assert ledger.get_unresolved()[0].id == "cycle_sample_size"
        assert len(ledger.get_resolved()) == 2

        # --- NARRATE: NarrativeEngine consumes the ledger ---
        engine = NarrativeEngine(full_provenance, ledger)
        draft = engine.generate()

        obs = draft.data_observations.lower()

        # Resolved insights appear in data_observations
        assert "skew" in obs
        assert "yeo-johnson" in obs or "power transform" in obs
        assert "outlier" in obs
        assert "percentile" in obs or "clip" in obs

        # Acknowledged limitation must NOT leak into data_observations
        assert "borderline" not in obs
        assert "regularization" not in obs

        # Discussion section should contain the acknowledged limitation
        discussion = draft.discussion.lower() if draft.discussion else ""
        if discussion:
            assert "sample size" in discussion or "borderline" in discussion

        # Manuscript renders without error
        md = draft.to_markdown()
        assert "## Methods" in md
        latex = draft.to_latex()
        assert "\\section{Methods}" in latex


class TestManuscriptDraft:

    def test_to_markdown(self, full_provenance, full_ledger):
        engine = NarrativeEngine(full_provenance, full_ledger)
        draft = engine.generate()
        md = draft.to_markdown()

        # The ownership preamble leads; the compiled sections follow.
        assert md.startswith("> **How to read this draft.**")
        assert "## Methods" in md
        assert "### Study Design" in md
        assert "### Data Preprocessing" in md
        assert "### Model Development" in md

    def test_to_latex(self, full_provenance, full_ledger):
        engine = NarrativeEngine(full_provenance, full_ledger)
        draft = engine.generate()
        latex = draft.to_latex()

        assert "\\section{Methods}" in latex
        assert "\\subsection{Study Design}" in latex
        assert "\\subsection{Data Preprocessing}" in latex

    def test_sections_dict_excludes_empty(self):
        draft = ManuscriptDraft()
        draft.study_design = "Some content"
        # All others empty

        assert "Study Design" in draft.sections
        assert len(draft.sections) == 1

    def test_completeness_warnings(self):
        """Empty provenance should generate completeness warnings."""
        prov = WorkflowProvenance()
        engine = NarrativeEngine(prov)
        draft = engine.generate()

        assert len(draft.warnings) > 0
        assert any("requires" in w for w in draft.warnings)

    def test_markdown_omits_completeness_notes(self):
        """Completeness notes should stay out of manuscript-facing markdown."""
        prov = WorkflowProvenance()
        engine = NarrativeEngine(prov)
        draft = engine.generate()
        md = draft.to_markdown()

        assert "Completeness Notes" not in md
        assert "[PLACEHOLDER]" not in md
        assert "[NOTE]" not in md

    def test_latex_uses_clean_completeness_comments(self):
        """Completeness notes may appear in LaTeX comments, but not raw tags."""
        prov = WorkflowProvenance()
        engine = NarrativeEngine(prov)
        draft = engine.generate()
        latex = draft.to_latex()

        assert "% NOTE:" in latex
        assert "[PLACEHOLDER]" not in latex
        assert "[NOTE]" not in latex


class TestResultsAndDiscussion:
    """Tests for #82: Results and Discussion sections."""

    def test_results_section_generated(self, full_provenance):
        """Results section should report best model and metrics."""
        engine = NarrativeEngine(full_provenance)
        draft = engine.generate()

        assert draft.results != ""
        assert "Random Forest" in draft.results  # best model
        assert "R²" in draft.results or "R2" in draft.results
        assert "10.1" in draft.results  # RF RMSE
        assert "0.85" in draft.results  # RF R2

    def test_study_design_reconciles_upload_and_analysis_counts_when_trimmed(self):
        """Study design should narrate the post-trim analysis population."""
        prov = WorkflowProvenance()
        prov.record_upload("glucose", "regression", ["age", "bmi"], 1000)
        prov.record_split(
            strategy="random",
            train_n=700,
            val_n=150,
            test_n=100,
            target_trim_enabled=True,
            target_trim_lower=0.05,
            target_trim_upper=0.95,
        )

        engine = NarrativeEngine(prov)
        draft = engine.generate()

        assert "950 observations" in draft.study_design
        assert "Of 1,000 available observations, 950 remained for analysis" in draft.study_design
        assert "lower 5%" in draft.study_design
        assert "upper 5%" in draft.study_design

    def test_predictor_variables_narrate_feature_funnel_and_singular_engineering(self):
        """Predictor narrative should explain original/candidate/selected counts cleanly."""
        prov = WorkflowProvenance()
        prov.record_upload("glucose", "regression", [f"base_{i}" for i in range(26)], 500)
        prov.record_feature_engineering(
            transforms=["age × waist circumference"],
            n_created=1,
            n_before=26,
            n_after=27,
        )
        prov.record_feature_selection(
            method="consensus",
            n_before=27,
            n_after=18,
            features_kept=[f"feat_{i}" for i in range(18)],
        )

        engine = NarrativeEngine(prov)
        draft = engine.generate()

        assert "1 engineered feature was created" in draft.predictor_variables
        assert "26 predictor variables" in draft.predictor_variables
        assert "27 candidate predictors" in draft.predictor_variables
        assert "18 predictors for final modeling" in draft.predictor_variables
        assert "1 engineered features were created" not in draft.predictor_variables

    def test_results_comparative_performance(self, full_provenance):
        """Results point to the table of every model and rank none on the test set.

        The metrics here are test metrics, and K7 (decision D14) lets the test
        set choose and rank nothing: the sentence naming the lowest and highest
        error is gone, and so is any "best".
        """
        engine = NarrativeEngine(full_provenance)
        draft = engine.generate()

        # It points to where the numbers are; "Table 1" is the population
        # table in the .tex and does not exist in the Markdown draft.
        assert "Table 1" not in draft.results
        assert "under Model Evaluation above" in draft.results
        said = draft.results.lower()
        for ranking in ("lowest", "highest", "best", "strongest"):
            assert ranking not in said, draft.results

    def test_results_say_nothing_about_simple_vs_complex_on_the_test_set(self):
        """The 'linear models were comparable' sentence compared model families
        on test metrics within 5%, the rule the coach retired."""
        prov = WorkflowProvenance()
        prov.record_upload("glucose", "regression", ["age", "bmi"], 500)
        prov.record_training(
            models_trained=["ridge", "rf"],
            primary_model="rf",
            metrics_by_model={
                "ridge": {"RMSE": 10.2, "R2": 0.84},
                "rf": {"RMSE": 10.1, "R2": 0.85},
            },
        )

        engine = NarrativeEngine(prov)
        draft = engine.generate()

        assert "linear" not in draft.results.lower(), draft.results
        assert "comparable" not in draft.results.lower(), draft.results

    def test_discussion_section_generated(self, full_provenance, full_ledger):
        """Discussion section should have structured skeleton."""
        engine = NarrativeEngine(full_provenance, full_ledger)
        draft = engine.generate()

        assert draft.discussion != ""
        # Check for subsection headers
        assert "Principal Findings" in draft.discussion
        assert "Comparison with Prior Work" in draft.discussion
        assert "Strengths and Limitations" in draft.discussion
        assert "Practical Implications" in draft.discussion or "Clinical" in draft.discussion
        assert "Conclusions" in draft.discussion

    def test_discussion_principal_findings_auto_generated(self, full_provenance):
        """Principal Findings should auto-summarize results."""
        engine = NarrativeEngine(full_provenance)
        draft = engine.generate()

        assert "Random Forest, the primary model," in draft.discussion
        assert "85%" in draft.discussion or "0.85" in draft.discussion  # R2 percentage
        assert "compared across" in draft.discussion.lower()  # comparison note
        # No family comparison read off the test metrics (K7, D14).
        assert "non-linear effects" not in draft.discussion
        assert "strongest" not in draft.discussion

    def test_discussion_placeholders(self, full_provenance):
        """Discussion should include placeholders for human completion."""
        engine = NarrativeEngine(full_provenance)
        draft = engine.generate()

        assert "[AUTHOR REQUIRED" in draft.discussion
        # At least 3 author-owned scaffolds (Prior Work, Implications, Conclusions)
        assert draft.discussion.count("[AUTHOR REQUIRED") >= 3

    def test_discussion_strengths_and_limitations_from_ledger(self, full_provenance, full_ledger):
        """Strengths and limitations should auto-populate from InsightLedger."""
        engine = NarrativeEngine(full_provenance, full_ledger)
        draft = engine.generate()

        assert "auto-generated from analysis ledger" in draft.discussion
        # Should include acknowledged limitations
        assert "Sample size" in draft.discussion or "adequate but not large" in draft.discussion
        # Should include strengths
        assert "Low overall missingness" in draft.discussion or "Favorable" in draft.discussion

    def test_discussion_uses_manuscript_context_for_error_and_feature_context(self, full_provenance, full_ledger):
        """Discussion should consume frozen export facts when available."""
        engine = NarrativeEngine(
            full_provenance,
            full_ledger,
            manuscript_context={
                'selected_model_results': {
                    'ridge': {'metrics': {'RMSE': 13.5, 'R2': 0.22}},
                    'rf': {'metrics': {'RMSE': 12.0, 'R2': 0.27}},
                    'histgb_reg': {'metrics': {'RMSE': 12.6, 'R2': 0.24}},
                },
                'manuscript_primary_model': 'rf',
                'target_stats': {'std': 24.0, 'min': 60.0, 'max': 180.0},
                'top_features': ['age', 'waist circumference', 'age x waist circumference'],
            },
        )
        draft = engine.generate()

        assert "approximately 0.50 SD of the outcome distribution" in draft.discussion
        assert "27% of outcome variance" in draft.discussion
        assert "age, waist circumference, and age x waist circumference" in draft.discussion

    def test_results_and_discussion_in_markdown(self, full_provenance):
        """Results and Discussion should render as top-level sections in markdown."""
        engine = NarrativeEngine(full_provenance)
        draft = engine.generate()
        md = draft.to_markdown()

        assert "## Methods" in md
        assert "## Results" in md
        assert "## Discussion" in md
        # Results should come before Discussion
        assert md.index("## Results") < md.index("## Discussion")

    def test_results_and_discussion_in_latex(self, full_provenance):
        """Results and Discussion should render as top-level sections in LaTeX."""
        engine = NarrativeEngine(full_provenance)
        draft = engine.generate()
        latex = draft.to_latex()

        assert "\\section{Methods}" in latex
        assert "\\section{Results}" in latex
        assert "\\section{Discussion}" in latex


class TestEdgeCases:

    def test_minimal_provenance(self):
        """Only upload — should generate study design but warn about missing sections."""
        prov = WorkflowProvenance()
        prov.record_upload("target", "classification", ["a", "b"], 200)

        engine = NarrativeEngine(prov)
        draft = engine.generate()

        assert "classification" in draft.study_design
        assert "200" in draft.study_design
        assert draft.data_preprocessing == ""
        assert draft.model_development == ""
        assert len(draft.warnings) > 0

    def test_no_ledger(self):
        """NarrativeEngine works without InsightLedger."""
        prov = WorkflowProvenance()
        prov.record_upload("target", "regression", ["a"], 100)
        prov.record_training(["ridge"], "ridge", "RMSE")

        engine = NarrativeEngine(prov, ledger=None)
        draft = engine.generate()

        assert draft.data_observations == ""
        assert "Ridge Regression" in draft.model_development

    def test_single_model_no_cv(self):
        """Single model without CV should still produce valid narrative."""
        prov = WorkflowProvenance()
        prov.record_upload("target", "regression", ["a", "b"], 100)
        prov.record_preprocessing(
            {"ridge": {"numeric_scaling": "standard"}},
            "mean",
        )
        prov.record_training(
            ["ridge"], "ridge", "RMSE",
            use_cv=False,
            hyperparameters={"ridge": {"alpha": 0.5}},
        )

        engine = NarrativeEngine(prov)
        draft = engine.generate()

        assert "Ridge Regression" in draft.model_development
        assert "cross-validation" not in draft.model_development.lower()
        assert "All models shared" in draft.data_preprocessing
        assert "alpha=0.5" in draft.model_development
