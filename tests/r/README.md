# R reference scripts

Every statistic the app computes with its own code (rather than by calling a
library function and reporting its result) has a script here that computes the
same quantity independently in R. Each script builds small deterministic data,
or reads a CSV from `fixtures/`, prints every value to 17 significant digits,
and says in its header what it checks, which definition it follows (with the
citation), and which pytest file pins its numbers against the app.

The pytest files hold R's printed values as constants and run in the ordinary
test suite, so R is not needed to run the tests, only to regenerate the
expected values.

## Running a script

R 4.6.0 (2026-04-24). Only base R is needed, plus the recommended package
`boot` for `bca_reference.R`. Where a script cites a package that is not part
of base R (rms, pROC, dcurves, car, tableone, mclust, DescTools, e1071,
BlandAltmanLeh, stabs), it cites the package's documented definition and
writes that definition out in base R; the package itself is not used.

From the repository root, in PowerShell on Windows:

```powershell
& "C:\Program Files\R\R-4.6.0\bin\Rscript.exe" --vanilla tests\r\bca_reference.R
```

On macOS or Linux:

```sh
Rscript --vanilla tests/r/bca_reference.R
```

Each script finds `fixtures/` relative to its own location, so it can be run
from any directory.

## Fixtures

`fixtures/write_fixtures.py` writes the CSVs whose data come from NumPy's
random number generator, which R cannot reproduce, and the app's own resampling
draws (bootstrap replicates, stability-selection subsamples).
`tests/test_r_fixtures_are_what_their_generator_writes.py` fails if a committed
CSV drifts from what the generator writes.

```sh
python tests/r/fixtures/write_fixtures.py
```

## Scripts

Where a component is changed by a fix branch that is not yet merged, its
numbers are pinned on that branch, and the script also prints what main
computes today.

| Script | App code | Python pin |
|---|---|---|
| `bca_reference.R` | `ml/bootstrap.py` BCa interval | `tests/test_bca_uses_the_full_jackknife.py` (fix/bca-uses-the-full-jackknife) |
| `bland_altman_reference.R` | `ml/eval.py` `analyze_bland_altman`, `visualizations.py` | `tests/test_bland_altman_uses_the_sample_sd.py` (fix/bland-altman-uses-the-sample-sd) |
| `influence_reference.R` | `ml/eda_actions.py` `influence_diagnostics` | leverage: `tests/test_eda_diagnostics_match_r.py`; Cook's distance: `tests/test_cooks_distance_matches_r.py` (fix/cooks-distance-matches-r) |
| `calibration_slope_reference.R` | `ml/calibration.py` `weak_calibration`, `calibration_regression` | `tests/test_calibration_intercept_is_calibration_in_the_large.py` (fix/calibration-intercept-is-calibration-in-the-large) |
| `calibration_curve_reference.R` | `ml/calibration.py` bins, Brier, ECE, MCE, `c_statistic` | `tests/test_calibration_curve_matches_r.py` |
| `decision_curve_reference.R` | `ml/calibration.py` `decision_curve_analysis` | `tests/test_calibration_curve_matches_r.py` |
| `table_one_reference.R` | `ml/table_one.py` SMDs and the Fisher rule | `tests/test_table_one_smd_and_fisher_rule.py` (fix/table-one-smd-and-fisher-rule) |
| `sample_sd_reference.R` | residual, seed-sensitivity, missingness and clustering SDs; the seed table's mean and range | `tests/test_standard_deviations_use_n_minus_1.py` (fix/standard-deviations-use-n-minus-1); mean and range: `tests/test_seed_sensitivity_summary_matches_r.py` |
| `welch_reference.R` | `ml/stats_tests.py` Welch's t-test and ANOVA, Table 1 | `tests/test_the_t_test_is_welch.py`, `tests/test_the_anova_is_welch.py` (fix/the-t-test-is-welch) |
| `residual_statistics_reference.R` | `ml/eval.py` residual summaries, quintile bias, stratified residuals | `tests/test_residual_statistics_match_r.py` |
| `missingness_screen_reference.R` | `ml/eda_actions.py` `missingness_target_association`, its Benjamini-Hochberg | `tests/test_eda_diagnostics_match_r.py` |
| `vif_reference.R` | `ml/eda_actions.py` `multicollinearity_vif` | `tests/test_eda_diagnostics_match_r.py` |
| `residual_normality_reference.R` | `ml/eda_actions.py` `normality_residuals` | `tests/test_eda_diagnostics_match_r.py` |
| `clustering_reference.R` | `ml/clustering.py` seed stability, shuffled-baseline p, cluster-outcome association | `tests/test_clustering_statistics_match_r.py`; 2x2 Cramer's V: `tests/test_cramers_v_uses_the_uncorrected_chi_square.py` (fix/cramers-v-uses-the-uncorrected-chi-square) |
| `importance_rank_reference.R` | `ml/eval.py` `compare_importance_ranks` | `tests/test_importance_and_multiplicity_match_r.py` |
| `multiplicity_reference.R` | `ml/multiplicity.py` | `tests/test_importance_and_multiplicity_match_r.py` |
| `stability_selection_reference.R` | `ml/feature_selection.py` `stability_parameters` and `stability_selection`: stabs' q, cutoff and error bound, and every subsample's first q variables on the exact lasso path (LARS, numeric outcome) and on the L1-penalized logistic and multinomial paths (two- and three-class outcomes) | `tests/test_stability_selection_counts_match_r.py` |
| `library_metrics_reference.R` | `ml/eval.py` regression and classification metrics, Brier | `tests/test_library_metrics_match_r.py`; F1: also `tests/test_f1_means_the_positive_class.py` (fix/f1-means-the-positive-class) |
| `hypothesis_tests_reference.R` | `ml/stats_tests.py` Kruskal-Wallis, chi-square, Fisher, Shapiro-Wilk | `tests/test_hypothesis_tests_match_r.py`; Fisher's conditional MLE: `tests/test_wilcoxon_and_fisher_follow_r.py` (fix/wilcoxon-and-fisher-follow-r) |
| `glm_reference.R` | `models/glm.py` logistic branch | `tests/test_the_glm_is_unpenalized.py` (fix/the-glm-is-unpenalized) |
| `glm_reference_level_reference.R` | `ml/pipeline.py` `onehot_drop_for`, `models/glm.py` (both branches) | `tests/test_the_unpenalized_glm_gets_a_reference_level.py` (fix/the-test-set-stays-sealed-everywhere) |
| `model_validity_reference.R` | `ml/model_validity.py` residual pattern, spread, Q-Q, Cook's distance, fold spread, events per parameter, overfitting gap (arrives with feat/the-train-page-separates-performance-from-validity) | `tests/test_model_validity_matches_r.py` (skipped until that module exists) |

feat/the-train-page-separates-performance-from-validity also adds
`calibration_reference.R`, the base-R `glm` reference for
`ml/model_validity.py`'s calibration slope and calibration-in-the-large with
their standard errors, pinned by `tests/test_validity_checks_from_known_truth.py`.
