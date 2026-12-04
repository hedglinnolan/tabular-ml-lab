# Standard deviations the app reports: residual SD (ml/eval.py
# analyze_residuals, analyze_residuals_extended), seed-sensitivity SD
# (ml/sensitivity.py sensitivity_summary_table), the missingness screen's
# standardized difference (ml/eda_actions.py missingness_target_association),
# the clustering null band and profile z-units (ml/clustering.py sweep_k,
# cluster_profile).
#
# WHAT IT CHECKS. That each is the sample SD, divisor n - 1.
#
# R DEFINITION. Base R stats::sd and base::scale (both divisor n - 1).
#
# PYTHON PIN. tests/test_standard_deviations_use_n_minus_1.py on branch
# fix/standard-deviations-use-n-minus-1 (tolerance 1e-12; the seed table is a
# four-decimal string, compared exactly; the profile z-units are rounded to
# three places by the app). main divides by n everywhere listed. The seed
# table's mean and range: tests/test_seed_sensitivity_summary_matches_r.py on
# this branch.
#
# Run: Rscript --vanilla tests/r/sample_sd_reference.R

show <- function(name, x) cat(sprintf("%-40s %s\n", name, paste(sprintf("%.17g", x), collapse = " ")))

y <- c(3.1, 4.7, 2.2, 5.9, 4.4, 3.8)
p <- c(2.9, 5.1, 2.6, 5.0, 4.9, 3.1)
show("residual sd", sd(y - p))
show("residual SD, divisor n (main)", sqrt(mean(((y - p) - mean(y - p))^2)))

seeds <- c(1.00, 1.99, 2.23, 5.56)
show("seed-sensitivity sd", sd(seeds))
show("seed-sensitivity sd, 4 places", round(sd(seeds), 4))
# The rest of the seed table, unchanged by any branch and pinned on
# test/custom-statistics-have-r-references in
# tests/test_seed_sensitivity_summary_matches_r.py:
show("seed-sensitivity mean", mean(seeds))
show("seed-sensitivity range", range(seeds))

t <- c(10, 12, 9, 15, 11, 14, 8, 13, 16, 7, 12, 10)
d <- mean(t[1:5]) - mean(t[6:12])
show("missingness difference", d)
show("missingness std. difference", d / sd(t))

nulls <- c(0.21, 0.25, 0.19, 0.23, 0.22, 0.27, 0.20, 0.24)
show("null silhouette mean", mean(nulls))
show("null silhouette sd", sd(nulls))

a <- c(1, 2, 3, 4, 10, 11, 12, 13)
b <- c(5, 3, 4, 6, 2, 1, 3, 2)
lab <- c(0, 0, 0, 0, 1, 1, 1, 1)
show("profile z, a by cluster", tapply(as.vector(scale(a)), lab, mean))
show("profile z, b by cluster", tapply(as.vector(scale(b)), lab, mean))
cat(R.version.string, "\n")
