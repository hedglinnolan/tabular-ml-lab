# Reference values for the categorical association test on the Hypothesis
# Testing page (ml/stats_tests.py: categorical_association_summary).
#
# Cramer's V is sqrt(X2 / (n * (min(r, c) - 1))) with X2 the UNCORRECTED
# Pearson chi-square, as DescTools::CramerV(correct = FALSE). The test itself
# is R's chisq.test default: Yates' continuity correction on a 2x2 table only.
#
# Base R only (stats::chisq.test). Run with:
#   Rscript --vanilla tests/r/cramers_v_reference.R
#
# tests/test_hypothesis_testing_reports_cramers_v.py pins the numbers this
# prints.

report <- function(name, t) {
  n <- sum(t)
  raw <- suppressWarnings(chisq.test(t, correct = FALSE))
  def <- suppressWarnings(chisq.test(t))
  v <- sqrt(raw$statistic / (n * (min(dim(t)) - 1)))
  cat(sprintf("%s n=%d V=%.15f X2_uncorrected=%.15f X2_default=%.15f p_default=%.15g df=%d min_expected=%.15f\n",
              name, n, v, raw$statistic, def$statistic, def$p.value,
              def$parameter, min(def$expected)))
}

report("t2x2", matrix(c(12, 5, 3, 10), nrow = 2, byrow = TRUE))
report("t2x3", matrix(c(10, 7, 3, 4, 9, 12), nrow = 2, byrow = TRUE))
report("t3x3", matrix(c(8, 2, 5, 3, 9, 4, 2, 6, 11), nrow = 3, byrow = TRUE))
