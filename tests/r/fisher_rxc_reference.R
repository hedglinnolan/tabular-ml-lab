# Reference values for Fisher's exact test on r x c tables
# (ml/fisher_rxc.py, used by Table 1 in ml/table_one.py).
#
# R's fisher.test computes the r x c p-value exactly with the network
# algorithm (FEXACT). Base R only (stats::fisher.test, stats::chisq.test).
# Run with:
#   Rscript --vanilla tests/r/fisher_rxc_reference.R
#
# tests/test_table_one_uses_fisher_for_any_small_table.py pins the numbers
# this prints (|difference| <= 1e-8).

report <- function(name, t) {
  e <- suppressWarnings(chisq.test(t))$expected
  p <- fisher.test(t, workspace = 2e8)$p.value
  cat(sprintf("%s n=%d min_expected=%.6f fisher_p=%.17g\n", name, sum(t), min(e), p))
}

report("t2x3", matrix(c(3, 1, 6, 2, 7, 1), nrow = 2, byrow = TRUE))
report("t3x3", matrix(c(2, 0, 4, 1, 5, 1, 3, 2, 0), nrow = 3, byrow = TRUE))
report("t2x4", matrix(c(1, 4, 6, 2, 5, 1, 2, 7), nrow = 2, byrow = TRUE))
# R's own example (?fisher.test): job satisfaction by income
report("job4x4", matrix(c(1, 2, 1, 0, 3, 3, 6, 1, 10, 10, 14, 9, 6, 7, 12, 11), 4, 4))
# Table 1 shapes: two groups, a rare category; three groups
report("t2x4_rare_n2000", matrix(c(3, 160, 350, 487, 3, 140, 350, 507), nrow = 2, byrow = TRUE))
report("t3x4_n250", matrix(c(1, 2, 20, 30, 2, 1, 40, 35, 3, 4, 50, 62), nrow = 3, byrow = TRUE))
report("t2x6_rare_n1000", matrix(c(2, 4, 100, 120, 130, 144, 1, 6, 110, 115, 125, 143), nrow = 2, byrow = TRUE))
# Far from independence: a very small p-value
report("t3x3_strong", matrix(c(12, 1, 0, 2, 10, 1, 0, 3, 9), nrow = 3, byrow = TRUE))
